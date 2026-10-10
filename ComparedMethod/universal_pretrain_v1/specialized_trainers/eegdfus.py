from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from common.specialized_runtime import (
    benchmark_predictor,
    count_parameters,
    evaluate_predictor,
    resolve_device,
    save_json,
    set_seed,
    update_early_stop,
)


def _build(root: Path, cfg: Dict[str, Any], channels: int, seq_len: int, device: torch.device):
    project = root / "ComparedMethod" / "JBHI_EEGDfus_2025" / "EEGDfus-main"
    if not project.is_dir():
        raise FileNotFoundError(project)
    sys.path.insert(0, str(project))
    from denoising_model import DualBranchDenoisingModel
    from DDPM import DDPM

    m = cfg.get("model", {})
    d = cfg.get("diffusion", {})
    base = DualBranchDenoisingModel(
        feats=int(m.get("feats", 64)),
        input_channels=int(channels),
        output_channels=int(channels),
        seq_len=int(seq_len),
        d_ff=int(m.get("d_ff", 512)),
        d_k=int(m.get("d_k", 64)),
        d_v=int(m.get("d_v", m.get("d_k", 64))),
        n_heads=int(m.get("n_heads", 1)),
    )
    ddpm_cfg = {
        "train": cfg.get("train", {}),
        "diffusion": {
            "beta_start": float(d.get("beta_start", 1e-4)),
            "beta_end": float(d.get("beta_end", 2e-2)),
            "num_steps": int(d.get("num_steps", 500)),
            "schedule": str(d.get("schedule", "linear")),
        },
    }
    return DDPM(base, ddpm_cfg, device=str(device), conditional=True).to(device)


def _objective_loss(model, loader, device: torch.device, seed: int, max_batches: int = 0) -> float:
    model.eval()
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    total = 0.0
    elements = 0
    with torch.no_grad():
        for idx, (clean, noisy) in enumerate(loader):
            if max_batches > 0 and idx >= max_batches:
                break
            clean = clean.to(device, non_blocking=True).float()
            noisy = noisy.to(device, non_blocking=True).float()
            loss = model(clean, noisy)
            total += float(loss.detach().cpu())
            elements += int(clean.numel())
    return total / max(elements, 1)


def run_eegdfus(root, cfg, train_set, val_set, test_set, channels, seq_len, make_loader, check_only=False):
    train_cfg = cfg.get("train", {})
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(str(train_cfg.get("device", "auto")))
    model = _build(root, cfg, channels, seq_len, device)
    report = count_parameters(model)
    print("model: EEGDfus")
    print("model_report:", json.dumps(report, indent=2))
    print("diffusion:", json.dumps(cfg.get("diffusion", {}), indent=2))
    if check_only:
        x = torch.randn(1, channels, seq_len, device=device)
        with torch.no_grad():
            y = model.direct_denoising(x)
        if y.shape != x.shape:
            raise RuntimeError(f"EEGDfus shape mismatch: {tuple(y.shape)} vs {tuple(x.shape)}")
        print("CHECK PASS", tuple(y.shape))
        return {}

    out_dir = root / str(cfg["experiment"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "config_resolved.json", cfg)

    bs = int(train_cfg.get("batch_size", 64))
    test_bs = int(train_cfg.get("test_batch_size", bs))
    workers = int(train_cfg.get("num_workers", 0))
    train_loader = make_loader(train_set, bs, True, workers, seed + 1, drop_last=True)
    val_loader = make_loader(val_set, test_bs, False, workers, seed + 2)
    test_loader = make_loader(test_set, test_bs, False, workers, seed + 3)

    optimizer = torch.optim.Adam(model.parameters(), lr=float(train_cfg.get("lr", 1e-3)))
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=int(train_cfg.get("lr_step_size", 1500)),
        gamma=float(train_cfg.get("lr_gamma", 0.1)),
    )
    epochs = int(train_cfg.get("epochs", 1000))
    eval_every = max(1, int(train_cfg.get("eval_every", 5)))
    patience = int(train_cfg.get("early_patience", 0))
    min_delta = float(train_cfg.get("early_min_delta", 0.0))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    val_max_batches = int(train_cfg.get("val_max_batches", 0))

    best_val = float("inf")
    best_epoch = -1
    bad_epochs = 0
    history = []
    stopped_epoch = epochs

    for epoch in range(1, epochs + 1):
        if hasattr(train_set, "set_epoch"):
            train_set.set_epoch(epoch)
        model.train()
        total = 0.0
        elements = 0
        for clean, noisy in train_loader:
            clean = clean.to(device, non_blocking=True).float()
            noisy = noisy.to(device, non_blocking=True).float()
            optimizer.zero_grad(set_to_none=True)
            loss = model(clean, noisy)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.model.parameters(), grad_clip)
            optimizer.step()
            total += float(loss.detach().cpu())
            elements += int(clean.numel())
        scheduler.step()
        train_loss = total / max(elements, 1)
        row = {"epoch": epoch, "train_noise_l1_per_element": train_loss, "lr": optimizer.param_groups[0]["lr"]}

        if epoch % eval_every == 0 or epoch == epochs:
            val_loss = _objective_loss(model, val_loader, device, seed + 100000 + epoch, val_max_batches)
            row["val_noise_l1_per_element"] = val_loss
            improved, best_val, bad_epochs = update_early_stop(val_loss, best_val, bad_epochs, min_delta)
            print(f"Epoch {epoch:04d}/{epochs} train={train_loss:.7f} val={val_loss:.7f} lr={optimizer.param_groups[0]['lr']:.3g}")
            if improved:
                best_epoch = epoch
                torch.save({"model": model.state_dict(), "epoch": epoch, "best_val": best_val}, out_dir / "best.pt")
            if patience > 0 and bad_epochs >= patience:
                stopped_epoch = epoch
                history.append(row)
                save_json(out_dir / "history.json", history)
                print(f"Early stopping at epoch {epoch}; best_epoch={best_epoch}, best_val={best_val:.7f}")
                break
        else:
            print(f"Epoch {epoch:04d}/{epochs} train={train_loss:.7f} lr={optimizer.param_groups[0]['lr']:.3g}")
        history.append(row)
        save_json(out_dir / "history.json", history)
        torch.save({"model": model.state_dict(), "epoch": epoch, "best_val": best_val}, out_dir / "last.pt")

    best_path = out_dir / "best.pt"
    if not best_path.exists():
        torch.save({"model": model.state_dict(), "epoch": stopped_epoch, "best_val": best_val}, best_path)
    state = torch.load(best_path, map_location=device)
    model.load_state_dict(state["model"])
    model.eval()

    direct = evaluate_predictor(model.direct_denoising, test_loader, device)
    direct_speed = benchmark_predictor(
        model.direct_denoising, test_loader, device,
        warmup_batches=int(train_cfg.get("benchmark_warmup_batches", 2)),
        measure_batches=int(train_cfg.get("benchmark_batches", 20)),
    )
    run_sampling = bool(cfg.get("evaluation", {}).get("run_sampling", True))
    sampling = None
    sampling_speed = None
    if run_sampling:
        sampling = evaluate_predictor(model.denoising, test_loader, device)
        sampling_speed = benchmark_predictor(
            model.denoising, test_loader, device,
            warmup_batches=int(train_cfg.get("sampling_benchmark_warmup_batches", 0)),
            measure_batches=int(train_cfg.get("sampling_benchmark_batches", 3)),
        )

    result = {
        "experiment": cfg["experiment"],
        "best_epoch": int(state.get("epoch", best_epoch)),
        "stopped_epoch": int(stopped_epoch),
        "best_val_loss": float(state.get("best_val", best_val)),
        "test": {"direct": direct, "sampling": sampling},
        "model": report,
        "efficiency": {"direct": direct_speed, "sampling": sampling_speed},
        "channels": int(channels),
        "nfe": {"direct": 1, "sampling": int(cfg.get("diffusion", {}).get("num_steps", 500)) if run_sampling else None},
    }
    save_json(out_dir / "result.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result
