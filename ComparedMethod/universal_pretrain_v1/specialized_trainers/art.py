from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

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


def _load_art(root: Path):
    project = root / "ComparedMethod" / "NeuroImage_ART"
    if not project.is_dir():
        raise FileNotFoundError(project)
    sys.path.insert(0, str(project))
    from art_ssed_utils import RunConfig, art_forward, art_loss, build_art_model
    return RunConfig, art_forward, art_loss, build_art_model


def run_art(root, cfg, train_set, val_set, test_set, channels, seq_len, make_loader, check_only=False):
    train_cfg = cfg.get("train", {})
    model_cfg = cfg.get("model", {})
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(str(train_cfg.get("device", "auto")))
    RunConfig, art_forward, art_loss, build_art_model = _load_art(root)
    run_cfg = RunConfig(
        channels=int(channels),
        seq_len=int(seq_len),
        target_sequence=str(model_cfg.get("target_sequence", "noise")),
        num_layers=int(model_cfg.get("num_layers", 2)),
        d_model=int(model_cfg.get("d_model", 128)),
        d_ff=int(model_cfg.get("d_ff", 2048)),
        heads=int(model_cfg.get("heads", 8)),
        dropout=float(model_cfg.get("dropout", 0.1)),
    )
    model = build_art_model(run_cfg).to(device)
    report = count_parameters(model)
    target_sequence = str(model_cfg.get("target_sequence", "noise"))
    append_mode = str(model_cfg.get("append_mode", "zero"))
    ignore_last = bool(model_cfg.get("ignore_last_loss", True))

    def predict(noisy: torch.Tensor) -> torch.Tensor:
        return art_forward(model, noisy, clean=None, target_sequence=target_sequence, append_mode=append_mode)

    def train_predict(noisy: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
        return art_forward(model, noisy, clean=clean, target_sequence=target_sequence, append_mode=append_mode)

    print("model: ART")
    print("model_report:", json.dumps(report, indent=2))
    if check_only:
        # A full 512-point ART forward is expensive on CPU. A short sequence
        # validates the original model interface without changing training.
        check_len = min(int(seq_len), 64)
        x = torch.randn(1, channels, check_len, device=device)
        with torch.no_grad():
            y = predict(x)
        if y.shape != x.shape:
            raise RuntimeError(f"ART shape mismatch: {tuple(y.shape)} vs {tuple(x.shape)}")
        print("CHECK PASS", tuple(y.shape), f"short_check_len={check_len}")
        return {}

    out_dir = root / str(cfg["experiment"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "config_resolved.json", cfg)

    bs = int(train_cfg.get("batch_size", 8))
    test_bs = int(train_cfg.get("test_batch_size", bs))
    workers = int(train_cfg.get("num_workers", 0))
    train_loader = make_loader(train_set, bs, True, workers, seed + 1, drop_last=False)
    val_loader = make_loader(val_set, test_bs, False, workers, seed + 2)
    test_loader = make_loader(test_set, test_bs, False, workers, seed + 3)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(train_cfg.get("lr", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )
    epochs = int(train_cfg.get("epochs", 20))
    eval_every = max(1, int(train_cfg.get("eval_every", 1)))
    patience = int(train_cfg.get("early_patience", 0))
    min_delta = float(train_cfg.get("early_min_delta", 0.0))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))

    best_val = float("inf")
    best_epoch = -1
    bad_epochs = 0
    stopped_epoch = epochs
    history = []

    def loss_fn(pred: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
        return art_loss(pred, clean, ignore_last=ignore_last)

    for epoch in range(1, epochs + 1):
        if hasattr(train_set, "set_epoch"):
            train_set.set_epoch(epoch)
        model.train()
        total = 0.0
        samples = 0
        for clean, noisy in train_loader:
            clean = clean.to(device, non_blocking=True).float()
            noisy = noisy.to(device, non_blocking=True).float()
            optimizer.zero_grad(set_to_none=True)
            pred = train_predict(noisy, clean)
            loss = loss_fn(pred, clean)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            bs_now = int(clean.shape[0])
            total += float(loss.detach().cpu()) * bs_now
            samples += bs_now
        train_loss = total / max(samples, 1)
        row = {"epoch": epoch, "train_loss": train_loss, "lr": optimizer.param_groups[0]["lr"]}

        if epoch % eval_every == 0 or epoch == epochs:
            model.eval()
            val = evaluate_predictor(predict, val_loader, device, loss_fn=loss_fn)
            row.update({f"val_{k}": v for k, v in val.items()})
            improved, best_val, bad_epochs = update_early_stop(val["loss"], best_val, bad_epochs, min_delta)
            print(
                f"Epoch {epoch:03d}/{epochs} train={train_loss:.6f} val={val['loss']:.6f} "
                f"CC={val['cc']:.5f} RRMSE_t={val['rrmse_t']:.5f}"
            )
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
            print(f"Epoch {epoch:03d}/{epochs} train={train_loss:.6f}")
        history.append(row)
        save_json(out_dir / "history.json", history)
        torch.save({"model": model.state_dict(), "epoch": epoch, "best_val": best_val}, out_dir / "last.pt")

    best_path = out_dir / "best.pt"
    if not best_path.exists():
        torch.save({"model": model.state_dict(), "epoch": stopped_epoch, "best_val": best_val}, best_path)
    state = torch.load(best_path, map_location=device)
    model.load_state_dict(state["model"])
    model.eval()
    test = evaluate_predictor(predict, test_loader, device, loss_fn=loss_fn)
    speed = benchmark_predictor(
        predict, test_loader, device,
        warmup_batches=int(train_cfg.get("benchmark_warmup_batches", 2)),
        measure_batches=int(train_cfg.get("benchmark_batches", 20)),
    )
    result = {
        "experiment": cfg["experiment"],
        "best_epoch": int(state.get("epoch", best_epoch)),
        "stopped_epoch": int(stopped_epoch),
        "best_val_loss": float(state.get("best_val", best_val)),
        "test": test,
        "model": report,
        "efficiency": speed,
        "channels": int(channels),
        "target_sequence": target_sequence,
        "append_mode": append_mode,
    }
    save_json(out_dir / "result.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result
