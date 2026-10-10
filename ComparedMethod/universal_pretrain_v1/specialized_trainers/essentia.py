from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn.functional as F

from common.specialized_runtime import (
    benchmark_predictor,
    count_parameters,
    evaluate_predictor,
    resolve_device,
    save_json,
    set_seed,
    update_early_stop,
)


def _load_classes(root: Path):
    project = root / "ComparedMethod" / "IEEE_ISSCAP_Essentia"
    if not project.is_dir():
        raise FileNotFoundError(project)
    sys.path.insert(0, str(project))
    from essentia_ssed import (
        ContrastiveSemanticTFNew,
        ContrastiveSemanticTFMulti,
        GaussianDiffusionE2ELoss,
        InfoNCELoss,
        UnetNKDMSem,
    )
    return ContrastiveSemanticTFNew, ContrastiveSemanticTFMulti, GaussianDiffusionE2ELoss, InfoNCELoss, UnetNKDMSem


def _negative_batch(noisy: torch.Tensor) -> torch.Tensor:
    if noisy.shape[0] <= 1:
        return noisy
    perm = torch.randperm(noisy.shape[0], device=noisy.device)
    if torch.equal(perm, torch.arange(noisy.shape[0], device=noisy.device)):
        perm = torch.roll(perm, shifts=1)
    return noisy[perm]


def run_essentia(root, cfg, train_set, val_set, test_set, channels, seq_len, make_loader, check_only=False):
    train_cfg = cfg.get("train", {})
    model_cfg = cfg.get("model", {})
    diff_cfg = cfg.get("diffusion", {})
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(str(train_cfg.get("device", "auto")))
    ContrastiveSemanticTFNew, ContrastiveSemanticTFMulti, GaussianDiffusionE2ELoss, InfoNCELoss, UnetNKDMSem = _load_classes(root)

    unet = UnetNKDMSem(
        dim=int(model_cfg.get("base_dim", 32)),
        signal_length=int(seq_len),
        dim_mults=tuple(int(v) for v in model_cfg.get("dim_mults", [1, 2, 4, 8])),
        channels=int(channels),
        guided_sr3=False,
        latent_diffusion=bool(model_cfg.get("latent_diffusion", True)),
        attn_heads=int(model_cfg.get("attn_heads", 8)),
        attn_dim_head=int(model_cfg.get("attn_dim_head", 64)),
    ).to(device)
    diffusion = GaussianDiffusionE2ELoss(
        model=unet,
        signal_length=int(seq_len),
        timesteps=int(diff_cfg.get("timesteps", 1000)),
        sampling_timesteps=int(diff_cfg.get("sampling_timesteps", 10)),
        beta_schedule=str(diff_cfg.get("beta_schedule", "linear")),
        ddim_sampling_eta=float(diff_cfg.get("ddim_eta", 0.5)),
    ).to(device)
    if int(channels) == 1:
        contrastive = ContrastiveSemanticTFNew(signal_length=int(seq_len)).to(device)
    else:
        contrastive = ContrastiveSemanticTFMulti(signal_length=int(seq_len), input_channels=int(channels)).to(device)
    info_loss = InfoNCELoss(temperature=float(model_cfg.get("temperature", 1.0))).to(device)
    report = count_parameters(diffusion, contrastive)

    def to_model(x: torch.Tensor) -> torch.Tensor:
        if int(channels) == 1:
            if x.ndim != 3 or x.shape[1] != 1:
                raise ValueError(f"Essentia single expects [B,1,T], got {tuple(x.shape)}")
            return x[:, 0, :]
        return x

    def from_model(x: torch.Tensor) -> torch.Tensor:
        if int(channels) == 1 and x.ndim == 2:
            return x.unsqueeze(1)
        return x

    def predict(noisy: torch.Tensor) -> torch.Tensor:
        noisy_m = to_model(noisy)
        semantic = contrastive(noisy_m)
        return from_model(diffusion.contrastive_sample(noisy_m, semantic, show_progress=False))

    print("model: Essentia")
    print("model_report:", json.dumps(report, indent=2))
    print("diffusion:", json.dumps(diff_cfg, indent=2))
    if check_only:
        # Full sampling is intentionally skipped in check-only because it is expensive.
        x = torch.randn(1, channels, seq_len, device=device)
        with torch.no_grad():
            semantic = contrastive(to_model(x))
        if semantic.shape != (1, seq_len):
            raise RuntimeError(f"Essentia semantic shape mismatch: {tuple(semantic.shape)}")
        print("CHECK PASS semantic", tuple(semantic.shape), "sampling skipped")
        return {}

    out_dir = root / str(cfg["experiment"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "config_resolved.json", cfg)

    bs = int(train_cfg.get("batch_size", 128))
    test_bs = int(train_cfg.get("test_batch_size", bs))
    workers = int(train_cfg.get("num_workers", 0))
    train_loader = make_loader(train_set, bs, True, workers, seed + 1, drop_last=False)
    val_loader = make_loader(val_set, test_bs, False, workers, seed + 2)
    test_loader = make_loader(test_set, test_bs, False, workers, seed + 3)

    parameters = list(diffusion.parameters()) + list(contrastive.parameters())
    optimizer = torch.optim.Adam(
        parameters,
        lr=float(train_cfg.get("lr", 1e-5)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
        betas=(0.9, 0.99),
    )
    epochs = int(train_cfg.get("epochs", 300))
    eval_every = max(1, int(train_cfg.get("eval_every", 5)))
    patience = int(train_cfg.get("early_patience", 0))
    min_delta = float(train_cfg.get("early_min_delta", 0.0))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    contrastive_weight = float(train_cfg.get("contrastive_weight", 0.1))
    x0_weight = float(train_cfg.get("x0_weight", 0.0))
    val_max_batches = int(train_cfg.get("val_max_batches", 0))

    best_val = float("inf")
    best_epoch = -1
    bad_epochs = 0
    stopped_epoch = epochs
    history = []

    for epoch in range(1, epochs + 1):
        if hasattr(train_set, "set_epoch"):
            train_set.set_epoch(epoch)
        diffusion.train()
        contrastive.train()
        sums = {"total": 0.0, "nkdm": 0.0, "contrastive": 0.0, "x0": 0.0}
        batches = 0
        for clean, noisy in train_loader:
            clean = clean.to(device, non_blocking=True).float()
            noisy = noisy.to(device, non_blocking=True).float()
            optimizer.zero_grad(set_to_none=True)

            clean_m = to_model(clean)
            noisy_m = to_model(noisy)
            semantic_noisy = contrastive(noisy_m)
            semantic_clean = contrastive(clean_m)
            semantic_neg = contrastive(_negative_batch(noisy_m))
            if x0_weight > 0:
                noise, pred_noise, pred_x0 = diffusion.contrastive_forward_pn(noisy_m, clean_m, semantic_noisy)
                x0_loss = F.mse_loss(pred_x0, clean_m)
            else:
                noise, pred_noise = diffusion.contrastive_forward(noisy_m, clean_m, semantic_noisy)
                x0_loss = clean_m.new_zeros(())
            nkdm_loss = F.mse_loss(pred_noise, noise)
            c_loss = info_loss(semantic_noisy, semantic_clean, semantic_neg)
            loss = nkdm_loss + contrastive_weight * c_loss + x0_weight * x0_loss
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(parameters, grad_clip)
            optimizer.step()

            sums["total"] += float(loss.detach().cpu())
            sums["nkdm"] += float(nkdm_loss.detach().cpu())
            sums["contrastive"] += float(c_loss.detach().cpu())
            sums["x0"] += float(x0_loss.detach().cpu())
            batches += 1

        row = {
            "epoch": epoch,
            "train_loss": sums["total"] / max(batches, 1),
            "train_nkdm_loss": sums["nkdm"] / max(batches, 1),
            "train_contrastive_loss": sums["contrastive"] / max(batches, 1),
            "train_x0_loss": sums["x0"] / max(batches, 1),
            "lr": optimizer.param_groups[0]["lr"],
        }

        if epoch % eval_every == 0 or epoch == epochs:
            diffusion.eval()
            contrastive.eval()
            val = evaluate_predictor(predict, val_loader, device, max_batches=val_max_batches)
            row.update({f"val_{k}": v for k, v in val.items()})
            improved, best_val, bad_epochs = update_early_stop(val["loss"], best_val, bad_epochs, min_delta)
            print(
                f"Epoch {epoch:03d}/{epochs} train={row['train_loss']:.6f} val={val['loss']:.6f} "
                f"CC={val['cc']:.5f} RRMSE_t={val['rrmse_t']:.5f}"
            )
            if improved:
                best_epoch = epoch
                torch.save(
                    {"diffusion": diffusion.state_dict(), "contrastive": contrastive.state_dict(), "epoch": epoch, "best_val": best_val},
                    out_dir / "best.pt",
                )
            if patience > 0 and bad_epochs >= patience:
                stopped_epoch = epoch
                history.append(row)
                save_json(out_dir / "history.json", history)
                print(f"Early stopping at epoch {epoch}; best_epoch={best_epoch}, best_val={best_val:.7f}")
                break
        else:
            print(f"Epoch {epoch:03d}/{epochs} train={row['train_loss']:.6f}")
        history.append(row)
        save_json(out_dir / "history.json", history)
        torch.save(
            {"diffusion": diffusion.state_dict(), "contrastive": contrastive.state_dict(), "epoch": epoch, "best_val": best_val},
            out_dir / "last.pt",
        )

    best_path = out_dir / "best.pt"
    if not best_path.exists():
        torch.save(
            {"diffusion": diffusion.state_dict(), "contrastive": contrastive.state_dict(), "epoch": stopped_epoch, "best_val": best_val},
            best_path,
        )
    state = torch.load(best_path, map_location=device)
    diffusion.load_state_dict(state["diffusion"])
    contrastive.load_state_dict(state["contrastive"])
    diffusion.eval()
    contrastive.eval()
    test = evaluate_predictor(predict, test_loader, device)
    speed = benchmark_predictor(
        predict, test_loader, device,
        warmup_batches=int(train_cfg.get("benchmark_warmup_batches", 1)),
        measure_batches=int(train_cfg.get("benchmark_batches", 5)),
    )
    result = {
        "experiment": cfg["experiment"],
        "best_epoch": int(state.get("epoch", best_epoch)),
        "stopped_epoch": int(stopped_epoch),
        "best_val_loss": float(state.get("best_val", best_val)),
        "test": {"sampling": test},
        "model": report,
        "efficiency": {"sampling": speed},
        "channels": int(channels),
        "nfe": int(diff_cfg.get("sampling_timesteps", 10)),
    }
    save_json(out_dir / "result.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result
