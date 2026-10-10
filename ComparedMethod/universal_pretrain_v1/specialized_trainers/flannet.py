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


def _build(root: Path, cfg: Dict[str, Any], channels: int, seq_len: int, device: torch.device):
    project = root / "ComparedMethod" / "JNE_FLANNET_GAN_2025"
    if not project.is_dir():
        raise FileNotFoundError(project)
    sys.path.insert(0, str(project))
    from flanet.models.flanet import FLANetGenerator, PatchDiscriminator
    from flanet.models.losses import discriminator_lsgan_loss, generator_total_loss

    m = cfg.get("model", {})
    generator = FLANetGenerator(
        in_ch=int(channels),
        seq_len=int(seq_len),
        base_channels=int(m.get("base_channels", 64)),
        fs=int(m.get("fs", 256)),
        ssafe_blocks=int(m.get("ssafe_blocks", 3)),
        heads=int(m.get("heads", 4)),
        dropout=float(m.get("dropout", 0.1)),
    ).to(device)
    discriminator = PatchDiscriminator(
        in_ch=int(channels),
        base=int(m.get("disc_base", 64)),
    ).to(device)
    return generator, discriminator, discriminator_lsgan_loss, generator_total_loss


def run_flannet(root, cfg, train_set, val_set, test_set, channels, seq_len, make_loader, check_only=False):
    train_cfg = cfg.get("train", {})
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(str(train_cfg.get("device", "auto")))
    G, D, d_loss_fn, g_loss_fn = _build(root, cfg, channels, seq_len, device)
    report_g = count_parameters(G)
    report_d = count_parameters(D)
    print("model: FLANNET-GAN")
    print("generator_report:", json.dumps(report_g, indent=2))
    print("discriminator_report:", json.dumps(report_d, indent=2))
    if check_only:
        # The multi-channel attention forward is very slow on CPU. Instantiation
        # is sufficient there; CUDA or single-channel mode performs a full check.
        if device.type == "cuda" or int(channels) == 1:
            x = torch.randn(2, channels, seq_len, device=device)
            with torch.no_grad():
                y = G(x)
                s = D(y)
            if y.shape != x.shape:
                raise RuntimeError(f"FLANNET shape mismatch: {tuple(y.shape)} vs {tuple(x.shape)}")
            print("CHECK PASS", tuple(y.shape), tuple(s.shape))
        else:
            print("CHECK PASS instantiation; multi-channel CPU forward skipped")
        return {}

    out_dir = root / str(cfg["experiment"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "config_resolved.json", cfg)

    bs = int(train_cfg.get("batch_size", 8))
    test_bs = int(train_cfg.get("test_batch_size", bs))
    workers = int(train_cfg.get("num_workers", 0))
    train_loader = make_loader(train_set, bs, True, workers, seed + 1, drop_last=True)
    val_loader = make_loader(val_set, test_bs, False, workers, seed + 2)
    test_loader = make_loader(test_set, test_bs, False, workers, seed + 3)

    lr = float(train_cfg.get("lr", 1e-5))
    min_lr = float(train_cfg.get("min_lr", 1e-6))
    epochs = int(train_cfg.get("epochs", 20))
    alpha = float(train_cfg.get("alpha", 0.05))
    beta = float(train_cfg.get("beta", 0.3))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    eval_every = max(1, int(train_cfg.get("eval_every", 1)))
    patience = int(train_cfg.get("early_patience", 0))
    min_delta = float(train_cfg.get("early_min_delta", 0.0))

    opt_g = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    sch_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=max(1, epochs), eta_min=min_lr)
    sch_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=max(1, epochs), eta_min=min_lr)

    best_val = float("inf")
    best_epoch = -1
    bad_epochs = 0
    stopped_epoch = epochs
    history = []

    for epoch in range(1, epochs + 1):
        if hasattr(train_set, "set_epoch"):
            train_set.set_epoch(epoch)
        G.train()
        D.train()
        sums = {"g": 0.0, "d": 0.0, "mse": 0.0, "adv": 0.0, "sdd": 0.0}
        batches = 0
        for clean, noisy in train_loader:
            clean = clean.to(device, non_blocking=True).float()
            noisy = noisy.to(device, non_blocking=True).float()

            # Discriminator update.
            opt_d.zero_grad(set_to_none=True)
            with torch.no_grad():
                fake_detached = G(noisy)
            real_score = D(clean)
            fake_score = D(fake_detached)
            d_loss = d_loss_fn(real_score, fake_score)
            d_loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(D.parameters(), grad_clip)
            opt_d.step()

            # Generator update. Freeze discriminator weights but retain gradient to input.
            for p in D.parameters():
                p.requires_grad_(False)
            opt_g.zero_grad(set_to_none=True)
            fake = G(noisy)
            fake_score, fake_feat = D(fake, return_features=True)
            _, clean_feat = D(clean, return_features=True)
            g_loss, parts = g_loss_fn(
                fake, clean, fake_score,
                clean_feat=clean_feat.detach(),
                denoised_feat=fake_feat,
                alpha=alpha,
                beta=beta,
            )
            g_loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(G.parameters(), grad_clip)
            opt_g.step()
            for p in D.parameters():
                p.requires_grad_(True)

            sums["g"] += float(g_loss.detach().cpu())
            sums["d"] += float(d_loss.detach().cpu())
            sums["mse"] += float(parts["mse"])
            sums["adv"] += float(parts["adv"])
            sums["sdd"] += float(parts["sdd"])
            batches += 1

        sch_g.step()
        sch_d.step()
        row = {
            "epoch": epoch,
            "train_g_loss": sums["g"] / max(batches, 1),
            "train_d_loss": sums["d"] / max(batches, 1),
            "train_mse": sums["mse"] / max(batches, 1),
            "train_adv": sums["adv"] / max(batches, 1),
            "train_sdd": sums["sdd"] / max(batches, 1),
            "lr": opt_g.param_groups[0]["lr"],
        }

        if epoch % eval_every == 0 or epoch == epochs:
            G.eval()
            val = evaluate_predictor(G, val_loader, device)
            row.update({f"val_{k}": v for k, v in val.items()})
            improved, best_val, bad_epochs = update_early_stop(val["loss"], best_val, bad_epochs, min_delta)
            print(
                f"Epoch {epoch:03d}/{epochs} G={row['train_g_loss']:.6f} D={row['train_d_loss']:.6f} "
                f"val={val['loss']:.6f} CC={val['cc']:.5f} RRMSE_t={val['rrmse_t']:.5f}"
            )
            if improved:
                best_epoch = epoch
                torch.save(
                    {"generator": G.state_dict(), "discriminator": D.state_dict(), "epoch": epoch, "best_val": best_val},
                    out_dir / "best.pt",
                )
            if patience > 0 and bad_epochs >= patience:
                stopped_epoch = epoch
                history.append(row)
                save_json(out_dir / "history.json", history)
                print(f"Early stopping at epoch {epoch}; best_epoch={best_epoch}, best_val={best_val:.7f}")
                break
        else:
            print(f"Epoch {epoch:03d}/{epochs} G={row['train_g_loss']:.6f} D={row['train_d_loss']:.6f}")
        history.append(row)
        save_json(out_dir / "history.json", history)
        torch.save(
            {"generator": G.state_dict(), "discriminator": D.state_dict(), "epoch": epoch, "best_val": best_val},
            out_dir / "last.pt",
        )

    best_path = out_dir / "best.pt"
    if not best_path.exists():
        torch.save(
            {"generator": G.state_dict(), "discriminator": D.state_dict(), "epoch": stopped_epoch, "best_val": best_val},
            best_path,
        )
    state = torch.load(best_path, map_location=device)
    G.load_state_dict(state["generator"])
    G.eval()
    test = evaluate_predictor(G, test_loader, device)
    speed = benchmark_predictor(
        G, test_loader, device,
        warmup_batches=int(train_cfg.get("benchmark_warmup_batches", 2)),
        measure_batches=int(train_cfg.get("benchmark_batches", 20)),
    )
    result = {
        "experiment": cfg["experiment"],
        "best_epoch": int(state.get("epoch", best_epoch)),
        "stopped_epoch": int(stopped_epoch),
        "best_val_loss": float(state.get("best_val", best_val)),
        "test": test,
        "model": {
            "generator": report_g,
            "discriminator": report_d,
            "training_parameters_million": report_g["parameters_million"] + report_d["parameters_million"],
            "inference_parameters_million": report_g["parameters_million"],
        },
        "efficiency": speed,
        "channels": int(channels),
    }
    save_json(out_dir / "result.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result
