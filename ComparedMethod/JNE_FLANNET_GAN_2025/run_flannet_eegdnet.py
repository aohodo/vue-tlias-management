from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from flanet.models.flanet import FLANetGenerator, PatchDiscriminator
from flanet.models.losses import discriminator_lsgan_loss, generator_total_loss
from eegdnet_adapter.EEGDenoiseNetDataset_V5_0 import get_EEGDenoiseNet_dataset
from eegdnet_adapter.metrics_eegdnet import CC, RRMSE, RRMSE_s, SNR, SNR_improvement, metric_bundle

EPS = 1e-8


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def load_yaml(path: str) -> dict:
    p = Path(path).expanduser().resolve()
    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg["_config_path"] = str(p)
    cfg["_config_dir"] = str(p.parent)
    return cfg


def count_params_m(model: nn.Module, trainable_only: bool = True) -> float:
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    return sum(p.numel() for p in model.parameters()) / 1e6


def infer_shape(dataset):
    clean, _ = dataset[0]
    if clean.ndim == 2:
        channels, seq_len = int(clean.shape[0]), int(clean.shape[1])
    elif clean.ndim == 1:
        channels, seq_len = 1, int(clean.shape[0])
    else:
        raise ValueError(f"Unsupported sample shape: {tuple(clean.shape)}")
    return channels, seq_len


def build_loaders(cfg: dict, batch_size: int, test_batch_size: int, num_workers: int):
    train_set, val_set, test_set = get_EEGDenoiseNet_dataset(cfg)
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    return train_set, val_set, test_set, train_loader, val_loader, test_loader


def normalize_for_model(batch, device):
    clean, noisy = batch
    clean = clean.float().to(device, non_blocking=True)
    noisy = noisy.float().to(device, non_blocking=True)
    if clean.ndim == 2:
        clean = clean.unsqueeze(1)
    if noisy.ndim == 2:
        noisy = noisy.unsqueeze(1)
    if clean.ndim != 3 or noisy.ndim != 3:
        raise ValueError(f"Expected [B,C,T] after normalization, got clean={tuple(clean.shape)}, noisy={tuple(noisy.shape)}")
    return clean, noisy


def output_to_3d(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 3:
        return x
    if x.ndim == 2:
        return x.unsqueeze(1)
    if x.ndim == 4 and x.shape[1] == 1:
        return x[:, 0]
    raise ValueError(f"Unexpected tensor shape: {tuple(x.shape)}")


def train_one_epoch(G, D, loader, opt_g, opt_d, device, alpha: float, beta: float, amp: bool, grad_clip: float):
    G.train()
    D.train()
    total = {"d_loss": 0.0, "g_loss": 0.0, "mse": 0.0, "adv": 0.0, "sdd": 0.0}
    total_n = 0
    scaler = train_one_epoch.scaler if amp and device.type == "cuda" else None

    for batch in loader:
        clean, noisy = normalize_for_model(batch, device)
        bs = int(clean.shape[0])

        # Train discriminator.
        opt_d.zero_grad(set_to_none=True)
        if scaler is not None:
            with torch.cuda.amp.autocast():
                with torch.no_grad():
                    fake = G(noisy)
                real_score = D(clean)
                fake_score = D(fake.detach())
                d_loss = discriminator_lsgan_loss(real_score, fake_score)
            scaler.scale(d_loss).backward()
            scaler.step(opt_d)
        else:
            with torch.no_grad():
                fake = G(noisy)
            real_score = D(clean)
            fake_score = D(fake.detach())
            d_loss = discriminator_lsgan_loss(real_score, fake_score)
            d_loss.backward()
            opt_d.step()

        # Train generator.
        opt_g.zero_grad(set_to_none=True)
        if scaler is not None:
            with torch.cuda.amp.autocast():
                fake = G(noisy)
                fake_score, fake_feat = D(fake, return_features=True)
                _, clean_feat = D(clean, return_features=True)
                g_loss, parts = generator_total_loss(
                    fake,
                    clean,
                    fake_score,
                    clean_feat.detach(),
                    fake_feat,
                    alpha=alpha,
                    beta=beta,
                )
            scaler.scale(g_loss).backward()
            if grad_clip > 0:
                scaler.unscale_(opt_g)
                torch.nn.utils.clip_grad_norm_(G.parameters(), grad_clip)
            scaler.step(opt_g)
            scaler.update()
        else:
            fake = G(noisy)
            fake_score, fake_feat = D(fake, return_features=True)
            _, clean_feat = D(clean, return_features=True)
            g_loss, parts = generator_total_loss(
                fake,
                clean,
                fake_score,
                clean_feat.detach(),
                fake_feat,
                alpha=alpha,
                beta=beta,
            )
            g_loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(G.parameters(), grad_clip)
            opt_g.step()

        total["d_loss"] += float(d_loss.detach().cpu().item()) * bs
        total["g_loss"] += float(g_loss.detach().cpu().item()) * bs
        for k in ["mse", "adv", "sdd"]:
            total[k] += float(parts[k]) * bs
        total_n += bs

    return {k: v / max(total_n, 1) for k, v in total.items()}


train_one_epoch.scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())


@torch.no_grad()
def validate_loss(G, loader, criterion, device):
    G.eval()
    total_loss = 0.0
    total_n = 0
    for batch in loader:
        clean, noisy = normalize_for_model(batch, device)
        pred = G(noisy)
        loss = criterion(pred, clean)
        bs = int(clean.shape[0])
        total_loss += float(loss.detach().cpu().item()) * bs
        total_n += bs
    return total_loss / max(total_n, 1)


@torch.no_grad()
def collect_predictions(G, loader, device, measure_time: bool = True):
    G.eval()
    clean_all = []
    noisy_all = []
    pred_all = []
    elapsed = 0.0
    total_n = 0

    for batch in loader:
        clean, noisy = normalize_for_model(batch, device)
        if measure_time and device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        pred = G(noisy)
        if measure_time and device.type == "cuda":
            torch.cuda.synchronize(device)
        if measure_time:
            elapsed += time.perf_counter() - t0
        total_n += int(clean.shape[0])
        clean_all.append(output_to_3d(clean).detach().cpu().numpy())
        noisy_all.append(output_to_3d(noisy).detach().cpu().numpy())
        pred_all.append(output_to_3d(pred).detach().cpu().numpy())

    clean_np = np.concatenate(clean_all, axis=0)
    noisy_np = np.concatenate(noisy_all, axis=0)
    pred_np = np.concatenate(pred_all, axis=0)
    ms_per_sample = 1000.0 * elapsed / max(total_n, 1)
    return clean_np, noisy_np, pred_np, ms_per_sample, elapsed, total_n


def print_overall(clean_np, noisy_np, pred_np, ms_per_sample, elapsed, total_n):
    m = metric_bundle(clean_np, noisy_np, pred_np)
    print("=" * 104)
    print(f"Noisy       CC={m['noisy_cc']:.4f}, RRMSE_t={m['noisy_rrmse_t']:.4f}, RRMSE_f={m['noisy_rrmse_f']:.4f}, SNR={m['noisy_snr']:.4f}")
    print(f"FLANet-GAN  CC={m['denoise_cc']:.4f}, RRMSE_t={m['denoise_rrmse_t']:.4f}, RRMSE_f={m['denoise_rrmse_f']:.4f}, SNR={m['denoise_snr']:.4f}, SNRi={m['snri']:.4f}")
    print(f"FLANet-GAN inference time: {ms_per_sample:.4f} ms/sample, total={elapsed:.4f}s, N={total_n}")
    print("=" * 104)
    return m


def print_snr_table(clean_np, noisy_np, pred_np, cfg):
    snr_grid = [float(x) for x in cfg.get("test_snr_grid", [-7.0, -5.0, -2.0, 0.0, 2.0, 6.0, 12.0])]
    if len(snr_grid) <= 0 or clean_np.shape[0] % len(snr_grid) != 0:
        print("[WARN] Cannot split test set by SNR grid; skipping SNR table.")
        return []
    block = clean_np.shape[0] // len(snr_grid)
    rows = []
    print("=" * 140)
    print("SNR(dB) | Noisy CC Noisy RRMSE_t Noisy RRMSE_f Noisy SNR | FLANet-GAN CC FLANet-GAN RRMSE_t FLANet-GAN RRMSE_f FLANet-GAN SNR FLANet-GAN SNRi")
    print("-" * 140)
    for i, snr in enumerate(snr_grid):
        s = i * block
        e = (i + 1) * block
        cn = clean_np[s:e]
        nn = noisy_np[s:e]
        pp = pred_np[s:e]
        row = {
            "snr_db": snr,
            "noisy_cc": CC(cn, nn),
            "noisy_rrmse_t": RRMSE(nn, cn),
            "noisy_rrmse_f": RRMSE_s(nn, cn),
            "noisy_snr": SNR(cn, nn),
            "flanet_cc": CC(cn, pp),
            "flanet_rrmse_t": RRMSE(pp, cn),
            "flanet_rrmse_f": RRMSE_s(pp, cn),
            "flanet_snr": SNR(cn, pp),
            "flanet_snri": SNR_improvement(nn, pp, cn),
        }
        rows.append(row)
        print(
            f"{snr:7.1f} | "
            f"{row['noisy_cc']:8.4f} {row['noisy_rrmse_t']:13.4f} {row['noisy_rrmse_f']:13.4f} {row['noisy_snr']:9.4f} | "
            f"{row['flanet_cc']:12.4f} {row['flanet_rrmse_t']:19.4f} {row['flanet_rrmse_f']:19.4f} {row['flanet_snr']:14.4f} {row['flanet_snri']:15.4f}"
        )
    print("=" * 140)
    return rows


def parse_args():
    p = argparse.ArgumentParser(description="Zero-intrusion FLANet-GAN runner for EEGDenoiseNet V5.0 only.")
    p.add_argument("--mode", choices=["train", "test", "train_test"], default="train_test")
    p.add_argument("--config", default="eegdnet_adapter/EEGDenoiseNet.yaml")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--output_dir", default="runs/FLANet_GAN_EEGDenoiseNet")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--test_batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--min_lr", type=float, default=1e-6)
    p.add_argument("--valid_epoch_interval", type=int, default=5)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--base_channels", type=int, default=64)
    p.add_argument("--ssafe_blocks", type=int, default=3)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--disc_base", type=int, default=64)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--beta", type=float, default=0.3)
    p.add_argument("--grad_clip", type=float, default=5.0)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_yaml(args.config)
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    setup_seed(seed)

    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_set, val_set, test_set, train_loader, val_loader, test_loader = build_loaders(
        cfg, args.batch_size, args.test_batch_size, args.num_workers
    )
    channels, seq_len = infer_shape(train_set)
    sample_rate = int(cfg.get("sample_rate", cfg.get("fs", 256)))

    print("========== FLANet-GAN EEGDenoiseNet zero-intrusion runner ==========")
    print("config:", cfg["_config_path"])
    print("device:", device)
    print(f"Inferred signal shape: channels={channels}, seq_len={seq_len}, sample_rate={sample_rate}")
    print(f"epochs={args.epochs}, batch_size={args.batch_size}, test_batch_size={args.test_batch_size}, lr={args.lr}")

    G = FLANetGenerator(
        in_ch=channels,
        seq_len=seq_len,
        base_channels=args.base_channels,
        fs=sample_rate,
        ssafe_blocks=args.ssafe_blocks,
        heads=args.heads,
        dropout=args.dropout,
    ).to(device)
    D = PatchDiscriminator(in_ch=channels, base=args.disc_base).to(device)

    print(f"Generator parameter count: {count_params_m(G):.4f} M")
    print(f"Discriminator parameter count: {count_params_m(D):.4f} M")
    print(f"Training total parameter count: {count_params_m(G) + count_params_m(D):.4f} M")

    criterion = nn.MSELoss()
    opt_g = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))
    sch_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=max(args.epochs, 1), eta_min=args.min_lr)
    sch_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=max(args.epochs, 1), eta_min=args.min_lr)

    best_path = ckpt_dir / "best_model.pt"
    last_path = ckpt_dir / "last_model.pt"
    best_cc = -float("inf")
    start_epoch = 0

    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location=device)
        if isinstance(state, dict) and "G" in state:
            G.load_state_dict(state["G"])
            if "D" in state:
                D.load_state_dict(state["D"])
            if args.mode != "test" and "opt_g" in state:
                opt_g.load_state_dict(state["opt_g"])
            if args.mode != "test" and "opt_d" in state:
                opt_d.load_state_dict(state["opt_d"])
            start_epoch = int(state.get("epoch", 0)) if args.mode != "test" else 0
            best_cc = float(state.get("best_cc", best_cc))
        elif isinstance(state, dict) and "model" in state:
            G.load_state_dict(state["model"])
        else:
            G.load_state_dict(state)
        print("Loaded checkpoint:", args.checkpoint)

    history = []
    if args.mode in ("train", "train_test"):
        for epoch in range(start_epoch, args.epochs):
            log = train_one_epoch(G, D, train_loader, opt_g, opt_d, device, args.alpha, args.beta, args.amp, args.grad_clip)
            sch_g.step()
            sch_d.step()
            lr_now = sch_g.get_last_lr()[0]
            print(
                f"Epoch {epoch + 1}/{args.epochs} | "
                f"d_loss={log['d_loss']:.6f} | g_loss={log['g_loss']:.6f} | "
                f"mse={log['mse']:.6f} | adv={log['adv']:.6f} | sdd={log['sdd']:.6f} | lr={lr_now:.8g}"
            )
            record = {"epoch": epoch + 1, "lr": lr_now, **log}

            if (epoch + 1) % max(args.valid_epoch_interval, 1) == 0 or epoch + 1 == args.epochs:
                val_loss = validate_loss(G, val_loader, criterion, device)
                val_clean, val_noisy, val_pred, _, _, _ = collect_predictions(G, val_loader, device, measure_time=False)
                val_m = metric_bundle(val_clean, val_noisy, val_pred)
                record["val_loss"] = val_loss
                record.update({f"val_{k}": v for k, v in val_m.items()})
                print(
                    f"Validation | epoch={epoch + 1} | valid_loss={val_loss:.6f} | "
                    f"CC={val_m['denoise_cc']:.4f} | RRMSE_t={val_m['denoise_rrmse_t']:.4f} | "
                    f"RRMSE_f={val_m['denoise_rrmse_f']:.4f} | SNR={val_m['denoise_snr']:.4f}"
                )
                state = {
                    "epoch": epoch + 1,
                    "G": G.state_dict(),
                    "D": D.state_dict(),
                    "opt_g": opt_g.state_dict(),
                    "opt_d": opt_d.state_dict(),
                    "best_cc": max(best_cc, float(val_m["denoise_cc"])),
                    "config": cfg,
                    "args": vars(args),
                    "val": val_m,
                    "val_loss": val_loss,
                }
                torch.save(state, last_path)
                if float(val_m["denoise_cc"]) > best_cc:
                    best_cc = float(val_m["denoise_cc"])
                    state["best_cc"] = best_cc
                    torch.save(state, best_path)
                    print(f"Best validation CC updated to {best_cc:.6f} at epoch {epoch + 1}")

            history.append(record)
            with open(out_dir / "history.json", "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2, ensure_ascii=False)

    if args.mode == "train":
        print("Training finished. Skip test because --mode train.")
        return

    if args.mode == "train_test" and best_path.exists():
        state = torch.load(best_path, map_location=device)
        G.load_state_dict(state["G"] if isinstance(state, dict) and "G" in state else state)
        print("Loaded best checkpoint for final test:", best_path)
    elif args.mode == "test" and args.checkpoint is None:
        raise ValueError("--checkpoint is required when --mode test")

    clean_np, noisy_np, pred_np, ms_per_sample, elapsed, total_n = collect_predictions(G, test_loader, device, measure_time=True)
    overall = print_overall(clean_np, noisy_np, pred_np, ms_per_sample, elapsed, total_n)
    snr_rows = print_snr_table(clean_np, noisy_np, pred_np, cfg)
    np.savez_compressed(out_dir / "test_predictions.npz", clean=clean_np, noisy=noisy_np, denoise=pred_np)
    with open(out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"overall": overall, "snr_rows": snr_rows, "inference_ms_per_sample": ms_per_sample, "n": total_n}, f, indent=2)
    print("Saved predictions:", out_dir / "test_predictions.npz")
    print("Saved metrics:", out_dir / "test_metrics.json")


if __name__ == "__main__":
    main()
