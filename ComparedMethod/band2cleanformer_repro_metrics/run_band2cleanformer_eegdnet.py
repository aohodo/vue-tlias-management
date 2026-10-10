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

from band2cleanformer.models import ChannelSharedBand2CleanFormer, count_parameters
from eegdnet_adapter.EEGDenoiseNetDataset_V5_0 import get_EEGDenoiseNet_dataset
from eegdnet_adapter.metrics_eegdnet import CC, RRMSE, RRMSE_s, SNR, SNR_improvement, metric_bundle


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


def count_params_m(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6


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
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                              pin_memory=torch.cuda.is_available(), drop_last=False)
    val_loader = DataLoader(val_set, batch_size=test_batch_size, shuffle=False, num_workers=num_workers,
                            pin_memory=torch.cuda.is_available(), drop_last=False)
    test_loader = DataLoader(test_set, batch_size=test_batch_size, shuffle=False, num_workers=num_workers,
                             pin_memory=torch.cuda.is_available(), drop_last=False)
    return train_set, val_set, test_set, train_loader, val_loader, test_loader


def normalize_for_model(batch, device):
    clean, noisy = batch
    clean = clean.float().to(device, non_blocking=True)
    noisy = noisy.float().to(device, non_blocking=True)
    if clean.ndim == 3 and clean.shape[1] == 1:
        clean = clean[:, 0, :]
    if noisy.ndim == 3 and noisy.shape[1] == 1:
        noisy = noisy[:, 0, :]
    if clean.ndim != 2 or noisy.ndim != 2:
        raise ValueError(f"EEGDenoiseNet runner expects [B,T] or [B,1,T], got clean={tuple(clean.shape)}, noisy={tuple(noisy.shape)}")
    return clean, noisy


def to_3d(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 2:
        return x.unsqueeze(1)
    if x.ndim == 3:
        return x
    raise ValueError(f"Unexpected tensor shape: {tuple(x.shape)}")


def make_model(args, cfg: dict) -> ChannelSharedBand2CleanFormer:
    sample_rate = float(cfg.get("sample_rate", cfg.get("fs", 256)))
    return ChannelSharedBand2CleanFormer(
        sample_rate=sample_rate,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        max_len=args.max_len,
        conv_blocks=args.conv_blocks,
        temporal_downsample=args.temporal_downsample,
    )


def train_one_epoch(model, loader, optimizer, criterion, device, amp: bool, grad_clip: float):
    model.train()
    scaler = train_one_epoch.scaler if amp and device.type == "cuda" else None
    total_loss = 0.0
    total_n = 0
    for batch in loader:
        clean, noisy = normalize_for_model(batch, device)
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            with torch.cuda.amp.autocast():
                pred = model(noisy)
                loss = criterion(pred, clean)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            pred = model(noisy)
            loss = criterion(pred, clean)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        bs = int(clean.shape[0])
        total_loss += float(loss.detach().cpu().item()) * bs
        total_n += bs
    return total_loss / max(total_n, 1)


train_one_epoch.scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())


@torch.no_grad()
def validate_loss(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_n = 0
    for batch in loader:
        clean, noisy = normalize_for_model(batch, device)
        pred = model(noisy)
        loss = criterion(pred, clean)
        bs = int(clean.shape[0])
        total_loss += float(loss.detach().cpu().item()) * bs
        total_n += bs
    return total_loss / max(total_n, 1)


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    clean_all, noisy_all, pred_all = [], [], []
    elapsed = 0.0
    total_n = 0
    for batch in loader:
        clean, noisy = normalize_for_model(batch, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        pred = model(noisy)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed += time.perf_counter() - t0
        total_n += int(clean.shape[0])
        clean_all.append(to_3d(clean).detach().cpu().numpy())
        noisy_all.append(to_3d(noisy).detach().cpu().numpy())
        pred_all.append(to_3d(pred).detach().cpu().numpy())
    clean_np = np.concatenate(clean_all, axis=0).astype(np.float32)
    noisy_np = np.concatenate(noisy_all, axis=0).astype(np.float32)
    pred_np = np.concatenate(pred_all, axis=0).astype(np.float32)
    ms_per_sample = 1000.0 * elapsed / max(total_n, 1)
    return clean_np, noisy_np, pred_np, ms_per_sample, elapsed, total_n


def print_overall(clean_np, noisy_np, pred_np, ms_per_sample, elapsed, total_n):
    m = metric_bundle(clean_np, noisy_np, pred_np)
    print("=" * 104)
    print(f"Noisy             CC={m['noisy_cc']:.4f}, RRMSE_t={m['noisy_rrmse_t']:.4f}, RRMSE_f={m['noisy_rrmse_f']:.4f}, SNR={m['noisy_snr']:.4f}")
    print(f"Band2CleanFormer  CC={m['denoise_cc']:.4f}, RRMSE_t={m['denoise_rrmse_t']:.4f}, RRMSE_f={m['denoise_rrmse_f']:.4f}, SNR={m['denoise_snr']:.4f}, SNRi={m['snri']:.4f}")
    print(f"Band2CleanFormer inference time: {ms_per_sample:.4f} ms/sample, total={elapsed:.4f}s, N={total_n}")
    print("=" * 104)
    return m


def print_snr_table(clean_np, noisy_np, pred_np, cfg):
    snr_grid = [float(x) for x in cfg.get("test_snr_grid", [-7.0, -5.0, -2.0, 0.0, 2.0, 6.0, 12.0])]
    if len(snr_grid) <= 0 or clean_np.shape[0] % len(snr_grid) != 0:
        print("[WARN] Cannot split test set by SNR grid; skipping SNR table.")
        return []
    block = clean_np.shape[0] // len(snr_grid)
    rows = []
    print("=" * 150)
    print("SNR(dB) | Noisy CC Noisy RRMSE_t Noisy RRMSE_f Noisy SNR | Band2CleanFormer CC Band2CleanFormer RRMSE_t Band2CleanFormer RRMSE_f Band2CleanFormer SNR Band2CleanFormer SNRi")
    print("-" * 150)
    for i, snr in enumerate(snr_grid):
        s = i * block
        e = (i + 1) * block
        cn, nn, pp = clean_np[s:e], noisy_np[s:e], pred_np[s:e]
        row = {
            "snr_db": snr,
            "noisy_cc": CC(cn, nn),
            "noisy_rrmse_t": RRMSE(nn, cn),
            "noisy_rrmse_f": RRMSE_s(nn, cn),
            "noisy_snr": SNR(cn, nn),
            "band2_cc": CC(cn, pp),
            "band2_rrmse_t": RRMSE(pp, cn),
            "band2_rrmse_f": RRMSE_s(pp, cn),
            "band2_snr": SNR(cn, pp),
            "band2_snri": SNR_improvement(nn, pp, cn),
        }
        rows.append(row)
        print(
            f"{snr:7.1f} | "
            f"{row['noisy_cc']:8.4f} {row['noisy_rrmse_t']:13.4f} {row['noisy_rrmse_f']:13.4f} {row['noisy_snr']:9.4f} | "
            f"{row['band2_cc']:18.4f} {row['band2_rrmse_t']:25.4f} {row['band2_rrmse_f']:25.4f} {row['band2_snr']:20.4f} {row['band2_snri']:21.4f}"
        )
    print("=" * 150)
    return rows


def parse_args():
    p = argparse.ArgumentParser(description="Zero-intrusion Band2CleanFormer runner for EEGDenoiseNet V5.0 only.")
    p.add_argument("--mode", choices=["train", "test", "train_test"], default="train_test")
    p.add_argument("--config", default="eegdnet_adapter/EEGDenoiseNet.yaml")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--output_dir", default="runs/Band2CleanFormer_EEGDenoiseNet")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--test_batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--valid_epoch_interval", type=int, default=5)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--d_model", type=int, default=64)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--num_layers", type=int, default=3)
    p.add_argument("--dim_feedforward", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--max_len", type=int, default=4096)
    p.add_argument("--conv_blocks", type=int, default=2)
    p.add_argument("--temporal_downsample", type=int, default=1)
    p.add_argument("--grad_clip", type=float, default=1.0)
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

    train_set, val_set, test_set, train_loader, val_loader, test_loader = build_loaders(cfg, args.batch_size, args.test_batch_size, args.num_workers)
    channels, seq_len = infer_shape(train_set)
    print("========== Band2CleanFormer EEGDenoiseNet zero-intrusion runner ==========")
    print("config:", cfg["_config_path"])
    print("device:", device)
    print(f"Inferred signal shape: channels={channels}, seq_len={seq_len}")
    print(f"epochs={args.epochs}, batch_size={args.batch_size}, test_batch_size={args.test_batch_size}, lr={args.lr}")

    model = make_model(args, cfg).to(device)
    print(f"Parameter count: {count_params_m(model):.4f} M")
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)

    best_path = ckpt_dir / "best_model.pt"
    last_path = ckpt_dir / "last_model.pt"
    best_val = float("inf")
    start_epoch = 0

    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location=device)
        if isinstance(state, dict) and "model" in state:
            model.load_state_dict(state["model"])
            if "optimizer" in state and args.mode != "test":
                optimizer.load_state_dict(state["optimizer"])
            start_epoch = int(state.get("epoch", 0)) if args.mode != "test" else 0
            best_val = float(state.get("best_val", best_val))
        else:
            model.load_state_dict(state)
        print("Loaded checkpoint:", args.checkpoint)

    history = []
    if args.mode in ("train", "train_test"):
        for epoch in range(start_epoch, args.epochs):
            tr_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, args.amp, args.grad_clip)
            print(f"Epoch {epoch + 1}/{args.epochs} | train_loss={tr_loss:.6f} | lr={args.lr}")
            record = {"epoch": epoch + 1, "train_loss": tr_loss}
            if (epoch + 1) % max(args.valid_epoch_interval, 1) == 0 or epoch + 1 == args.epochs:
                val_loss = validate_loss(model, val_loader, criterion, device)
                record["val_loss"] = val_loss
                print(f"Validation | epoch={epoch + 1} | valid_loss={val_loss:.6f}")
                state = {
                    "epoch": epoch + 1,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "best_val": min(best_val, val_loss),
                    "config": cfg,
                    "args": vars(args),
                }
                torch.save(state, last_path)
                if val_loss < best_val:
                    best_val = val_loss
                    state["best_val"] = best_val
                    torch.save(state, best_path)
                    print(f"Best validation loss updated to {best_val:.6f} at epoch {epoch + 1}")
            history.append(record)
            with open(out_dir / "history.json", "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2, ensure_ascii=False)

    if args.mode == "train":
        print("Training finished. Skip test because --mode train.")
        return

    if args.mode == "train_test" and best_path.exists():
        state = torch.load(best_path, map_location=device)
        model.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state)
        print("Loaded best checkpoint for final test:", best_path)
    elif args.mode == "test" and args.checkpoint is None:
        raise ValueError("--checkpoint is required when --mode test")

    clean_np, noisy_np, pred_np, ms_per_sample, elapsed, total_n = collect_predictions(model, test_loader, device)
    overall = print_overall(clean_np, noisy_np, pred_np, ms_per_sample, elapsed, total_n)
    snr_rows = print_snr_table(clean_np, noisy_np, pred_np, cfg)
    np.savez_compressed(out_dir / "test_predictions.npz", clean=clean_np, noisy=noisy_np, denoise=pred_np)
    with open(out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"overall": overall, "snr_rows": snr_rows, "inference_ms_per_sample": ms_per_sample, "n": total_n}, f, indent=2)
    print("Saved predictions:", out_dir / "test_predictions.npz")
    print("Saved metrics:", out_dir / "test_metrics.json")


if __name__ == "__main__":
    main()
