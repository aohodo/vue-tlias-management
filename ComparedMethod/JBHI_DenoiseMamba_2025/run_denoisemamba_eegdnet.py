#!/usr/bin/env python3
"""
Zero-intrusion EEGDenoiseNet V5.0 adapter for DenoiseMamba.

This script does not modify the original DenoiseMamba/SSED files. It imports the
original model implementation and uses adapter-local EEGDenoiseNet loader and
metrics.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise ImportError("Please install pyyaml: pip install pyyaml") from exc

from denoisemamba.models.denoisemamba import DenoiseMamba
from eegdnet_adapter.EEGDenoiseNetDataset_V5_0 import (
    get_EEGDenoiseNet_dataset,
    select_test_snr_block,
)
from eegdnet_adapter.metrics_eegdnet import CC, RRMSE, RRMSE_s, SNR, SNR_improvement


# -----------------------------------------------------------------------------
# Basic utilities
# -----------------------------------------------------------------------------
def load_yaml(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        raise ValueError(f"Empty YAML config: {path}")
    if not isinstance(cfg, dict):
        raise TypeError(f"YAML root must be a dict, got {type(cfg)}")
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def resolve_device(device_arg: str) -> torch.device:
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_arg)


def move_batch(batch, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    clean, noisy = batch[:2]
    return clean.to(device, non_blocking=True).float(), noisy.to(device, non_blocking=True).float()


def count_parameters_m(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def infer_channels_and_len(train_set: TensorDataset) -> Tuple[int, int]:
    sample = train_set[0][0]
    if isinstance(sample, torch.Tensor):
        shape = tuple(sample.shape)
    else:
        shape = tuple(np.asarray(sample).shape)
    if len(shape) == 1:
        return 1, int(shape[-1])
    if len(shape) == 2:
        return int(shape[0]), int(shape[-1])
    raise ValueError(f"Expected sample shape [T] or [C,T], got {shape}")


def make_model(args: argparse.Namespace, channels: int) -> nn.Module:
    return DenoiseMamba(
        in_channels=int(channels),
        out_channels=int(channels),
        base_dim=int(args.base_dim),
        dropout=float(args.dropout),
        ssd_backend=str(args.ssd_backend),
        d_state=int(args.d_state),
        residual_output=bool(args.residual_output),
    )


def get_loaders(args: argparse.Namespace):
    dataset_cfg = load_yaml(args.config)
    train_set, val_set, test_set = get_EEGDenoiseNet_dataset(dataset_cfg)

    pin = bool(args.device.startswith("cuda") and torch.cuda.is_available())
    train_loader = DataLoader(
        train_set,
        batch_size=int(args.batch_size),
        shuffle=True,
        drop_last=False,
        num_workers=int(args.num_workers),
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=int(args.test_batch_size),
        shuffle=False,
        drop_last=False,
        num_workers=int(args.num_workers),
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=int(args.test_batch_size),
        shuffle=False,
        drop_last=False,
        num_workers=int(args.num_workers),
        pin_memory=pin,
    )
    return dataset_cfg, train_set, val_set, test_set, train_loader, val_loader, test_loader


# -----------------------------------------------------------------------------
# Metrics / evaluation
# -----------------------------------------------------------------------------
def metric_dict(clean: np.ndarray, noisy: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    return {
        "noisy_cc": float(CC(clean, noisy)),
        "noisy_rrmse_t": float(RRMSE(noisy, clean)),
        "noisy_rrmse_f": float(RRMSE_s(noisy, clean)),
        "noisy_snr": float(SNR(clean, noisy)),
        "pred_cc": float(CC(clean, pred)),
        "pred_rrmse_t": float(RRMSE(pred, clean)),
        "pred_rrmse_f": float(RRMSE_s(pred, clean)),
        "pred_snr": float(SNR(clean, pred)),
        "snri": float(SNR_improvement(noisy, pred, clean)),
        "mse": float(np.mean((pred - clean) ** 2)),
    }


@torch.no_grad()
def collect_predictions(model: nn.Module, loader: DataLoader, device: torch.device, amp: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
    model.eval()
    clean_all: List[np.ndarray] = []
    noisy_all: List[np.ndarray] = []
    pred_all: List[np.ndarray] = []
    total_time = 0.0
    total_samples = 0
    use_amp = bool(amp and device.type == "cuda")

    for batch in loader:
        clean, noisy = move_batch(batch, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.autocast(device_type="cuda", enabled=use_amp):
            pred = model(noisy)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        total_time += time.perf_counter() - t0
        total_samples += int(noisy.shape[0])

        clean_all.append(clean.detach().cpu().numpy())
        noisy_all.append(noisy.detach().cpu().numpy())
        pred_all.append(pred.detach().cpu().numpy())

    if not clean_all:
        raise RuntimeError("Evaluation loader produced no batches.")
    return (
        np.concatenate(clean_all, axis=0),
        np.concatenate(noisy_all, axis=0),
        np.concatenate(pred_all, axis=0),
        total_time,
        total_samples,
    )


@torch.no_grad()
def evaluate_loss(model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module, amp: bool = False) -> float:
    model.eval()
    total = 0.0
    n = 0
    use_amp = bool(amp and device.type == "cuda")
    for batch in loader:
        clean, noisy = move_batch(batch, device)
        with torch.autocast(device_type="cuda", enabled=use_amp):
            pred = model(noisy)
            loss = criterion(pred, clean)
        total += float(loss.item()) * int(clean.shape[0])
        n += int(clean.shape[0])
    return total / max(n, 1)


def print_overall_report(name: str, metrics: Dict[str, float], infer_time: float, n: int) -> None:
    print("=" * 96)
    print(
        f"Noisy   CC={metrics['noisy_cc']:.4f}, RRMSE_t={metrics['noisy_rrmse_t']:.4f}, "
        f"RRMSE_f={metrics['noisy_rrmse_f']:.4f}, SNR={metrics['noisy_snr']:.4f}"
    )
    print(
        f"{name:<12} CC={metrics['pred_cc']:.4f}, RRMSE_t={metrics['pred_rrmse_t']:.4f}, "
        f"RRMSE_f={metrics['pred_rrmse_f']:.4f}, SNR={metrics['pred_snr']:.4f}, "
        f"SNRi={metrics['snri']:.4f}"
    )
    print(
        f"{name} inference time: {infer_time * 1000.0 / max(n, 1):.4f} ms/sample, "
        f"total={infer_time:.4f}s, N={n}"
    )
    print("=" * 96)


def print_snr_table(model: nn.Module, test_set: TensorDataset, dataset_cfg: Dict, args: argparse.Namespace, device: torch.device) -> None:
    snr_grid = dataset_cfg.get("test_snr_grid", [-7.0, -5.0, -2.0, 0.0, 2.0, 6.0, 12.0])
    snr_grid = [float(x) for x in snr_grid]
    if len(test_set) % len(snr_grid) != 0:
        print(f"[WARN] Test set length {len(test_set)} is not divisible by len(test_snr_grid)={len(snr_grid)}. Skip SNR table.")
        return

    print("=" * 112)
    print("SNR(dB) | Noisy CC Noisy RRMSE_t Noisy RRMSE_f Noisy SNR | DenoiseMamba CC DenoiseMamba RRMSE_t DenoiseMamba RRMSE_f DenoiseMamba SNR")
    print("-" * 112)
    infer_times = []

    for idx, snr_db in enumerate(snr_grid):
        block = select_test_snr_block(test_set, idx, num_test_snr=len(snr_grid))
        loader = DataLoader(
            block,
            batch_size=int(args.test_batch_size),
            shuffle=False,
            drop_last=False,
            num_workers=int(args.num_workers),
            pin_memory=(device.type == "cuda"),
        )
        clean, noisy, pred, infer_time, n = collect_predictions(model, loader, device, amp=bool(args.amp))
        m = metric_dict(clean, noisy, pred)
        infer_times.append(infer_time * 1000.0 / max(n, 1))
        print(
            f"{snr_db:7.1f} | "
            f"{m['noisy_cc']:8.4f} {m['noisy_rrmse_t']:13.4f} {m['noisy_rrmse_f']:13.4f} {m['noisy_snr']:10.4f} | "
            f"{m['pred_cc']:14.4f} {m['pred_rrmse_t']:22.4f} {m['pred_rrmse_f']:22.4f} {m['pred_snr']:17.4f}"
        )

    print("=" * 112)
    if infer_times:
        print(f"DenoiseMamba inference time mean over SNR blocks: {float(np.mean(infer_times)):.4f} ms/sample")


# -----------------------------------------------------------------------------
# Train / test
# -----------------------------------------------------------------------------
def save_checkpoint(path: Path, model: nn.Module, optimizer, epoch: int, best_val: float, args: argparse.Namespace, dataset_cfg: Dict) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "epoch": int(epoch),
            "best_val_loss": float(best_val),
            "args": vars(args),
            "dataset_cfg": dataset_cfg,
        },
        path,
    )


def load_checkpoint(model: nn.Module, ckpt_path: str, device: torch.device) -> Dict:
    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "model" in state:
        model.load_state_dict(state["model"])
        return state
    if isinstance(state, dict) and "state_dict" in state:
        model.load_state_dict(state["state_dict"])
        return state
    if isinstance(state, dict):
        model.load_state_dict(state)
        return {"model": state}
    raise TypeError(f"Unsupported checkpoint type: {type(state)}")


def run_train(args: argparse.Namespace) -> Path:
    set_seed(int(args.seed))
    device = resolve_device(args.device)
    out_dir = ensure_dir(args.output_dir)
    ckpt_dir = ensure_dir(out_dir / "checkpoints")

    dataset_cfg, train_set, val_set, test_set, train_loader, val_loader, test_loader = get_loaders(args)
    channels, seq_len = infer_channels_and_len(train_set)
    model = make_model(args, channels=channels).to(device)
    print("========== DenoiseMamba EEGDenoiseNet Training ==========")
    print("Zero-intrusion adapter: original DenoiseMamba/SSED files are not modified.")
    print(f"device={device}, channels={channels}, seq_len={seq_len}")
    print(f"epochs={args.epochs}, batch_size={args.batch_size}, test_batch_size={args.test_batch_size}, lr={args.lr}")
    print(f"base_dim={args.base_dim}, dropout={args.dropout}, ssd_backend={args.ssd_backend}, d_state={args.d_state}, residual_output={args.residual_output}")
    print(f"Parameter count: {count_parameters_m(model):.4f} M")
    print(f"Train/Val/Test sizes: {len(train_set)}, {len(val_set)}, {len(test_set)}")

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    scheduler = None
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(args.epochs)), eta_min=float(args.min_lr))
    elif args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    best_val = float("inf")
    history = []
    best_path = ckpt_dir / "best_model.pt"
    last_path = ckpt_dir / "last_model.pt"
    use_amp = bool(args.amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        total = 0.0
        n = 0
        for batch in train_loader:
            clean, noisy = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                pred = model(noisy)
                loss = criterion(pred, clean)
            if use_amp:
                scaler.scale(loss).backward()
                if float(args.grad_clip) > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if float(args.grad_clip) > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
                optimizer.step()
            total += float(loss.item()) * int(clean.shape[0])
            n += int(clean.shape[0])

        train_loss = total / max(n, 1)
        lr_now = optimizer.param_groups[0]["lr"]
        record = {"epoch": epoch, "train_loss": train_loss, "lr": lr_now}

        do_val = (epoch % int(args.valid_epoch_interval) == 0) or (epoch == int(args.epochs))
        if do_val:
            val_loss = evaluate_loss(model, val_loader, device, criterion, amp=bool(args.amp))
            record["val_loss"] = val_loss
            print(f"Epoch {epoch:04d}/{args.epochs} | train_loss={train_loss:.6f} | val_loss={val_loss:.6f} | lr={lr_now:.6g}")
            if scheduler is not None and args.scheduler == "plateau":
                scheduler.step(val_loss)
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(best_path, model, optimizer, epoch, best_val, args, dataset_cfg)
                print(f"Best validation loss updated to {best_val:.6f} at epoch {epoch}")
        else:
            print(f"Epoch {epoch:04d}/{args.epochs} | train_loss={train_loss:.6f} | val=skipped | lr={lr_now:.6g}")

        if scheduler is not None and args.scheduler == "cosine":
            scheduler.step()

        save_checkpoint(last_path, model, optimizer, epoch, best_val, args, dataset_cfg)
        history.append(record)
        with open(out_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    if not best_path.exists():
        save_checkpoint(best_path, model, optimizer, int(args.epochs), best_val, args, dataset_cfg)
    return best_path


def run_test(args: argparse.Namespace) -> None:
    set_seed(int(args.seed))
    device = resolve_device(args.device)
    out_dir = ensure_dir(args.output_dir)

    dataset_cfg, train_set, val_set, test_set, train_loader, val_loader, test_loader = get_loaders(args)
    channels, seq_len = infer_channels_and_len(train_set)
    model = make_model(args, channels=channels).to(device)
    print("========== DenoiseMamba EEGDenoiseNet Testing ==========")
    print(f"device={device}, channels={channels}, seq_len={seq_len}")
    print(f"Parameter count: {count_parameters_m(model):.4f} M")

    if args.checkpoint:
        load_checkpoint(model, args.checkpoint, device)
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        raise ValueError("--checkpoint is required in test mode")

    clean, noisy, pred, infer_time, n = collect_predictions(model, test_loader, device, amp=bool(args.amp))
    metrics = metric_dict(clean, noisy, pred)
    print_overall_report("DenoiseMamba", metrics, infer_time, n)
    print_snr_table(model, test_set, dataset_cfg, args, device)

    report = {
        "parameter_count_M": count_parameters_m(model),
        "overall": metrics,
        "inference_time_ms_per_sample": infer_time * 1000.0 / max(n, 1),
        "inference_total_sec": infer_time,
        "num_samples": n,
    }
    with open(out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="DenoiseMamba EEGDenoiseNet V5.0 zero-intrusion runner")
    parser.add_argument("--mode", type=str, choices=["train", "test", "train_test"], default="train_test")
    parser.add_argument("--config", type=str, default="eegdnet_adapter/EEGDenoiseNet.yaml")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="runs/DenoiseMamba_EEGDenoiseNet")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--test_batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--valid_epoch_interval", type=int, default=5)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--scheduler", type=str, choices=["none", "cosine", "plateau"], default="none")
    parser.add_argument("--min_lr", type=float, default=1e-5)
    parser.add_argument("--amp", action="store_true", help="Enable torch autocast + GradScaler on CUDA.")

    parser.add_argument("--base_dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--ssd_backend", type=str, choices=["fallback", "mamba2", "auto"], default="fallback")
    parser.add_argument("--d_state", type=int, default=16)
    parser.add_argument("--residual_output", action="store_true")

    args = parser.parse_args()

    if args.mode == "train":
        run_train(args)
    elif args.mode == "test":
        run_test(args)
    else:
        best_path = run_train(args)
        args.checkpoint = str(best_path)
        run_test(args)


if __name__ == "__main__":
    main()
