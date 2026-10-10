from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from .data_bridge import make_loader
from .metrics import MetricAccumulator


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def model_report(model: nn.Module) -> Dict[str, float]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "parameters": int(total),
        "trainable_parameters": int(trainable),
        "parameters_million": total / 1e6,
    }


def _device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


@torch.no_grad()
def evaluate(adapter, loader, device: torch.device, criterion, amp: bool) -> Dict[str, float]:
    adapter.model.eval()
    total_loss = 0.0
    samples = 0
    acc = MetricAccumulator()
    for clean, noisy in tqdm(loader, desc="eval", leave=False):
        clean = clean.to(device, non_blocking=True)
        noisy = noisy.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            pred = adapter.forward(noisy)
            loss = criterion(pred, clean)
        bs = int(clean.shape[0])
        total_loss += float(loss.detach().cpu()) * bs
        samples += bs
        acc.update(pred, clean)
    metrics = acc.compute()
    metrics["loss"] = total_loss / max(samples, 1)
    return metrics


@torch.no_grad()
def benchmark(adapter, loader, device: torch.device, amp: bool, warmup: int, batches: int) -> Dict[str, float]:
    adapter.model.eval()
    total_ms = 0.0
    measured_batches = 0
    measured_samples = 0
    measured_windows = 0
    for idx, (_, noisy) in enumerate(loader):
        noisy = noisy.to(device, non_blocking=True)
        if idx < warmup:
            with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                _ = adapter.forward(noisy)
            continue
        if measured_batches >= batches:
            break
        if device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            with torch.autocast(device_type="cuda", enabled=amp):
                _ = adapter.forward(noisy)
            end.record()
            torch.cuda.synchronize(device)
            elapsed = float(start.elapsed_time(end))
        else:
            t0 = time.perf_counter()
            _ = adapter.forward(noisy)
            elapsed = (time.perf_counter() - t0) * 1000.0
        total_ms += elapsed
        measured_batches += 1
        measured_samples += int(noisy.shape[0])
        measured_windows += int(noisy.shape[0] * (noisy.shape[1] if noisy.ndim == 3 else 1))
    return {
        "total_ms": total_ms,
        "batches": measured_batches,
        "samples": measured_samples,
        "channel_windows": measured_windows,
        "ms_per_batch": total_ms / max(measured_batches, 1),
        "ms_per_sample": total_ms / max(measured_samples, 1),
        "ms_per_channel_window": total_ms / max(measured_windows, 1),
    }


def run_training(root: Path, cfg: Dict[str, Any], adapter, train_set, val_set, test_set, channels: int) -> Dict[str, Any]:
    train_cfg = cfg.get("train", {})
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = _device(str(train_cfg.get("device", "auto")))
    adapter.model.to(device)

    out_dir = root / str(cfg["experiment"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "config_resolved.json").open("w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    batch_size = int(train_cfg.get("batch_size", 64))
    test_batch_size = int(train_cfg.get("test_batch_size", batch_size))
    workers = int(train_cfg.get("num_workers", 0))
    val_loader = make_loader(val_set, test_batch_size, False, workers, seed + 1001)
    test_loader = make_loader(test_set, test_batch_size, False, workers, seed + 2001)

    criterion = nn.MSELoss()
    optimizer = adapter.optimizer(train_cfg)
    scheduler = adapter.scheduler(optimizer, train_cfg)
    epochs = int(train_cfg.get("epochs", 100))
    patience = int(train_cfg.get("early_patience", 0))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    amp = bool(train_cfg.get("amp", True))
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")

    best_val = float("inf")
    bad_epochs = 0
    history = []
    for epoch in range(1, epochs + 1):
        if hasattr(train_set, "set_epoch"):
            train_set.set_epoch(epoch)
        train_loader = make_loader(train_set, batch_size, True, workers, seed + epoch)
        adapter.model.train()
        total_loss = 0.0
        samples = 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{epochs}", leave=False)
        for clean, noisy in pbar:
            clean = clean.to(device, non_blocking=True)
            noisy = noisy.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                pred = adapter.forward(noisy)
                loss = criterion(pred, clean)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(adapter.model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            bs = int(clean.shape[0])
            total_loss += float(loss.detach().cpu()) * bs
            samples += bs
            pbar.set_postfix(loss=total_loss / max(samples, 1))

        train_loss = total_loss / max(samples, 1)
        val = evaluate(adapter, val_loader, device, criterion, amp)
        adapter.scheduler_step(scheduler, val["loss"])
        record = {"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in val.items()}}
        history.append(record)
        print(
            f"Epoch {epoch:03d}/{epochs:03d} | train={train_loss:.6f} | val={val['loss']:.6f} | "
            f"CC={val['cc']:.5f} RRMSE_t={val['rrmse_t']:.5f} "
            f"RRMSE_f={val['rrmse_f']:.5f} SNR={val['snr']:.4f}"
        )

        torch.save({"model": adapter.model.state_dict(), "epoch": epoch, "best_val": best_val}, out_dir / "last.pt")
        if val["loss"] < best_val:
            best_val = val["loss"]
            bad_epochs = 0
            torch.save({"model": adapter.model.state_dict(), "epoch": epoch, "best_val": best_val}, out_dir / "best.pt")
        else:
            bad_epochs += 1
        with (out_dir / "history.json").open("w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
        if patience > 0 and bad_epochs >= patience:
            print(f"Early stopping at epoch {epoch}; best_val={best_val:.6f}")
            break

    state = torch.load(out_dir / "best.pt", map_location=device)
    adapter.model.load_state_dict(state["model"])
    test = evaluate(adapter, test_loader, device, criterion, amp)
    speed = benchmark(
        adapter, test_loader, device, amp,
        warmup=int(train_cfg.get("benchmark_warmup_batches", 2)),
        batches=int(train_cfg.get("benchmark_batches", 20)),
    )
    result = {
        "experiment": cfg["experiment"],
        "best_epoch": int(state["epoch"]),
        "best_val_loss": float(state["best_val"]),
        "test": test,
        "model": model_report(adapter.model),
        "efficiency": speed,
        "channels": int(channels),
    }
    with (out_dir / "result.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result
