from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Tuple

import numpy as np
import torch
import torch.nn as nn


EPS = 1e-12


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value.startswith("cuda") and not torch.cuda.is_available():
        print(f"[WARN] CUDA unavailable; falling back from {value} to cpu")
        return torch.device("cpu")
    return torch.device(value)


def count_parameters(*models: nn.Module) -> Dict[str, Any]:
    total = sum(sum(p.numel() for p in model.parameters()) for model in models)
    trainable = sum(sum(p.numel() for p in model.parameters() if p.requires_grad) for model in models)
    return {
        "parameters": int(total),
        "trainable_parameters": int(trainable),
        "parameters_million": float(total / 1e6),
        "trainable_parameters_million": float(trainable / 1e6),
    }


def save_json(path: Path, obj: Dict[str, Any] | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _flatten_rows(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 2:
        return x.float()
    if x.ndim == 3:
        return x.float().reshape(-1, x.shape[-1])
    raise ValueError(f"Expected [B,T] or [B,C,T], got {tuple(x.shape)}")


class MetricAccumulator:
    def __init__(self, fft_n: int = 400):
        self.fft_n = int(fft_n)
        self.cc_sum = 0.0
        self.rrmse_t_sum = 0.0
        self.rrmse_f_sum = 0.0
        self.snr_sum = 0.0
        self.count = 0

    @torch.no_grad()
    def update(self, pred: torch.Tensor, clean: torch.Tensor) -> None:
        p = _flatten_rows(pred.detach())
        c = _flatten_rows(clean.detach())
        if p.shape != c.shape:
            raise ValueError(f"Metric shape mismatch: {tuple(p.shape)} vs {tuple(c.shape)}")

        p0 = p - p.mean(dim=-1, keepdim=True)
        c0 = c - c.mean(dim=-1, keepdim=True)
        cc = (p0 * c0).sum(dim=-1) / (
            torch.sqrt(p0.square().sum(dim=-1) * c0.square().sum(dim=-1)) + EPS
        )
        rrmse_t = torch.sqrt((p - c).square().mean(dim=-1)) / (
            torch.sqrt(c.square().mean(dim=-1)) + EPS
        )
        p_psd = torch.fft.fft(p, n=self.fft_n, dim=-1).abs().square() / self.fft_n
        c_psd = torch.fft.fft(c, n=self.fft_n, dim=-1).abs().square() / self.fft_n
        rrmse_f = torch.sqrt((p_psd - c_psd).square().mean(dim=-1)) / (
            torch.sqrt(c_psd.square().mean(dim=-1)) + EPS
        )
        snr = 10.0 * torch.log10(
            c.square().sum(dim=-1) / ((p - c).square().sum(dim=-1) + EPS)
        )
        n = int(p.shape[0])
        self.cc_sum += float(torch.nan_to_num(cc).sum().cpu())
        self.rrmse_t_sum += float(torch.nan_to_num(rrmse_t).sum().cpu())
        self.rrmse_f_sum += float(torch.nan_to_num(rrmse_f).sum().cpu())
        self.snr_sum += float(torch.nan_to_num(snr).sum().cpu())
        self.count += n

    def compute(self) -> Dict[str, float]:
        n = max(self.count, 1)
        return {
            "cc": self.cc_sum / n,
            "rrmse_t": self.rrmse_t_sum / n,
            "rrmse_f": self.rrmse_f_sum / n,
            "snr": self.snr_sum / n,
        }


@torch.no_grad()
def evaluate_predictor(
    predictor: Callable[[torch.Tensor], torch.Tensor],
    loader: Iterable,
    device: torch.device,
    amp: bool = False,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    max_batches: int = 0,
) -> Dict[str, float]:
    acc = MetricAccumulator()
    total_loss = 0.0
    samples = 0
    for batch_idx, (clean, noisy) in enumerate(loader):
        if max_batches > 0 and batch_idx >= max_batches:
            break
        clean = clean.to(device, non_blocking=True).float()
        noisy = noisy.to(device, non_blocking=True).float()
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            pred = predictor(noisy)
            loss = loss_fn(pred, clean) if loss_fn is not None else torch.mean((pred - clean) ** 2)
        bs = int(clean.shape[0])
        total_loss += float(loss.detach().cpu()) * bs
        samples += bs
        acc.update(pred, clean)
    result = acc.compute()
    result["loss"] = total_loss / max(samples, 1)
    return result


@torch.no_grad()
def benchmark_predictor(
    predictor: Callable[[torch.Tensor], torch.Tensor],
    loader: Iterable,
    device: torch.device,
    amp: bool = False,
    warmup_batches: int = 2,
    measure_batches: int = 20,
) -> Dict[str, float]:
    cached = []
    for _, noisy in loader:
        cached.append(noisy)
        if len(cached) >= max(1, warmup_batches + measure_batches):
            break
    if not cached:
        return {
            "total_ms": 0.0,
            "batches": 0,
            "samples": 0,
            "channel_windows": 0,
            "ms_per_batch": 0.0,
            "ms_per_sample": 0.0,
            "ms_per_channel_window": 0.0,
        }

    for i in range(max(0, warmup_batches)):
        noisy = cached[i % len(cached)].to(device, non_blocking=True).float()
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            _ = predictor(noisy)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    total_ms = 0.0
    batches = 0
    samples = 0
    channel_windows = 0
    for i in range(max(1, measure_batches)):
        noisy = cached[(warmup_batches + i) % len(cached)].to(device, non_blocking=True).float()
        if device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            with torch.autocast(device_type="cuda", enabled=amp):
                _ = predictor(noisy)
            end.record()
            torch.cuda.synchronize(device)
            elapsed = float(start.elapsed_time(end))
        else:
            t0 = time.perf_counter()
            _ = predictor(noisy)
            elapsed = (time.perf_counter() - t0) * 1000.0
        total_ms += elapsed
        batches += 1
        samples += int(noisy.shape[0])
        channel_windows += int(noisy.shape[0] * (noisy.shape[1] if noisy.ndim == 3 else 1))
    return {
        "total_ms": total_ms,
        "batches": batches,
        "samples": samples,
        "channel_windows": channel_windows,
        "ms_per_batch": total_ms / max(batches, 1),
        "ms_per_sample": total_ms / max(samples, 1),
        "ms_per_channel_window": total_ms / max(channel_windows, 1),
    }


def update_early_stop(
    val_loss: float,
    best_loss: float,
    bad_epochs: int,
    min_delta: float,
) -> Tuple[bool, float, int]:
    improved = val_loss < (best_loss - min_delta)
    if improved:
        return True, float(val_loss), 0
    return False, float(best_loss), int(bad_epochs + 1)
