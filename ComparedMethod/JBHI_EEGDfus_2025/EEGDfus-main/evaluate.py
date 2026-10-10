"""Evaluation helpers for EEGDfus."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from metrics import CC, RRMSE, RRMSE_s, SNR


@dataclass
class EvalResult:
    clean: np.ndarray
    noisy: np.ndarray
    pred: np.ndarray
    seconds: float
    samples: int

    @property
    def ms_per_sample(self) -> float:
        return 1000.0 * self.seconds / max(1, self.samples)


def parameter_count_m(model: torch.nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


def _sync_if_cuda(device: torch.device | str) -> None:
    device = torch.device(device)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def collect_predictions(model, loader: DataLoader, device: str, method: str = "direct") -> EvalResult:
    """Collect model predictions and measure inference latency.

    No warm-up pass is used.  CUDA synchronization is only used around the timed
    region so the reported time includes the actual GPU kernels.
    """
    method = method.lower()
    model.eval()
    clean_all, noisy_all, pred_all = [], [], []
    samples = 0

    _sync_if_cuda(device)
    start = time.perf_counter()
    with torch.no_grad():
        for clean, noisy in loader:
            clean = clean.to(device, non_blocking=True).float()
            noisy = noisy.to(device, non_blocking=True).float()
            if method in {"direct", "one_step", "nfe1"}:
                pred = model.direct_denoising(noisy)
            elif method in {"sampling", "sample", "iterative"}:
                pred = model.denoising(noisy)
            else:
                raise ValueError(f"Unknown eval method: {method}")
            clean_all.append(clean.detach().cpu().numpy())
            noisy_all.append(noisy.detach().cpu().numpy())
            pred_all.append(pred.detach().cpu().numpy())
            samples += int(clean.shape[0])
    _sync_if_cuda(device)
    seconds = time.perf_counter() - start

    return EvalResult(
        clean=np.concatenate(clean_all, axis=0),
        noisy=np.concatenate(noisy_all, axis=0),
        pred=np.concatenate(pred_all, axis=0),
        seconds=seconds,
        samples=samples,
    )


def compute_metrics(clean: np.ndarray, test: np.ndarray) -> dict[str, float]:
    return {
        "CC": float(CC(clean, test)),
        "RRMSE_t": float(RRMSE(test, clean)),
        "RRMSE_f": float(RRMSE_s(test, clean)),
        "SNR": float(SNR(clean, test)),
    }


def format_metric_line(prefix: str, m: dict[str, float]) -> str:
    return f"{prefix} CC={m['CC']:.4f}, RRMSE_t={m['RRMSE_t']:.4f}, RRMSE_f={m['RRMSE_f']:.4f}, SNR={m['SNR']:.4f}"


def evaluate_loader(model, loader: DataLoader, device: str, run_sampling: bool = True) -> dict[str, object]:
    direct = collect_predictions(model, loader, device, method="direct")
    direct_metrics = compute_metrics(direct.clean, direct.pred)
    noisy_metrics = compute_metrics(direct.clean, direct.noisy)

    out: dict[str, object] = {
        "noisy_metrics": noisy_metrics,
        "direct": direct,
        "direct_metrics": direct_metrics,
    }

    if run_sampling:
        sampling = collect_predictions(model, loader, device, method="sampling")
        sampling_metrics = compute_metrics(sampling.clean, sampling.pred)
        out["sampling"] = sampling
        out["sampling_metrics"] = sampling_metrics

    return out


def _subset_by_block(dataset: Dataset, block_index: int, num_blocks: int) -> Subset:
    total = len(dataset)
    if total % num_blocks != 0:
        raise ValueError(f"Test set length {total} is not divisible by num SNR levels {num_blocks}.")
    n_per = total // num_blocks
    start = block_index * n_per
    end = (block_index + 1) * n_per
    return Subset(dataset, range(start, end))


def print_overall_report(model, loader: DataLoader, device: str, run_sampling: bool = True) -> None:
    print("=" * 96)
    print(f"Parameter count: {parameter_count_m(model):.4f} M")
    results = evaluate_loader(model, loader, device, run_sampling=run_sampling)
    print(format_metric_line("Noisy  ", results["noisy_metrics"]))
    print(format_metric_line("Direct ", results["direct_metrics"]))
    direct = results["direct"]
    print(f"Direct inference time: {direct.ms_per_sample:.4f} ms/sample, total={direct.seconds:.4f}s, N={direct.samples}")
    if run_sampling:
        print(format_metric_line("Sampling", results["sampling_metrics"]))
        sampling = results["sampling"]
        print(f"Sampling inference time: {sampling.ms_per_sample:.4f} ms/sample, total={sampling.seconds:.4f}s, N={sampling.samples}")
    print("=" * 96)


def print_eegdnet_snr_table(
    model,
    test_set: Dataset,
    snr_grid: Iterable[float],
    batch_size: int,
    num_workers: int,
    device: str,
    run_sampling: bool = True,
) -> None:
    snr_grid = [float(x) for x in snr_grid]
    print("=" * 160)
    header = (
        "SNR(dB) | "
        "Noisy CC Noisy RRMSE_t Noisy RRMSE_f Noisy SNR | "
        "Direct CC Direct RRMSE_t Direct RRMSE_f Direct SNR | "
        "Sampling CC Sampling RRMSE_t Sampling RRMSE_f Sampling SNR"
    )
    print(header)
    print("-" * 160)

    direct_times = []
    sampling_times = []
    for i, snr_db in enumerate(snr_grid):
        block = _subset_by_block(test_set, i, len(snr_grid))
        loader = DataLoader(block, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=num_workers, pin_memory=torch.cuda.is_available())
        res = evaluate_loader(model, loader, device, run_sampling=run_sampling)
        nm = res["noisy_metrics"]
        dm = res["direct_metrics"]
        direct_times.append(res["direct"].ms_per_sample)
        if run_sampling:
            sm = res["sampling_metrics"]
            sampling_times.append(res["sampling"].ms_per_sample)
        else:
            sm = {"CC": float("nan"), "RRMSE_t": float("nan"), "RRMSE_f": float("nan"), "SNR": float("nan")}

        print(
            f"{snr_db:7.1f} | "
            f"{nm['CC']:8.4f} {nm['RRMSE_t']:13.4f} {nm['RRMSE_f']:13.4f} {nm['SNR']:9.4f} | "
            f"{dm['CC']:9.4f} {dm['RRMSE_t']:14.4f} {dm['RRMSE_f']:14.4f} {dm['SNR']:10.4f} | "
            f"{sm['CC']:11.4f} {sm['RRMSE_t']:16.4f} {sm['RRMSE_f']:16.4f} {sm['SNR']:12.4f}"
        )
    print("=" * 160)
    if direct_times:
        print(f"Direct inference time mean over SNR blocks: {float(np.mean(direct_times)):.4f} ms/sample")
    if sampling_times:
        print(f"Sampling inference time mean over SNR blocks: {float(np.mean(sampling_times)):.4f} ms/sample")
