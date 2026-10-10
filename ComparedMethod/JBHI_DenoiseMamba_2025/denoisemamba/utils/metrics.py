from __future__ import annotations

from typing import Dict

import numpy as np
import torch


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=np.float32)


def _as_nct(x: np.ndarray | torch.Tensor) -> np.ndarray:
    """Return array as [N, C, T].

    Metric convention for multi-channel EEG:
    1. compute metric along the time dimension for each sample-channel pair;
    2. average over channels and samples.

    This avoids artificially favorable global flattening over [C, T].
    """
    x = _to_numpy(x).astype(np.float32, copy=False)
    if x.ndim == 2:      # [N, T]
        x = x[:, None, :]
    if x.ndim != 3:
        raise ValueError(f"Expected [N,C,T] or [N,T], got {x.shape}")
    return x


def mse(pred, target) -> float:
    pred = _as_nct(pred)
    target = _as_nct(target)
    return float(np.mean((pred - target) ** 2))


def rrmse_temporal(pred, target, eps: float = 1e-8) -> float:
    """Temporal RRMSE, channel-wise then averaged.

    For pred/target shaped [N, C, T]:
        RRMSE_t[n,c] = RMS_t(pred[n,c]-target[n,c]) / RMS_t(target[n,c])
    return mean_{n,c} RRMSE_t[n,c]
    """
    pred = _as_nct(pred)
    target = _as_nct(target)
    err_rms = np.sqrt(np.mean((pred - target) ** 2, axis=-1))
    target_rms = np.sqrt(np.mean(target ** 2, axis=-1))
    return float(np.mean(err_rms / (target_rms + eps)))


def rrmse_spectral(pred, target, eps: float = 1e-8) -> float:
    """Spectral RRMSE using PSD-like power spectrum, channel-wise then averaged.

    The original paper defines RRMSE_s with PSD(.), not amplitude spectrum.
    Here PSD is implemented as |rFFT(x)|^2 / T. The constant scale cancels in
    the ratio, but it keeps values numerically stable.
    """
    pred = _as_nct(pred)
    target = _as_nct(target)
    T = target.shape[-1]
    psd_pred = (np.abs(np.fft.rfft(pred, axis=-1)) ** 2) / T
    psd_target = (np.abs(np.fft.rfft(target, axis=-1)) ** 2) / T
    err_rms = np.sqrt(np.mean((psd_pred - psd_target) ** 2, axis=-1))
    target_rms = np.sqrt(np.mean(psd_target ** 2, axis=-1))
    return float(np.mean(err_rms / (target_rms + eps)))


def snr_db(pred, target, eps: float = 1e-8) -> float:
    """SNR in dB, channel-wise then averaged."""
    pred = _as_nct(pred)
    target = _as_nct(target)
    signal_power = np.sum(target ** 2, axis=-1)
    noise_power = np.sum((target - pred) ** 2, axis=-1)
    return float(np.mean(10.0 * np.log10((signal_power + eps) / (noise_power + eps))))


def correlation_coefficient(pred, target, eps: float = 1e-8) -> float:
    """Pearson CC, channel-wise then averaged."""
    pred = _as_nct(pred)
    target = _as_nct(target)
    pred_centered = pred - pred.mean(axis=-1, keepdims=True)
    target_centered = target - target.mean(axis=-1, keepdims=True)
    numerator = np.sum(pred_centered * target_centered, axis=-1)
    denominator = np.sqrt(
        np.sum(pred_centered ** 2, axis=-1) * np.sum(target_centered ** 2, axis=-1)
    )
    return float(np.mean(numerator / (denominator + eps)))


# Backward-compatible aliases for the typo used in the initial package.
def rrmsse_temporal(pred, target, eps: float = 1e-8) -> float:
    return rrmse_temporal(pred, target, eps)


def rrmsse_spectral(pred, target, eps: float = 1e-8) -> float:
    return rrmse_spectral(pred, target, eps)


def compute_all_metrics(pred, target) -> Dict[str, float]:
    return {
        "mse": mse(pred, target),
        "rrmse_t": rrmse_temporal(pred, target),
        "rrmse_s": rrmse_spectral(pred, target),
        "snr_db": snr_db(pred, target),
        "cc": correlation_coefficient(pred, target),
    }


class MetricAccumulator:
    def __init__(self):
        self.preds = []
        self.targets = []

    def update(self, pred, target):
        self.preds.append(_to_numpy(pred))
        self.targets.append(_to_numpy(target))

    def compute(self) -> Dict[str, float]:
        pred = np.concatenate(self.preds, axis=0)
        target = np.concatenate(self.targets, axis=0)
        return compute_all_metrics(pred, target)
