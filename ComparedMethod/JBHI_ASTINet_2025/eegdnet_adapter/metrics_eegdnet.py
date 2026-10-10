from __future__ import annotations

import numpy as np
from scipy.fftpack import fft
from scipy.stats import pearsonr

NUM_FFT = 400
EPS = 1e-12


def _to_3d(x):
    x = np.asarray(x)
    if x.ndim == 2:
        return x[:, None, :]
    if x.ndim == 3:
        return x
    if x.ndim == 4 and x.shape[1] == 1:
        return x[:, 0]
    raise ValueError(f"Input must be 2D (B,T), 3D (B,C,T), or 4D (B,1,C,T), got {x.shape}")


def SNR(y_clean, y_test):
    y_clean = _to_3d(y_clean).astype(np.float64)
    y_test = _to_3d(y_test).astype(np.float64)
    n = np.sum(y_clean ** 2, axis=-1)
    d = np.sum((y_test - y_clean) ** 2, axis=-1)
    return float(np.mean(10.0 * np.log10(n / (d + EPS))))


def SNR_improvement(y_in, y_out, y_clean):
    return float(SNR(y_clean, y_out) - SNR(y_clean, y_in))


def CC(x, y):
    x = _to_3d(x).astype(np.float64)
    y = _to_3d(y).astype(np.float64)
    vals = []
    for b in range(x.shape[0]):
        for c in range(x.shape[1]):
            xb = x[b, c]
            yb = y[b, c]
            if np.std(xb) < EPS or np.std(yb) < EPS:
                vals.append(0.0)
            else:
                cc, _ = pearsonr(xb, yb)
                vals.append(float(cc) if np.isfinite(cc) else 0.0)
    return float(np.mean(vals))


def RRMSE(denoise, clean):
    denoise = _to_3d(denoise).astype(np.float64)
    clean = _to_3d(clean).astype(np.float64)
    num = np.sqrt(np.mean((denoise - clean) ** 2, axis=-1))
    den = np.sqrt(np.mean(clean ** 2, axis=-1))
    return float(np.mean(num / (den + EPS)))


def get_PSD(x):
    x = _to_3d(x)
    x_fft = fft(x, NUM_FFT, axis=-1)
    return (np.abs(x_fft) ** 2) / NUM_FFT


def RRMSE_s(denoise, clean):
    psd_d = get_PSD(denoise).astype(np.float64)
    psd_c = get_PSD(clean).astype(np.float64)
    num = np.sqrt(np.mean((psd_d - psd_c) ** 2, axis=-1))
    den = np.sqrt(np.mean(psd_c ** 2, axis=-1))
    return float(np.mean(num / (den + EPS)))


def metric_bundle(clean, noisy, denoise):
    return {
        "noisy_cc": CC(clean, noisy),
        "noisy_rrmse_t": RRMSE(noisy, clean),
        "noisy_rrmse_f": RRMSE_s(noisy, clean),
        "noisy_snr": SNR(clean, noisy),
        "denoise_cc": CC(clean, denoise),
        "denoise_rrmse_t": RRMSE(denoise, clean),
        "denoise_rrmse_f": RRMSE_s(denoise, clean),
        "denoise_snr": SNR(clean, denoise),
        "snri": SNR_improvement(noisy, denoise, clean),
    }
