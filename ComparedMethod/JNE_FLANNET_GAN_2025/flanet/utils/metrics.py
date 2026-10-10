import numpy as np
import torch


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return x.astype(np.float64)


def rrmse_temporal(pred, clean, eps=1e-12):
    p, y = _to_numpy(pred), _to_numpy(clean)
    return np.sqrt(np.mean((p - y) ** 2, axis=-1)) / (np.sqrt(np.mean(y ** 2, axis=-1)) + eps)


def rrmse_spectral(pred, clean, eps=1e-12):
    p, y = _to_numpy(pred), _to_numpy(clean)
    psd_p = np.abs(np.fft.rfft(p, axis=-1)) ** 2
    psd_y = np.abs(np.fft.rfft(y, axis=-1)) ** 2
    return np.sqrt(np.mean((psd_p - psd_y) ** 2, axis=-1)) / (np.sqrt(np.mean(psd_y ** 2, axis=-1)) + eps)


def correlation_coefficient(pred, clean, eps=1e-12):
    p, y = _to_numpy(pred), _to_numpy(clean)
    p = p - p.mean(axis=-1, keepdims=True)
    y = y - y.mean(axis=-1, keepdims=True)
    return np.sum(p * y, axis=-1) / (np.sqrt(np.sum(p ** 2, axis=-1) * np.sum(y ** 2, axis=-1)) + eps)


def snr_db(pred, clean, eps=1e-12):
    p, y = _to_numpy(pred), _to_numpy(clean)
    return 10.0 * np.log10((np.sum(y ** 2, axis=-1) + eps) / (np.sum((p - y) ** 2, axis=-1) + eps))


def summarize_metrics(pred, clean):
    vals = {
        "rrmse_t": rrmse_temporal(pred, clean),
        "rrmse_f": rrmse_spectral(pred, clean),
        "cc": correlation_coefficient(pred, clean),
        "snr_db": snr_db(pred, clean),
    }
    return {k: float(np.mean(v)) for k, v in vals.items()}
