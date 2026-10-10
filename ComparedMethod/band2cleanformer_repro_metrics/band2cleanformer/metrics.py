# import numpy as np
# import math
# from sklearn.metrics import mean_squared_error
# from scipy.stats import pearsonr
# from scipy.fftpack import fft

# num_fft = 400
# '''
#     EEGDfs的评估指标,可以直接迁移
# '''
# def SNR(y1, y2):
#     N = np.sum(np.square(y1), axis=1)
#     D = np.sum(np.square(y2 - y1), axis=1)

#     SNR = 10 * np.log10(N / D)

#     return np.mean(SNR)

# def SNR_improvement(y_in, y_out, y_clean):
    
#     return SNR(y_clean, y_out)-SNR(y_clean, y_in)

# def CC(x, y):
#     x = x.squeeze()
#     y = y.squeeze()
#     cc_total = 0
#     num = x.shape[0]
#     for i in range(num):
#         cc, p_value = pearsonr(x[i], y[i])
#         cc_total = cc_total + cc

#     return cc_total / num

# def Pvalue(x, y):
#     x = x.squeeze()
#     y = y.squeeze()
#     p_total = 0
#     num = x.shape[0]
#     for i in range(num):
#         cc, p_value = pearsonr(x[i], y[i])
#         p_total = p_total + p_value

#     return p_total / num

# def RRMSE(denoise, clean):
#     clean = clean.squeeze()
#     denoise = denoise.squeeze()
#     rmse1 = np.sqrt(mean_squared_error(denoise, clean))
#     rmse2 = np.sqrt(mean_squared_error(clean, np.zeros(clean.shape, dtype=float)))

#     return rmse1 / rmse2

# def get_PSD(records):
#     x_fft = fft(records, num_fft)
#     x_fft = np.abs(x_fft)
#     psd = x_fft ** 2 / num_fft
#     return psd

# def RRMSE_s(denoise, clean):
#     clean = clean.squeeze()
#     denoise = denoise.squeeze()
#     rmse1 = np.sqrt(mean_squared_error(get_PSD(denoise), get_PSD(clean)))
#     rmse2 = np.sqrt(mean_squared_error(get_PSD(clean), np.zeros(get_PSD(clean).shape, dtype=float)))

#     return rmse1/rmse2

# ============================================================
# EEGDfs-style Evaluation Metrics
# Supports 2D (B, T) and 3D (B, C, T) EEG signals
# Channel-wise & trial-wise evaluation (paper-consistent)
# ============================================================

import numpy as np
from scipy.stats import pearsonr
from scipy.fftpack import fft

# ------------------------------------------------------------
# Global config
# ------------------------------------------------------------
NUM_FFT = 400
EPS = 1e-12


# ------------------------------------------------------------
# Utility
# ------------------------------------------------------------
def _to_3d(x):
    """
    Convert input to shape (B, C, T)

    (B, T)   -> (B, 1, T)
    (B, C, T)-> (B, C, T)
    """
    x = np.asarray(x)
    if x.ndim == 2:
        return x[:, None, :]
    elif x.ndim == 3:
        return x
    else:
        raise ValueError(f"Input must be 2D or 3D, got shape {x.shape}")


# ------------------------------------------------------------
# SNR
# ------------------------------------------------------------
def SNR(y_clean, y_test):
    """
    Signal-to-Noise Ratio (dB)
    """
    y_clean = _to_3d(y_clean)
    y_test  = _to_3d(y_test)

    N = np.sum(y_clean ** 2, axis=-1)                  # (B, C)
    D = np.sum((y_test - y_clean) ** 2, axis=-1)

    snr = 10 * np.log10(N / (D + EPS))
    return np.mean(snr)


def SNR_improvement(y_in, y_out, y_clean):
    """
    SNR improvement (dB)
    """
    return SNR(y_clean, y_out) - SNR(y_clean, y_in)


# ------------------------------------------------------------
# Correlation Coefficient
# ------------------------------------------------------------
def CC(x, y):
    """
    Pearson Correlation Coefficient
    """
    x = _to_3d(x)
    y = _to_3d(y)

    B, C, _ = x.shape
    cc_all = []

    for b in range(B):
        for c in range(C):
            cc, _ = pearsonr(x[b, c], y[b, c])
            cc_all.append(cc)

    return np.mean(cc_all)


def Pvalue(x, y):
    """
    Pearson correlation p-value
    """
    x = _to_3d(x)
    y = _to_3d(y)

    B, C, _ = x.shape
    p_all = []

    for b in range(B):
        for c in range(C):
            _, p = pearsonr(x[b, c], y[b, c])
            p_all.append(p)

    return np.mean(p_all)


# ------------------------------------------------------------
# RRMSE (Time domain)
# ------------------------------------------------------------
def RRMSE(denoise, clean):
    """
    Relative Root Mean Square Error (time domain)
    """
    denoise = _to_3d(denoise)
    clean   = _to_3d(clean)

    num = np.sqrt(np.mean((denoise - clean) ** 2, axis=-1))  # (B, C)
    den = np.sqrt(np.mean(clean ** 2, axis=-1))

    return np.mean(num / (den + EPS))


# ------------------------------------------------------------
# PSD
# ------------------------------------------------------------
def get_PSD(x):
    """
    Power Spectral Density
    """
    x = _to_3d(x)
    x_fft = fft(x, NUM_FFT, axis=-1)
    psd = (np.abs(x_fft) ** 2) / NUM_FFT
    return psd


# ------------------------------------------------------------
# RRMSE (Frequency domain)
# ------------------------------------------------------------
def RRMSE_s(denoise, clean):
    """
    Relative RMSE in frequency domain (PSD-based)
    """
    denoise = _to_3d(denoise)
    clean   = _to_3d(clean)

    psd_d = get_PSD(denoise)
    psd_c = get_PSD(clean)

    num = np.sqrt(np.mean((psd_d - psd_c) ** 2, axis=-1))
    den = np.sqrt(np.mean(psd_c ** 2, axis=-1))

    return np.mean(num / (den + EPS))


# ------------------------------------------------------------
# Example (for sanity check)
# ------------------------------------------------------------
if __name__ == "__main__":
    # Dummy data
    B, C, T = 8, 4, 512
    clean  = np.random.randn(B, C, T)
    noise  = 0.3 * np.random.randn(B, C, T)
    noisy  = clean + noise
    output = clean + 0.1 * np.random.randn(B, C, T)

    print("SNR:", SNR(clean, output))
    print("SNR improvement:", SNR_improvement(noisy, output, clean))
    print("CC:", CC(clean, output))
    print("P-value:", Pvalue(clean, output))
    print("RRMSE:", RRMSE(output, clean))
    print("RRMSE_s:", RRMSE_s(output, clean))


# ------------------------------------------------------------
# Package helper: compute full report from numpy arrays
# ------------------------------------------------------------
def evaluate_arrays(clean, noisy, denoised):
    """
    Return all EEGDfs-style metrics using the exact functions above.

    clean/noisy/denoised support:
        (B, T) or (B, C, T)

    Returned keys:
        mse
        rrmse_t   -> RRMSE(denoised, clean)
        rrmse_f   -> RRMSE_s(denoised, clean)
        cc        -> CC(clean, denoised)
        snr_in
        snr_out
        snr_imp
    """
    clean = np.asarray(clean, dtype=np.float64)
    noisy = np.asarray(noisy, dtype=np.float64)
    denoised = np.asarray(denoised, dtype=np.float64)

    mse = float(np.mean((denoised - clean) ** 2))

    report = {
        "mse": mse,
        "rrmse_t": float(RRMSE(denoised, clean)),
        "rrmse_f": float(RRMSE_s(denoised, clean)),
        "cc": float(CC(clean, denoised)),
        "snr_in": float(SNR(clean, noisy)),
        "snr_out": float(SNR(clean, denoised)),
        "snr_imp": float(SNR_improvement(noisy, denoised, clean)),
    }

    # Keep JSON safe if pathological constant signals occur.
    for k, v in list(report.items()):
        if not np.isfinite(v):
            report[k] = float("nan")
    return report


# ------------------------------------------------------------
# Backward-compatible torch wrappers
# They are kept only so older infer.py/check code can import them.
# Main training/evaluation uses evaluate_arrays above.
# ------------------------------------------------------------
def _torch_to_numpy(x):
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().float().cpu().numpy()
    except Exception:
        pass
    return np.asarray(x)


def rrmse_time(pred, target):
    try:
        import torch
        value = RRMSE(_torch_to_numpy(pred), _torch_to_numpy(target))
        return torch.tensor([value], dtype=torch.float32)
    except Exception:
        return np.asarray([RRMSE(_torch_to_numpy(pred), _torch_to_numpy(target))], dtype=np.float32)


def rrmse_freq(pred, target):
    try:
        import torch
        value = RRMSE_s(_torch_to_numpy(pred), _torch_to_numpy(target))
        return torch.tensor([value], dtype=torch.float32)
    except Exception:
        return np.asarray([RRMSE_s(_torch_to_numpy(pred), _torch_to_numpy(target))], dtype=np.float32)


def corrcoef(pred, target):
    try:
        import torch
        value = CC(_torch_to_numpy(target), _torch_to_numpy(pred))
        return torch.tensor([value], dtype=torch.float32)
    except Exception:
        return np.asarray([CC(_torch_to_numpy(target), _torch_to_numpy(pred))], dtype=np.float32)


def batch_metrics(pred, target, noisy=None):
    pred_np = _torch_to_numpy(pred)
    target_np = _torch_to_numpy(target)
    if noisy is None:
        noisy_np = pred_np
    else:
        noisy_np = _torch_to_numpy(noisy)
    return evaluate_arrays(target_np, noisy_np, pred_np)
