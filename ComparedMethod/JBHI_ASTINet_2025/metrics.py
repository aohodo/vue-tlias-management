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
def snr_metric(y_clean, y_test):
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
def cc_metric(x, y):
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
def rrmse_temporal_metric(denoise, clean):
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
def rrmse_spectral_metric(denoise, clean):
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
