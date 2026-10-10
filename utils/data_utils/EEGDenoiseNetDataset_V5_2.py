"""
EEGDenoiseNet V5.2 loader: V4.11 stable baseline + hybrid offline/online EOG train mixing.

Drop-in interface:
    get_EEGDenoiseNet_dataset(config) -> train_set, val_set, test_set

Return convention:
    TensorDataset(clean, noisy)

Design goals:
    1) Use EEGDenoiseNet only:
        EEG_all_epochs.npy + EMG_all_epochs.npy / EOG_all_epochs.npy
    2) Keep the external API unchanged.
    3) For EMG, avoid treating -7 dB as the normal operating condition.
       Use a realistic SNR mixture dominated by mild-to-moderate contamination,
       with a small severe-contamination tail.
    4) Keep true RMS-dB mixing:
        coeff = RMS(eeg) / (RMS(noise) * 10^(snr_db / 20))
    5) Add mild single-channel realism controls:
        - optional FFT band shaping for EMG
        - robust EMG centering / scaling
        - local RMS cap
        - peak-ratio cap
    6) Keep output shape:
        clean/noisy: [N, 1, 512]

Recommended minimal config:
    {
        "file_path": "./data/EEGDenoiseNet",
        "noise_type": "EMG",
        "combin_num": 11,
        "seed": 42
    }

Optional realistic EMG config keys:
    realistic_emg: bool = True
    SNR_MIXTURE:
        - [0.10, 12.0, 22.0]
        - [0.20, 6.0, 12.0]
        - [0.30, 2.0, 6.0]
        - [0.25, -2.0, 2.0]
        - [0.10, -5.0, -2.0]
        - [0.05, -8.0, -5.0]
    test_snr_mode: "grid" or "mixture" = "grid"
    test_snr_grid: [-7.0, -5.0, -2.0, 0.0, 2.0, 6.0, 12.0]
"""

from __future__ import annotations

import os
import random
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import TensorDataset, Dataset

try:
    import yaml
except ImportError:  # yaml loading is optional; dict config still works.
    yaml = None


DEFAULT_SEED = 42
EPS = 1e-8

# Realistic single-channel EMG distribution.
# Most samples are mild/moderate. Severe low-SNR samples are a small tail.
DEFAULT_EMG_SNR_MIXTURE = [
    [0.10, 12.0, 22.0],   # very mild
    [0.20, 6.0, 12.0],    # mild
    [0.30, 2.0, 6.0],     # moderate
    [0.25, -2.0, 2.0],    # clear contamination
    [0.10, -5.0, -2.0],   # strong
    [0.05, -8.0, -5.0],   # severe tail
]

DEFAULT_TEST_SNR_GRID = [-7.0, -5.0, -2.0, 0.0, 2.0, 6.0, 12.0]


# ============================================================
# Basic utilities
# ============================================================
def _cfg(config: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    """Case-tolerant config getter."""
    for k in keys:
        if k in config:
            return config[k]
    return default


def _as_2d(x: np.ndarray, name: str) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    x = np.squeeze(x)
    if x.ndim != 2:
        raise ValueError(f"{name} must be 2D after squeeze, got shape={x.shape}")
    return x.astype(np.float32)


def _filter_valid(x: np.ndarray, name: str) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    keep = np.isfinite(x).all(axis=1) & (np.std(x.astype(np.float64), axis=1) > 1e-8)
    dropped = int(np.sum(~keep))
    if dropped > 0:
        print(f"[WARN] {name}: dropped {dropped}/{len(x)} invalid or flat epochs")
    x = x[keep]
    if len(x) == 0:
        raise ValueError(f"All epochs in {name} were filtered out.")
    return x.astype(np.float32)


def _random_signal(signal: np.ndarray, combin_num: int) -> np.ndarray:
    """
    EEGDenoiseNet-style random recombination.
    Input:  [N, L]
    Output: [N * combin_num, L]
    """
    signal = np.asarray(signal, dtype=np.float32)
    out = []
    for _ in range(int(combin_num)):
        perm = np.random.permutation(signal.shape[0])
        out.append(signal[perm])
    return np.concatenate(out, axis=0).astype(np.float32)


def _rms(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return math.sqrt(float(np.mean(x ** 2)) + 1e-12)


def _safe_cc(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if np.std(a) < EPS or np.std(b) < EPS:
        return 0.0
    aa = a - np.mean(a)
    bb = b - np.mean(b)
    denom = np.sqrt(np.sum(aa ** 2)) * np.sqrt(np.sum(bb ** 2)) + 1e-12
    val = float(np.sum(aa * bb) / denom)
    return val if np.isfinite(val) else 0.0


def _robust_normalize_1d(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Median/MAD normalization for a single epoch.
    This removes arbitrary EMG amplitude scale before true-dB mixing.
    The final artifact amplitude is still controlled by the sampled SNR.
    """
    x = np.asarray(x, dtype=np.float32)
    med = float(np.median(x))
    centered = x - med
    mad = float(np.median(np.abs(centered)))
    scale = 1.4826 * mad
    if (not np.isfinite(scale)) or scale < eps:
        scale = _rms(centered)
    if (not np.isfinite(scale)) or scale < eps:
        scale = 1.0
    return (centered / scale).astype(np.float32)


def _smooth_fft_band_shape_1d(
    x: np.ndarray,
    fs: float,
    lowcut: float,
    highcut: float,
    transition_hz: float = 3.0,
) -> np.ndarray:
    """
    Soft FFT band shaping without scipy dependency.
    This is not a strict zero-phase clinical filter; it is a lightweight
    artifact-shaping step for data simulation.
    """
    x = np.asarray(x, dtype=np.float32)
    if fs <= 0:
        return x.astype(np.float32)

    nyq = fs * 0.5
    lowcut = max(0.0, float(lowcut))
    highcut = min(float(highcut), nyq - 1e-3)
    if highcut <= lowcut:
        return x.astype(np.float32)

    freqs = np.fft.rfftfreq(x.shape[-1], d=1.0 / float(fs))
    transition_hz = max(float(transition_hz), 1e-3)

    z_low = np.clip(-(freqs - lowcut) / transition_hz, -60, 60)
    z_high = np.clip((freqs - highcut) / transition_hz, -60, 60)

    low_resp = 1.0 / (1.0 + np.exp(z_low))
    high_resp = 1.0 / (1.0 + np.exp(z_high))
    response = (low_resp * high_resp).astype(np.float32)

    spec = np.fft.rfft(x)
    y = np.fft.irfft(spec * response, n=x.shape[-1]).astype(np.float32)
    return y


# ============================================================
# Loading and splitting
# ============================================================
def _load_eegdenoisenet_arrays(file_path: str, noise_type: str, seed: int):
    noise_type = str(noise_type).upper()

    if noise_type == "EOG":
        eeg_path = os.path.join(file_path, "EEG_all_epochs.npy")
        noise_path = os.path.join(file_path, "EOG_all_epochs.npy")
    elif noise_type == "EMG":
        # Prefer 512Hz-specific files if present, otherwise use standard files.
        eeg_512 = os.path.join(file_path, "EEG_all_epochs_512hz.npy")
        emg_512 = os.path.join(file_path, "EMG_all_epochs_512hz.npy")
        if os.path.exists(eeg_512) and os.path.exists(emg_512):
            eeg_path = eeg_512
            noise_path = emg_512
        else:
            eeg_path = os.path.join(file_path, "EEG_all_epochs.npy")
            noise_path = os.path.join(file_path, "EMG_all_epochs.npy")
    else:
        raise ValueError(f"noise_type must be 'EMG' or 'EOG', got {noise_type}")

    EEG_all = _as_2d(np.load(eeg_path, allow_pickle=True), "EEG_all")
    noise_all = _as_2d(np.load(noise_path, allow_pickle=True), f"{noise_type}_all")

    EEG_all = _filter_valid(EEG_all, "EEG_all")
    noise_all = _filter_valid(noise_all, f"{noise_type}_all")

    # Shuffle once before alignment.
    np.random.seed(seed)
    EEG_all = _random_signal(EEG_all, 1)

    np.random.seed(seed + 17)
    noise_all = _random_signal(noise_all, 1)

    # EEGDenoiseNet EMG may have more artifact epochs than EEG epochs.
    # Reuse EEG epochs to align lengths, consistent with common usage.
    if noise_all.shape[0] > EEG_all.shape[0]:
        rng = np.random.default_rng(seed + 33)
        reuse_num = noise_all.shape[0] - EEG_all.shape[0]
        reuse_idx = rng.choice(EEG_all.shape[0], size=reuse_num, replace=True)
        EEG_all = np.concatenate([EEG_all, EEG_all[reuse_idx]], axis=0)
    else:
        EEG_all = EEG_all[:noise_all.shape[0]]
        noise_all = noise_all[:EEG_all.shape[0]]

    assert EEG_all.shape[0] == noise_all.shape[0], (EEG_all.shape, noise_all.shape)
    return EEG_all.astype(np.float32), noise_all.astype(np.float32), eeg_path, noise_path


def _resolve_split_ratio(config: Dict[str, Any]) -> Tuple[float, float, float]:
    """
    Resolve train/val/test split ratio.

    Recommended YAML:
        split_ratio: [0.8, 0.1, 0.1]

    Backward-compatible YAML:
        train_per: 0.8
        val_per: 0.1
        # test_per is inferred as 1 - train_per - val_per

    Note:
        The old single value train_per: 0.9 only described train/test splitting.
        This loader returns train/val/test, so val_per is needed if split_ratio is not used.
    """
    split_ratio = _cfg(config, "split_ratio", "SPLIT_RATIO", default=None)
    if split_ratio is not None:
        if len(split_ratio) != 3:
            raise ValueError(f"split_ratio must be [train, val, test], got {split_ratio}")
        train_per, val_per, test_per = map(float, split_ratio)
    else:
        train_per = float(_cfg(config, "train_per", "TRAIN_PER", default=0.8))
        val_per = float(_cfg(config, "val_per", "VAL_PER", default=0.1))
        test_per_cfg = _cfg(config, "test_per", "TEST_PER", default=None)
        test_per = float(test_per_cfg) if test_per_cfg is not None else 1.0 - train_per - val_per

    ratio = np.asarray([train_per, val_per, test_per], dtype=np.float64)
    if np.any(~np.isfinite(ratio)) or np.any(ratio < 0):
        raise ValueError(f"Invalid split ratio: train={train_per}, val={val_per}, test={test_per}")
    if ratio.sum() <= 0:
        raise ValueError(f"Split ratio sums to zero: {ratio.tolist()}")

    ratio = ratio / ratio.sum()

    # Keep all three sets non-empty for normal dataset sizes.
    return float(ratio[0]), float(ratio[1]), float(ratio[2])


def _split_by_ratio(eeg: np.ndarray, noise: np.ndarray, config: Dict[str, Any]):
    n = eeg.shape[0]
    train_per, val_per, test_per = _resolve_split_ratio(config)

    n_train = int(round(n * train_per))
    n_val = int(round(n * val_per))

    # Avoid empty val/test when the dataset is reasonably large.
    if n >= 3:
        n_train = min(max(n_train, 1), n - 2)
        n_val = min(max(n_val, 1), n - n_train - 1)

    train_eeg = eeg[:n_train]
    train_noise = noise[:n_train]

    val_eeg = eeg[n_train:n_train + n_val]
    val_noise = noise[n_train:n_train + n_val]

    test_eeg = eeg[n_train + n_val:]
    test_noise = noise[n_train + n_val:]

    return train_eeg, train_noise, val_eeg, val_noise, test_eeg, test_noise


# ============================================================
# SNR sampling
# ============================================================
def _validate_mixture(mixture: Sequence[Sequence[float]]) -> List[List[float]]:
    if not mixture:
        raise ValueError("SNR_MIXTURE is empty")

    parsed = []
    for item in mixture:
        if len(item) != 3:
            raise ValueError(f"Each SNR_MIXTURE item must be [prob, lo, hi], got {item}")
        p, lo, hi = float(item[0]), float(item[1]), float(item[2])
        if p < 0:
            raise ValueError(f"SNR_MIXTURE probability must be non-negative, got {item}")
        if hi < lo:
            raise ValueError(f"SNR_MIXTURE hi must be >= lo, got {item}")
        parsed.append([p, lo, hi])

    total = sum(x[0] for x in parsed)
    if total <= 0:
        raise ValueError("SNR_MIXTURE probabilities sum to zero")
    return parsed


def _sample_snr_values(config: Dict[str, Any], rng: np.random.Generator, n: int, noise_type: str) -> np.ndarray:
    noise_type = str(noise_type).upper()
    realistic_emg = bool(_cfg(config, "realistic_emg", "REALISTIC_EMG", default=(noise_type == "EMG")))

    mixture = _cfg(config, "SNR_MIXTURE", "snr_mixture", default=None)
    if mixture is None and realistic_emg and noise_type == "EMG":
        mixture = DEFAULT_EMG_SNR_MIXTURE

    if mixture is not None:
        mixture = _validate_mixture(mixture)
        probs = np.asarray([x[0] for x in mixture], dtype=np.float64)
        probs = probs / probs.sum()
        idx = rng.choice(len(mixture), size=n, p=probs)

        snrs = np.zeros((n,), dtype=np.float32)
        for k, (_, lo, hi) in enumerate(mixture):
            mask = idx == k
            if np.any(mask):
                snrs[mask] = rng.uniform(lo, hi, size=int(np.sum(mask))).astype(np.float32)
        return snrs.astype(np.float32)

    # Fallback: legacy uniform SNR range.
    snr_range = _cfg(config, "snr_range", "SNR_RANGE", default=None)
    if snr_range is None:
        snr_range = (-7.0, 4.0) if noise_type == "EMG" else (-7.0, 2.0)
    lo, hi = float(snr_range[0]), float(snr_range[1])
    return rng.uniform(lo, hi, size=n).astype(np.float32)


def _get_test_snr_grid(config: Dict[str, Any]) -> np.ndarray:
    grid = _cfg(config, "test_snr_grid", "TEST_SNR_GRID", default=DEFAULT_TEST_SNR_GRID)
    return np.asarray([float(x) for x in grid], dtype=np.float32)


# ============================================================
# EMG preprocessing and mixing
# ============================================================
def _preprocess_noise_epoch(
    noise: np.ndarray,
    config: Dict[str, Any],
    noise_type: str,
) -> np.ndarray:
    noise_type = str(noise_type).upper()
    x = np.asarray(noise, dtype=np.float32).copy()

    if noise_type != "EMG":
        return x

    realistic_emg = bool(_cfg(config, "realistic_emg", "REALISTIC_EMG", default=True))
    if not realistic_emg:
        return x

    # Demean/center.
    if bool(_cfg(config, "emg_center", "EMG_CENTER", default=True)):
        x = x - np.median(x)

    # Mild band shaping. This is useful because realistic scalp EMG contamination
    # mainly affects beta/gamma-related bands, but overlaps with EEG.
    if bool(_cfg(config, "emg_fft_bandpass", "EMG_FFT_BANDPASS", default=True)):
        fs = float(_cfg(config, "sample_rate", "SAMPLE_RATE", "fs", "FS", default=256))
        band = _cfg(config, "emg_bandpass", "EMG_BANDPASS", default=[8.0, 40.0])
        transition = float(_cfg(config, "emg_band_transition_hz", "EMG_BAND_TRANSITION_HZ", default=3.0))
        x = _smooth_fft_band_shape_1d(x, fs=fs, lowcut=float(band[0]), highcut=float(band[1]), transition_hz=transition)

    # Robust normalization removes arbitrary source amplitude.
    # The final artifact amplitude is set later by true-dB mixing.
    if bool(_cfg(config, "emg_robust_normalize", "EMG_ROBUST_NORMALIZE", default=True)):
        x = _robust_normalize_1d(x)

    # Very mild robust clipping to prevent single-sample spikes from dominating.
    # Set emg_pre_clip_robust_z <= 0 to disable.
    clip_z = float(_cfg(config, "emg_pre_clip_robust_z", "EMG_PRE_CLIP_ROBUST_Z", default=8.0))
    if clip_z > 0:
        x = np.clip(x, -clip_z, clip_z).astype(np.float32)
        # Re-normalize after clipping so true-dB scaling remains stable.
        if bool(_cfg(config, "emg_robust_normalize", "EMG_ROBUST_NORMALIZE", default=True)):
            x = _robust_normalize_1d(x)

    return x.astype(np.float32)


def _calculate_coeff_true_db(eeg: np.ndarray, noise: np.ndarray, snr_db: float) -> float:
    """
    Desired:
        snr_db = 20 * log10(RMS(eeg) / RMS(coeff * noise))

    Therefore:
        coeff = RMS(eeg) / (RMS(noise) * 10^(snr_db / 20))
    """
    amp_ratio = 10.0 ** (float(snr_db) / 20.0)
    return _rms(eeg) / (_rms(noise) * amp_ratio + 1e-12)


def _apply_single_channel_caps(
    eeg: np.ndarray,
    artifact: np.ndarray,
    snr_db: float,
    config: Dict[str, Any],
    noise_type: str,
) -> Tuple[np.ndarray, int]:
    noise_type = str(noise_type).upper()

    if noise_type != "EMG":
        return artifact.astype(np.float32), 0

    realistic_emg = bool(_cfg(config, "realistic_emg", "REALISTIC_EMG", default=True))
    apply_cap = bool(_cfg(config, "apply_local_cap", "APPLY_LOCAL_CAP", default=realistic_emg))
    if not apply_cap:
        return artifact.astype(np.float32), 0

    capped = 0
    artifact = np.asarray(artifact, dtype=np.float32)

    # Global RMS ratio is the only available dominance measure in single-channel data.
    # Positive SNR samples should already be mild. Negative SNR samples are allowed
    # to be stronger, but not unbounded.
    rms_ratio = _rms(artifact) / (_rms(eeg) + 1e-12)
    cap = (
        float(_cfg(config, "local_rms_cap_pos_snr", "LOCAL_RMS_CAP_POS_SNR", default=1.20))
        if snr_db > 0
        else float(_cfg(config, "local_rms_cap_neg_snr", "LOCAL_RMS_CAP_NEG_SNR", default=2.30))
    )
    if rms_ratio > cap:
        artifact = artifact * (cap / (rms_ratio + 1e-12))
        capped = 1

    # Peak cap prevents pathological EMG burst spikes from making the target
    # locally unrecoverable.
    peak_cap = float(_cfg(config, "peak_ratio_cap", "PEAK_RATIO_CAP", default=8.0))
    if peak_cap > 0:
        peak_ratio = float(np.max(np.abs(artifact)) / (np.max(np.abs(eeg)) + 1e-12))
        if peak_ratio > peak_cap:
            artifact = artifact * (peak_cap / (peak_ratio + 1e-12))
            capped = 1

    return artifact.astype(np.float32), capped


def _normalize_pair(
    eeg: np.ndarray,
    noisy: np.ndarray,
    config: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    mode = str(_cfg(config, "normalize_mode", "NORMALIZE_MODE", default="noisy_std")).lower()

    eeg = np.asarray(eeg, dtype=np.float32)
    noisy = np.asarray(noisy, dtype=np.float32)

    if mode in ("none", "raw", "false"):
        return eeg.astype(np.float32), noisy.astype(np.float32)

    if mode in ("noisy_std", "std_noisy"):
        std_value = float(np.std(noisy))
        if (not np.isfinite(std_value)) or std_value < EPS:
            std_value = 1.0
        return (eeg / std_value).astype(np.float32), (noisy / std_value).astype(np.float32)

    if mode in ("pair_standardize", "standardize_pair"):
        eeg0 = eeg - np.mean(eeg)
        noisy0 = noisy - np.mean(noisy)
        std_value = float(np.std(noisy0))
        if (not np.isfinite(std_value)) or std_value < EPS:
            std_value = 1.0
        return (eeg0 / std_value).astype(np.float32), (noisy0 / std_value).astype(np.float32)

    raise ValueError(f"Unknown normalize_mode: {mode}")


def _mix_and_normalize(
    eeg: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    config: Dict[str, Any],
    noise_type: str,
):
    eeg = np.asarray(eeg, dtype=np.float32)
    noise = _preprocess_noise_epoch(noise, config, noise_type)

    coeff = _calculate_coeff_true_db(eeg, noise, snr_db)
    artifact_raw = coeff * noise
    artifact_raw, cap_applied = _apply_single_channel_caps(eeg, artifact_raw, snr_db, config, noise_type)

    noisy_raw = eeg + artifact_raw

    mode = str(_cfg(config, "normalize_mode", "NORMALIZE_MODE", default="noisy_std")).lower()

    if mode in ("none", "raw", "false"):
        target = eeg.astype(np.float32)
        feature = noisy_raw.astype(np.float32)
        artifact_norm = artifact_raw.astype(np.float32)

    elif mode in ("noisy_std", "std_noisy"):
        # EEGDenoiseNet-style pair normalization:
        # clean/noisy/artifact must use the same denominator.
        std_value = float(np.std(noisy_raw))
        if (not np.isfinite(std_value)) or std_value < EPS:
            std_value = 1.0
        target = (eeg / std_value).astype(np.float32)
        feature = (noisy_raw / std_value).astype(np.float32)
        artifact_norm = (artifact_raw / std_value).astype(np.float32)

    elif mode in ("pair_standardize", "standardize_pair"):
        # If pair centering is requested, diagnose the additive component
        # under the same noisy std. This keeps effective_snr interpretable.
        eeg0 = eeg - np.mean(eeg)
        noisy0 = noisy_raw - np.mean(noisy_raw)
        artifact0 = artifact_raw - np.mean(artifact_raw)
        std_value = float(np.std(noisy0))
        if (not np.isfinite(std_value)) or std_value < EPS:
            std_value = 1.0
        target = (eeg0 / std_value).astype(np.float32)
        feature = (noisy0 / std_value).astype(np.float32)
        artifact_norm = (artifact0 / std_value).astype(np.float32)

    else:
        raise ValueError(f"Unknown normalize_mode: {mode}")

    eff_snr = 20.0 * np.log10((_rms(target) + 1e-12) / (_rms(artifact_norm) + 1e-12))
    rms_ratio = (_rms(artifact_norm) / (_rms(target) + 1e-12))
    peak_ratio = float(np.max(np.abs(artifact_norm)) / (np.max(np.abs(target)) + 1e-12))
    noisy_cc = _safe_cc(target, feature)

    target = np.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    feature = np.nan_to_num(feature, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    stats = {
        "target_snr": float(snr_db),
        "effective_snr": float(eff_snr),
        "rms_ratio": float(rms_ratio),
        "peak_ratio": float(peak_ratio),
        "noisy_cc": float(noisy_cc),
        "cap_applied": float(cap_applied),
    }

    return target, feature, stats



# ============================================================
# Dataset construction
# ============================================================
def _empty_stats(n: int) -> Dict[str, np.ndarray]:
    return {
        "target_snr": np.zeros((n,), dtype=np.float32),
        "effective_snr": np.zeros((n,), dtype=np.float32),
        "rms_ratio": np.zeros((n,), dtype=np.float32),
        "peak_ratio": np.zeros((n,), dtype=np.float32),
        "noisy_cc": np.zeros((n,), dtype=np.float32),
        "cap_applied": np.zeros((n,), dtype=np.float32),
    }


def _build_snr_sampled_set(
    eeg: np.ndarray,
    noise: np.ndarray,
    config: Dict[str, Any],
    noise_type: str,
    seed: int,
):
    rng = np.random.default_rng(seed)
    n, length = eeg.shape

    clean = np.zeros((n, 1, length), dtype=np.float32)
    noisy = np.zeros((n, 1, length), dtype=np.float32)
    stats = _empty_stats(n)

    snr_db_all = _sample_snr_values(config, rng, n, noise_type)

    for i in range(n):
        target, feature, st = _mix_and_normalize(eeg[i], noise[i], float(snr_db_all[i]), config, noise_type)
        clean[i, 0] = target
        noisy[i, 0] = feature
        for k in stats:
            stats[k][i] = st[k]

    return clean, noisy, stats


def _build_fixed_snr_grid_set(
    eeg: np.ndarray,
    noise: np.ndarray,
    config: Dict[str, Any],
    noise_type: str,
):
    n, length = eeg.shape
    snr_grid = _get_test_snr_grid(config)
    num_snr = len(snr_grid)

    clean_all = np.zeros((num_snr, n, 1, length), dtype=np.float32)
    noisy_all = np.zeros((num_snr, n, 1, length), dtype=np.float32)
    stats_by_snr = []

    for s, snr_db in enumerate(snr_grid):
        stats = _empty_stats(n)
        for i in range(n):
            target, feature, st = _mix_and_normalize(eeg[i], noise[i], float(snr_db), config, noise_type)
            clean_all[s, i, 0] = target
            noisy_all[s, i, 0] = feature
            for k in stats:
                stats[k][i] = st[k]
        stats_by_snr.append(stats)

    clean_all = clean_all.reshape(-1, 1, length)
    noisy_all = noisy_all.reshape(-1, 1, length)

    return clean_all.astype(np.float32), noisy_all.astype(np.float32), snr_grid, stats_by_snr


# ============================================================
# Diagnostics
# ============================================================
def _pct(x: np.ndarray) -> np.ndarray:
    return np.percentile(np.asarray(x, dtype=np.float64), [0, 25, 50, 75, 100])


def _print_stats(prefix: str, stats: Dict[str, np.ndarray]):
    print(
        f"{prefix}: "
        f"target_snr={_pct(stats['target_snr'])}, "
        f"effective_snr={_pct(stats['effective_snr'])}, "
        f"rms_ratio={_pct(stats['rms_ratio'])}, "
        f"peak_ratio={_pct(stats['peak_ratio'])}, "
        f"noisy_cc={_pct(stats['noisy_cc'])}, "
        f"cap_rate={float(np.mean(stats['cap_applied'])):.4f}"
    )


def _print_test_grid_stats(snr_grid: np.ndarray, stats_by_snr: List[Dict[str, np.ndarray]]):
    print("Test SNR grid diagnostics:")
    for i, snr_db in enumerate(snr_grid):
        st = stats_by_snr[i]
        print(
            f"  block {i:02d} | target={float(snr_db):7.2f} dB | "
            f"eff_median={float(np.median(st['effective_snr'])):8.3f} dB | "
            f"rms_ratio_median={float(np.median(st['rms_ratio'])):7.3f} | "
            f"peak_ratio_95={float(np.percentile(st['peak_ratio'], 95)):7.3f} | "
            f"noisy_cc_median={float(np.median(st['noisy_cc'])):7.3f} | "
            f"cap_rate={float(np.mean(st['cap_applied'])):6.3f}"
        )


def _print_snr_mixture(config: Dict[str, Any], noise_type: str):
    noise_type = str(noise_type).upper()
    mixture = _cfg(config, "SNR_MIXTURE", "snr_mixture", default=None)
    if mixture is None and bool(_cfg(config, "realistic_emg", "REALISTIC_EMG", default=(noise_type == "EMG"))) and noise_type == "EMG":
        mixture = DEFAULT_EMG_SNR_MIXTURE

    if mixture is None:
        snr_range = _cfg(config, "snr_range", "SNR_RANGE", default=(-7.0, 4.0) if noise_type == "EMG" else (-7.0, 2.0))
        print(f"SNR sampling: uniform range {tuple(float(x) for x in snr_range)} dB")
        return

    mixture = _validate_mixture(mixture)
    probs = np.asarray([x[0] for x in mixture], dtype=np.float64)
    probs = probs / probs.sum()
    mean_est = 0.0
    print("SNR sampling: mixture")
    for p, item in zip(probs, mixture):
        _, lo, hi = item
        mean_est += float(p) * (float(lo) + float(hi)) / 2.0
        print(f"  p={float(p):.3f}, range=[{float(lo):.2f}, {float(hi):.2f}] dB")
    print(f"  approximate mean SNR: {mean_est:.3f} dB")




# ============================================================
# Legacy EOG dataset branch
# ============================================================
def _legacy_random_copy(signal: np.ndarray, copy_num: int, rng: np.random.Generator) -> np.ndarray:
    """
    Legacy EEGDenoiseNet-style copy/shuffle used by the older EOG loader.
    Input:  [N, L]
    Output: [N * copy_num, L]
    """
    signal = np.asarray(signal, dtype=np.float32)
    copy_num = max(1, int(copy_num))
    out = []
    for _ in range(copy_num):
        idx = rng.permutation(signal.shape[0])
        out.append(signal[idx])
    return np.concatenate(out, axis=0).astype(np.float32)


def _legacy_train_test_split(x: np.ndarray, test_size: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Minimal sklearn.train_test_split replacement with shuffle=True.
    This avoids adding sklearn as a runtime dependency.
    """
    x = np.asarray(x, dtype=np.float32)
    n = x.shape[0]
    if n < 2:
        raise ValueError(f"Need at least 2 epochs for legacy split, got {n}")

    test_size = float(test_size)
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must be in (0, 1), got {test_size}")

    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_test = int(round(n * test_size))
    n_test = min(max(n_test, 1), n - 1)
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]
    return x[train_idx].astype(np.float32), x[test_idx].astype(np.float32)


def _legacy_match_noise_length(noise: np.ndarray, target_n: int, rng: np.random.Generator) -> np.ndarray:
    """
    Older generate_data.py behavior: if artifact epochs are fewer than EEG
    epochs after copying, append sampled artifact epochs until lengths match.
    If artifact epochs are more than EEG epochs, truncate.
    """
    noise = np.asarray(noise, dtype=np.float32)
    target_n = int(target_n)
    if noise.shape[0] == target_n:
        return noise.astype(np.float32)
    if noise.shape[0] > target_n:
        return noise[:target_n].astype(np.float32)

    need = target_n - noise.shape[0]
    replace = need > noise.shape[0]
    idx = rng.choice(noise.shape[0], size=need, replace=replace)
    return np.concatenate([noise, noise[idx]], axis=0).astype(np.float32)


def _legacy_eog_preprocess_epoch(x: np.ndarray, config: Dict[str, Any]) -> np.ndarray:
    """
    Legacy EOG branch intentionally keeps the raw EOG morphology.
    By default, this does not center, filter, event-crop, shift, or z-score.
    Optional centering is exposed only for ablation.
    """
    x = np.asarray(x, dtype=np.float32).copy()
    if bool(_cfg(config, "eog_legacy_center", "EOG_LEGACY_CENTER", default=False)):
        x = x - np.mean(x)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _legacy_eog_coeff(eeg: np.ndarray, noise: np.ndarray, snr_db: float, config: Dict[str, Any]) -> float:
    """
    Legacy EOG coefficient.

    The older generate_data.py / data_input.py implementation used:
        SNR = 10 ** (0.1 * db)
        coeff = RMS(eeg) / (RMS(noise) * SNR)

    This is kept as default for reproduction, even though the strict true-RMS-dB
    amplitude formula would use 10 ** (db / 20). Set
    eog_legacy_snr_formula: true_rms_db to use the strict formula.
    """
    formula = str(_cfg(config, "eog_legacy_snr_formula", "EOG_LEGACY_SNR_FORMULA", default="power10")).lower()
    if formula in ("power10", "legacy", "old", "db10"):
        amp_ratio = 10.0 ** (float(snr_db) / 10.0)
    elif formula in ("true_rms_db", "true20", "db20", "rms_db"):
        amp_ratio = 10.0 ** (float(snr_db) / 20.0)
    else:
        raise ValueError(f"Unknown eog_legacy_snr_formula: {formula}")
    return _rms(eeg) / (_rms(noise) * amp_ratio + 1e-12)


def _legacy_eog_normalize_pair(eeg: np.ndarray, noisy: np.ndarray, artifact: np.ndarray, config: Dict[str, Any]):
    """
    Legacy generate_data.py used no final normalization.
    Legacy data_input.py used noisy_std. Default is noisy_std for numerical stability in the current Cold Diffusion training; this matches the older EEGDenoiseNet data_input.py style.
    """
    mode = str(_cfg(config, "eog_legacy_normalize_mode", "EOG_LEGACY_NORMALIZE_MODE", default="noisy_std")).lower()

    eeg = np.asarray(eeg, dtype=np.float32)
    noisy = np.asarray(noisy, dtype=np.float32)
    artifact = np.asarray(artifact, dtype=np.float32)

    if mode in ("none", "raw", "false"):
        return eeg.astype(np.float32), noisy.astype(np.float32), artifact.astype(np.float32)

    if mode in ("noisy_std", "std_noisy"):
        std_value = float(np.std(noisy))
        if (not np.isfinite(std_value)) or std_value < EPS:
            std_value = 1.0
        return (eeg / std_value).astype(np.float32), (noisy / std_value).astype(np.float32), (artifact / std_value).astype(np.float32)

    if mode in ("zscore_clean_artifact", "standardize_before_mix"):
        # Kept only as an emergency ablation option. Not legacy default.
        eeg_std = float(np.std(eeg))
        art_std = float(np.std(artifact))
        eeg0 = (eeg - np.mean(eeg)) / (eeg_std + EPS) if eeg_std >= EPS else np.zeros_like(eeg)
        artifact0 = (artifact - np.mean(artifact)) / (art_std + EPS) if art_std >= EPS else np.zeros_like(artifact)
        noisy0 = eeg0 + artifact0
        return eeg0.astype(np.float32), noisy0.astype(np.float32), artifact0.astype(np.float32)

    raise ValueError(f"Unknown eog_legacy_normalize_mode: {mode}")


def _legacy_eog_mix_one(eeg: np.ndarray, noise: np.ndarray, snr_db: float, config: Dict[str, Any]):
    eeg = np.asarray(eeg, dtype=np.float32)
    noise = _legacy_eog_preprocess_epoch(noise, config)

    coeff = _legacy_eog_coeff(eeg, noise, snr_db, config)
    artifact = coeff * noise
    noisy = eeg + artifact

    target, feature, artifact_norm = _legacy_eog_normalize_pair(eeg, noisy, artifact, config)

    eff_snr = 20.0 * np.log10((_rms(target) + 1e-12) / (_rms(artifact_norm) + 1e-12))
    rms_ratio = (_rms(artifact_norm) / (_rms(target) + 1e-12))
    peak_ratio = float(np.max(np.abs(artifact_norm)) / (np.max(np.abs(target)) + 1e-12))
    noisy_cc = _safe_cc(target, feature)

    target = np.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    feature = np.nan_to_num(feature, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    stats = {
        "target_snr": float(snr_db),
        "effective_snr": float(eff_snr),
        "rms_ratio": float(rms_ratio),
        "peak_ratio": float(peak_ratio),
        "noisy_cc": float(noisy_cc),
        "cap_applied": 0.0,
    }
    return target, feature, stats


def _legacy_eog_sample_snr_values(config: Dict[str, Any], rng: np.random.Generator, n: int) -> np.ndarray:
    """
    Sample EOG training SNRs for the legacy/stable EOG branch.

    V4.10 used only eog_legacy_lr_db as a uniform range. V4.11 adds an
    optional EOG-specific mixture so train/val can cover the same low, middle,
    and high SNR regimes used by fixed-grid testing without reusing the EMG
    mixture.
    """
    mixture = _cfg(config, "eog_legacy_snr_mixture", "EOG_LEGACY_SNR_MIXTURE", default=None)
    if mixture is not None:
        mixture = _validate_mixture(mixture)
        probs = np.asarray([x[0] for x in mixture], dtype=np.float64)
        probs = probs / probs.sum()
        idx = rng.choice(len(mixture), size=n, p=probs)
        snrs = np.zeros((n,), dtype=np.float32)
        for k, (_, lo, hi) in enumerate(mixture):
            mask = idx == k
            if np.any(mask):
                snrs[mask] = rng.uniform(float(lo), float(hi), size=int(np.sum(mask))).astype(np.float32)
        return snrs.astype(np.float32)

    lr_db = _cfg(config, "eog_legacy_lr_db", "EOG_LEGACY_LR_DB", default=_cfg(config, "snr_range", "SNR_RANGE", default=[-7.0, -2.0]))
    lo, hi = float(lr_db[0]), float(lr_db[1])
    return rng.uniform(lo, hi, size=n).astype(np.float32)


def _legacy_eog_build_sampled(eeg: np.ndarray, noise: np.ndarray, config: Dict[str, Any], seed: int):
    rng = np.random.default_rng(seed)
    n, length = eeg.shape
    clean = np.zeros((n, 1, length), dtype=np.float32)
    noisy = np.zeros((n, 1, length), dtype=np.float32)
    stats = _empty_stats(n)

    snr_db_all = _legacy_eog_sample_snr_values(config, rng, n)

    for i in range(n):
        target, feature, st = _legacy_eog_mix_one(eeg[i], noise[i], float(snr_db_all[i]), config)
        clean[i, 0] = target
        noisy[i, 0] = feature
        for k in stats:
            stats[k][i] = st[k]
    return clean, noisy, stats


def _legacy_eog_build_grid(eeg: np.ndarray, noise: np.ndarray, config: Dict[str, Any]):
    n, length = eeg.shape
    snr_grid = _get_test_snr_grid(config)
    num_snr = len(snr_grid)

    clean_all = np.zeros((num_snr, n, 1, length), dtype=np.float32)
    noisy_all = np.zeros((num_snr, n, 1, length), dtype=np.float32)
    stats_by_snr = []

    for s, snr_db in enumerate(snr_grid):
        stats = _empty_stats(n)
        for i in range(n):
            target, feature, st = _legacy_eog_mix_one(eeg[i], noise[i], float(snr_db), config)
            clean_all[s, i, 0] = target
            noisy_all[s, i, 0] = feature
            for k in stats:
                stats[k][i] = st[k]
        stats_by_snr.append(stats)

    return (
        clean_all.reshape(-1, 1, length).astype(np.float32),
        noisy_all.reshape(-1, 1, length).astype(np.float32),
        snr_grid,
        stats_by_snr,
    )


def _split_trainval_from_legacy_train(clean: np.ndarray, noisy: np.ndarray, stats: Dict[str, np.ndarray], config: Dict[str, Any], seed: int):
    """
    Old loader only had train/test. V4.x requires train/val/test.
    Split a validation subset from the legacy generated training mixtures.
    """
    split_ratio = _resolve_split_ratio(config)
    train_ratio, val_ratio, _ = split_ratio
    val_fraction = val_ratio / max(train_ratio + val_ratio, 1e-12)
    val_fraction = float(_cfg(config, "eog_legacy_val_fraction", "EOG_LEGACY_VAL_FRACTION", default=val_fraction))
    val_fraction = min(max(val_fraction, 0.0), 0.5)

    n = clean.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_val = int(round(n * val_fraction))
    n_val = min(max(n_val, 1), n - 1)
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]

    stats_train = {k: v[train_idx] for k, v in stats.items()}
    stats_val = {k: v[val_idx] for k, v in stats.items()}
    return clean[train_idx], noisy[train_idx], stats_train, clean[val_idx], noisy[val_idx], stats_val




# ============================================================
# V5 online EOG training dataset
# ============================================================
def _shift_non_circular_1d(x: np.ndarray, shift: int) -> np.ndarray:
    """
    Non-circular temporal shift. Vacated samples are filled with edge values.
    This avoids wrap-around artifacts in EOG epochs.
    """
    x = np.asarray(x, dtype=np.float32)
    shift = int(shift)
    if shift == 0:
        return x.astype(np.float32)
    y = np.empty_like(x)
    if shift > 0:
        y[:shift] = x[0]
        y[shift:] = x[:-shift]
    else:
        s = -shift
        y[-s:] = x[-1]
        y[:-s] = x[s:]
    return y.astype(np.float32)


def _augment_online_eog_noise(noise: np.ndarray, config: Dict[str, Any], rng: np.random.Generator) -> np.ndarray:
    """
    Lightweight online-only EOG perturbations.
    Defaults are deliberately conservative so V5.1 can isolate the effect of
    online recombination before adding realistic perturbations.
    """
    x = np.asarray(noise, dtype=np.float32).copy()

    if bool(_cfg(config, "eog_online_random_polarity", "EOG_ONLINE_RANDOM_POLARITY", default=False)):
        if rng.random() < 0.5:
            x = -x

    if bool(_cfg(config, "eog_online_random_shift", "EOG_ONLINE_RANDOM_SHIFT", default=False)):
        max_shift = int(_cfg(config, "eog_online_max_shift", "EOG_ONLINE_MAX_SHIFT", default=16))
        max_shift = max(0, max_shift)
        if max_shift > 0:
            shift = int(rng.integers(-max_shift, max_shift + 1))
            x = _shift_non_circular_1d(x, shift)

    return x.astype(np.float32)


class OnlineLegacyEOGDataset(Dataset):
    """
    V5.1 online-mixing training dataset for the V4.11 EOG branch.

    Each __getitem__ samples:
        clean EEG epoch, EOG epoch, SNR value, optional EOG shift/polarity.

    The dataset length defines how many online mixtures are seen per epoch.
    It is not the number of unique possible samples.
    """
    def __init__(
        self,
        eeg_pool: np.ndarray,
        eog_pool: np.ndarray,
        config: Dict[str, Any],
        length: int,
        seed: int = DEFAULT_SEED,
    ):
        super().__init__()
        self.eeg_pool = np.asarray(eeg_pool, dtype=np.float32)
        self.eog_pool = np.asarray(eog_pool, dtype=np.float32)
        if self.eeg_pool.ndim != 2 or self.eog_pool.ndim != 2:
            raise ValueError("OnlineLegacyEOGDataset expects 2D [N,L] pools")
        if self.eeg_pool.shape[1] != self.eog_pool.shape[1]:
            raise ValueError(f"EEG/EOG length mismatch: {self.eeg_pool.shape}, {self.eog_pool.shape}")
        self.config = dict(config)
        self.length = int(length)
        if self.length <= 0:
            raise ValueError(f"online dataset length must be positive, got {self.length}")
        self.seed = int(seed)
        self._counter = 0

    def __len__(self) -> int:
        return self.length

    def _make_rng(self, index: int) -> np.random.Generator:
        # torch.initial_seed() changes across DataLoader workers/iterators.
        # _counter makes num_workers=0 also see new samples across epochs.
        torch_seed = int(torch.initial_seed() % (2**32 - 1))
        c = self._counter
        self._counter += 1
        seed = (self.seed + 1000003 * int(index) + 9176 * c + torch_seed) % (2**32 - 1)
        return np.random.default_rng(seed)

    def __getitem__(self, index: int):
        rng = self._make_rng(index)
        eeg_idx = int(rng.integers(0, self.eeg_pool.shape[0]))
        eog_idx = int(rng.integers(0, self.eog_pool.shape[0]))

        eeg = self.eeg_pool[eeg_idx]
        eog = self.eog_pool[eog_idx]
        eog = _augment_online_eog_noise(eog, self.config, rng)

        snr_db = float(_legacy_eog_sample_snr_values(self.config, rng, 1)[0])
        jitter = float(_cfg(self.config, "eog_online_snr_jitter_db", "EOG_ONLINE_SNR_JITTER_DB", default=0.0))
        if jitter > 0:
            snr_db += float(rng.uniform(-jitter, jitter))

        target, feature, _ = _legacy_eog_mix_one(eeg, eog, snr_db, self.config)
        return torch.from_numpy(target[None, :]).float(), torch.from_numpy(feature[None, :]).float()




def _legacy_eog_mix_batch(
    eeg_batch: np.ndarray,
    eog_batch: np.ndarray,
    snr_db_all: np.ndarray,
    config: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vectorized legacy EOG mixing for cached online training.
    This matches _legacy_eog_mix_one for the default V4.11/V5 settings:
        eog_legacy_snr_formula: true_rms_db
        eog_legacy_normalize_mode: noisy_std
        eog_legacy_center: false
    Output shapes: clean/noisy [N, 1, L].
    """
    eeg = np.asarray(eeg_batch, dtype=np.float32)
    eog = np.asarray(eog_batch, dtype=np.float32).copy()
    snr_db_all = np.asarray(snr_db_all, dtype=np.float32).reshape(-1)

    if eeg.ndim != 2 or eog.ndim != 2:
        raise ValueError(f"batch mixing expects [N,L], got {eeg.shape}, {eog.shape}")
    if eeg.shape != eog.shape:
        raise ValueError(f"EEG/EOG batch shape mismatch: {eeg.shape}, {eog.shape}")

    if bool(_cfg(config, "eog_legacy_center", "EOG_LEGACY_CENTER", default=False)):
        eog = eog - np.mean(eog, axis=1, keepdims=True)

    formula = str(_cfg(config, "eog_legacy_snr_formula", "EOG_LEGACY_SNR_FORMULA", default="power10")).lower()
    if formula in ("power10", "legacy", "old", "db10"):
        amp_ratio = np.power(10.0, snr_db_all / 10.0).astype(np.float32)
    elif formula in ("true_rms_db", "true20", "db20", "rms_db"):
        amp_ratio = np.power(10.0, snr_db_all / 20.0).astype(np.float32)
    else:
        raise ValueError(f"Unknown eog_legacy_snr_formula: {formula}")

    eeg_rms = np.sqrt(np.mean(eeg.astype(np.float64) ** 2, axis=1) + 1e-12).astype(np.float32)
    eog_rms = np.sqrt(np.mean(eog.astype(np.float64) ** 2, axis=1) + 1e-12).astype(np.float32)
    coeff = eeg_rms / (eog_rms * amp_ratio + 1e-12)
    artifact = eog * coeff[:, None]
    noisy = eeg + artifact

    mode = str(_cfg(config, "eog_legacy_normalize_mode", "EOG_LEGACY_NORMALIZE_MODE", default="noisy_std")).lower()
    if mode in ("none", "raw", "false"):
        target = eeg
        feature = noisy
    elif mode in ("noisy_std", "std_noisy"):
        std_value = np.std(noisy, axis=1, keepdims=True).astype(np.float32)
        std_value[~np.isfinite(std_value)] = 1.0
        std_value = np.maximum(std_value, EPS)
        target = eeg / std_value
        feature = noisy / std_value
    elif mode in ("zscore_clean_artifact", "standardize_before_mix"):
        eeg_std = np.std(eeg, axis=1, keepdims=True).astype(np.float32)
        art_std = np.std(artifact, axis=1, keepdims=True).astype(np.float32)
        eeg_std = np.maximum(eeg_std, EPS)
        art_std = np.maximum(art_std, EPS)
        target = (eeg - np.mean(eeg, axis=1, keepdims=True)) / eeg_std
        artifact0 = (artifact - np.mean(artifact, axis=1, keepdims=True)) / art_std
        feature = target + artifact0
    else:
        raise ValueError(f"Unknown eog_legacy_normalize_mode: {mode}")

    target = np.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    feature = np.nan_to_num(feature, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return target[:, None, :], feature[:, None, :]


class CachedOnlineLegacyEOGDataset(Dataset):
    """
    Fast cached online-mixing dataset.

    It keeps V5.0's online idea, but avoids doing RMS/std/SNR computation for
    every single __getitem__. A cache of random online mixtures is generated in
    vectorized numpy blocks, then served as torch tensors.
    """
    def __init__(
        self,
        eeg_pool: np.ndarray,
        eog_pool: np.ndarray,
        config: Dict[str, Any],
        length: int,
        seed: int = DEFAULT_SEED,
        cache_size: int = 8192,
    ):
        super().__init__()
        self.eeg_pool = np.asarray(eeg_pool, dtype=np.float32)
        self.eog_pool = np.asarray(eog_pool, dtype=np.float32)
        if self.eeg_pool.ndim != 2 or self.eog_pool.ndim != 2:
            raise ValueError("CachedOnlineLegacyEOGDataset expects 2D [N,L] pools")
        if self.eeg_pool.shape[1] != self.eog_pool.shape[1]:
            raise ValueError(f"EEG/EOG length mismatch: {self.eeg_pool.shape}, {self.eog_pool.shape}")
        self.config = dict(config)
        self.length = int(length)
        if self.length <= 0:
            raise ValueError(f"online dataset length must be positive, got {self.length}")
        self.seed = int(seed)
        self.cache_size = max(1, int(cache_size))
        self._served = 0
        self._cache_version = 0
        self._cache_clean: Optional[torch.Tensor] = None
        self._cache_noisy: Optional[torch.Tensor] = None

    def __len__(self) -> int:
        return self.length

    def _build_cache(self):
        # Mix seed with torch.initial_seed so multiple DataLoader workers do not
        # deterministically build identical caches.
        torch_seed = int(torch.initial_seed() % (2**32 - 1))
        seed = (self.seed + 104729 * self._cache_version + torch_seed) % (2**32 - 1)
        rng = np.random.default_rng(seed)
        n = self.cache_size

        eeg_idx = rng.integers(0, self.eeg_pool.shape[0], size=n)
        eog_idx = rng.integers(0, self.eog_pool.shape[0], size=n)
        eeg = self.eeg_pool[eeg_idx]
        eog = self.eog_pool[eog_idx].copy()

        if bool(_cfg(self.config, "eog_online_random_polarity", "EOG_ONLINE_RANDOM_POLARITY", default=False)):
            signs = rng.choice(np.asarray([-1.0, 1.0], dtype=np.float32), size=n)
            eog = eog * signs[:, None]

        if bool(_cfg(self.config, "eog_online_random_shift", "EOG_ONLINE_RANDOM_SHIFT", default=False)):
            max_shift = int(_cfg(self.config, "eog_online_max_shift", "EOG_ONLINE_MAX_SHIFT", default=16))
            max_shift = max(0, max_shift)
            if max_shift > 0:
                shifts = rng.integers(-max_shift, max_shift + 1, size=n)
                for i, s in enumerate(shifts):
                    if int(s) != 0:
                        eog[i] = _shift_non_circular_1d(eog[i], int(s))

        snr_db = _legacy_eog_sample_snr_values(self.config, rng, n)
        jitter = float(_cfg(self.config, "eog_online_snr_jitter_db", "EOG_ONLINE_SNR_JITTER_DB", default=0.0))
        if jitter > 0:
            snr_db = snr_db + rng.uniform(-jitter, jitter, size=n).astype(np.float32)

        clean, noisy = _legacy_eog_mix_batch(eeg, eog, snr_db, self.config)
        self._cache_clean = torch.from_numpy(clean).float()
        self._cache_noisy = torch.from_numpy(noisy).float()
        self._cache_version += 1

    def __getitem__(self, index: int):
        if self._cache_clean is None or self._served >= self.cache_size:
            self._build_cache()
            self._served = 0
        slot = self._served
        self._served += 1
        return self._cache_clean[slot], self._cache_noisy[slot]


class HybridLegacyEOGTrainDataset(Dataset):
    """
    Hybrid EOG training dataset.

    Purpose:
        Keep V4.11 fixed offline mixtures as an anchor for spectral stability,
        while injecting V5 online mixtures to increase pair/SNR diversity.

    __getitem__ returns TensorDataset-compatible pairs: (clean, noisy).
    """
    def __init__(
        self,
        offline_clean: np.ndarray,
        offline_noisy: np.ndarray,
        online_dataset: Dataset,
        length: int,
        online_ratio: float = 0.5,
        seed: int = DEFAULT_SEED,
    ):
        super().__init__()
        offline_clean = np.asarray(offline_clean, dtype=np.float32)
        offline_noisy = np.asarray(offline_noisy, dtype=np.float32)
        if offline_clean.shape != offline_noisy.shape:
            raise ValueError(f"offline clean/noisy shape mismatch: {offline_clean.shape}, {offline_noisy.shape}")
        self.offline_clean = torch.from_numpy(offline_clean).float()
        self.offline_noisy = torch.from_numpy(offline_noisy).float()
        self.online_dataset = online_dataset
        self.length = int(length)
        self.online_ratio = float(np.clip(online_ratio, 0.0, 1.0))
        self.seed = int(seed)
        if self.length <= 0:
            raise ValueError(f"hybrid dataset length must be positive, got {self.length}")

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int):
        # Use a deterministic per-call RNG seed mixed with worker seed. This keeps
        # offline/online selection reproducible while avoiding identical worker streams.
        torch_seed = int(torch.initial_seed() % (2**32 - 1))
        seed = (self.seed + 1000003 * int(index) + torch_seed) % (2**32 - 1)
        rng = np.random.default_rng(seed)

        if rng.random() < self.online_ratio:
            return self.online_dataset[index % len(self.online_dataset)]

        j = int(rng.integers(0, self.offline_clean.shape[0]))
        return self.offline_clean[j], self.offline_noisy[j]

def _diagnose_online_eog_dataset(dataset: OnlineLegacyEOGDataset, num_samples: int = 1024) -> Dict[str, np.ndarray]:
    """Small diagnostic sample for online EOG training distribution."""
    n = min(int(num_samples), len(dataset))
    stats = _empty_stats(n)
    rng = np.random.default_rng(dataset.seed + 9091)
    for i in range(n):
        eeg = dataset.eeg_pool[int(rng.integers(0, dataset.eeg_pool.shape[0]))]
        eog = dataset.eog_pool[int(rng.integers(0, dataset.eog_pool.shape[0]))]
        eog = _augment_online_eog_noise(eog, dataset.config, rng)
        snr_db = float(_legacy_eog_sample_snr_values(dataset.config, rng, 1)[0])
        jitter = float(_cfg(dataset.config, "eog_online_snr_jitter_db", "EOG_ONLINE_SNR_JITTER_DB", default=0.0))
        if jitter > 0:
            snr_db += float(rng.uniform(-jitter, jitter))
        _, _, st = _legacy_eog_mix_one(eeg, eog, snr_db, dataset.config)
        for k in stats:
            stats[k][i] = st[k]
    return stats


def _get_eegdenoisenet_eog_legacy_dataset(config: Dict[str, Any]):
    """
    V4.11 EOG branch.
    Reproduces the older generate_data.py / DenoiseDataset style as closely as
    possible while preserving the V4.x external API and TensorDataset(clean,noisy)
    convention. EMG never uses this branch.
    """
    file_path = str(_cfg(config, "file_path", "FILE_PATH", default="./data/EEGDenoiseNet"))
    combin_num = int(_cfg(config, "combin_num", "COMBIN_NUM", default=10))
    seed = int(_cfg(config, "seed", "SEED", default=DEFAULT_SEED))

    split_ratio = _resolve_split_ratio(config)
    test_size = float(_cfg(config, "eog_legacy_test_size", "EOG_LEGACY_TEST_SIZE", default=split_ratio[2]))

    eeg_path = os.path.join(file_path, "EEG_all_epochs.npy")
    noise_path = os.path.join(file_path, "EOG_all_epochs.npy")

    EEG_all = _as_2d(np.load(eeg_path, allow_pickle=True), "EEG_all")
    EOG_all = _as_2d(np.load(noise_path, allow_pickle=True), "EOG_all")
    EEG_all = _filter_valid(EEG_all, "EEG_all")
    EOG_all = _filter_valid(EOG_all, "EOG_all")

    # Older generate_data.py split EEG and artifact independently with the same seed.
    eeg_train_raw, eeg_test_raw = _legacy_train_test_split(EEG_all, test_size, seed)
    eog_train_raw, eog_test_raw = _legacy_train_test_split(EOG_all, test_size, seed)

    eeg_train = _legacy_random_copy(eeg_train_raw, combin_num, np.random.default_rng(seed + 101))
    eog_train = _legacy_random_copy(eog_train_raw, combin_num, np.random.default_rng(seed + 102))
    eog_train = _legacy_match_noise_length(eog_train, eeg_train.shape[0], np.random.default_rng(seed + 103))

    eeg_test = _legacy_random_copy(eeg_test_raw, combin_num, np.random.default_rng(seed + 201))
    eog_test = _legacy_random_copy(eog_test_raw, combin_num, np.random.default_rng(seed + 202))
    eog_test = _legacy_match_noise_length(eog_test, eeg_test.shape[0], np.random.default_rng(seed + 203))

    online_train = bool(_cfg(config, "online_train_mixing", "ONLINE_TRAIN_MIXING", default=False))

    # Build the V4.11 train-like validation split. If online training is enabled,
    # the offline train subset is discarded after its length and diagnostics are
    # used; validation/test remain fixed for reproducible monitoring.
    y_train_all, X_train_all, stats_train_all = _legacy_eog_build_sampled(
        eeg_train, eog_train, config, seed + 1001
    )
    y_train, X_train, stats_train, y_val, X_val, stats_val = _split_trainval_from_legacy_train(
        y_train_all, X_train_all, stats_train_all, config, seed + 3001
    )

    if online_train:
        default_epoch_size = int(y_train.shape[0])
        epoch_size_cfg = _cfg(config, "eog_online_epoch_size", "EOG_ONLINE_EPOCH_SIZE", default=None)
        if epoch_size_cfg is None:
            multiplier = float(_cfg(config, "eog_online_epoch_multiplier", "EOG_ONLINE_EPOCH_MULTIPLIER", default=1.0))
            train_epoch_size = max(1, int(round(default_epoch_size * multiplier)))
        else:
            train_epoch_size = int(epoch_size_cfg)
        use_fast_cache = bool(_cfg(config, "eog_online_fast_cache", "EOG_ONLINE_FAST_CACHE", default=True))
        if use_fast_cache:
            train_set_online = CachedOnlineLegacyEOGDataset(
                eeg_pool=eeg_train_raw,
                eog_pool=eog_train_raw,
                config=config,
                length=train_epoch_size,
                seed=seed + 5001,
                cache_size=int(_cfg(config, "eog_online_cache_size", "EOG_ONLINE_CACHE_SIZE", default=8192)),
            )
        else:
            train_set_online = OnlineLegacyEOGDataset(
                eeg_pool=eeg_train_raw,
                eog_pool=eog_train_raw,
                config=config,
                length=train_epoch_size,
                seed=seed + 5001,
            )
        hybrid_online = bool(_cfg(config, "eog_hybrid_train", "EOG_HYBRID_TRAIN", default=False))
        if hybrid_online:
            online_ratio = float(_cfg(config, "eog_hybrid_online_ratio", "EOG_HYBRID_ONLINE_RATIO", default=0.5))
            train_set_online = HybridLegacyEOGTrainDataset(
                offline_clean=y_train,
                offline_noisy=X_train,
                online_dataset=train_set_online,
                length=train_epoch_size,
                online_ratio=online_ratio,
                seed=seed + 7001,
            )
        stats_train_online = _diagnose_online_eog_dataset(
            train_set_online.online_dataset if isinstance(train_set_online, HybridLegacyEOGTrainDataset) else train_set_online,
            num_samples=int(_cfg(config, "eog_online_diagnostic_samples", "EOG_ONLINE_DIAGNOSTIC_SAMPLES", default=1024)),
        )
    else:
        train_set_online = None
        stats_train_online = None

    test_snr_mode = str(_cfg(config, "test_snr_mode", "TEST_SNR_MODE", default="grid")).lower()
    if test_snr_mode in ("grid", "fixed", "fixed_grid"):
        y_test, X_test, snr_grid, stats_test_grid = _legacy_eog_build_grid(eeg_test, eog_test, config)
        test_desc = f"legacy EOG fixed grid {list(map(float, snr_grid))} dB; flattened contiguous SNR blocks"
        stats_test_sampled = None
    elif test_snr_mode in ("mixture", "sampled", "random"):
        y_test, X_test, stats_test_sampled = _legacy_eog_build_sampled(eeg_test, eog_test, config, seed + 1003)
        snr_grid, stats_test_grid = None, None
        test_desc = "legacy EOG random-SNR test sampled from eog_legacy_lr_db"
    else:
        raise ValueError(f"Unknown test_snr_mode: {test_snr_mode}")

    print("=" * 80)
    print("EEGDenoiseNet loader V5.2 | V4.11 stable EOG + hybrid offline/online train mixing")
    print("External API: get_EEGDenoiseNet_dataset(config) -> train_set, val_set, test_set")
    print("Return convention: TensorDataset(clean, noisy)")
    print("EMG branch is not used here; V4.3 EMG path is preserved for noise_type=EMG.")
    print("Online train mixing:", online_train)
    print("Legacy EOG formula:", str(_cfg(config, "eog_legacy_snr_formula", "EOG_LEGACY_SNR_FORMULA", default="power10")))
    print("Legacy EOG normalization:", str(_cfg(config, "eog_legacy_normalize_mode", "EOG_LEGACY_NORMALIZE_MODE", default="noisy_std")))
    print(f"noise_type: EOG")
    print(f"loaded EEG:   {eeg_path}")
    print(f"loaded noise: {noise_path}")
    print(f"raw EEG/EOG: {EEG_all.shape}, {EOG_all.shape}")
    print(f"legacy split test_size: {test_size:.3f}")
    print(f"combin_num: {combin_num}")
    print(f"raw train/test EEG: {eeg_train_raw.shape}, {eeg_test_raw.shape}")
    print(f"raw train/test EOG: {eog_train_raw.shape}, {eog_test_raw.shape}")
    print(f"copied train EEG/EOG: {eeg_train.shape}, {eog_train.shape}")
    print(f"copied test EEG/EOG:  {eeg_test.shape}, {eog_test.shape}")
    lr_db = _cfg(config, "eog_legacy_lr_db", "EOG_LEGACY_LR_DB", default=_cfg(config, "snr_range", "SNR_RANGE", default=[-7.0, -2.0]))
    mixture = _cfg(config, "eog_legacy_snr_mixture", "EOG_LEGACY_SNR_MIXTURE", default=None)
    if mixture is None:
        print(f"train/val random SNR range: [{float(lr_db[0]):.2f}, {float(lr_db[1]):.2f}] dB")
    else:
        print("train/val EOG SNR sampling: mixture")
        for item in _validate_mixture(mixture):
            print(f"  p={float(item[0]):.3f}, range=[{float(item[1]):.2f}, {float(item[2]):.2f}] dB")
    print(f"test mode: {test_desc}")
    if online_train:
        print(f"train clean/noisy: online/hybrid Dataset, epoch length={len(train_set_online)}, raw pools EEG/EOG={eeg_train_raw.shape}/{eog_train_raw.shape}")
        print(f"online fast cache: {bool(_cfg(config, 'eog_online_fast_cache', 'EOG_ONLINE_FAST_CACHE', default=True))}, cache_size={int(_cfg(config, 'eog_online_cache_size', 'EOG_ONLINE_CACHE_SIZE', default=8192))}")
        print(f"hybrid train: {bool(_cfg(config, 'eog_hybrid_train', 'EOG_HYBRID_TRAIN', default=False))}, online_ratio={float(_cfg(config, 'eog_hybrid_online_ratio', 'EOG_HYBRID_ONLINE_RATIO', default=0.5))}")
    else:
        print(f"train clean/noisy: {y_train.shape}, {X_train.shape}")
    print(f"val clean/noisy:   {y_val.shape}, {X_val.shape}")
    print(f"test clean/noisy:  {y_test.shape}, {X_test.shape}")
    if online_train:
        _print_stats("Train online diagnostics(sampled)", stats_train_online)
    else:
        _print_stats("Train diagnostics", stats_train)
    _print_stats("Val diagnostics", stats_val)
    if stats_test_grid is not None:
        _print_test_grid_stats(snr_grid, stats_test_grid)
    else:
        _print_stats("Test diagnostics", stats_test_sampled)
    print("=" * 80)

    if online_train:
        train_set = train_set_online
    else:
        train_set = TensorDataset(torch.from_numpy(y_train).float(), torch.from_numpy(X_train).float())
    val_set = TensorDataset(torch.from_numpy(y_val).float(), torch.from_numpy(X_val).float())
    test_set = TensorDataset(torch.from_numpy(y_test).float(), torch.from_numpy(X_test).float())
    return train_set, val_set, test_set


# ============================================================
# YAML config helper
# ============================================================
def load_config_from_yaml(yaml_path: str) -> Dict[str, Any]:
    """
    Load dataset config from a YAML file.

    This helper is optional. Existing training scripts can still pass a dict
    directly to get_EEGDenoiseNet_dataset(config).
    """
    if yaml is None:
        raise ImportError("PyYAML is required for load_config_from_yaml. Install with: pip install pyyaml")

    with open(yaml_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if config is None:
        raise ValueError(f"Empty YAML config: {yaml_path}")
    if not isinstance(config, dict):
        raise TypeError(f"YAML config must be a mapping/dict, got {type(config)}")
    return config


def get_EEGDenoiseNet_dataset_from_yaml(yaml_path: str):
    """
    Convenience API:
        train_set, val_set, test_set = get_EEGDenoiseNet_dataset_from_yaml("config.yaml")
    """
    config = load_config_from_yaml(yaml_path)
    return get_EEGDenoiseNet_dataset(config)


# ============================================================
# Public API
# ============================================================
def get_EEGDenoiseNet_dataset(config: Dict[str, Any]):
    """
    Drop-in EEGDenoiseNet dataset API.

    Args:
        config: dict with at least:
            file_path: path to EEGDenoiseNet folder
            noise_type: "EMG" or "EOG"
            combin_num: random recombination multiplier

    Returns:
        train_set, val_set, test_set
        where each set is TensorDataset(clean, noisy)
    """
    if config is None:
        raise ValueError("config must be a dict")

    file_path = str(_cfg(config, "file_path", "FILE_PATH", default="./data/EEGDenoiseNet"))
    noise_type = str(_cfg(config, "noise_type", "NOISE_TYPE", default="EMG")).upper()
    combin_num = int(_cfg(config, "combin_num", "COMBIN_NUM", default=11))
    seed = int(_cfg(config, "seed", "SEED", default=DEFAULT_SEED))
    split_ratio = _resolve_split_ratio(config)

    np.random.seed(seed)
    random.seed(seed)

    if noise_type == "EOG" and bool(_cfg(config, "eog_legacy_dataset", "EOG_LEGACY_DATASET", default=True)):
        return _get_eegdenoisenet_eog_legacy_dataset(config)

    EEG_all, noise_all, eeg_path, noise_path = _load_eegdenoisenet_arrays(file_path, noise_type, seed)

    train_eeg, train_noise, val_eeg, val_noise, test_eeg, test_noise = _split_by_ratio(EEG_all, noise_all, config)

    # Recombine splits independently.
    np.random.seed(seed + 101)
    train_eeg = _random_signal(train_eeg, combin_num)
    np.random.seed(seed + 102)
    train_noise = _random_signal(train_noise, combin_num)

    np.random.seed(seed + 201)
    val_eeg = _random_signal(val_eeg, combin_num)
    np.random.seed(seed + 202)
    val_noise = _random_signal(val_noise, combin_num)

    np.random.seed(seed + 301)
    test_eeg = _random_signal(test_eeg, combin_num)
    np.random.seed(seed + 302)
    test_noise = _random_signal(test_noise, combin_num)

    y_train, X_train, stats_train = _build_snr_sampled_set(
        train_eeg, train_noise, config, noise_type, seed + 1001
    )
    y_val, X_val, stats_val = _build_snr_sampled_set(
        val_eeg, val_noise, config, noise_type, seed + 1002
    )

    test_snr_mode = str(_cfg(config, "test_snr_mode", "TEST_SNR_MODE", default="grid")).lower()
    if test_snr_mode in ("grid", "fixed", "fixed_grid"):
        y_test, X_test, snr_grid, stats_test_grid = _build_fixed_snr_grid_set(
            test_eeg, test_noise, config, noise_type
        )
        test_desc = f"fixed grid {list(map(float, snr_grid))} dB; flattened contiguous SNR blocks"
        stats_test_sampled = None
    elif test_snr_mode in ("mixture", "sampled", "random"):
        y_test, X_test, stats_test_sampled = _build_snr_sampled_set(
            test_eeg, test_noise, config, noise_type, seed + 1003
        )
        snr_grid, stats_test_grid = None, None
        test_desc = "sampled from the same SNR distribution as train/val"
    else:
        raise ValueError(f"Unknown test_snr_mode: {test_snr_mode}")

    print("=" * 80)
    print("EEGDenoiseNet loader V5.2 | V4.11 baseline + hybrid offline/online train mixing")
    print("External API: get_EEGDenoiseNet_dataset(config) -> train_set, val_set, test_set")
    print("Return convention: TensorDataset(clean, noisy)")
    print("True-dB formula: coeff = RMS(eeg) / (RMS(noise) * 10^(snr_db/20))")
    print("Normalization mode:", str(_cfg(config, "normalize_mode", "NORMALIZE_MODE", default="noisy_std")))
    print("Realistic EMG mode:", bool(_cfg(config, "realistic_emg", "REALISTIC_EMG", default=(noise_type == "EMG"))))
    print(f"noise_type: {noise_type}")
    print(f"loaded EEG:   {eeg_path}")
    print(f"loaded noise: {noise_path}")
    print(f"aligned EEG/noise: {EEG_all.shape}, {noise_all.shape}")
    print(f"combin_num: {combin_num}")
    print(f"Split ratio: train={split_ratio[0]:.3f}, val={split_ratio[1]:.3f}, test={split_ratio[2]:.3f}")
    _print_snr_mixture(config, noise_type)
    print(f"test mode: {test_desc}")
    print(f"train clean/noisy: {y_train.shape}, {X_train.shape}")
    print(f"val clean/noisy:   {y_val.shape}, {X_val.shape}")
    print(f"test clean/noisy:  {y_test.shape}, {X_test.shape}")
    _print_stats("Train diagnostics", stats_train)
    _print_stats("Val diagnostics", stats_val)
    if stats_test_grid is not None:
        _print_test_grid_stats(snr_grid, stats_test_grid)
    else:
        _print_stats("Test diagnostics", stats_test_sampled)
    print("=" * 80)

    train_set = TensorDataset(torch.from_numpy(y_train).float(), torch.from_numpy(X_train).float())
    val_set = TensorDataset(torch.from_numpy(y_val).float(), torch.from_numpy(X_val).float())
    test_set = TensorDataset(torch.from_numpy(y_test).float(), torch.from_numpy(X_test).float())

    return train_set, val_set, test_set


# Backward-compatible alias for older typo/name used in some projects.
def get_EEGNDenoiseNet_dataset(config: Dict[str, Any]):
    return get_EEGDenoiseNet_dataset(config)


def select_test_snr_block(test_set: TensorDataset, snr_index: int, num_test_snr: Optional[int] = None) -> TensorDataset:
    """
    Helper for fixed-grid test mode.

    If test_snr_grid is [-7, -5, -2, 0, 2, 6, 12], then:
        snr_index=0 -> -7 dB block
        snr_index=1 -> -5 dB block
        ...

    This function is optional. The main required API is get_EEGDenoiseNet_dataset.
    """
    clean_all, noisy_all = test_set.tensors

    if clean_all.dim() != 3:
        raise ValueError(f"Expected test tensors with shape [N, 1, L], got {clean_all.shape}")

    total = int(clean_all.shape[0])
    if num_test_snr is None:
        # Default grid length.
        num_test_snr = len(DEFAULT_TEST_SNR_GRID)

    if total % int(num_test_snr) != 0:
        raise ValueError(f"Test length {total} is not divisible by num_test_snr={num_test_snr}")

    n_per = total // int(num_test_snr)
    start = int(snr_index) * n_per
    end = (int(snr_index) + 1) * n_per

    if start < 0 or end > total:
        raise IndexError(f"snr_index={snr_index} is out of range for num_test_snr={num_test_snr}")

    return TensorDataset(clean_all[start:end], noisy_all[start:end])
