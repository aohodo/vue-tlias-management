"""
EEGDenoiseNetDataset.py

Protocol-fast EEGDenoiseNet loader.

External API:
    get_EEGNDenoiseNet_dataset(config) -> train_set, val_set, test_set

Return convention:
    TensorDataset(clean, noisy)

Purpose:
    This version is closer to the common EEGDenoiseNet protocol than the strict V2 loader:
        1. EEG and artifact epochs are first aligned to the same length.
        2. train/test are split on aligned base pairs.
        3. train mixtures are generated from train base pairs.
        4. val is split from train mixtures, like the common benchmark-style protocol.
        5. test remains held-out and uses a fixed 11-SNR grid.
        6. dataset size is reduced for faster iteration.
        7. sklearn.preprocessing.scale is not used.

Why this version:
    - V2 was a strict independent raw-epoch validation loader. It is more conservative,
      but it can make validation plateau early.
    - This file is intended for practical training / tuning and benchmark-style validation.

Expected unchanged config keys:
    file_path
    noise_type: "EOG" or "EMG"
    snr_range: [-7, 2]
    combin_num
    train_per

Optional config keys, if already present:
    seed
"""

from __future__ import annotations

import os
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import TensorDataset


# =========================================================
# File-level knobs. No config changes required.
# =========================================================
DEFAULT_SEED = 42
VAL_RATIO_IN_TRAIN_MIXTURE = 0.20
NUM_TEST_SNR = 11

# Reduce dataset size. Set to None if you want to use config["combin_num"] fully.
MAX_TRAIN_COMBIN = 3
MAX_TEST_COMBIN = 1

# Optional hard caps. Keep None to disable.
MAX_TRAIN_MIXTURE_SAMPLES = None
MAX_VAL_MIXTURE_SAMPLES = None
MAX_TEST_BASE_PAIRS = None

# Test is flattened as [11 * N, 1, L], with contiguous SNR blocks.
FLATTEN_TEST = True

MIN_EPOCH_STD = 1e-7
EPS = 1e-8


# =========================================================
# Numerical utilities
# =========================================================
def _to_2d_epochs(x: np.ndarray, name: str) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 3 and x.shape[1] == 1:
        x = x[:, 0, :]
    if x.ndim != 2:
        raise ValueError(f"{name} should be [N, L] or [N, 1, L], got {x.shape}")
    return x.astype(np.float32)


def _filter_valid_epochs(x: np.ndarray, name: str) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    finite_mask = np.isfinite(x).all(axis=1)
    std = np.std(x.astype(np.float64), axis=1)
    std_mask = std > MIN_EPOCH_STD
    keep = finite_mask & std_mask

    dropped = int(np.sum(~keep))
    if dropped > 0:
        print(f"[WARN] {name}: dropped {dropped}/{len(x)} invalid or near-flat epochs")

    x = x[keep]
    if len(x) == 0:
        raise ValueError(f"All epochs in {name} were filtered out.")
    return x.astype(np.float32)


def _safe_zscore_epoch(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    x64 = x.astype(np.float64)
    mean = float(np.mean(x64))
    std = float(np.std(x64))

    if (not np.isfinite(std)) or std < EPS:
        return np.zeros_like(x, dtype=np.float32)

    y = (x64 - mean) / (std + EPS)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    return y.astype(np.float32)


def _rms(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(x)) + 1e-12))


def _mix_one(clean_raw: np.ndarray, artifact_raw: np.ndarray, snr_db: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    EEGDenoiseNet-style mixing:
        z-score clean epoch
        z-score artifact epoch
        scale artifact to target SNR
        noisy = clean + scaled artifact

    SNR:
        20 * log10(rms(clean) / rms(artifact_scaled)) = snr_db
    """
    clean = _safe_zscore_epoch(clean_raw)
    artifact = _safe_zscore_epoch(artifact_raw)

    clean_r = _rms(clean)
    artifact_r = _rms(artifact)

    if clean_r < EPS or artifact_r < EPS:
        return clean.astype(np.float32), clean.astype(np.float32)

    amp_ratio = 10.0 ** (float(snr_db) / 20.0)
    scale = clean_r / (artifact_r * amp_ratio + 1e-12)

    artifact = artifact * scale
    noisy = clean + artifact

    return clean.astype(np.float32), noisy.astype(np.float32)


# =========================================================
# EEGDenoiseNet protocol utilities
# =========================================================
def _align_eeg_and_artifact(
    eeg_all: np.ndarray,
    artifact_all: np.ndarray,
    noise_type: str,
    rng: np.random.Generator,
):
    """
    Match EEG and artifact epoch counts.

    EOG protocol:
        artifact count is smaller; truncate shuffled EEG to EOG count.

    EMG protocol:
        artifact count is larger; reuse shuffled EEG within the aligned pool
        until it reaches EMG count.

    This mirrors the old logic while avoiding deterministic "first segment" reuse.
    """
    eeg = eeg_all[rng.permutation(len(eeg_all))]
    artifact = artifact_all[rng.permutation(len(artifact_all))]

    n_eeg = len(eeg)
    n_art = len(artifact)

    if noise_type == "EOG":
        n = min(n_eeg, n_art)
        eeg_aligned = eeg[:n]
        art_aligned = artifact[:n]

    elif noise_type == "EMG":
        n = n_art
        if n_eeg >= n:
            eeg_aligned = eeg[:n]
        else:
            chunks = []
            remaining = n
            while remaining > 0:
                idx = rng.permutation(n_eeg)
                take = min(remaining, n_eeg)
                chunks.append(eeg[idx[:take]])
                remaining -= take
            eeg_aligned = np.concatenate(chunks, axis=0)
        art_aligned = artifact[:n]

    else:
        raise ValueError(f"noise_type must be EOG or EMG, got {noise_type}")

    if len(eeg_aligned) != len(art_aligned):
        raise RuntimeError(f"Alignment failed: EEG {eeg_aligned.shape}, artifact {art_aligned.shape}")

    return eeg_aligned.astype(np.float32), art_aligned.astype(np.float32)


def _split_train_test_pairs(
    eeg_aligned: np.ndarray,
    art_aligned: np.ndarray,
    train_per: float,
    rng: np.random.Generator,
):
    n = len(eeg_aligned)
    idx = rng.permutation(n)

    n_train = int(round(float(train_per) * n))
    n_train = min(max(n_train, 1), n - 1)

    train_idx = idx[:n_train]
    test_idx = idx[n_train:]

    return (
        eeg_aligned[train_idx],
        art_aligned[train_idx],
        eeg_aligned[test_idx],
        art_aligned[test_idx],
    )


def _make_protocol_pairs(
    eeg_pool: np.ndarray,
    art_pool: np.ndarray,
    repeat: int,
    rng: np.random.Generator,
):
    """
    Build repeated random combinations within one pool.
    """
    repeat = max(1, int(repeat))
    n = len(eeg_pool)

    eeg_pairs = []
    art_pairs = []

    for _ in range(repeat):
        eeg_idx = rng.permutation(n)
        art_idx = rng.permutation(n)
        eeg_pairs.append(eeg_pool[eeg_idx])
        art_pairs.append(art_pool[art_idx])

    return (
        np.concatenate(eeg_pairs, axis=0).astype(np.float32),
        np.concatenate(art_pairs, axis=0).astype(np.float32),
    )


def _build_random_snr_mixture(
    eeg_pairs: np.ndarray,
    art_pairs: np.ndarray,
    snr_range,
    rng: np.random.Generator,
):
    n, length = eeg_pairs.shape
    clean_all = np.zeros((n, 1, length), dtype=np.float32)
    noisy_all = np.zeros((n, 1, length), dtype=np.float32)

    snr_db_all = rng.uniform(float(snr_range[0]), float(snr_range[1]), size=n)

    for i in range(n):
        clean, noisy = _mix_one(eeg_pairs[i], art_pairs[i], float(snr_db_all[i]))
        clean_all[i, 0] = clean
        noisy_all[i, 0] = noisy

    return noisy_all, clean_all


def _split_train_val_from_mixture(
    X: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
):
    """
    Benchmark-style validation:
        train and val are split from the generated train mixture.
    """
    n = len(X)
    idx = rng.permutation(n)

    n_val = int(round(VAL_RATIO_IN_TRAIN_MIXTURE * n))
    n_val = min(max(n_val, 1), n - 1)

    val_idx = idx[:n_val]
    train_idx = idx[n_val:]

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    if MAX_TRAIN_MIXTURE_SAMPLES is not None and len(X_train) > MAX_TRAIN_MIXTURE_SAMPLES:
        keep = rng.choice(len(X_train), size=int(MAX_TRAIN_MIXTURE_SAMPLES), replace=False)
        X_train, y_train = X_train[keep], y_train[keep]

    if MAX_VAL_MIXTURE_SAMPLES is not None and len(X_val) > MAX_VAL_MIXTURE_SAMPLES:
        keep = rng.choice(len(X_val), size=int(MAX_VAL_MIXTURE_SAMPLES), replace=False)
        X_val, y_val = X_val[keep], y_val[keep]

    return X_train, y_train, X_val, y_val


def _build_fixed_snr_test(
    eeg_test: np.ndarray,
    art_test: np.ndarray,
    repeat: int,
    snr_range,
    rng: np.random.Generator,
):
    if MAX_TEST_BASE_PAIRS is not None and len(eeg_test) > MAX_TEST_BASE_PAIRS:
        keep = rng.choice(len(eeg_test), size=int(MAX_TEST_BASE_PAIRS), replace=False)
        eeg_test = eeg_test[keep]
        art_test = art_test[keep]

    eeg_pairs, art_pairs = _make_protocol_pairs(eeg_test, art_test, repeat, rng)

    n, length = eeg_pairs.shape
    snr_grid = np.linspace(float(snr_range[0]), float(snr_range[1]), NUM_TEST_SNR).astype(np.float32)

    clean_all = np.zeros((NUM_TEST_SNR, n, 1, length), dtype=np.float32)
    noisy_all = np.zeros((NUM_TEST_SNR, n, 1, length), dtype=np.float32)

    for s, snr_db in enumerate(snr_grid):
        for i in range(n):
            clean, noisy = _mix_one(eeg_pairs[i], art_pairs[i], float(snr_db))
            clean_all[s, i, 0] = clean
            noisy_all[s, i, 0] = noisy

    if FLATTEN_TEST:
        clean_all = clean_all.reshape(-1, 1, length)
        noisy_all = noisy_all.reshape(-1, 1, length)

    return noisy_all.astype(np.float32), clean_all.astype(np.float32), snr_grid


# =========================================================
# Public API
# =========================================================
def get_EEGNDenoiseNet_dataset(config):
    file_path = config["file_path"]
    noise_type = str(config["noise_type"]).upper()
    snr_range = config["snr_range"]
    combin_num = int(config["combin_num"])
    train_per = float(config["train_per"])
    seed = int(config.get("seed", DEFAULT_SEED))

    train_repeat = min(combin_num, MAX_TRAIN_COMBIN) if MAX_TRAIN_COMBIN is not None else combin_num
    test_repeat = min(combin_num, MAX_TEST_COMBIN) if MAX_TEST_COMBIN is not None else combin_num

    eeg_path = os.path.join(file_path, "EEG_all_epochs.npy")
    if noise_type == "EOG":
        art_path = os.path.join(file_path, "EOG_all_epochs.npy")
    elif noise_type == "EMG":
        art_path = os.path.join(file_path, "EMG_all_epochs.npy")
    else:
        raise ValueError(f"noise_type must be EOG or EMG, got {noise_type}")

    EEG_all = _to_2d_epochs(np.load(eeg_path), "EEG_all")
    art_all = _to_2d_epochs(np.load(art_path), f"{noise_type}_all")

    EEG_all = _filter_valid_epochs(EEG_all, "EEG_all")
    art_all = _filter_valid_epochs(art_all, f"{noise_type}_all")

    rng_align = np.random.default_rng(seed)
    eeg_aligned, art_aligned = _align_eeg_and_artifact(EEG_all, art_all, noise_type, rng_align)

    eeg_train_base, art_train_base, eeg_test_base, art_test_base = _split_train_test_pairs(
        eeg_aligned,
        art_aligned,
        train_per,
        np.random.default_rng(seed + 11),
    )

    eeg_train_pairs, art_train_pairs = _make_protocol_pairs(
        eeg_train_base,
        art_train_base,
        train_repeat,
        np.random.default_rng(seed + 22),
    )

    X_train_mix, y_train_mix = _build_random_snr_mixture(
        eeg_train_pairs,
        art_train_pairs,
        snr_range,
        np.random.default_rng(seed + 33),
    )

    X_train, y_train, X_val, y_val = _split_train_val_from_mixture(
        X_train_mix,
        y_train_mix,
        np.random.default_rng(seed + 44),
    )

    X_test, y_test, snr_grid = _build_fixed_snr_test(
        eeg_test_base,
        art_test_base,
        test_repeat,
        snr_range,
        np.random.default_rng(seed + 55),
    )

    print("=" * 70)
    print("EEGDenoiseNetDataset.py | protocol-fast loader")
    print("No sklearn preprocessing is used in this file.")
    print(f"noise_type: {noise_type}")
    print(f"snr_range: [{float(snr_range[0])}, {float(snr_range[1])}]")
    print(f"test_snr_grid: {snr_grid}")
    print(f"config combin_num={combin_num}, used train_repeat={train_repeat}, test_repeat={test_repeat}")
    print("Raw epochs after filtering:")
    print(f"  EEG_all:      {EEG_all.shape}")
    print(f"  artifact_all: {art_all.shape}")
    print("Aligned protocol pool:")
    print(f"  eeg_aligned / art_aligned: {eeg_aligned.shape}, {art_aligned.shape}")
    print("Base train/test split:")
    print(f"  train base: {eeg_train_base.shape}, {art_train_base.shape}")
    print(f"  test base:  {eeg_test_base.shape}, {art_test_base.shape}")
    print("Mixture tensors:")
    print(f"  train clean/noisy: {y_train.shape}, {X_train.shape}")
    print(f"  val clean/noisy:   {y_val.shape}, {X_val.shape}")
    print(f"  test clean/noisy:  {y_test.shape}, {X_test.shape}")
    if FLATTEN_TEST:
        print("  Test is flattened. SNR blocks are contiguous by order.")
    print("=" * 70)

    train_set = TensorDataset(
        torch.from_numpy(y_train).float(),
        torch.from_numpy(X_train).float(),
    )
    val_set = TensorDataset(
        torch.from_numpy(y_val).float(),
        torch.from_numpy(X_val).float(),
    )
    test_set = TensorDataset(
        torch.from_numpy(y_test).float(),
        torch.from_numpy(X_test).float(),
    )

    return train_set, val_set, test_set


def get_EEGDenoiseNet_dataset(config):
    return get_EEGNDenoiseNet_dataset(config)


def select_test_snr_block(test_set: TensorDataset, snr_index: int, num_test_snr: int = NUM_TEST_SNR) -> TensorDataset:
    clean_all, noisy_all = test_set.tensors

    if clean_all.dim() == 4:
        clean_sel = clean_all[snr_index]
        noisy_sel = noisy_all[snr_index]

    elif clean_all.dim() == 3:
        total = clean_all.shape[0]
        if total % num_test_snr != 0:
            raise ValueError(f"Test length {total} is not divisible by num_test_snr={num_test_snr}")
        n_per_snr = total // num_test_snr
        start = int(snr_index) * n_per_snr
        end = (int(snr_index) + 1) * n_per_snr
        clean_sel = clean_all[start:end]
        noisy_sel = noisy_all[start:end]

    else:
        raise ValueError(f"Unexpected test tensor shape: {clean_all.shape}")

    return TensorDataset(clean_sel, noisy_sel)
