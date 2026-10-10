"""
EEGDenoiseNet dataset loader with split-first synthesis.

Public interface:
    get_EEGNDenoiseNet_dataset(config) -> train_set, val_set, test_set

Return convention:
    TensorDataset(clean, noisy)

Expected config keys, unchanged from the old loader:
    file_path
    noise_type: "EOG" or "EMG"
    snr_range: [low, high], e.g. [-7, 2]
    combin_num
    train_per

Optional config keys, not required:
    seed: int, default 42
    val_ratio: float, default 0.2
    num_test_snr: int, default 11
    verbose: bool, default True

Main behavior:
    1. Load clean EEG and artifact epochs.
    2. Filter invalid / near-flat epochs.
    3. Split raw clean EEG and artifact epochs into train / val / test first.
    4. Synthesize train and val with random SNR.
    5. Synthesize test with a fixed SNR grid and flatten it to [num_test_snr * N, 1, L].

The flattened test order is contiguous by SNR:
    block 0 -> lowest SNR, usually -7 dB
    block 10 -> highest SNR, usually 2 dB when num_test_snr=11
"""

from __future__ import annotations

import os
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import TensorDataset


# =========================================================
# Basic numerical utilities
# =========================================================
def _join_path(root: str, filename: str) -> str:
    return os.path.join(root, filename)


def _to_2d_epochs(x: np.ndarray, name: str) -> np.ndarray:
    """Convert epoch array to [N, L]."""
    x = np.asarray(x, dtype=np.float32)

    if x.ndim == 3 and x.shape[1] == 1:
        x = x[:, 0, :]

    if x.ndim != 2:
        raise ValueError(f"{name} should have shape [N, L] or [N, 1, L], got {x.shape}")

    return x.astype(np.float32, copy=False)


def _filter_valid_epochs(x: np.ndarray, name: str, min_std: float = 1e-7, verbose: bool = True) -> np.ndarray:
    """
    Remove invalid, non-finite, or near-flat epochs.
    This avoids sklearn.preprocessing.scale warnings and prevents zero-energy mixtures.
    """
    x = np.asarray(x, dtype=np.float32)

    finite_mask = np.isfinite(x).all(axis=1)
    std = np.std(x.astype(np.float64), axis=1)
    std_mask = std > float(min_std)
    keep = finite_mask & std_mask

    dropped = int(np.sum(~keep))
    if verbose and dropped > 0:
        print(f"[WARN] {name}: dropped {dropped}/{len(x)} invalid or near-flat epochs")

    x = x[keep]
    if len(x) == 0:
        raise ValueError(f"All epochs in {name} were filtered out.")

    return x.astype(np.float32, copy=False)


def _safe_zscore(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Replacement for sklearn.preprocessing.scale on a single 1D epoch.
    Returns zeros only for degenerate inputs, which should already be filtered out.
    """
    x = np.asarray(x, dtype=np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    x64 = x.astype(np.float64)
    mean = float(np.mean(x64))
    std = float(np.std(x64))

    if (not np.isfinite(std)) or std < eps:
        return np.zeros_like(x, dtype=np.float32)

    y = (x64 - mean) / std
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    return y.astype(np.float32)


def _mean_square(x: np.ndarray, eps: float = 1e-12) -> float:
    """
    Match the old get_rms(..., multi_channels=0) behavior: mean square, not sqrt RMS.
    """
    return float(np.mean(np.square(x)) + eps)


def _scale_artifact_to_snr(clean: np.ndarray, artifact: np.ndarray, snr_db: float) -> np.ndarray:
    """
    Preserve the old scaling convention:
        SNR_amp = sqrt(10 ** (0.1 * snr_db)) = 10 ** (snr_db / 20)
        coef = mean_square(clean) / (mean_square(artifact) * SNR_amp)
    """
    snr_amp = float(np.sqrt(10.0 ** (0.1 * float(snr_db))))
    coef = _mean_square(clean) / (_mean_square(artifact) * snr_amp)
    return (artifact * coef).astype(np.float32)


def _mix_one(clean_epoch: np.ndarray, noise_epoch: np.ndarray, snr_db: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return clean_z, noisy = clean_z + scaled noise_z."""
    clean = _safe_zscore(clean_epoch)
    noise = _safe_zscore(noise_epoch)

    if _mean_square(clean) < 1e-8 or _mean_square(noise) < 1e-8:
        # Should be rare after filtering; keep shapes stable.
        noisy = clean.copy()
    else:
        noise = _scale_artifact_to_snr(clean, noise, snr_db)
        noisy = clean + noise

    clean = np.nan_to_num(clean, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    noisy = np.nan_to_num(noisy, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return clean, noisy


# =========================================================
# Split and pairing utilities
# =========================================================
def _split_raw_epochs(x: np.ndarray, train_per: float, val_ratio: float, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split raw epochs into train / val / test.

    If train_per=0.9 and val_ratio=0.2:
        trainval = 90%
        test = 10%
        train = 72%
        val = 18%

    This matches the old effective train/val/test proportions, but performs the split
    before mixture synthesis.
    """
    n = int(x.shape[0])
    if n < 3:
        raise ValueError(f"Need at least 3 epochs to split, got {n}")

    idx = rng.permutation(n)
    x = x[idx]

    n_trainval = int(round(float(train_per) * n))
    n_trainval = min(max(n_trainval, 2), n - 1)

    trainval = x[:n_trainval]
    test = x[n_trainval:]

    n_val = int(round(float(val_ratio) * n_trainval))
    n_val = min(max(n_val, 1), n_trainval - 1)

    train = trainval[:-n_val]
    val = trainval[-n_val:]

    return train.astype(np.float32), val.astype(np.float32), test.astype(np.float32)


def _sample_clean_indices(n_clean: int, target_len: int, rng: np.random.Generator) -> np.ndarray:
    """
    Sample clean indices within the current split only.
    Uses shuffled cycles when clean count is smaller than target_len.
    """
    out = []
    while len(out) < target_len:
        out.extend(rng.permutation(n_clean).tolist())
    return np.asarray(out[:target_len], dtype=np.int64)


def _make_pairs(clean_pool: np.ndarray, noise_pool: np.ndarray, repeat: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create clean-noise epoch pairs inside one split.

    Noise epochs are used as the base, because EEGDenoiseNet has unequal EEG/EOG/EMG counts.
    Clean epochs are reused only inside the same split when needed.
    """
    repeat = max(1, int(repeat))
    n_noise = int(noise_pool.shape[0])
    n_clean = int(clean_pool.shape[0])

    clean_list = []
    noise_list = []

    for _ in range(repeat):
        noise_idx = rng.permutation(n_noise)
        clean_idx = _sample_clean_indices(n_clean, n_noise, rng)

        clean_list.append(clean_pool[clean_idx])
        noise_list.append(noise_pool[noise_idx])

    clean_pair = np.concatenate(clean_list, axis=0).astype(np.float32)
    noise_pair = np.concatenate(noise_list, axis=0).astype(np.float32)
    return clean_pair, noise_pair


# =========================================================
# Synthesis utilities
# =========================================================
def _build_random_snr_split(clean_pair: np.ndarray, noise_pair: np.ndarray, snr_range) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build train or val split using random SNR.

    Returns:
        X_noisy: [N, 1, L]
        y_clean: [N, 1, L]
    """
    n, length = clean_pair.shape
    X_noisy = np.zeros((n, 1, length), dtype=np.float32)
    y_clean = np.zeros((n, 1, length), dtype=np.float32)

    snr_db_all = np.random.uniform(float(snr_range[0]), float(snr_range[1]), size=n)

    for i in range(n):
        clean, noisy = _mix_one(clean_pair[i], noise_pair[i], snr_db_all[i])
        y_clean[i, 0] = clean
        X_noisy[i, 0] = noisy

    return X_noisy, y_clean


def _build_fixed_snr_test_split(clean_pair: np.ndarray, noise_pair: np.ndarray, snr_range, num_test_snr: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build fixed-SNR test set.

    The returned test tensors are flattened for standard Conv1d testing:
        X_test: [num_test_snr * N, 1, L]
        y_test: [num_test_snr * N, 1, L]

    The sample order is contiguous by SNR block.
    """
    n, length = clean_pair.shape
    snr_grid = np.linspace(float(snr_range[0]), float(snr_range[1]), int(num_test_snr)).astype(np.float32)

    X_blocks = []
    y_blocks = []

    for snr_db in snr_grid:
        X_noisy = np.zeros((n, 1, length), dtype=np.float32)
        y_clean = np.zeros((n, 1, length), dtype=np.float32)

        for i in range(n):
            clean, noisy = _mix_one(clean_pair[i], noise_pair[i], float(snr_db))
            y_clean[i, 0] = clean
            X_noisy[i, 0] = noisy

        X_blocks.append(X_noisy)
        y_blocks.append(y_clean)

    X_test = np.concatenate(X_blocks, axis=0).astype(np.float32)
    y_test = np.concatenate(y_blocks, axis=0).astype(np.float32)

    return X_test, y_test, snr_grid


# =========================================================
# Public loader
# =========================================================
def _load_eegdenoisenet_arrays(file_path: str, noise_type: str, verbose: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    noise_type = str(noise_type).upper()

    eeg_path = _join_path(file_path, "EEG_all_epochs.npy")
    if noise_type == "EOG":
        noise_path = _join_path(file_path, "EOG_all_epochs.npy")
    elif noise_type == "EMG":
        noise_path = _join_path(file_path, "EMG_all_epochs.npy")
    else:
        raise ValueError(f"noise_type must be 'EOG' or 'EMG', got {noise_type}")

    if not os.path.exists(eeg_path):
        raise FileNotFoundError(eeg_path)
    if not os.path.exists(noise_path):
        raise FileNotFoundError(noise_path)

    eeg_all = _to_2d_epochs(np.load(eeg_path), "EEG_all")
    noise_all = _to_2d_epochs(np.load(noise_path), f"{noise_type}_all")

    eeg_all = _filter_valid_epochs(eeg_all, "EEG_all", verbose=verbose)
    noise_all = _filter_valid_epochs(noise_all, f"{noise_type}_all", verbose=verbose)

    if eeg_all.shape[1] != noise_all.shape[1]:
        raise ValueError(f"Epoch length mismatch: EEG {eeg_all.shape}, noise {noise_all.shape}")

    return eeg_all, noise_all


def get_EEGNDenoiseNet_dataset(config: Dict):
    """
    Build train / val / test TensorDataset for EEGDenoiseNet.

    External behavior:
        train_set, val_set, test_set = get_EEGNDenoiseNet_dataset(config)

    Returned dataset order:
        TensorDataset(clean, noisy)
    """
    file_path = config["file_path"]
    noise_type = config["noise_type"]
    snr_range = config["snr_range"]
    combin_num = int(config["combin_num"])
    train_per = float(config["train_per"])

    # Optional keys. They do not need to be added to existing configs.
    seed = int(config.get("seed", 42))
    val_ratio = float(config.get("val_ratio", 0.2))
    num_test_snr = int(config.get("num_test_snr", 11))
    verbose = bool(config.get("verbose", True))

    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    eeg_all, noise_all = _load_eegdenoisenet_arrays(file_path, noise_type, verbose=verbose)

    eeg_train, eeg_val, eeg_test = _split_raw_epochs(eeg_all, train_per, val_ratio, rng)
    noise_train, noise_val, noise_test = _split_raw_epochs(noise_all, train_per, val_ratio, rng)

    # Keep the old expansion strength for all splits to avoid changing external dataset scale too much.
    eeg_train_pair, noise_train_pair = _make_pairs(eeg_train, noise_train, combin_num, np.random.default_rng(seed + 11))
    eeg_val_pair, noise_val_pair = _make_pairs(eeg_val, noise_val, combin_num, np.random.default_rng(seed + 22))
    eeg_test_pair, noise_test_pair = _make_pairs(eeg_test, noise_test, combin_num, np.random.default_rng(seed + 33))

    X_train, y_train = _build_random_snr_split(eeg_train_pair, noise_train_pair, snr_range)
    X_val, y_val = _build_random_snr_split(eeg_val_pair, noise_val_pair, snr_range)
    X_test, y_test, snr_grid = _build_fixed_snr_test_split(eeg_test_pair, noise_test_pair, snr_range, num_test_snr)

    if verbose:
        print("=" * 70)
        print("EEGDenoiseNetDataset.py")
        print(f"noise_type: {str(noise_type).upper()}")
        print(f"snr_range: {snr_range}")
        print(f"test_snr_grid: {snr_grid}")
        print("Raw epochs:")
        print(f"  EEG_all:   {eeg_all.shape}")
        print(f"  noise_all: {noise_all.shape}")
        print("Raw split:")
        print(f"  eeg_train / eeg_val / eeg_test:       {eeg_train.shape}, {eeg_val.shape}, {eeg_test.shape}")
        print(f"  noise_train / noise_val / noise_test: {noise_train.shape}, {noise_val.shape}, {noise_test.shape}")
        print("Paired split:")
        print(f"  train pairs: {eeg_train_pair.shape}")
        print(f"  val pairs:   {eeg_val_pair.shape}")
        print(f"  test pairs:  {eeg_test_pair.shape}")
        print("Final tensors:")
        print(f"  train clean/noisy: {y_train.shape}, {X_train.shape}")
        print(f"  val clean/noisy:   {y_val.shape}, {X_val.shape}")
        print(f"  test clean/noisy:  {y_test.shape}, {X_test.shape}")
        print("  Test is flattened. SNR blocks are contiguous by order.")
        print("=" * 70)

    train_set = TensorDataset(torch.from_numpy(y_train).float(), torch.from_numpy(X_train).float())
    val_set = TensorDataset(torch.from_numpy(y_val).float(), torch.from_numpy(X_val).float())
    test_set = TensorDataset(torch.from_numpy(y_test).float(), torch.from_numpy(X_test).float())

    return train_set, val_set, test_set


# Common alias in case the import name is corrected elsewhere.
def get_EEGDenoiseNet_dataset(config: Dict):
    return get_EEGNDenoiseNet_dataset(config)


# =========================================================
# Optional helper, does not affect the public interface
# =========================================================
def select_test_snr_block(test_set: TensorDataset, snr_index: int, num_test_snr: int = 11) -> TensorDataset:
    """
    Select one SNR block from the flattened test_set.

    Example:
        snr_index=0  -> lowest SNR, usually -7 dB
        snr_index=10 -> highest SNR, usually 2 dB
    """
    clean_all, noisy_all = test_set.tensors

    if clean_all.dim() != 3:
        raise ValueError(f"Expected flattened test tensors [N, 1, L], got {clean_all.shape}")

    total = clean_all.shape[0]
    if total % int(num_test_snr) != 0:
        raise ValueError(f"Test length {total} cannot be divided by num_test_snr={num_test_snr}")

    n_per_snr = total // int(num_test_snr)
    start = int(snr_index) * n_per_snr
    end = (int(snr_index) + 1) * n_per_snr

    return TensorDataset(clean_all[start:end], noisy_all[start:end])
