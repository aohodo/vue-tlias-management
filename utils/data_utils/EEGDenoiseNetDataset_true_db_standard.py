"""
EEGDenoiseNetDataset.py

True-dB EEGDenoiseNet standard-style loader for this ColdDiffusion project.

External API unchanged:
    get_EEGNDenoiseNet_dataset(config) -> train_set, val_set, test_set

Return convention unchanged:
    TensorDataset(clean, noisy)

Design:
    - no EMG filtering
    - no local cap
    - no curriculum
    - no SSED-style synthesis
    - no sklearn.preprocessing.scale
    - standard RMS-SNR additive synthesis
    - IMPORTANT: dB is implemented as true amplitude/RMS dB:
          amp_ratio = 10 ** (snr_db / 20)
          coeff = RMS(eeg) / (RMS(noise) * amp_ratio)
      Therefore snr_db=-7 gives effective SNR=-7 dB, not -14 dB.

Normalization:
    After mixing, both noisy and clean are divided by std(noisy):
          feature = noisy / std(noisy)
          target  = eeg   / std(noisy)
    This matches common EEGDenoiseNet-style preprocessing while fixing the dB formula.

Default SNR:
    By default, this file respects config["snr_range"].
    If config does not contain snr_range:
        EMG: [-7, 4] dB
        EOG: [-7, 2] dB

Test set:
    Fixed 11 SNR levels are generated and flattened to [11*N, 1, L].
    SNR blocks remain contiguous:
        block 0 = lowest SNR
        block 10 = highest SNR
"""

from __future__ import annotations

import os
import random
import math
from typing import Tuple, Dict

import numpy as np
import torch
from torch.utils.data import TensorDataset


DEFAULT_SEED = 42
EPS = 1e-8
NUM_TEST_SNR = 11

# If True, use config["snr_range"] when available.
# If False, force common defaults: EMG [-7,4], EOG [-7,2].
USE_CONFIG_SNR_RANGE = True


def _as_2d(x: np.ndarray, name: str) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    x = np.squeeze(x)
    if x.ndim != 2:
        raise ValueError(f"{name} must be 2D after squeeze, got {x.shape}")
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
    Common EEGDenoiseNet random recombination.
    """
    signal = np.asarray(signal, dtype=np.float32)
    random_result = []
    for _ in range(int(combin_num)):
        random_num = np.random.permutation(signal.shape[0])
        shuffled_dataset = signal[random_num, :]
        shuffled_dataset = shuffled_dataset.reshape(signal.shape[0], signal.shape[1])
        random_result.append(shuffled_dataset)
    random_result = np.array(random_result).reshape(-1, signal.shape[-1])
    return random_result.astype(np.float32)


def _rms(records: np.ndarray) -> float:
    records = np.asarray(records, dtype=np.float64)
    return math.sqrt(float(np.mean(records ** 2)) + 1e-12)


def _safe_cc(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if np.std(a) < EPS or np.std(b) < EPS:
        return 0.0
    aa = a - np.mean(a)
    bb = b - np.mean(b)
    cc = float(np.sum(aa * bb) / (np.sqrt(np.sum(aa ** 2)) * np.sqrt(np.sum(bb ** 2)) + 1e-12))
    if not np.isfinite(cc):
        return 0.0
    return cc


def _calculate_coeff_true_db(eeg: np.ndarray, noise: np.ndarray, snr_db: float) -> float:
    """
    True RMS/amplitude dB implementation.

    Desired:
        SNR_dB = 20 * log10(RMS(eeg) / RMS(coeff * noise))

    Therefore:
        RMS(coeff * noise) = RMS(eeg) / 10^(SNR_dB/20)
        coeff = RMS(eeg) / (RMS(noise) * 10^(SNR_dB/20))

    Example:
        snr_db = -7
        artifact_RMS / clean_RMS = 10^(7/20) = 2.2387
        effective SNR = -7 dB
    """
    amp_ratio = 10.0 ** (float(snr_db) / 20.0)
    return _rms(eeg) / (_rms(noise) * amp_ratio + 1e-12)


def _mix_and_normalize(eeg: np.ndarray, noise: np.ndarray, snr_db: float):
    """
    Returns:
        target:  clean EEG normalized by std(noisy), shape [L]
        feature: noisy EEG normalized by std(noisy), shape [L]
        stats: diagnostic dictionary
    """
    coeff = _calculate_coeff_true_db(eeg, noise, snr_db)
    artifact_raw = coeff * noise
    noisy_raw = eeg + artifact_raw

    std_value = float(np.std(noisy_raw))
    if (not np.isfinite(std_value)) or std_value < EPS:
        std_value = 1.0

    target = eeg / std_value
    artifact = artifact_raw / std_value
    feature = noisy_raw / std_value

    target = np.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    artifact = np.nan_to_num(artifact, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    feature = np.nan_to_num(feature, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    eff_snr = 20.0 * np.log10((_rms(target) + 1e-12) / (_rms(artifact) + 1e-12))
    rms_ratio = (_rms(artifact) / (_rms(target) + 1e-12))
    peak_ratio = float(np.max(np.abs(artifact)) / (np.max(np.abs(target)) + 1e-12))
    noisy_cc = _safe_cc(target, feature)

    stats = {
        "target_snr": float(snr_db),
        "effective_snr": float(eff_snr),
        "rms_ratio": float(rms_ratio),
        "peak_ratio": float(peak_ratio),
        "noisy_cc": float(noisy_cc),
    }

    return target, feature, stats


def _build_random_snr_set(eeg: np.ndarray, noise: np.ndarray, snr_range: Tuple[float, float], seed: int):
    rng = np.random.default_rng(seed)
    n, length = eeg.shape

    clean = np.zeros((n, 1, length), dtype=np.float32)
    noisy = np.zeros((n, 1, length), dtype=np.float32)

    snr_db_all = rng.uniform(float(snr_range[0]), float(snr_range[1]), size=n).astype(np.float32)

    stats = {
        "target_snr": np.zeros((n,), dtype=np.float32),
        "effective_snr": np.zeros((n,), dtype=np.float32),
        "rms_ratio": np.zeros((n,), dtype=np.float32),
        "peak_ratio": np.zeros((n,), dtype=np.float32),
        "noisy_cc": np.zeros((n,), dtype=np.float32),
    }

    for i in range(n):
        target, feature, st = _mix_and_normalize(eeg[i], noise[i], float(snr_db_all[i]))
        clean[i, 0] = target
        noisy[i, 0] = feature
        for k in stats:
            stats[k][i] = st[k]

    return clean, noisy, stats


def _build_fixed_snr_test(eeg: np.ndarray, noise: np.ndarray, snr_range: Tuple[float, float]):
    n, length = eeg.shape
    snr_grid = np.linspace(float(snr_range[0]), float(snr_range[1]), NUM_TEST_SNR).astype(np.float32)

    clean_all = np.zeros((NUM_TEST_SNR, n, 1, length), dtype=np.float32)
    noisy_all = np.zeros((NUM_TEST_SNR, n, 1, length), dtype=np.float32)

    stats_by_snr = []

    for s, snr_db in enumerate(snr_grid):
        stats = {
            "target_snr": np.zeros((n,), dtype=np.float32),
            "effective_snr": np.zeros((n,), dtype=np.float32),
            "rms_ratio": np.zeros((n,), dtype=np.float32),
            "peak_ratio": np.zeros((n,), dtype=np.float32),
            "noisy_cc": np.zeros((n,), dtype=np.float32),
        }

        for i in range(n):
            target, feature, st = _mix_and_normalize(eeg[i], noise[i], float(snr_db))
            clean_all[s, i, 0] = target
            noisy_all[s, i, 0] = feature
            for k in stats:
                stats[k][i] = st[k]

        stats_by_snr.append(stats)

    clean_all = clean_all.reshape(-1, 1, length)
    noisy_all = noisy_all.reshape(-1, 1, length)

    return clean_all.astype(np.float32), noisy_all.astype(np.float32), snr_grid, stats_by_snr


def _split_8_1_1(eeg: np.ndarray, noise: np.ndarray):
    n = eeg.shape[0]
    n_train = round(n * 0.8)
    n_val = round(n * 0.1)
    if n_train + n_val >= n:
        n_val = max(1, n - n_train - 1)

    train_eeg = eeg[:n_train]
    train_noise = noise[:n_train]

    val_eeg = eeg[n_train:n_train + n_val]
    val_noise = noise[n_train:n_train + n_val]

    test_eeg = eeg[n_train + n_val:]
    test_noise = noise[n_train + n_val:]

    return train_eeg, train_noise, val_eeg, val_noise, test_eeg, test_noise


def _load_eegdenoisenet_arrays(file_path: str, noise_type: str, seed: int):
    noise_type = str(noise_type).upper()

    if noise_type == "EOG":
        eeg_path = os.path.join(file_path, "EEG_all_epochs.npy")
        noise_path = os.path.join(file_path, "EOG_all_epochs.npy")
    elif noise_type == "EMG":
        eeg_512 = os.path.join(file_path, "EEG_all_epochs_512hz.npy")
        emg_512 = os.path.join(file_path, "EMG_all_epochs_512hz.npy")
        if os.path.exists(eeg_512) and os.path.exists(emg_512):
            eeg_path = eeg_512
            noise_path = emg_512
        else:
            eeg_path = os.path.join(file_path, "EEG_all_epochs.npy")
            noise_path = os.path.join(file_path, "EMG_all_epochs.npy")
    else:
        raise ValueError(f"noise_type must be EOG or EMG, got {noise_type}")

    EEG_all = _as_2d(np.load(eeg_path, allow_pickle=True), "EEG_all")
    noise_all = _as_2d(np.load(noise_path, allow_pickle=True), f"{noise_type}_all")

    EEG_all = _filter_valid(EEG_all, "EEG_all")
    noise_all = _filter_valid(noise_all, f"{noise_type}_all")

    # Randomize once before alignment.
    np.random.seed(seed)
    EEG_all = _random_signal(EEG_all, 1)
    noise_all = _random_signal(noise_all, 1)

    if noise_type == "EMG":
        reuse_num = noise_all.shape[0] - EEG_all.shape[0]
        if reuse_num > 0:
            random.seed(seed)
            reuse_index = random.choices(list(range(EEG_all.shape[0])), k=reuse_num)
            EEG_all = np.concatenate((EEG_all, EEG_all[reuse_index, :]), axis=0)
        else:
            EEG_all = EEG_all[:noise_all.shape[0]]
    else:
        EEG_all = EEG_all[:noise_all.shape[0]]

    assert EEG_all.shape[0] == noise_all.shape[0], (EEG_all.shape, noise_all.shape)

    return EEG_all.astype(np.float32), noise_all.astype(np.float32), eeg_path, noise_path


def _resolve_snr_range(config: Dict, noise_type: str):
    if USE_CONFIG_SNR_RANGE and "snr_range" in config:
        return tuple(float(x) for x in config["snr_range"])
    return (-7.0, 4.0) if noise_type == "EMG" else (-7.0, 2.0)


def _print_stats(prefix: str, stats: Dict[str, np.ndarray]):
    def pct(x):
        return np.percentile(np.asarray(x, dtype=np.float64), [0, 25, 50, 75, 100])

    print(
        f"{prefix}: "
        f"target_snr={pct(stats['target_snr'])}, "
        f"effective_snr={pct(stats['effective_snr'])}, "
        f"rms_ratio={pct(stats['rms_ratio'])}, "
        f"peak_ratio={pct(stats['peak_ratio'])}, "
        f"noisy_cc={pct(stats['noisy_cc'])}"
    )


def _print_test_stats(snr_grid: np.ndarray, stats_by_snr):
    print("Test SNR grid diagnostics:")
    for i, snr_db in enumerate(snr_grid):
        st = stats_by_snr[i]
        eff_med = float(np.median(st["effective_snr"]))
        cc_med = float(np.median(st["noisy_cc"]))
        peak95 = float(np.percentile(st["peak_ratio"], 95))
        rms_med = float(np.median(st["rms_ratio"]))
        print(
            f"  block {i:02d} | target={float(snr_db):6.2f} dB | "
            f"eff_median={eff_med:7.3f} dB | "
            f"rms_ratio_median={rms_med:6.3f} | "
            f"noisy_cc_median={cc_med:6.3f} | "
            f"peak_ratio_95={peak95:6.3f}"
        )


def get_EEGNDenoiseNet_dataset(config):
    file_path = config["file_path"]
    noise_type = str(config["noise_type"]).upper()
    combin_num = int(config["combin_num"])
    seed = int(config.get("seed", DEFAULT_SEED))

    np.random.seed(seed)
    random.seed(seed)

    EEG_all, noise_all, eeg_path, noise_path = _load_eegdenoisenet_arrays(file_path, noise_type, seed)
    snr_range = _resolve_snr_range(config, noise_type)

    train_eeg, train_noise, val_eeg, val_noise, test_eeg, test_noise = _split_8_1_1(EEG_all, noise_all)

    train_eeg = _random_signal(train_eeg, combin_num)
    train_noise = _random_signal(train_noise, combin_num)

    val_eeg = _random_signal(val_eeg, combin_num)
    val_noise = _random_signal(val_noise, combin_num)

    test_eeg = _random_signal(test_eeg, combin_num)
    test_noise = _random_signal(test_noise, combin_num)

    y_train, X_train, stats_train = _build_random_snr_set(train_eeg, train_noise, snr_range, seed + 101)
    y_val, X_val, stats_val = _build_random_snr_set(val_eeg, val_noise, snr_range, seed + 202)
    y_test, X_test, snr_grid, stats_test = _build_fixed_snr_test(test_eeg, test_noise, snr_range)

    print("=" * 80)
    print("EEGDenoiseNetDataset.py | true-dB standard loader")
    print("No EMG filtering, no local cap, no curriculum, no sklearn.")
    print("SNR formula: coeff = RMS(eeg) / (RMS(noise) * 10^(snr_db/20))")
    print("Therefore target -7 dB gives effective -7 dB.")
    print("Post-mix normalization: clean and noisy are both divided by std(noisy).")
    print(f"noise_type: {noise_type}")
    print(f"loaded EEG:   {eeg_path}")
    print(f"loaded noise: {noise_path}")
    print(f"aligned EEG/noise: {EEG_all.shape}, {noise_all.shape}")
    print(f"snr_range used: {snr_range} dB")
    print(f"combin_num: {combin_num}")
    print("Split ratio: 8:1:1")
    print(f"train clean/noisy: {y_train.shape}, {X_train.shape}")
    print(f"val clean/noisy:   {y_val.shape}, {X_val.shape}")
    print(f"test clean/noisy:  {y_test.shape}, {X_test.shape}; flattened 11 SNR blocks")
    _print_stats("Train diagnostics", stats_train)
    _print_stats("Val diagnostics", stats_val)
    _print_test_stats(snr_grid, stats_test)
    print("=" * 80)

    train_set = TensorDataset(torch.from_numpy(y_train).float(), torch.from_numpy(X_train).float())
    val_set = TensorDataset(torch.from_numpy(y_val).float(), torch.from_numpy(X_val).float())
    test_set = TensorDataset(torch.from_numpy(y_test).float(), torch.from_numpy(X_test).float())

    return train_set, val_set, test_set


def get_EEGDenoiseNet_dataset(config):
    return get_EEGNDenoiseNet_dataset(config)


def select_test_snr_block(test_set: TensorDataset, snr_index: int, num_test_snr: int = NUM_TEST_SNR) -> TensorDataset:
    clean_all, noisy_all = test_set.tensors

    if clean_all.dim() == 4:
        return TensorDataset(clean_all[snr_index], noisy_all[snr_index])

    if clean_all.dim() == 3:
        total = clean_all.shape[0]
        if total % num_test_snr != 0:
            raise ValueError(f"Test length {total} is not divisible by {num_test_snr}")
        n_per = total // num_test_snr
        start = int(snr_index) * n_per
        end = (int(snr_index) + 1) * n_per
        return TensorDataset(clean_all[start:end], noisy_all[start:end])

    raise ValueError(f"Unexpected test tensor shape: {clean_all.shape}")
