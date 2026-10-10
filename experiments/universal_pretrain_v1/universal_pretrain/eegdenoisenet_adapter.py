"""Raw-source-split-first adapter for EEGDenoiseNet.

This module imports validated low-level preprocessing helpers but never calls or
modifies the legacy public loader. All source arrays are split before any
replication, pairing, or artifact synthesis.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping

import numpy as np

from utils.data_utils.EEGDenoiseNetDataset_V5_0 import _as_2d, _filter_valid, _preprocess_noise_epoch
from .common import resolve_path, split_indices, validate_disjoint_indices


def _load_valid(path: str, name: str) -> np.ndarray:
    return _filter_valid(_as_2d(np.load(path, allow_pickle=True), name), name).astype(np.float32)


def _source_files(project_root: str, cfg: Mapping[str, Any]) -> Dict[str, str]:
    root = Path(resolve_path(project_root, cfg.get("path", "./data/EEGDenoiseNet")))
    standard_eeg = root / "EEG_all_epochs.npy"
    eog = root / "EOG_all_epochs.npy"
    standard_emg = root / "EMG_all_epochs.npy"
    eeg_512 = root / "EEG_all_epochs_512hz.npy"
    emg_512 = root / "EMG_all_epochs_512hz.npy"
    use_512 = eeg_512.exists() and emg_512.exists()
    return {
        "clean": str(standard_eeg),
        "eog": str(eog),
        "emg_clean": str(eeg_512 if use_512 else standard_eeg),
        "emg": str(emg_512 if use_512 else standard_emg),
    }


def _validate_shape(array: np.ndarray, seq_len: int, name: str) -> None:
    if array.ndim != 2 or array.shape[1] != seq_len:
        raise ValueError(f"{name} expected [N,{seq_len}], got {array.shape}")


def build_eegd_banks(project_root: str, cfg: Mapping[str, Any]) -> Dict[str, Dict[str, np.ndarray]]:
    files = _source_files(project_root, cfg)
    seq_len = int(cfg.get("seq_len", 512))
    ratios = cfg.get("split_ratio", [0.8, 0.1, 0.1])
    seed = int(cfg.get("seed", 42))

    arrays = {
        "clean": _load_valid(files["clean"], "EEGDenoiseNet clean"),
        "eog": _load_valid(files["eog"], "EEGDenoiseNet EOG"),
        "emg_clean": _load_valid(files["emg_clean"], "EEGDenoiseNet EMG clean"),
        "emg": _load_valid(files["emg"], "EEGDenoiseNet EMG"),
    }
    for name, array in arrays.items():
        _validate_shape(array, seq_len, name)

    parts = {
        "clean": split_indices(len(arrays["clean"]), ratios, seed),
        "eog": split_indices(len(arrays["eog"]), ratios, seed + 101),
        "emg_clean": split_indices(len(arrays["emg_clean"]), ratios, seed),
        "emg": split_indices(len(arrays["emg"]), ratios, seed + 202),
    }
    for name, split in parts.items():
        validate_disjoint_indices(split, len(arrays[name]))

    emg_cfg = dict(cfg.get("emg_processing", {}))
    emg_cfg.setdefault("sample_rate", int(cfg.get("sample_rate", 256)))
    processed_emg = np.stack(
        [_preprocess_noise_epoch(epoch, emg_cfg, "EMG") for epoch in arrays["emg"]], axis=0
    ).astype(np.float32)

    banks: Dict[str, Dict[str, np.ndarray]] = {}
    for split_name in ("train", "val", "test"):
        clean_bank = arrays["clean"][parts["clean"][split_name]]
        # The 512-Hz clean file is a separate source pool. Keep it only in its own
        # split and append it without cross-split reuse.
        if files["emg_clean"] != files["clean"]:
            clean_bank = np.concatenate(
                [clean_bank, arrays["emg_clean"][parts["emg_clean"][split_name]]], axis=0
            )
        banks[split_name] = {
            "clean": clean_bank[:, None, :].astype(np.float32),
            "eog": arrays["eog"][parts["eog"][split_name]][:, None, :].astype(np.float32),
            "emg": processed_emg[parts["emg"][split_name]][:, None, :].astype(np.float32),
        }
    return banks
