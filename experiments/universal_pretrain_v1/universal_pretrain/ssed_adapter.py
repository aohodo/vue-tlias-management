"""Shared-record-split SSED EOG/EMG adapter for the isolated experiment."""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np
import scipy.io

from utils.data_utils import SSEDMutiChDataset as legacy_eog
from utils.data_utils import SSED_EMGDataset as legacy_emg
from .channel_schema import CANONICAL_SSED_CHANNELS, assert_eeg_shape
from .common import load_yaml, resolve_path
from .split_manifest import get_ssed_manifest


def _mat_dict(path: str) -> Dict[str, np.ndarray]:
    value = scipy.io.loadmat(path)
    for key in ("__header__", "__version__", "__globals__"):
        value.pop(key, None)
    return value


def _offsets(value: Sequence[int] | None, default: Tuple[int, ...]) -> Tuple[int, ...]:
    return default if value is None else tuple(int(x) for x in value)


def _segment_without_standardization(
    clean: np.ndarray, noisy: np.ndarray, length: int, stride: int, offsets: Sequence[int]
) -> Tuple[np.ndarray, np.ndarray]:
    if clean.shape != noisy.shape:
        raise ValueError(f"SSED record mismatch: {clean.shape} vs {noisy.shape}")
    channels, total = clean.shape
    if total < length:
        pad = length - total
        clean = np.pad(clean, ((0, 0), (0, pad)))
        noisy = np.pad(noisy, ((0, 0), (0, pad)))
        return clean[None].astype(np.float32), noisy[None].astype(np.float32)
    clean_windows, noisy_windows, seen = [], [], set()
    for offset in offsets:
        for start in range(int(offset), total - length + 1, int(stride)):
            if start in seen:
                continue
            seen.add(start)
            clean_windows.append(clean[:, start:start + length])
            noisy_windows.append(noisy[:, start:start + length])
    if not clean_windows:
        empty = np.empty((0, channels, length), dtype=np.float32)
        return empty, empty.copy()
    return np.stack(clean_windows).astype(np.float32), np.stack(noisy_windows).astype(np.float32)


def _build_eog_split(
    clean_records: Mapping[str, np.ndarray], noisy_records: Mapping[str, np.ndarray],
    record_ids: Sequence[int], cfg: Mapping[str, Any], split: str,
) -> Tuple[np.ndarray, np.ndarray]:
    clean_output, artifact_output = [], []
    stride = int(cfg["stride_train"] if split == "train" else cfg["stride_eval"])
    offsets = _offsets(
        cfg.get("train_offsets") if split == "train" else cfg.get("eval_offsets"),
        (0, 64, 128, 192) if split == "train" else (0,),
    )
    for record_id in record_ids:
        clean_key = f"sim{record_id}_resampled"
        noisy_key = f"sim{record_id}_con"
        if clean_key not in clean_records or noisy_key not in noisy_records:
            raise KeyError(f"Missing SSED keys: {clean_key}/{noisy_key}")
        clean, noisy = legacy_eog.preprocess_record(
            clean_records[clean_key], noisy_records[noisy_key],
            original_fs=int(cfg.get("original_fs", 200)),
            target_fs=int(cfg.get("sample_rate", 256)), do_resample=True,
        )
        clean_windows, noisy_windows = _segment_without_standardization(
            clean, noisy, int(cfg.get("seq_len", 512)), stride, offsets
        )
        clean_output.append(clean_windows)
        artifact_output.append(noisy_windows - clean_windows)
    clean_array = np.concatenate(clean_output).astype(np.float32)
    artifact_array = np.concatenate(artifact_output).astype(np.float32)
    assert_eeg_shape(clean_array, 19, int(cfg.get("seq_len", 512)))
    assert_eeg_shape(artifact_array, 19, int(cfg.get("seq_len", 512)))
    return clean_array, artifact_array


def _prepare_emg_cfg(project_root: str, source_cfg: Mapping[str, Any]) -> Dict[str, Any]:
    config_path = resolve_path(project_root, source_cfg["config_path"])
    cfg = deepcopy(legacy_emg._prepare_cfg(config_path))
    cfg["PURE_DATA_MAT"] = resolve_path(project_root, cfg["PURE_DATA_MAT"])
    cfg["MIMETIC_SOURCE"] = resolve_path(project_root, cfg["MIMETIC_SOURCE"])
    # Override only the private in-memory config copy. The legacy YAML is untouched.
    cfg["CHANNEL_NAMES"] = list(CANONICAL_SSED_CHANNELS)
    cfg.update(deepcopy(dict(source_cfg.get("overrides", {}))))
    return cfg


def _build_emg_banks(project_root: str, source_cfg: Mapping[str, Any], manifest_name: str):
    cfg = _prepare_emg_cfg(project_root, source_cfg)
    manifest = get_ssed_manifest(manifest_name)
    clean_records = _mat_dict(cfg["PURE_DATA_MAT"])
    emg_pool = legacy_emg.build_mimetic_pool_in_memory(cfg)
    output = {}
    for split in ("train", "val", "test"):
        ids_zero_based = np.asarray(manifest.ids(split, zero_based=True), dtype=np.int64)
        stride = cfg["STRIDE_TRAIN"] if split == "train" else cfg["STRIDE_EVAL"]
        offsets = cfg["TRAIN_OFFSETS"] if split == "train" else cfg["EVAL_OFFSETS"]
        clean_windows, record_ids = legacy_emg.build_clean_split(
            clean_records, ids_zero_based, cfg, stride, offsets
        )
        emg_split = legacy_emg.get_emg_split(emg_pool, cfg, split)
        synthesized = legacy_emg.synthesize_split(clean_windows, record_ids, emg_split, cfg, split)
        if synthesized is None:
            raise RuntimeError(f"No SSED+Mimetic samples for split={split}")
        clean = synthesized["clean"].astype(np.float32)
        artifact = (synthesized["noisy"] - synthesized["clean"]).astype(np.float32)
        assert_eeg_shape(clean, 19, int(cfg["WINDOW_LEN"]))
        assert_eeg_shape(artifact, 19, int(cfg["WINDOW_LEN"]))
        output[split] = {"clean": clean, "artifact": artifact}
    return output


def build_ssed_banks(project_root: str, cfg: Mapping[str, Any]) -> Dict[str, Dict[str, np.ndarray]]:
    manifest_name = str(cfg.get("split_manifest", "SSED_EOG_SEED_3407_8_1_1"))
    manifest = get_ssed_manifest(manifest_name)

    eog_cfg = load_yaml(resolve_path(project_root, cfg["eog_config_path"]))
    clean_records = _mat_dict(resolve_path(project_root, eog_cfg["EEG_path"]))
    noisy_records = _mat_dict(resolve_path(project_root, eog_cfg["noise_path"]))
    eog_banks = {}
    for split in ("train", "val", "test"):
        clean, artifact = _build_eog_split(clean_records, noisy_records, manifest.ids(split), eog_cfg, split)
        eog_banks[split] = {"clean": clean, "artifact": artifact}

    emg_banks = _build_emg_banks(project_root, cfg["emg"], manifest_name)
    banks: Dict[str, Dict[str, np.ndarray]] = {}
    for split in ("train", "val", "test"):
        banks[split] = {
            "clean": np.concatenate([eog_banks[split]["clean"], emg_banks[split]["clean"]]).astype(np.float32),
            "eog": eog_banks[split]["artifact"].astype(np.float32),
            "emg": emg_banks[split]["artifact"].astype(np.float32),
        }
    return banks
