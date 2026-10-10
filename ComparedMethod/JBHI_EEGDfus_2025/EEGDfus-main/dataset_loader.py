"""Dataset registry for the adapted EEGDfus experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import yaml
import torch
from torch.utils.data import Dataset


ROOT = Path(__file__).resolve().parent


def load_yaml(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        return {}
    if not isinstance(cfg, dict):
        raise TypeError(f"YAML config must be a mapping: {path}")
    return cfg


def load_dataset(dataset: str, dataset_config: str | Path) -> Tuple[Dataset, Dataset, Dataset, Dict[str, Any]]:
    dataset = dataset.lower().strip()
    cfg = load_yaml(dataset_config)

    if dataset in {"eegdnet", "eegdenoisenet", "eegdenoisenet_v5"}:
        from Data_Preparation.EEGDenoiseNetDataset_V5_0 import get_EEGDenoiseNet_dataset
        train_set, val_set, test_set = get_EEGDenoiseNet_dataset(cfg)
    elif dataset in {"ssed", "ssed_eog", "ssed_multi", "ssed_multichannel"}:
        from Data_Preparation.SSEDMutiChDataset import get_SSED_MultiChannel_dataset
        train_set, val_set, test_set = get_SSED_MultiChannel_dataset(cfg)
    elif dataset in {"ssed_emg", "ssed_multichannel_emg", "ssed_mimetic_emg"}:
        from Data_Preparation.SSED_EMGDataset import get_SSED_EMG_dataset
        train_set, val_set, test_set = get_SSED_EMG_dataset(cfg)
    else:
        raise ValueError(
            f"Unknown dataset '{dataset}'. Use one of: eegdnet, ssed_eog, ssed_emg."
        )

    return train_set, val_set, test_set, cfg


def infer_signal_shape(dataset: Dataset) -> tuple[int, int]:
    """Return (channels, seq_len) from the first clean/noisy pair."""
    sample = dataset[0]
    if not isinstance(sample, (tuple, list)) or len(sample) < 2:
        raise ValueError("Dataset samples must be (clean, noisy).")
    clean = sample[0]
    if not torch.is_tensor(clean):
        clean = torch.as_tensor(clean)
    if clean.dim() == 1:
        return 1, int(clean.shape[0])
    if clean.dim() == 2:
        return int(clean.shape[0]), int(clean.shape[1])
    raise ValueError(f"Expected clean sample with shape [T] or [C, T], got {tuple(clean.shape)}")
