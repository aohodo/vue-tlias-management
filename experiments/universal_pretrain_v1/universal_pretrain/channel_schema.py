"""Canonical SSED channel order used only by the new experiment."""
from __future__ import annotations

from typing import Sequence, Tuple
import numpy as np

CANONICAL_SSED_CHANNELS: Tuple[str, ...] = (
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz",
)


def validate_channel_names(channel_names: Sequence[str]) -> None:
    names = tuple(str(x) for x in channel_names)
    if len(names) != 19 or len(set(names)) != 19:
        raise ValueError(f"Expected 19 unique channel names, got {names}")
    if set(names) != set(CANONICAL_SSED_CHANNELS):
        missing = sorted(set(CANONICAL_SSED_CHANNELS) - set(names))
        extra = sorted(set(names) - set(CANONICAL_SSED_CHANNELS))
        raise ValueError(f"Channel set mismatch; missing={missing}, extra={extra}")


def permutation_to_canonical(channel_names: Sequence[str]) -> Tuple[int, ...]:
    validate_channel_names(channel_names)
    lookup = {str(name): idx for idx, name in enumerate(channel_names)}
    return tuple(lookup[name] for name in CANONICAL_SSED_CHANNELS)


def reorder_to_canonical(array: np.ndarray, channel_names: Sequence[str], channel_axis: int = -2) -> np.ndarray:
    return np.take(np.asarray(array), permutation_to_canonical(channel_names), axis=channel_axis).copy()


def assert_eeg_shape(array: np.ndarray, channels: int, seq_len: int) -> None:
    shape = tuple(np.asarray(array).shape)
    if len(shape) != 3 or shape[1:] != (int(channels), int(seq_len)):
        raise ValueError(f"Expected [N,{channels},{seq_len}], got {shape}")
