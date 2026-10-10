"""Utilities isolated from all legacy experiment modules."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np
import yaml

EPS = 1e-8


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        value = yaml.safe_load(f)
    if not isinstance(value, dict):
        raise TypeError(f"YAML root must be a mapping: {path}")
    return value


def resolve_path(project_root: str | Path, value: str | Path) -> str:
    path = Path(value)
    return str(path if path.is_absolute() else (Path(project_root) / path).resolve())


def split_indices(n: int, ratios: Sequence[float], seed: int) -> Dict[str, np.ndarray]:
    if n < 3:
        raise ValueError(f"At least 3 source epochs required, got {n}")
    ratio = np.asarray(ratios, dtype=np.float64)
    if ratio.shape != (3,) or np.any(ratio < 0) or ratio.sum() <= 0:
        raise ValueError(f"Invalid split ratios: {ratios}")
    ratio /= ratio.sum()
    rng = np.random.default_rng(int(seed))
    indices = np.arange(n, dtype=np.int64)
    rng.shuffle(indices)
    n_train = min(max(int(round(n * ratio[0])), 1), n - 2)
    n_val = min(max(int(round(n * ratio[1])), 1), n - n_train - 1)
    return {
        "train": np.sort(indices[:n_train]),
        "val": np.sort(indices[n_train:n_train + n_val]),
        "test": np.sort(indices[n_train + n_val:]),
    }


def validate_disjoint_indices(parts: Mapping[str, np.ndarray], n: int) -> None:
    sets = {k: set(np.asarray(v).tolist()) for k, v in parts.items()}
    names = list(sets)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            overlap = sets[left] & sets[right]
            if overlap:
                raise ValueError(f"Source leakage between {left}/{right}: {sorted(overlap)[:10]}")
    if set().union(*sets.values()) != set(range(n)):
        raise ValueError("Split does not cover complete source pool")


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(x, dtype=np.float64))) + 1e-12))


def scale_to_snr(clean: np.ndarray, artifact: np.ndarray, snr_db: float) -> np.ndarray:
    a_rms = rms(artifact)
    if not np.isfinite(a_rms) or a_rms < EPS:
        return np.zeros_like(artifact, dtype=np.float32)
    coefficient = rms(clean) / (a_rms * (10.0 ** (float(snr_db) / 20.0)) + 1e-12)
    return (np.asarray(artifact, dtype=np.float32) * coefficient).astype(np.float32)


def normalize_pair(clean: np.ndarray, noisy: np.ndarray, mode: str) -> Tuple[np.ndarray, np.ndarray]:
    clean = np.asarray(clean, dtype=np.float32)
    noisy = np.asarray(noisy, dtype=np.float32)
    mode = str(mode).lower()
    if mode == "none":
        return clean.copy(), noisy.copy()
    if mode == "noisy_std_centered":
        clean = clean - float(np.mean(clean))
        noisy = noisy - float(np.mean(noisy))
    elif mode != "noisy_std":
        raise ValueError(f"Unsupported normalize_mode: {mode}")
    denominator = float(np.std(noisy))
    if not np.isfinite(denominator) or denominator < EPS:
        denominator = 1.0
    return (clean / denominator).astype(np.float32), (noisy / denominator).astype(np.float32)


def sample_weighted_key(weights: Mapping[str, float], rng: np.random.Generator) -> str:
    keys = tuple(weights)
    probabilities = np.asarray([float(weights[k]) for k in keys], dtype=np.float64)
    if np.any(probabilities < 0) or probabilities.sum() <= 0:
        raise ValueError(f"Invalid weights: {weights}")
    probabilities /= probabilities.sum()
    return str(rng.choice(keys, p=probabilities))


def sample_mixture(mixture: Sequence[Sequence[float]], rng: np.random.Generator) -> float:
    probabilities = np.asarray([float(row[0]) for row in mixture], dtype=np.float64)
    if len(probabilities) == 0 or np.any(probabilities < 0) or probabilities.sum() <= 0:
        raise ValueError(f"Invalid SNR mixture: {mixture}")
    probabilities /= probabilities.sum()
    idx = int(rng.choice(len(mixture), p=probabilities))
    _, low, high = mixture[idx]
    return float(rng.uniform(float(low), float(high)))


def smooth_random_envelope(length: int, rng: np.random.Generator, cfg: Mapping[str, Any]) -> np.ndarray:
    ranges = cfg.get(
        "duration_ranges",
        [[0.25, 0.05, 0.15], [0.30, 0.15, 0.35], [0.25, 0.35, 0.70], [0.20, 0.70, 1.00]],
    )
    probabilities = np.asarray([float(x[0]) for x in ranges], dtype=np.float64)
    probabilities /= probabilities.sum()
    row = ranges[int(rng.choice(len(ranges), p=probabilities))]
    width = max(4, min(length, int(round(length * rng.uniform(float(row[1]), float(row[2]))))))
    start = int(rng.integers(0, max(1, length - width + 1)))
    envelope = np.zeros(length, dtype=np.float32)
    if width == length:
        envelope[:] = 1.0
        return envelope
    window = np.hanning(width + 2)[1:-1].astype(np.float32)
    envelope[start:start + width] = window
    return envelope


def stable_seed(base_seed: int, split: str, index: int, stream: str = "default") -> int:
    payload = f"{base_seed}:{split}:{index}:{stream}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF
