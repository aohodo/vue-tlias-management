from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, resample
from sklearn.model_selection import StratifiedShuffleSplit


CHANNELS = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz",
]
FS_IN = 200
FS_MODEL = 256
SEQ_LEN = 512
EPS = 1e-8

# Preserve the numeric class convention used by the existing CEDAR Kaya audit.
# The exported NEMAR ``trial_type`` text is known in this project to disagree
# with the original Kaya numeric coding. We therefore keep numeric labels for
# comparability, but always print the value/trial_type cross-tab so the mapping
# is explicit and auditable.
KAYA_BINARY_VALUE_TO_LABEL = {1: 0, 2: 1}
KAYA_BINARY_LABEL_NAMES = {0: "left_hand", 1: "right_hand"}


@dataclass
class SubjectTrials:
    x_norm: np.ndarray       # [N, 19, 512], CEDAR input
    y: np.ndarray            # [N]
    onset_sec: np.ndarray    # [N]
    mean_v: np.ndarray       # [N, 1, 1]
    std_v: np.ndarray        # [N, 1, 1]
    value: np.ndarray        # [N]
    trial_type: List[str]


def preprocess_continuous(x: np.ndarray) -> np.ndarray:
    """Match the current Kaya zero-shot CEDAR preprocessing."""
    n = int(x.shape[1] * FS_MODEL / FS_IN)
    y = np.zeros((x.shape[0], n), dtype=np.float32)
    for c in range(x.shape[0]):
        y[c] = resample(x[c], n).astype(np.float32)

    b, a = butter(5, [0.5 / FS_MODEL * 2, 40.0 / FS_MODEL * 2], btype="bandpass")
    for c in range(y.shape[0]):
        y[c] = filtfilt(b, a, y[c]).astype(np.float32)
    return y


def _window_normalize(window_v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = window_v.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    std = window_v.std(axis=(0, 1), keepdims=True).astype(np.float32)
    if (not np.isfinite(std).all()) or float(std.reshape(-1)[0]) < EPS:
        std[...] = 1.0
    norm = ((window_v - mean) / std).astype(np.float32)
    return norm, mean, std


def load_subject_trials(
    raw_dir: Path,
    subject: int,
    *,
    pre_sec: float = 1.0,
    post_sec: float = 1.0,
) -> Tuple[SubjectTrials, pd.DataFrame]:
    """
    Extract event-aligned 2 s windows for CEDAR.

    Default window: [onset-1 s, onset+1 s]. The downstream evaluator uses only
    the post-onset 1 s task slice, matching the existing Kaya classification
    protocol while still giving CEDAR its required 512-sample context.
    """
    if abs((pre_sec + post_sec) * FS_MODEL - SEQ_LEN) > 1e-6:
        raise ValueError(
            f"CEDAR requires exactly {SEQ_LEN} samples at {FS_MODEL} Hz; "
            f"got pre_sec+post_sec={pre_sec + post_sec}."
        )

    bdf = raw_dir / f"sub-{subject}_ses-0_task-imagery_run-0_eeg.bdf"
    events_path = raw_dir / f"sub-{subject}_ses-0_task-imagery_run-0_events.tsv"
    if not bdf.exists():
        raise FileNotFoundError(bdf)
    if not events_path.exists():
        raise FileNotFoundError(events_path)

    raw = mne.io.read_raw_bdf(bdf, preload=False, verbose="ERROR")
    if raw.ch_names != CHANNELS:
        raise RuntimeError(f"Channel order mismatch for sub-{subject}:\nexpected={CHANNELS}\nactual={raw.ch_names}")
    if float(raw.info["sfreq"]) != FS_IN:
        raise RuntimeError(f"Expected {FS_IN} Hz, got {raw.info['sfreq']}")

    full = raw.get_data().astype(np.float32)
    full = preprocess_continuous(full)

    events = pd.read_csv(events_path, sep="\t").sort_values("onset").reset_index(drop=True)
    # Visible audit: do not silently hide disagreement between numeric values
    # and NEMAR text labels.
    cross_tab = pd.crosstab(events["value"], events["trial_type"], dropna=False)

    pre = int(round(pre_sec * FS_MODEL))
    post = int(round(post_sec * FS_MODEL))

    xs, ys, onsets, means, stds, values, trial_types = [], [], [], [], [], [], []
    for row in events.itertuples(index=False):
        try:
            value = int(row.value)
        except Exception:
            continue
        if value not in KAYA_BINARY_VALUE_TO_LABEL:
            continue

        onset = int(round(float(row.onset) * FS_MODEL))
        start = onset - pre
        end = onset + post
        if start < 0 or end > full.shape[1]:
            continue

        window = full[:, start:end]
        if window.shape != (len(CHANNELS), SEQ_LEN):
            continue
        if not np.all(np.isfinite(window)):
            continue

        norm, mean, std = _window_normalize(window)
        xs.append(norm)
        ys.append(KAYA_BINARY_VALUE_TO_LABEL[value])
        onsets.append(float(row.onset))
        means.append(mean)
        stds.append(std)
        values.append(value)
        trial_types.append(str(row.trial_type))

    if not xs:
        raise RuntimeError(f"No usable binary MI trials found for sub-{subject}")

    trials = SubjectTrials(
        x_norm=np.stack(xs).astype(np.float32),
        y=np.asarray(ys, dtype=np.int64),
        onset_sec=np.asarray(onsets, dtype=np.float64),
        mean_v=np.concatenate(means, axis=0).reshape(-1, 1, 1).astype(np.float32),
        std_v=np.concatenate(stds, axis=0).reshape(-1, 1, 1).astype(np.float32),
        value=np.asarray(values, dtype=np.int64),
        trial_type=trial_types,
    )
    return trials, cross_tab


def make_chronological_folds(n_trials: int, n_folds: int = 5):
    indices = np.arange(n_trials)
    chunks = np.array_split(indices, n_folds)
    folds = []
    for fold_id, test_idx in enumerate(chunks):
        train_mask = np.ones(n_trials, dtype=bool)
        train_mask[test_idx] = False
        train_idx = indices[train_mask]
        folds.append((fold_id, train_idx, test_idx))
    return folds


def train_val_split(train_idx: np.ndarray, y: np.ndarray, *, val_fraction: float, seed: int):
    y_train = y[train_idx]
    if len(np.unique(y_train)) < 2:
        raise RuntimeError("Training split contains fewer than two classes.")
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    rel_train, rel_val = next(splitter.split(np.zeros(len(train_idx)), y_train))
    return train_idx[rel_train], train_idx[rel_val]


def validate_split(name: str, idx: np.ndarray, y: np.ndarray):
    labels = np.unique(y[idx])
    if len(labels) != 2:
        raise RuntimeError(f"{name} split does not contain both classes: labels={labels.tolist()}")
