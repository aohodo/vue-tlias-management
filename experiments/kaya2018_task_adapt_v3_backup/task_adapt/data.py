from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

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

# IMPORTANT: use the exported semantic trial_type, not historical hard-coded
# numeric event conventions.  The currently downloaded Kaya/NEMAR files are
# internally unambiguous: value 1=left_hand, 2=passive, 3=right_hand.  The
# previous pilot's {1,2} selection therefore trained left-vs-passive while
# calling it left-vs-right.  Keep numeric ``value`` only for auditing.
KAYA_BINARY_TYPE_TO_LABEL = {"left_hand": 0, "right_hand": 1}
KAYA_BINARY_LABEL_NAMES = {0: "left_hand", 1: "right_hand"}


@dataclass
class SubjectTrials:
    x_norm: np.ndarray
    y: np.ndarray
    onset_sec: np.ndarray
    mean_v: np.ndarray
    std_v: np.ndarray
    value: np.ndarray
    trial_type: List[str]


def preprocess_continuous(x: np.ndarray) -> np.ndarray:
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
    """Extract semantic left/right MI trials as event-aligned 2 s CEDAR windows."""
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

    full = preprocess_continuous(raw.get_data().astype(np.float32))

    events = pd.read_csv(events_path, sep="\t").sort_values("onset").reset_index(drop=True)
    events["trial_type"] = events["trial_type"].astype(str).str.strip()
    cross_tab = pd.crosstab(events["value"], events["trial_type"], dropna=False)

    # Fail loudly if the current file is not semantically self-consistent.
    semantic = events[events["trial_type"].isin(KAYA_BINARY_TYPE_TO_LABEL)].copy()
    if semantic.empty:
        raise RuntimeError("No left_hand/right_hand events found from trial_type labels.")

    pre = int(round(pre_sec * FS_MODEL))
    post = int(round(post_sec * FS_MODEL))

    xs, ys, onsets, means, stds, values, trial_types = [], [], [], [], [], [], []
    for row in semantic.itertuples(index=False):
        trial_type = str(row.trial_type).strip()
        if trial_type not in KAYA_BINARY_TYPE_TO_LABEL:
            continue
        try:
            value = int(row.value)
        except Exception:
            value = -1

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
        ys.append(KAYA_BINARY_TYPE_TO_LABEL[trial_type])
        onsets.append(float(row.onset))
        means.append(mean)
        stds.append(std)
        values.append(value)
        trial_types.append(trial_type)

    if not xs:
        raise RuntimeError(f"No usable left/right MI trials found for sub-{subject}")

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
