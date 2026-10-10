"""
SSED + Mimetic real facial sEMG V4.4 in-memory dataset loader.

Exposed interfaces:
    get_SSED_EMG_dataset(config)
    get_SSED_MultiChannel_dataset(config)
    get_SSED_MultiChannel_EMG_dataset(config)

Return convention:
    TensorDataset(clean, noisy)

This file reads the SSED clean EEG .mat file and the Mimetic Interfaces facial
sEMG zip/directory directly. It does not save train.npz/val.npz/test.npz or any
Mimetic cache file. All generation parameters should be provided by the YAML
config and passed in as a dict by main.py.
"""

from __future__ import annotations

import io
import os
import re
import math
import zipfile
import struct
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import scipy.io
import torch
from torch.utils.data import TensorDataset
from scipy.signal import butter, filtfilt, iirnotch, resample, resample_poly

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None


# =========================================================
# MATLAB table reader for Mimetic dataXXA/B.mat
# =========================================================
# MATLAB Level-5 data type ids
MI_INT8 = 1
MI_UINT8 = 2
MI_INT16 = 3
MI_UINT16 = 4
MI_INT32 = 5
MI_UINT32 = 6
MI_SINGLE = 7
MI_DOUBLE = 9
MI_INT64 = 12
MI_UINT64 = 13
MI_MATRIX = 14
MI_UTF8 = 16
MI_UTF16 = 17
MI_UTF32 = 18

# MATLAB array class ids
MX_CELL = 1
MX_STRUCT = 2
MX_CHAR = 4
MX_DOUBLE = 6
MX_SINGLE = 7
MX_INT8 = 8
MX_UINT8 = 9
MX_INT16 = 10
MX_UINT16 = 11
MX_INT32 = 12
MX_UINT32 = 13
MX_INT64 = 14
MX_UINT64 = 15
MX_OPAQUE = 17

_VALID_MI_TYPES = {
    MI_INT8, MI_UINT8, MI_INT16, MI_UINT16, MI_INT32, MI_UINT32,
    MI_SINGLE, MI_DOUBLE, MI_INT64, MI_UINT64, MI_MATRIX,
    MI_UTF8, MI_UTF16, MI_UTF32,
}

_DTYPE_MAP = {
    MI_DOUBLE: np.dtype("<f8"),
    MI_SINGLE: np.dtype("<f4"),
    MI_INT8: np.dtype("i1"),
    MI_UINT8: np.dtype("u1"),
    MI_INT16: np.dtype("<i2"),
    MI_UINT16: np.dtype("<u2"),
    MI_INT32: np.dtype("<i4"),
    MI_UINT32: np.dtype("<u4"),
    MI_INT64: np.dtype("<i8"),
    MI_UINT64: np.dtype("<u8"),
}

_NUMERIC_CLASSES = {
    MX_DOUBLE, MX_SINGLE, MX_INT8, MX_UINT8, MX_INT16,
    MX_UINT16, MX_INT32, MX_UINT32, MX_INT64, MX_UINT64,
}


class MatrixHeader:
    def __init__(self, cls: Optional[int], dims: List[int], name: str, data_start: int, end: int, offset: int, next: int, size: int, empty: bool = False):
        self.cls = cls
        self.dims = dims
        self.name = name
        self.data_start = data_start
        self.end = end
        self.offset = offset
        self.next = next
        self.size = size
        self.empty = empty


def _read_tag(buf: bytes, off: int) -> Tuple[int, int, int, int, bool]:
    a, b = struct.unpack_from("<II", buf, off)

    typ_small = a & 0xFFFF
    size_small = (a >> 16) & 0xFFFF
    if size_small and size_small <= 4 and typ_small in _VALID_MI_TYPES:
        return typ_small, size_small, off + 4, off + 8, True

    typ, size = a, b
    data_off = off + 8
    next_off = data_off + size + ((8 - (size % 8)) % 8)
    return typ, size, data_off, next_off, False


def _matrix_header(buf: bytes, data_off: int, size: int, matrix_offset: int, next_off: int) -> MatrixHeader:
    cur = data_off
    end = data_off + size

    typ, sz, do, nxt, _ = _read_tag(buf, cur)
    cur = nxt
    if typ != MI_UINT32 or sz < 4:
        raise ValueError(f"Bad MATLAB matrix flags at offset={matrix_offset}")
    cls = int(buf[do])

    typ, sz, do, nxt, _ = _read_tag(buf, cur)
    cur = nxt
    dims = np.frombuffer(buf[do:do + sz], dtype="<i4").astype(int).tolist()

    typ, sz, do, nxt, _ = _read_tag(buf, cur)
    cur = nxt
    name = buf[do:do + sz].decode("latin1", errors="ignore")

    return MatrixHeader(
        cls=cls,
        dims=dims,
        name=name,
        data_start=cur,
        end=end,
        offset=matrix_offset,
        next=next_off,
        size=size,
        empty=False,
    )


def _parse_matrix_at(buf: bytes, off: int) -> MatrixHeader:
    typ, sz, do, nxt, _ = _read_tag(buf, off)
    if typ != MI_MATRIX:
        raise ValueError(f"Expected miMATRIX at offset={off}, got type={typ}")
    if sz == 0:
        return MatrixHeader(
            cls=None,
            dims=[],
            name="",
            data_start=do,
            end=do,
            offset=off,
            next=nxt,
            size=sz,
            empty=True,
        )
    return _matrix_header(buf, do, sz, off, nxt)


def _cell_elements(buf: bytes, matrix: MatrixHeader) -> List[MatrixHeader]:
    cur = matrix.data_start
    elems: List[MatrixHeader] = []
    while cur < matrix.end:
        elem = _parse_matrix_at(buf, cur)
        elems.append(elem)
        cur = elem.next
    return elems


def _read_numeric(buf: bytes, matrix: MatrixHeader) -> np.ndarray:
    if matrix.cls not in _NUMERIC_CLASSES:
        raise ValueError(f"Not a numeric MATLAB matrix: class={matrix.cls}")
    typ, sz, do, _, _ = _read_tag(buf, matrix.data_start)
    if typ not in _DTYPE_MAP:
        raise ValueError(f"Unsupported numeric data type: {typ}")
    arr = np.frombuffer(buf[do:do + sz], dtype=_DTYPE_MAP[typ])
    dims = tuple(matrix.dims if matrix.dims else [1, 1])
    return arr.reshape(dims, order="F")


def _read_char(buf: bytes, matrix: MatrixHeader) -> str:
    if matrix.cls != MX_CHAR:
        raise ValueError(f"Not a MATLAB char matrix: class={matrix.cls}")
    typ, sz, do, _, _ = _read_tag(buf, matrix.data_start)
    raw = buf[do:do + sz]
    if typ in (MI_UTF8, MI_INT8, MI_UINT8):
        return raw.decode("utf-8", errors="ignore").rstrip("\x00")
    if typ in (MI_UTF16, MI_UINT16):
        return raw.decode("utf-16le", errors="ignore").rstrip("\x00")
    if typ == MI_UTF32:
        return raw.decode("utf-32le", errors="ignore").rstrip("\x00")
    return raw.decode("latin1", errors="ignore").rstrip("\x00")


def _parse_mcos_table_from_workspace(workspace: bytes) -> Dict[str, object]:
    buf = workspace
    top = _parse_matrix_at(buf, 8)
    if top.cls != MX_STRUCT:
        raise ValueError("Unexpected MCOS workspace layout: top object is not a struct")

    cur = top.data_start
    _, _, _, cur, _ = _read_tag(buf, cur)  # field name length
    _, _, _, cur, _ = _read_tag(buf, cur)  # field names

    opaque = _parse_matrix_at(buf, cur)
    if opaque.cls != MX_OPAQUE:
        raise ValueError("Unexpected MCOS workspace layout: expected an opaque object")

    cur = opaque.data_start
    _, _, _, cur, _ = _read_tag(buf, cur)  # opaque class name
    wrapper_cell = _parse_matrix_at(buf, cur)
    if wrapper_cell.cls != MX_CELL:
        raise ValueError("Unexpected MCOS workspace layout: expected FileWrapper cell")

    elems = _cell_elements(buf, wrapper_cell)
    if len(elems) < 6:
        raise ValueError(f"Unexpected FileWrapper cell length: {len(elems)}")

    varname_cell = elems[4]
    data_cell = elems[5]

    names = [_read_char(buf, e) for e in _cell_elements(buf, varname_cell)]
    values: List[object] = []
    for e in _cell_elements(buf, data_cell):
        if e.empty:
            values.append(None)
        elif e.cls in _NUMERIC_CLASSES:
            values.append(_read_numeric(buf, e))
        elif e.cls == MX_CHAR:
            values.append(_read_char(buf, e))
        else:
            values.append(None)
    return dict(zip(names, values))


def extract_eraw_from_mat_bytes(mat_bytes: bytes) -> np.ndarray:
    mat = scipy.io.loadmat(io.BytesIO(mat_bytes), squeeze_me=True, struct_as_record=False)
    if "__function_workspace__" not in mat:
        raise ValueError("No __function_workspace__ found; this may not be the expected MATLAB table file")
    workspace = np.asarray(mat["__function_workspace__"], dtype=np.uint8).tobytes()
    table = _parse_mcos_table_from_workspace(workspace)
    if "Eraw" not in table:
        raise ValueError(f"Table variables found but no Eraw: {list(table.keys())}")
    eraw = np.asarray(table["Eraw"], dtype=np.float64)
    if eraw.ndim != 2:
        raise ValueError(f"Eraw must be 2D, got shape={eraw.shape}")
    return eraw


def extract_eraw_from_mat_file(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        return extract_eraw_from_mat_bytes(f.read())


def list_mimetic_mat_files(zip_or_dir: str) -> List[str]:
    pattern = re.compile(r"Data/data\d\d[AB]\.mat$")
    if os.path.isdir(zip_or_dir):
        out = []
        for root, _, files in os.walk(zip_or_dir):
            for fn in files:
                rel = os.path.relpath(os.path.join(root, fn), zip_or_dir).replace(os.sep, "/")
                if pattern.match(rel):
                    out.append(rel)
        return sorted(out)
    with zipfile.ZipFile(zip_or_dir, "r") as z:
        return sorted([n for n in z.namelist() if pattern.match(n)])


def read_mimetic_mat(zip_or_dir: str, rel_name: str) -> np.ndarray:
    if os.path.isdir(zip_or_dir):
        return extract_eraw_from_mat_file(os.path.join(zip_or_dir, rel_name))
    with zipfile.ZipFile(zip_or_dir, "r") as z:
        return extract_eraw_from_mat_bytes(z.read(rel_name))


def subject_phase_from_name(rel_name: str) -> Tuple[int, str]:
    m = re.search(r"data(\d\d)([AB])\.mat$", rel_name)
    if not m:
        raise ValueError(f"Cannot parse subject/phase from {rel_name}")
    return int(m.group(1)), m.group(2)


def muscle_names_for_phase(phase: str) -> List[str]:
    if phase == "A":
        return ["corrugator", "zygomaticus", "orbicularis_oris", "orbicularis_oculi"]
    if phase == "B":
        return ["masseter", "zygomaticus", "orbicularis_oris", "orbicularis_oculi"]
    raise ValueError(f"Unknown phase: {phase}")


# =========================================================
# General utilities
# =========================================================
def _load_config(config: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
    if isinstance(config, str):
        if yaml is None:
            raise ImportError("pyyaml is required when config is passed as a YAML path")
        with open(config, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f)
        if loaded is None:
            raise ValueError(f"Empty YAML config: {config}")
        return loaded
    return dict(config)


def _require(cfg: Dict[str, Any], key: str, aliases: Tuple[str, ...] = ()):
    if key in cfg:
        return cfg[key]
    for a in aliases:
        if a in cfg:
            return cfg[a]
    raise KeyError(f"Missing required config key '{key}'")


def _tuple_map(d: Dict[str, Any]) -> Dict[str, Tuple[float, float]]:
    return {k: tuple(v) for k, v in d.items()}


def _as_tuple(x):
    return tuple(x) if isinstance(x, (list, tuple)) else x


def _limit_samples(eeg: np.ndarray, nos: np.ndarray, max_samples: Optional[int]):
    if max_samples is None or int(max_samples) <= 0:
        return eeg, nos
    m = min(int(max_samples), eeg.shape[0])
    return eeg[:m], nos[:m]


def rms(x, axis=None, keepdims=False):
    return np.sqrt(np.mean(np.square(x), axis=axis, keepdims=keepdims) + 1e-12)


def robust_channel_normalize(x, eps=1e-8):
    med = np.median(x, axis=-1, keepdims=True)
    mad = np.median(np.abs(x - med), axis=-1, keepdims=True)
    scale = 1.4826 * mad
    fallback = rms(x - med, axis=-1, keepdims=True)
    scale = np.where(scale < eps, fallback, scale)
    scale = np.where(scale < eps, 1.0, scale)
    return (x - med) / scale


def standardize_pair(clean: np.ndarray, noisy: np.ndarray, eps=1e-8):
    clean = clean.astype(np.float32)
    noisy = noisy.astype(np.float32)
    clean = clean - np.mean(clean)
    noisy = noisy - np.mean(noisy)
    std = max(float(np.std(noisy)), eps)
    return (clean / std).astype(np.float32), (noisy / std).astype(np.float32)


def sample_snr_db(cfg, rng):
    probs = np.asarray([w for w, _, _ in cfg["SNR_MIXTURE"]], dtype=np.float64)
    probs = probs / probs.sum()
    idx = int(rng.choice(len(cfg["SNR_MIXTURE"]), p=probs))
    _, lo, hi = cfg["SNR_MIXTURE"][idx]
    return float(rng.uniform(lo, hi))


def bandpower_mean(x, fs, band):
    freqs = np.fft.rfftfreq(x.shape[-1], d=1.0 / fs)
    spec = np.fft.rfft(x, axis=-1)
    psd = np.abs(spec) ** 2
    mask = (freqs >= float(band[0])) & (freqs <= float(band[1]))
    if not np.any(mask):
        return 0.0
    return float(psd[..., mask].mean())


def artifact_burst_score(x):
    env = np.mean(np.abs(x), axis=0) if x.ndim == 2 else np.abs(x)
    return float(np.percentile(env, 95) / (np.mean(env) + 1e-8))


def psd_ratio_stats(clean, artifact, fs, band=(8.0, 40.0)):
    freqs = np.fft.rfftfreq(clean.shape[-1], d=1.0 / fs)
    clean_psd = np.abs(np.fft.rfft(clean, axis=-1)) ** 2
    art_psd = np.abs(np.fft.rfft(artifact, axis=-1)) ** 2
    mask = (freqs >= float(band[0])) & (freqs <= float(band[1]))
    if not np.any(mask):
        return 0.0, 0.0
    clean_band = clean_psd[:, mask]
    art_band = art_psd[:, mask]
    peak_ratio = float(np.max(art_band) / (np.max(clean_band) + 1e-12))
    mean_ratio = float(np.mean(art_band) / (np.mean(clean_band) + 1e-12))
    return peak_ratio, mean_ratio


def sample_emg_shape_band(cfg, rng):
    choices = cfg["EMG_BAND_SHAPING_CHOICES"]
    probs = np.asarray([p for p, _, _ in choices], dtype=np.float64)
    probs = probs / probs.sum()
    idx = int(rng.choice(len(choices), p=probs))
    _, low, high = choices[idx]
    return float(low), float(high)


def smooth_fft_band_shape(x, fs, lowcut, highcut, transition_hz=3.0):
    x = np.asarray(x, dtype=np.float32)
    freqs = np.fft.rfftfreq(x.shape[-1], d=1.0 / fs)
    transition_hz = max(float(transition_hz), 1e-3)
    z_low = np.clip(-(freqs - float(lowcut)) / transition_hz, -60, 60)
    z_high = np.clip((freqs - float(highcut)) / transition_hz, -60, 60)
    low_resp = 1.0 / (1.0 + np.exp(z_low))
    high_resp = 1.0 / (1.0 + np.exp(z_high))
    resp = (low_resp * high_resp).astype(np.float32)
    spec = np.fft.rfft(x, axis=-1)
    y = np.fft.irfft(spec * resp[None, :], n=x.shape[-1], axis=-1).astype(np.float32)
    return y


# =========================================================
# Filtering / resampling / segmentation
# =========================================================
def butter_bandpass_filter_1d(x, lowcut, highcut, fs, order=4):
    nyq = fs * 0.5
    highcut = min(float(highcut), nyq - 1e-3)
    low = float(lowcut) / nyq
    high = float(highcut) / nyq
    b, a = butter(order, [low, high], btype="bandpass")
    return filtfilt(b, a, x)


def apply_bandpass_channels(x, lowcut, highcut, fs, order=4):
    out = np.zeros_like(x, dtype=np.float32)
    for c in range(x.shape[0]):
        out[c] = butter_bandpass_filter_1d(x[c], lowcut, highcut, fs, order=order)
    return out


def apply_notch_channels(x, fs, notch_freq=50.0, q=30.0):
    if notch_freq <= 0 or notch_freq >= fs / 2:
        return x.astype(np.float32)
    b, a = iirnotch(w0=notch_freq, Q=q, fs=fs)
    out = np.zeros_like(x, dtype=np.float32)
    for c in range(x.shape[0]):
        out[c] = filtfilt(b, a, x[c])
    return out


def resample_signal_poly(x, original_fs, target_fs):
    if int(original_fs) == int(target_fs):
        return x.astype(np.float32)
    g = math.gcd(int(original_fs), int(target_fs))
    up = int(target_fs // g)
    down = int(original_fs // g)
    return resample_poly(x, up=up, down=down, axis=-1).astype(np.float32)


def resample_signal_fft(x, original_fs, target_fs):
    if int(original_fs) == int(target_fs):
        return x.astype(np.float32)
    num_samples = int(x.shape[1] * target_fs / original_fs)
    out = np.zeros((x.shape[0], num_samples), dtype=np.float32)
    for c in range(x.shape[0]):
        out[c] = resample(x[c], num_samples)
    return out


def segment_record(x, segment_len, stride, offsets=(0,)):
    C, T = x.shape
    windows = []
    if T < segment_len:
        pad_len = segment_len - T
        padded = np.concatenate([x, np.zeros((C, pad_len), dtype=np.float32)], axis=1)
        return padded[None].astype(np.float32)
    seen = set()
    for offset in offsets:
        for start in range(int(offset), T - segment_len + 1, int(stride)):
            if start in seen:
                continue
            seen.add(start)
            windows.append(x[:, start:start + segment_len])
    if not windows:
        return np.empty((0, C, segment_len), dtype=np.float32)
    return np.stack(windows, axis=0).astype(np.float32)


# =========================================================
# SSED clean EEG loading
# =========================================================
def divide_dataset(person_num=54, n_splits=10):
    indices = np.arange(person_num)
    fold_sizes = np.full(n_splits, person_num // n_splits, dtype=int)
    fold_sizes[: person_num % n_splits] += 1
    train_list, val_list, test_list = [], [], []
    current = 0
    for fold_size in fold_sizes:
        start, stop = current, current + fold_size
        test_index = indices[start:stop]
        train_index = np.concatenate([indices[:start], indices[stop:]])
        val_num = max(1, int(person_num * 0.1))
        val_list.append(train_index[:val_num])
        train_list.append(train_index[val_num:])
        test_list.append(test_index)
        current = stop
    return train_list, val_list, test_list


def preprocess_clean_record(reference, original_fs, target_fs, eeg_band):
    reference = reference.astype(np.float32)
    reference = resample_signal_fft(reference, original_fs, target_fs)
    reference = apply_bandpass_channels(reference, eeg_band[0], eeg_band[1], target_fs, order=5)
    return reference.astype(np.float32)


def build_clean_split(data_signals, id_list, cfg, stride, offsets):
    clean_all = []
    record_id_all = []
    for n in id_list:
        n1 = int(n) + 1
        key = f"sim{n1}_resampled"
        if key not in data_signals:
            raise KeyError(f"{key} not found in {cfg['PURE_DATA_MAT']}")
        reference = preprocess_clean_record(
            data_signals[key],
            original_fs=cfg["SSED_ORIG_FS"],
            target_fs=cfg["TARGET_FS"],
            eeg_band=cfg["EEG_BANDPASS"],
        )
        clean_wins = segment_record(reference, cfg["WINDOW_LEN"], stride, offsets)
        if len(clean_wins) == 0:
            print(f"[WARN] EEG record {n1}: no windows")
            continue
        clean_all.append(clean_wins)
        record_id_all.extend([n1] * len(clean_wins))
        print(f"EEG record {n1}: {len(clean_wins)} windows")
    if not clean_all:
        return np.empty((0, 19, cfg["WINDOW_LEN"]), dtype=np.float32), np.empty((0,), dtype=np.int32)
    return np.concatenate(clean_all, axis=0).astype(np.float32), np.asarray(record_id_all, dtype=np.int32)


def load_ssed_clean_only(cfg):
    data_signals = scipy.io.loadmat(cfg["PURE_DATA_MAT"])
    for k in ["__header__", "__version__", "__globals__"]:
        data_signals.pop(k, None)

    train_list, val_list, test_list = divide_dataset(person_num=int(cfg["SSED_NUM_RECORDS"]))
    fold = int(cfg["FOLD"])
    train_id, val_id, test_id = train_list[fold], val_list[fold], test_list[fold]

    print("SSED split:")
    print("train id:", train_id)
    print("val id:", val_id)
    print("test id:", test_id)

    eeg_train, train_record_ids = build_clean_split(
        data_signals, train_id, cfg, cfg["STRIDE_TRAIN"], cfg["TRAIN_OFFSETS"]
    )
    eeg_val, val_record_ids = build_clean_split(
        data_signals, val_id, cfg, cfg["STRIDE_EVAL"], cfg["EVAL_OFFSETS"]
    )
    eeg_test, test_record_ids = build_clean_split(
        data_signals, test_id, cfg, cfg["STRIDE_EVAL"], cfg["EVAL_OFFSETS"]
    )
    return eeg_train, train_record_ids, eeg_val, val_record_ids, eeg_test, test_record_ids


# =========================================================
# Mimetic real facial sEMG loading: in-memory, no cache file
# =========================================================
def preprocess_mimetic_eraw(eraw, phase, cfg):
    # eraw: [T, 4] -> [4, T]. Filtering is performed on continuous Mimetic records.
    x = np.asarray(eraw, dtype=np.float32).T
    x = x - np.mean(x, axis=1, keepdims=True)
    x = apply_notch_channels(x, fs=cfg["MIMETIC_ORIG_FS"], notch_freq=cfg["EMG_NOTCH"], q=30.0)
    low, high = cfg["EMG_CACHE_BANDPASS"]
    x = apply_bandpass_channels(x, low, high, cfg["MIMETIC_ORIG_FS"], order=4)
    x = resample_signal_poly(x, cfg["MIMETIC_ORIG_FS"], cfg["TARGET_FS"])
    x = robust_channel_normalize(x)
    return x.astype(np.float32), muscle_names_for_phase(phase)


def build_mimetic_pool_in_memory(cfg):
    source = cfg["MIMETIC_SOURCE"]
    print(f"Reading Mimetic real facial sEMG from: {source}")
    all_windows = []
    all_subject = []
    all_phase = []
    all_muscles = []

    files = list_mimetic_mat_files(source)
    if not files:
        raise FileNotFoundError(f"No Data/dataXXA.mat or dataXXB.mat found in {source}")

    for rel in files:
        sid, phase = subject_phase_from_name(rel)
        eraw = read_mimetic_mat(source, rel)
        x, muscles = preprocess_mimetic_eraw(eraw, phase, cfg)
        w = segment_record(x, cfg["WINDOW_LEN"], stride=cfg["STRIDE_TRAIN"], offsets=(0,))
        if len(w) == 0:
            print(f"[WARN] no windows: {rel}")
            continue
        per_win_rms = rms(w, axis=(1, 2))
        thr = np.quantile(per_win_rms, cfg["EMG_DROP_LOW_RMS_QUANTILE"])
        keep = per_win_rms > thr
        w = w[keep]
        all_windows.append(w.astype(np.float32))
        all_subject.extend([sid] * len(w))
        all_phase.extend([phase] * len(w))
        all_muscles.extend(["|".join(muscles)] * len(w))
        print(f"Mimetic {rel}: kept {len(w)} windows, muscles={muscles}")

    if not all_windows:
        raise RuntimeError("No Mimetic EMG windows were constructed")

    return {
        "emg_windows": np.concatenate(all_windows, axis=0).astype(np.float32),
        "subject_id": np.asarray(all_subject, dtype=np.int32),
        "phase": np.asarray(all_phase, dtype=object),
        "muscle_names": np.asarray(all_muscles, dtype=object),
    }


def get_emg_split(pool, cfg, split_name):
    sids = set(int(x) for x in cfg["EMG_SUBJECT_SPLIT"][split_name])
    mask = np.asarray([int(sid) in sids for sid in pool["subject_id"]], dtype=bool)
    return {
        "emg_windows": pool["emg_windows"][mask],
        "subject_id": pool["subject_id"][mask],
        "phase": pool["phase"][mask],
        "muscle_names": pool["muscle_names"][mask],
    }


# =========================================================
# Muscle-specific spatial projection
# =========================================================
def _mirror_xy(xy):
    return (-xy[0], xy[1])


def _mirror_channel_name(ch):
    pairs = {
        "Fp1": "Fp2", "Fp2": "Fp1",
        "F7": "F8", "F8": "F7",
        "F3": "F4", "F4": "F3",
        "T3": "T4", "T4": "T3",
        "C3": "C4", "C4": "C3",
        "T5": "T6", "T6": "T5",
        "P3": "P4", "P4": "P3",
        "O1": "O2", "O2": "O1",
    }
    return pairs.get(ch, ch)


def rbf_weight(elec_xy, src_xy, sigma):
    p = np.asarray(elec_xy, dtype=np.float32)
    s = np.asarray(src_xy, dtype=np.float32)
    d2 = np.sum((p - s) ** 2)
    return float(np.exp(-d2 / (2.0 * sigma ** 2)))


def build_muscle_spatial_projection(channel_names, muscles, cfg, rng, mirror_left=False):
    pos_map = _tuple_map(cfg["EEG_1020_POS"])
    anchors = _tuple_map(cfg["RIGHT_MUSCLE_ANCHORS"])
    muscle_sigma = {k: float(v) for k, v in cfg["MUSCLE_SIGMA"].items()}
    muscle_active_ch = {k: set(v) for k, v in cfg["MUSCLE_ACTIVE_CH"].items()}

    leakage = float(rng.uniform(cfg["LEAKAGE_RANGE"][0], cfg["LEAKAGE_RANGE"][1]))
    A = np.zeros((len(channel_names), len(muscles)), dtype=np.float32)
    active_set = set()

    for k, muscle in enumerate(muscles):
        if muscle not in anchors:
            raise ValueError(f"Unsupported muscle: {muscle}")
        anchor = anchors[muscle]
        if mirror_left:
            anchor = _mirror_xy(anchor)
        sigma = muscle_sigma[muscle] * float(rng.uniform(cfg["SPATIAL_SIGMA_JITTER"][0], cfg["SPATIAL_SIGMA_JITTER"][1]))

        for c, ch in enumerate(channel_names):
            A[c, k] = leakage + rbf_weight(pos_map[ch], anchor, sigma)

        if mirror_left:
            active_set.update({_mirror_channel_name(ch) for ch in muscle_active_ch[muscle]})
        else:
            active_set.update(muscle_active_ch[muscle])

    A = A / (A.max(axis=0, keepdims=True) + 1e-8)
    A *= rng.uniform(cfg["SPATIAL_WEIGHT_JITTER"][0], cfg["SPATIAL_WEIGHT_JITTER"][1], size=A.shape).astype(np.float32)

    posterior = set(cfg.get("POSTERIOR_CHANNELS", ["P3", "Pz", "P4", "O1", "O2"]))
    for c, ch in enumerate(channel_names):
        if ch in posterior:
            A[c] *= float(rng.uniform(cfg["POSTERIOR_ATTENUATION_RANGE"][0], cfg["POSTERIOR_ATTENUATION_RANGE"][1]))

    A = A / (A.max() + 1e-8)
    active_idx = [i for i, ch in enumerate(channel_names) if ch in active_set]
    if not active_idx:
        active_idx = [int(np.argmax(A[:, k])) for k in range(A.shape[1])]
    return A.astype(np.float32), active_idx


# =========================================================
# Synthesis
# =========================================================
def snr_db_from_signal(clean, artifact, idx=None):
    if idx is not None:
        clean = clean[idx]
        artifact = artifact[idx]
    return float(20.0 * np.log10(rms(clean) / (rms(artifact) + 1e-12)))


def min_channel_snr_db(clean, artifact):
    clean_r = rms(clean, axis=1)
    art_r = rms(artifact, axis=1)
    return float(np.min(20.0 * np.log10(clean_r / (art_r + 1e-12))))


def scale_artifact_by_active_snr(clean_eeg, artifact, snr_db, active_idx, cfg):
    if not active_idx:
        active_idx = list(range(clean_eeg.shape[0]))
    clean_r = rms(clean_eeg[active_idx])
    art_r = rms(artifact[active_idx])
    lam = float(clean_r / (art_r * (10.0 ** (snr_db / 20.0)) + 1e-12))
    artifact = artifact * lam

    ratio_c = rms(artifact, axis=1) / (rms(clean_eeg, axis=1) + 1e-12)
    max_ratio = float(np.max(ratio_c))
    cap = float(cfg["LOCAL_DOM_CAP_POS_SNR"] if snr_db > 0 else cfg["LOCAL_DOM_CAP_NEG_SNR"])
    if max_ratio > cap:
        artifact = artifact * (cap / (max_ratio + 1e-12))
    return artifact.astype(np.float32)


def _shift_1d_zero(x, shift):
    x = x.astype(np.float32)
    y = np.zeros_like(x, dtype=np.float32)
    if shift == 0:
        return x.copy()
    if shift > 0:
        if shift < x.shape[-1]:
            y[..., shift:] = x[..., :-shift]
    else:
        s = -shift
        if s < x.shape[-1]:
            y[..., :-s] = x[..., s:]
    return y


def _make_bilateral_side_variant(emg_mod, cfg, rng):
    """Create a slightly different source waveform for the opposite side.

    The Mimetic source is real right-face sEMG. For bilateral simulation, the
    same real muscle activation is reused as a generic facial-muscle source,
    with mild gain/sign/latency perturbations to avoid perfectly symmetric
    shortcuts. No synthetic carrier is generated.
    """
    y = emg_mod.copy().astype(np.float32)
    gain_lo, gain_hi = cfg.get("BILATERAL_SOURCE_GAIN_JITTER", [0.75, 1.25])
    sign_p = float(cfg.get("BILATERAL_SIGN_FLIP_PROB", 0.50))
    shift_lo, shift_hi = cfg.get("BILATERAL_SHIFT_RANGE", [-2, 2])

    for k in range(y.shape[0]):
        y[k] *= float(rng.uniform(gain_lo, gain_hi))
        if rng.random() < sign_p:
            y[k] *= -1.0
        shift = int(rng.integers(int(shift_lo), int(shift_hi) + 1))
        y[k] = _shift_1d_zero(y[k], shift)
    return y.astype(np.float32)


def _choose_laterality_mode(cfg, rng, split_name):
    """Return one of: right, left, bilateral.

    Mimetic was recorded on the right face. V4.4 uses right/left mirroring and
    partial bilateralization to avoid a right-template shortcut and to better
    approximate real EEG recordings, where facial EMG can occur on either side
    or bilaterally.
    """
    if split_name == "train":
        bilateral_prob = float(cfg.get("BILATERAL_TRAIN_PROB", 0.0))
        mirror_prob = float(cfg.get("MIRROR_TRAIN_PROB", 0.0))
    else:
        bilateral_prob = float(cfg.get("BILATERAL_EVAL_PROB", 0.0))
        mirror_prob = float(cfg.get("MIRROR_EVAL_PROB", 0.0))

    if rng.random() < bilateral_prob:
        return "bilateral"
    return "left" if rng.random() < mirror_prob else "right"


def synthesize_one_window(clean_eeg, emg_win, muscles_str, cfg, rng, split_name):
    fs = cfg["TARGET_FS"]
    muscles = str(muscles_str).split("|")
    emg_mod = emg_win.copy().astype(np.float32)

    if cfg.get("APPLY_RANDOM_EMG_BAND_SHAPING", False):
        emg_band_low, emg_band_high = sample_emg_shape_band(cfg, rng)
        emg_mod = smooth_fft_band_shape(
            emg_mod,
            fs=fs,
            lowcut=emg_band_low,
            highcut=emg_band_high,
            transition_hz=cfg.get("EMG_BAND_SHAPE_TRANSITION_HZ", 3.0),
        )
    else:
        emg_band_low, emg_band_high = cfg["EMG_CACHE_BANDPASS"]

    for k in range(emg_mod.shape[0]):
        if rng.random() < cfg["SOURCE_SIGN_FLIP_PROB"]:
            emg_mod[k] *= -1.0
        emg_mod[k] *= float(rng.uniform(cfg["SOURCE_GAIN_RANGE"][0], cfg["SOURCE_GAIN_RANGE"][1]))
        if rng.random() < cfg["SOURCE_DROPOUT_PROB"]:
            emg_mod[k] *= float(rng.uniform(0.15, 0.45))

    laterality_mode = _choose_laterality_mode(cfg, rng, split_name)

    if laterality_mode == "right":
        A, active_idx = build_muscle_spatial_projection(
            cfg["CHANNEL_NAMES"], muscles, cfg, rng, mirror_left=False
        )
        artifact = A @ emg_mod
    elif laterality_mode == "left":
        A, active_idx = build_muscle_spatial_projection(
            cfg["CHANNEL_NAMES"], muscles, cfg, rng, mirror_left=True
        )
        artifact = A @ emg_mod
    else:
        A_r, active_r = build_muscle_spatial_projection(
            cfg["CHANNEL_NAMES"], muscles, cfg, rng, mirror_left=False
        )
        A_l, active_l = build_muscle_spatial_projection(
            cfg["CHANNEL_NAMES"], muscles, cfg, rng, mirror_left=True
        )

        main_lo, main_hi = cfg.get("BILATERAL_MAIN_SIDE_GAIN_RANGE", [0.70, 1.10])
        weak_lo, weak_hi = cfg.get("BILATERAL_WEAK_SIDE_GAIN_RANGE", [0.35, 0.85])
        g_main = float(rng.uniform(main_lo, main_hi))
        g_weak = float(rng.uniform(weak_lo, weak_hi))

        if rng.random() < 0.5:
            g_r, g_l = g_main, g_weak
        else:
            g_r, g_l = g_weak, g_main

        emg_left = _make_bilateral_side_variant(emg_mod, cfg, rng)
        artifact = g_r * (A_r @ emg_mod) + g_l * (A_l @ emg_left)
        active_idx = sorted(set(active_r).union(set(active_l)))

    target_snr_db = sample_snr_db(cfg, rng)
    if cfg["APPLY_ACTIVE_REGION_SNR"]:
        artifact = scale_artifact_by_active_snr(clean_eeg, artifact, target_snr_db, active_idx, cfg)
    else:
        lam = float(rms(clean_eeg) / (rms(artifact) * (10.0 ** (target_snr_db / 20.0)) + 1e-12))
        artifact = (artifact * lam).astype(np.float32)

    noisy = clean_eeg + artifact
    if cfg["APPLY_FINAL_NOISY_BANDPASS"]:
        low, high = cfg["FINAL_NOISY_BANDPASS"]
        noisy = apply_bandpass_channels(noisy, low, high, fs, order=5)
        artifact = noisy - clean_eeg

    clean_hp = bandpower_mean(clean_eeg, fs, cfg["HIGH_BAND"])
    noisy_hp = bandpower_mean(noisy, fs, cfg["HIGH_BAND"])
    burst_score = artifact_burst_score(artifact[active_idx])
    local_ratio = float(np.max(rms(artifact, axis=1) / (rms(clean_eeg, axis=1) + 1e-12)))
    actual_global_snr_db = snr_db_from_signal(clean_eeg, artifact)
    actual_active_snr_db = snr_db_from_signal(clean_eeg, artifact, active_idx)
    worst_channel_snr_db = min_channel_snr_db(clean_eeg, artifact)
    psd_peak_ratio, psd_mean_ratio = psd_ratio_stats(
        clean_eeg, artifact, fs, band=cfg.get("PSD_RATIO_BAND", [8.0, 40.0])
    )

    ok = True
    if cfg["ENABLE_QUALITY_CHECK"]:
        cond1 = noisy_hp >= clean_hp * cfg["HIGH_BAND_GAIN_MIN"]
        cond2 = burst_score >= cfg["BURST_SCORE_MIN"]
        cap = cfg["LOCAL_DOM_CAP_POS_SNR"] if target_snr_db > 0 else cfg["LOCAL_DOM_CAP_NEG_SNR"]
        cond3 = local_ratio <= cap
        if cfg.get("ENABLE_PSD_RATIO_QC", True):
            cond4 = (
                psd_peak_ratio <= cfg["ARTIFACT_PSD_PEAK_RATIO_MAX"]
                and psd_mean_ratio <= cfg["ARTIFACT_BANDPOWER_RATIO_MAX"]
            )
        else:
            cond4 = True
        ok = bool(cond1 and cond2 and cond3 and cond4)

    stats = {
        "snr_db": np.float32(target_snr_db),
        "actual_global_snr_db": np.float32(actual_global_snr_db),
        "actual_active_snr_db": np.float32(actual_active_snr_db),
        "worst_channel_snr_db": np.float32(worst_channel_snr_db),
        "burst_score": np.float32(burst_score),
        "high_band_clean": np.float32(clean_hp),
        "high_band_noisy": np.float32(noisy_hp),
        "local_dom_ratio": np.float32(local_ratio),
        "psd_peak_ratio": np.float32(psd_peak_ratio),
        "psd_mean_ratio": np.float32(psd_mean_ratio),
        "emg_band_low": np.float32(emg_band_low),
        "emg_band_high": np.float32(emg_band_high),
        "mirror_left": np.int32(1 if laterality_mode == "left" else 0),
        "bilateral": np.int32(1 if laterality_mode == "bilateral" else 0),
        "laterality_mode": laterality_mode,
        "quality_pass": np.int32(1 if ok else 0),
    }
    return noisy.astype(np.float32), artifact.astype(np.float32), ok, stats


def synthesize_split(clean_windows, clean_record_ids, emg_pool, cfg, split_name):
    if len(clean_windows) == 0:
        return None
    if len(emg_pool["emg_windows"]) == 0:
        raise ValueError(f"No EMG windows for split={split_name}")

    repeat = int(cfg["REPEAT_PER_CLEAN"][split_name])
    rng = np.random.default_rng(cfg["SEED"] + {"train": 0, "val": 1, "test": 2}[split_name])
    max_retry = int(cfg["QUALITY_MAX_RETRY"])

    N0 = len(clean_windows)
    N = N0 * repeat
    shape = (N, clean_windows.shape[1], clean_windows.shape[2])
    clean_all = np.zeros(shape, dtype=np.float32)
    noisy_all = np.zeros(shape, dtype=np.float32)

    quality_pass = np.zeros((N,), dtype=np.int32)
    retry_count = np.zeros((N,), dtype=np.int32)
    local_dom_ratio = np.zeros((N,), dtype=np.float32)

    out_i = 0
    for base_i in range(N0):
        clean = clean_windows[base_i]
        for _ in range(repeat):
            best_pack = None
            best_score = -1e18
            used_retry = max_retry
            for retry_idx in range(max_retry):
                j = int(rng.integers(0, len(emg_pool["emg_windows"])))
                emg_win = emg_pool["emg_windows"][j]
                muscles = emg_pool["muscle_names"][j]
                noisy, art, ok, stats = synthesize_one_window(clean, emg_win, muscles, cfg, rng, split_name)

                score = (
                    0.20 * float(stats["burst_score"])
                    - 0.25 * max(0.0, float(stats["local_dom_ratio"]) - 1.6)
                    - 0.05 * max(0.0, -float(stats["worst_channel_snr_db"]) - 8.0)
                )
                if score > best_score:
                    best_score = score
                    best_pack = (noisy, stats)
                    used_retry = retry_idx + 1
                if ok or not cfg["ENABLE_QUALITY_CHECK"]:
                    best_pack = (noisy, stats)
                    used_retry = retry_idx + 1
                    break

            noisy, stats = best_pack
            if cfg.get("STANDARDIZE_PAIR", False):
                clean_out, noisy_out = standardize_pair(clean, noisy)
            else:
                clean_out, noisy_out = clean, noisy
            clean_all[out_i] = clean_out
            noisy_all[out_i] = noisy_out
            quality_pass[out_i] = int(stats["quality_pass"])
            retry_count[out_i] = used_retry
            local_dom_ratio[out_i] = float(stats["local_dom_ratio"])
            out_i += 1

        if (base_i + 1) % 200 == 0 or (base_i + 1) == N0:
            pass_rate = float(np.mean(quality_pass[:out_i]))
            print(f"{split_name}: synthesized clean {base_i + 1}/{N0}, total={out_i}, quality_pass={pass_rate:.3f}")

    return {
        "clean": clean_all,
        "noisy": noisy_all,
        "quality_pass": quality_pass,
        "retry_count": retry_count,
        "local_dom_ratio": local_dom_ratio,
    }


# =========================================================
# Public dataset interfaces
# =========================================================
def _prepare_cfg(config: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
    cfg = _load_config(config)
    cfg["PURE_DATA_MAT"] = _require(cfg, "PURE_DATA_MAT", aliases=("EEG_path", "EEG_PATH"))
    cfg["MIMETIC_SOURCE"] = _require(cfg, "MIMETIC_SOURCE", aliases=("mimetic_source", "MIMETIC_ZIP"))

    # Normalize a few list-like fields to tuples where needed.
    for key in ["TRAIN_OFFSETS", "EVAL_OFFSETS", "EEG_BANDPASS", "EMG_CACHE_BANDPASS", "FINAL_NOISY_BANDPASS"]:
        if key in cfg:
            cfg[key] = _as_tuple(cfg[key])

    return cfg


def _build_numpy_arrays(cfg: Dict[str, Any]):
    print("========== LOAD SSED CLEAN EEG ==========")
    eeg_train, eeg_train_record_ids, eeg_val, eeg_val_record_ids, eeg_test, eeg_test_record_ids = load_ssed_clean_only(cfg)
    print("train clean raw:", eeg_train.shape)
    print("val clean raw:", eeg_val.shape)
    print("test clean raw:", eeg_test.shape)

    print("\n========== READ MIMETIC REAL FACIAL sEMG ==========")
    pool = build_mimetic_pool_in_memory(cfg)
    emg_train = get_emg_split(pool, cfg, "train")
    emg_val = get_emg_split(pool, cfg, "val")
    emg_test = get_emg_split(pool, cfg, "test")
    print("train emg:", emg_train["emg_windows"].shape)
    print("val emg:", emg_val["emg_windows"].shape)
    print("test emg:", emg_test["emg_windows"].shape)

    print("\n========== SYNTHESIZE IN MEMORY ==========")
    train_data = synthesize_split(eeg_train, eeg_train_record_ids, emg_train, cfg, "train")
    val_data = synthesize_split(eeg_val, eeg_val_record_ids, emg_val, cfg, "val")
    test_data = synthesize_split(eeg_test, eeg_test_record_ids, emg_test, cfg, "test")

    EEG_train_data = train_data["clean"].astype(np.float32)
    NOS_train_data = train_data["noisy"].astype(np.float32)
    EEG_val_data = val_data["clean"].astype(np.float32)
    NOS_val_data = val_data["noisy"].astype(np.float32)
    EEG_test_data = test_data["clean"].astype(np.float32)
    NOS_test_data = test_data["noisy"].astype(np.float32)

    EEG_train_data, NOS_train_data = _limit_samples(EEG_train_data, NOS_train_data, cfg.get("max_train_samples"))
    EEG_val_data, NOS_val_data = _limit_samples(EEG_val_data, NOS_val_data, cfg.get("max_val_samples"))
    EEG_test_data, NOS_test_data = _limit_samples(EEG_test_data, NOS_test_data, cfg.get("max_test_samples"))

    return EEG_train_data, NOS_train_data, EEG_val_data, NOS_val_data, EEG_test_data, NOS_test_data


def get_SSED_EMG_dataset(config: Union[str, Dict[str, Any]]):
    """
    Build SSED + Mimetic real facial sEMG V4.4 dataset in memory.

    Args:
        config: dict loaded by main.py from config YAML, or a YAML path.

    Returns:
        train_set, val_set, test_set, each TensorDataset(clean, noisy).
    """
    cfg = _prepare_cfg(config)

    EEG_train_data, NOS_train_data, EEG_val_data, NOS_val_data, EEG_test_data, NOS_test_data = _build_numpy_arrays(cfg)

    print("train clean:", EEG_train_data.shape, "train noisy:", NOS_train_data.shape)
    print("val clean:", EEG_val_data.shape, "val noisy:", NOS_val_data.shape)
    print("test clean:", EEG_test_data.shape, "test noisy:", NOS_test_data.shape)

    X_train = torch.FloatTensor(NOS_train_data)
    y_train = torch.FloatTensor(EEG_train_data)

    X_val = torch.FloatTensor(NOS_val_data)
    y_val = torch.FloatTensor(EEG_val_data)

    X_test = torch.FloatTensor(NOS_test_data)
    y_test = torch.FloatTensor(EEG_test_data)

    train_set = TensorDataset(y_train, X_train)
    val_set = TensorDataset(y_val, X_val)
    test_set = TensorDataset(y_test, X_test)

    return train_set, val_set, test_set


def get_SSED_MultiChannel_dataset(config: Union[str, Dict[str, Any]]):
    return get_SSED_EMG_dataset(config)


def get_SSED_MultiChannel_EMG_dataset(config: Union[str, Dict[str, Any]]):
    return get_SSED_EMG_dataset(config)
