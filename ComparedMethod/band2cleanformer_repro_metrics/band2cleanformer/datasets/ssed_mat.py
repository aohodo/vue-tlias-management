"""
SSED .mat loader compatible with the user's existing code style.

The returned TensorDataset order is always (clean, noisy). The model-side
adapter handles [B, 19, 512] directly, so no dataset-code modification is needed.
"""
import numpy as np
import scipy.io
from scipy.signal import butter, filtfilt, resample
import torch
from torch.utils.data import TensorDataset


CHANNEL_NAMES_19 = [
    "FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz",
]


def resample_signal(signal, original_fs, target_fs):
    if original_fs == target_fs:
        return signal.astype(np.float32)
    num_samples = int(signal.shape[1] * target_fs / original_fs)
    out = np.zeros((signal.shape[0], num_samples), dtype=np.float32)
    for c in range(signal.shape[0]):
        out[c] = resample(signal[c], num_samples)
    return out


def standardize_pair(clean, noisy, eps=1e-8):
    clean = clean.astype(np.float32)
    noisy = noisy.astype(np.float32)
    clean = clean - np.mean(clean)
    noisy = noisy - np.mean(noisy)
    std = max(float(np.std(noisy)), eps)
    return (clean / std).astype(np.float32), (noisy / std).astype(np.float32)


def filter_eeg(eeg, f1=0.5, f2=40.0, fs=256):
    nyq = fs / 2.0
    f2 = min(float(f2), nyq - 1e-3)
    b, a = butter(5, [float(f1) / nyq, f2 / nyq], btype="bandpass")
    return filtfilt(b, a, eeg).astype(np.float32)


def preprocess_record(reference, data_artifact, original_fs=200, target_fs=256, do_resample=True,
                      filter_low=0.5, filter_high=40.0, do_filter=True):
    reference = reference.astype(np.float32)
    data_artifact = data_artifact.astype(np.float32)
    if do_resample:
        reference = resample_signal(reference, original_fs, target_fs)
        data_artifact = resample_signal(data_artifact, original_fs, target_fs)
    if do_filter:
        for c in range(reference.shape[0]):
            reference[c] = filter_eeg(reference[c], f1=filter_low, f2=filter_high, fs=target_fs)
            data_artifact[c] = filter_eeg(data_artifact[c], f1=filter_low, f2=filter_high, fs=target_fs)
    return reference.astype(np.float32), data_artifact.astype(np.float32)


def segment_record(reference, data_artifact, segment_len=512, stride=256, offsets=(0,)):
    assert reference.shape == data_artifact.shape
    channels, length = reference.shape
    clean_windows, noisy_windows = [], []

    if length < segment_len:
        pad_len = segment_len - length
        reference = np.concatenate([reference, np.zeros((channels, pad_len), dtype=np.float32)], axis=1)
        data_artifact = np.concatenate([data_artifact, np.zeros((channels, pad_len), dtype=np.float32)], axis=1)
        clean_win, noisy_win = standardize_pair(reference, data_artifact)
        clean_windows.append(clean_win)
        noisy_windows.append(noisy_win)
    else:
        seen = set()
        for offset in offsets:
            for start in range(int(offset), length - segment_len + 1, stride):
                if start in seen:
                    continue
                seen.add(start)
                clean_win = reference[:, start:start + segment_len]
                noisy_win = data_artifact[:, start:start + segment_len]
                clean_win, noisy_win = standardize_pair(clean_win, noisy_win)
                clean_windows.append(clean_win)
                noisy_windows.append(noisy_win)

    return np.stack(clean_windows).astype(np.float32), np.stack(noisy_windows).astype(np.float32)


def random_split_sim_ids(person_num=54, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42):
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    rng = np.random.default_rng(seed)
    ids = np.arange(person_num)
    rng.shuffle(ids)
    train_num = int(round(person_num * train_ratio))
    val_num = int(round(person_num * val_ratio))
    if train_num + val_num >= person_num:
        val_num = max(1, val_num - 1)
    train_id = np.sort(ids[:train_num])
    val_id = np.sort(ids[train_num:train_num + val_num])
    test_id = np.sort(ids[train_num + val_num:])
    return train_id, val_id, test_id


def parse_offsets(value, default):
    if value is None:
        return tuple(default)
    if isinstance(value, (list, tuple)):
        return tuple(int(v) for v in value)
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return tuple(default)
        return tuple(int(v.strip()) for v in value.split(","))
    return tuple(default)


def _drop_mat_meta(d):
    return {k: v for k, v in d.items() if k not in ["__header__", "__version__", "__globals__"]}


def build_split(data_signals, noisy_artifact, id_list, original_fs=200, target_fs=256,
                segment_len=512, stride=256, offsets=(0,), do_resample=True,
                filter_low=0.5, filter_high=40.0, do_filter=True):
    clean_all, noisy_all = [], []
    for n in id_list:
        sim_id = int(n) + 1
        clean_key = f"sim{sim_id}_resampled"
        noisy_key = f"sim{sim_id}_con"
        if clean_key not in data_signals:
            raise KeyError(f"clean mat missing key: {clean_key}")
        if noisy_key not in noisy_artifact:
            raise KeyError(f"noisy mat missing key: {noisy_key}")
        reference = data_signals[clean_key]
        data_artifact = noisy_artifact[noisy_key]
        reference, data_artifact = preprocess_record(
            reference, data_artifact,
            original_fs=original_fs,
            target_fs=target_fs,
            do_resample=do_resample,
            filter_low=filter_low,
            filter_high=filter_high,
            do_filter=do_filter,
        )
        clean_wins, noisy_wins = segment_record(
            reference, data_artifact,
            segment_len=segment_len,
            stride=stride,
            offsets=offsets,
        )
        clean_all.append(clean_wins)
        noisy_all.append(noisy_wins)
    return np.concatenate(clean_all, axis=0).astype(np.float32), np.concatenate(noisy_all, axis=0).astype(np.float32)


def load_ssed_arrays(config):
    data_signals = _drop_mat_meta(scipy.io.loadmat(config["EEG_path"]))
    noisy_artifact = _drop_mat_meta(scipy.io.loadmat(config["noise_path"]))

    seed = int(config.get("split_seed", 42))
    train_ratio = float(config.get("train_ratio", 0.8))
    val_ratio = float(config.get("val_ratio", 0.1))
    test_ratio = float(config.get("test_ratio", 0.1))
    segment_len = int(config.get("seq_len", 512))
    stride_train = int(config.get("stride_train", 256))
    stride_eval = int(config.get("stride_eval", 256))
    train_offsets = parse_offsets(config.get("train_offsets", None), default=(0, 64, 128, 192))
    eval_offsets = parse_offsets(config.get("eval_offsets", None), default=(0,))
    original_fs = int(config.get("original_fs", 200))
    target_fs = int(config.get("target_fs", 256))
    do_resample = bool(config.get("do_resample", True))
    do_filter = bool(config.get("do_filter", True))
    filter_low = float(config.get("filter_low", 0.5))
    filter_high = float(config.get("filter_high", 40.0))
    person_num = int(config.get("person_num", 54))

    train_id, val_id, test_id = random_split_sim_ids(
        person_num=person_num,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    print("========== Random Sim-Level Split ==========")
    print("seed:", seed)
    print("train_id:", train_id + 1)
    print("val_id:  ", val_id + 1)
    print("test_id: ", test_id + 1)
    print("train_offsets:", train_offsets)
    print("eval_offsets:", eval_offsets)
    print("filter:", (filter_low, filter_high), "do_filter:", do_filter)

    build_kwargs = dict(
        original_fs=original_fs,
        target_fs=target_fs,
        segment_len=segment_len,
        do_resample=do_resample,
        filter_low=filter_low,
        filter_high=filter_high,
        do_filter=do_filter,
    )
    train_c, train_n = build_split(data_signals, noisy_artifact, train_id, stride=stride_train, offsets=train_offsets, **build_kwargs)
    val_c, val_n = build_split(data_signals, noisy_artifact, val_id, stride=stride_eval, offsets=eval_offsets, **build_kwargs)
    test_c, test_n = build_split(data_signals, noisy_artifact, test_id, stride=stride_eval, offsets=eval_offsets, **build_kwargs)

    print("========== SSED Dataset Shapes ==========")
    print("train clean/noisy:", train_c.shape, train_n.shape)
    print("val clean/noisy:  ", val_c.shape, val_n.shape)
    print("test clean/noisy: ", test_c.shape, test_n.shape)
    return train_c, train_n, val_c, val_n, test_c, test_n


def get_SSED_MultiChannel_dataset(config):
    train_c, train_n, val_c, val_n, test_c, test_n = load_ssed_arrays(config)
    return (
        TensorDataset(torch.from_numpy(train_c).float(), torch.from_numpy(train_n).float()),
        TensorDataset(torch.from_numpy(val_c).float(), torch.from_numpy(val_n).float()),
        TensorDataset(torch.from_numpy(test_c).float(), torch.from_numpy(test_n).float()),
    )


def get_SSED_EOG_dataset(config):
    return get_SSED_MultiChannel_dataset(config)


def get_SSED_EMG_dataset(config):
    return get_SSED_MultiChannel_dataset(config)
