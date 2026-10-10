# FP1, FP2, F3, F4, C3, C4, P3, P4, O1, O2, F7, F8, T3, T4, T5, T6, Fz, Cz, Pz
# 19 channels, 10-20 International System

import scipy
import numpy as np
from scipy.signal import butter, filtfilt, resample
import torch
from torch.utils.data import TensorDataset


def resample_signal(signal, original_fs, target_fs):
    """
    signal: [C, T]
    """
    if original_fs == target_fs:
        return signal.astype(np.float32)

    num_samples = int(signal.shape[1] * target_fs / original_fs)
    out = np.zeros((signal.shape[0], num_samples), dtype=np.float32)

    for c in range(signal.shape[0]):
        out[c] = resample(signal[c], num_samples)

    return out


def standardize_pair(clean, noisy, eps=1e-8):
    """
    对每个 window 做 pair-wise 标准化。

    clean 和 noisy 先分别去均值；
    然后都除以 noisy 的 std。
    这样 noisy 的尺度固定，clean/noisy 保持同一比例。
    """
    clean = clean.astype(np.float32)
    noisy = noisy.astype(np.float32)

    clean = clean - np.mean(clean)
    noisy = noisy - np.mean(noisy)

    std = np.std(noisy)
    std = max(std, eps)

    clean = clean / std
    noisy = noisy / std

    return clean.astype(np.float32), noisy.astype(np.float32)


def Filter_EEG(eeg, f1=0.5, f2=40, fs=256):
    b, a = butter(5, [f1 / fs * 2, f2 / fs * 2], btype="bandpass")
    return filtfilt(b, a, eeg).astype(np.float32)


def preprocess_record(reference, data_artifact,
                      original_fs=200,
                      target_fs=256,
                      do_resample=True):
    """
    reference: clean EEG, [C, T]
    data_artifact: contaminated EEG, [C, T]
    """
    reference = reference.astype(np.float32)
    data_artifact = data_artifact.astype(np.float32)

    if do_resample:
        reference = resample_signal(reference, original_fs, target_fs)
        data_artifact = resample_signal(data_artifact, original_fs, target_fs)

    for c in range(reference.shape[0]):
        reference[c] = Filter_EEG(reference[c], fs=target_fs)
        data_artifact[c] = Filter_EEG(data_artifact[c], fs=target_fs)

    return reference.astype(np.float32), data_artifact.astype(np.float32)


def segment_record(reference,
                   data_artifact,
                   segment_len=512,
                   stride=256,
                   offsets=(0,)):
    """
    输入:
        reference: [C, T]
        data_artifact: [C, T]

    输出:
        clean_windows: [N, C, segment_len]
        noisy_windows: [N, C, segment_len]
    """
    assert reference.shape == data_artifact.shape

    C, T = reference.shape

    clean_windows = []
    noisy_windows = []

    if T < segment_len:
        pad_len = segment_len - T

        reference = np.concatenate(
            [reference, np.zeros((C, pad_len), dtype=np.float32)],
            axis=1
        )

        data_artifact = np.concatenate(
            [data_artifact, np.zeros((C, pad_len), dtype=np.float32)],
            axis=1
        )

        clean_win, noisy_win = standardize_pair(reference, data_artifact)
        clean_windows.append(clean_win)
        noisy_windows.append(noisy_win)

    else:
        seen = set()

        for offset in offsets:
            offset = int(offset)

            for start in range(offset, T - segment_len + 1, stride):
                if start in seen:
                    continue

                seen.add(start)

                end = start + segment_len

                clean_win = reference[:, start:end]
                noisy_win = data_artifact[:, start:end]

                clean_win, noisy_win = standardize_pair(clean_win, noisy_win)

                clean_windows.append(clean_win)
                noisy_windows.append(noisy_win)

    clean_windows = np.stack(clean_windows, axis=0).astype(np.float32)
    noisy_windows = np.stack(noisy_windows, axis=0).astype(np.float32)

    return clean_windows, noisy_windows


def random_split_sim_ids(person_num=54,
                         train_ratio=0.8,
                         val_ratio=0.1,
                         test_ratio=0.1,
                         seed=42):
    """
    按 sim id 随机划分 train / val / test。

    注意：
    这里不是窗口级随机，而是 sim 级随机。
    这样可以避免同一个 sim 的相邻窗口同时出现在 train 和 test 中。
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    rng = np.random.default_rng(seed)

    ids = np.arange(person_num)
    rng.shuffle(ids)

    train_num = int(round(person_num * train_ratio))
    val_num = int(round(person_num * val_ratio))

    # 保证 test 至少有 1 个
    if train_num + val_num >= person_num:
        val_num = max(1, val_num - 1)

    train_id = ids[:train_num]
    val_id = ids[train_num:train_num + val_num]
    test_id = ids[train_num + val_num:]

    train_id = np.sort(train_id)
    val_id = np.sort(val_id)
    test_id = np.sort(test_id)

    return train_id, val_id, test_id


def build_split(data_signals,
                noisy_artifact,
                id_list,
                original_fs=200,
                target_fs=256,
                segment_len=512,
                stride=256,
                offsets=(0,),
                do_resample=True):
    clean_all = []
    noisy_all = []

    for n in id_list:
        sim_id = int(n) + 1

        reference = data_signals[f"sim{sim_id}_resampled"]
        data_artifact = noisy_artifact[f"sim{sim_id}_con"]

        reference, data_artifact = preprocess_record(
            reference,
            data_artifact,
            original_fs=original_fs,
            target_fs=target_fs,
            do_resample=do_resample
        )

        clean_wins, noisy_wins = segment_record(
            reference,
            data_artifact,
            segment_len=segment_len,
            stride=stride,
            offsets=offsets
        )

        clean_all.append(clean_wins)
        noisy_all.append(noisy_wins)

    clean_all = np.concatenate(clean_all, axis=0).astype(np.float32)
    noisy_all = np.concatenate(noisy_all, axis=0).astype(np.float32)

    return clean_all, noisy_all


def parse_offsets(value, default):
    """
    YAML 里可以写:
        train_offsets: [0, 64, 128, 192]

    如果没写，就用 default。
    """
    if value is None:
        return tuple(default)

    if isinstance(value, (list, tuple)):
        return tuple(int(v) for v in value)

    if isinstance(value, str):
        value = value.strip()
        if value == "":
            return tuple(default)
        return tuple(int(v.strip()) for v in value.split(","))

    return tuple(default)


def LoadEEGData_2s_random(EEG_path,
                          NOS_path,
                          original_fs=200,
                          target_fs=256,
                          segment_len=512,
                          stride_train=256,
                          stride_eval=256,
                          train_offsets=(0, 64, 128, 192),
                          eval_offsets=(0,),
                          do_resample=True,
                          seed=42,
                          train_ratio=0.8,
                          val_ratio=0.1,
                          test_ratio=0.1,
                          person_num=54):
    data_signals = scipy.io.loadmat(EEG_path)
    noisy_artifact = scipy.io.loadmat(NOS_path)

    for k in ["__header__", "__version__", "__globals__"]:
        if k in data_signals:
            del data_signals[k]
        if k in noisy_artifact:
            del noisy_artifact[k]

    train_id, val_id, test_id = random_split_sim_ids(
        person_num=person_num,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed
    )

    print("========== Random Sim-Level Split ==========")
    print("seed:", seed)
    print("train_id:", train_id + 1)
    print("val_id:  ", val_id + 1)
    print("test_id: ", test_id + 1)
    print("train_offsets:", train_offsets)
    print("eval_offsets:", eval_offsets)
    print("stride_train:", stride_train)
    print("stride_eval:", stride_eval)

    EEG_train_data, NOS_train_data = build_split(
        data_signals,
        noisy_artifact,
        train_id,
        original_fs=original_fs,
        target_fs=target_fs,
        segment_len=segment_len,
        stride=stride_train,
        offsets=train_offsets,
        do_resample=do_resample
    )

    EEG_val_data, NOS_val_data = build_split(
        data_signals,
        noisy_artifact,
        val_id,
        original_fs=original_fs,
        target_fs=target_fs,
        segment_len=segment_len,
        stride=stride_eval,
        offsets=eval_offsets,
        do_resample=do_resample
    )

    EEG_test_data, NOS_test_data = build_split(
        data_signals,
        noisy_artifact,
        test_id,
        original_fs=original_fs,
        target_fs=target_fs,
        segment_len=segment_len,
        stride=stride_eval,
        offsets=eval_offsets,
        do_resample=do_resample
    )

    print("========== Dataset Shapes ==========")
    print("train clean:", EEG_train_data.shape)
    print("train noisy:", NOS_train_data.shape)
    print("val clean:  ", EEG_val_data.shape)
    print("val noisy:  ", NOS_val_data.shape)
    print("test clean: ", EEG_test_data.shape)
    print("test noisy: ", NOS_test_data.shape)

    return (
        EEG_train_data,
        NOS_train_data,
        EEG_val_data,
        NOS_val_data,
        EEG_test_data,
        NOS_test_data
    )


def get_SSED_MultiChannel_dataset(config):
    """
    返回:
        train_set, val_set, test_set

    每个样本返回:
        clean, noisy

    即:
        for clean_eeg, noised_eeg in loader:
            ...
    """
    print(config)

    noise_path = config["noise_path"]
    eeg_path = config["EEG_path"]

    seed = int(config.get("split_seed", 42))

    train_ratio = float(config.get("train_ratio", 0.8))
    val_ratio = float(config.get("val_ratio", 0.1))
    test_ratio = float(config.get("test_ratio", 0.1))

    segment_len = int(config.get("seq_len", 512))
    original_fs = int(config.get("original_fs", 200))
    target_fs = int(config.get("sample_rate", config.get("target_fs", 256)))
    do_resample = bool(config.get("do_resample", True))
    person_num = int(config.get("person_num", 54))

    stride_train = int(config.get("stride_train", 256))
    stride_eval = int(config.get("stride_eval", 256))

    # 默认训练集 4 个 offset，数据量约为原来双 offset 的 2 倍
    train_offsets = parse_offsets(
        config.get("train_offsets", None),
        default=(0, 64, 128, 192)
    )

    eval_offsets = parse_offsets(
        config.get("eval_offsets", None),
        default=(0,)
    )

    EEG_train_data, NOS_train_data, EEG_val_data, NOS_val_data, EEG_test_data, NOS_test_data = \
        LoadEEGData_2s_random(
            eeg_path,
            noise_path,
            original_fs=original_fs,
            target_fs=target_fs,
            segment_len=segment_len,
            stride_train=stride_train,
            stride_eval=stride_eval,
            train_offsets=train_offsets,
            eval_offsets=eval_offsets,
            do_resample=True,
            seed=seed,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            person_num=person_num
        )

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