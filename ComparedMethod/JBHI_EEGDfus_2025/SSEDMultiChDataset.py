# FP1, FP2, F3, F4, C3, C4, P3, P4, O1, O2, F7, F8, T3, T4, T5, T6, Fz, Cz, Pz。这些电极按 10–20 International System 放置。


import scipy
import numpy as np
from scipy.signal import butter, filtfilt, resample
from sklearn.model_selection import KFold
import torch 
from torch.utils.data import TensorDataset, Subset


def resample_signal(signal, original_fs, target_fs):
    if original_fs == target_fs:
        return signal
    num_samples = int(signal.shape[1] * target_fs / original_fs)
    out = np.zeros((signal.shape[0], num_samples), dtype=np.float32)
    for c in range(signal.shape[0]):
        out[c] = resample(signal[c], num_samples)
    return out

def DivideDataset(person_num=54):
    x = np.arange(person_num)
    kf = KFold(n_splits=10, shuffle=False)
    train_list, val_list, test_list = [], [], []
    for train_index, test_index in kf.split(x):
        val_num = max(1, int(person_num * 0.1))
        val_list.append(train_index[:val_num])
        train_list.append(train_index[val_num:])
        test_list.append(test_index)
    return train_list, val_list, test_list

def standardize_pair(clean, noisy, eps=1e-8):
    clean = clean.astype(np.float32)
    noisy = noisy.astype(np.float32)

    clean = clean - np.mean(clean)
    noisy = noisy - np.mean(noisy)

    std = np.std(noisy)
    std = max(std, eps)

    clean = clean / std
    noisy = noisy / std
    return clean, noisy

def Filter_EEG(eeg, f1=0.5, f2=40, fs=256):
    b, a = butter(5, [f1 / fs * 2, f2 / fs * 2], btype='bandpass')
    return filtfilt(b, a, eeg).astype(np.float32)

def preprocess_record(reference, data_artifact, original_fs=200, target_fs=256, do_resample=True):
    if do_resample:
        reference = resample_signal(reference, original_fs, target_fs)
        data_artifact = resample_signal(data_artifact, original_fs, target_fs)

    for c in range(reference.shape[0]):
        reference[c] = Filter_EEG(reference[c], fs=target_fs)
        data_artifact[c] = Filter_EEG(data_artifact[c], fs=target_fs)

    return reference, data_artifact

def segment_record(reference, data_artifact, segment_len=512, stride=256, offsets=(0,)):
    """
    输入: [C, T]
    输出: [N, C, segment_len]
    """
    assert reference.shape == data_artifact.shape
    C, T = reference.shape

    clean_windows = []
    noisy_windows = []

    if T < segment_len:
        pad_len = segment_len - T
        reference = np.concatenate([reference, np.zeros((C, pad_len), dtype=np.float32)], axis=1)
        data_artifact = np.concatenate([data_artifact, np.zeros((C, pad_len), dtype=np.float32)], axis=1)
        clean_win, noisy_win = standardize_pair(reference, data_artifact)
        clean_windows.append(clean_win)
        noisy_windows.append(noisy_win)
    else:
        seen = set()
        for offset in offsets:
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

    clean_windows = np.stack(clean_windows, axis=0)
    noisy_windows = np.stack(noisy_windows, axis=0)
    return clean_windows, noisy_windows

def build_split(data_signals, noisy_artifact, id_list,
                original_fs=200, target_fs=256,
                segment_len=512, stride=256, offsets=(0,),
                do_resample=True):
    clean_all = []
    noisy_all = []

    for n in id_list:
        n = n + 1
        reference = data_signals[f'sim{n}_resampled']
        data_artifact = noisy_artifact[f'sim{n}_con']

        reference, data_artifact = preprocess_record(
            reference, data_artifact,
            original_fs=original_fs, target_fs=target_fs,
            do_resample=do_resample
        )

        clean_wins, noisy_wins = segment_record(
            reference, data_artifact,
            segment_len=segment_len,
            stride=stride,
            offsets=offsets
        )

        clean_all.append(clean_wins)
        noisy_all.append(noisy_wins)

    clean_all = np.concatenate(clean_all, axis=0)
    noisy_all = np.concatenate(noisy_all, axis=0)
    return clean_all, noisy_all

def LoadEEGData_2s_v3(EEG_path, NOS_path, fold,
                      original_fs=200, target_fs=256,
                      segment_len=512,
                      stride_train=256, stride_eval=256,
                      train_offsets=(0,), eval_offsets=(0,),
                      do_resample=True):
    data_signals = scipy.io.loadmat(EEG_path)
    noisy_artifact = scipy.io.loadmat(NOS_path)

    for k in ['__header__', '__version__', '__globals__']:
        if k in data_signals:
            del data_signals[k]
        if k in noisy_artifact:
            del noisy_artifact[k]

    train_list, val_list, test_list = DivideDataset(person_num=54)
    train_id, val_id, test_id = train_list[fold], val_list[fold], test_list[fold]

    EEG_train_data, NOS_train_data = build_split(
        data_signals, noisy_artifact, train_id,
        original_fs, target_fs, segment_len,
        stride_train, train_offsets, do_resample
    )
    EEG_val_data, NOS_val_data = build_split(
        data_signals, noisy_artifact, val_id,
        original_fs, target_fs, segment_len,
        stride_eval, eval_offsets, do_resample
    )
    EEG_test_data, NOS_test_data = build_split(
        data_signals, noisy_artifact, test_id,
        original_fs, target_fs, segment_len,
        stride_eval, eval_offsets, do_resample
    )

    return EEG_train_data, NOS_train_data, EEG_val_data, NOS_val_data, EEG_test_data, NOS_test_data

def get_SSED_MultiChannel_dataset(config):
    
    """
    构建训练/验证/测试 DataLoader，基于给定配置参数。

    Args:
        config (dict): 包含 file_path, combin_num, train_per, noise_type, snr_range, batch_size 等参数。

    Returns:
        train_dataset, val_dataset, test_dataset
    """
    # === 1. 创建数据集对象并生成数据 ===
    print(config)
    noise_path = config['noise_path']
    eeg_path = config['EEG_path']

    EEG_train_data, NOS_train_data, EEG_val_data, NOS_val_data, EEG_test_data, NOS_test_data = \
        LoadEEGData_2s_v3(
            eeg_path, noise_path, fold=1,
            original_fs=200, target_fs=256,
            segment_len=512,
            stride_train=256,
            stride_eval=256,
            train_offsets=(0, 128),   # 训练集双offset，接近翻倍
            eval_offsets=(0,),        # 验证/测试不扩
            do_resample=True
        )
    '''
    print("train clean:", EEG_train_data.shape)
    print("train noisy:", NOS_train_data.shape)
    print("val clean:", EEG_val_data.shape) 注意下这个Diffusion,clean是x，noise是y
    print("test clean:", EEG_test_data.shape)
    '''
    
        
    X_train = torch.FloatTensor(NOS_train_data)
    y_train = torch.FloatTensor(EEG_train_data)
    X_val = torch.FloatTensor(NOS_val_data)
    y_val = torch.FloatTensor(EEG_val_data)
    X_test = torch.FloatTensor(NOS_test_data)
    y_test = torch.FloatTensor(EEG_test_data)
    
    
    train_set = TensorDataset(y_train, X_train) #注意Diffusion的写法问题，不然变成反向了
    val_set = TensorDataset(y_val,X_val) #干净：脏 这个键值对
    test_set = TensorDataset(y_test, X_test)
    return train_set,val_set,test_set
##应该是没问题了，导入数据集
    

