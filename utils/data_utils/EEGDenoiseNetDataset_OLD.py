import numpy as np
import torch 
import torch.nn as nn 
from torch.utils.data import TensorDataset,Subset
import numpy as np
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
import os

def get_rms(records, multi_channels):
    """
    均方根值 反映的是有效值而不是平均值
    """
    if multi_channels == 1:
        n = records.shape[0]
        rms = 0
        for i in range(n):
            rms_t = np.sum([records[i]**2]) / len(records[i])
            rms = rms + rms_t
        return rms / n

    if multi_channels == 0:
        rms = np.sum([records**2]) / len(records)
        return rms
        
def get_SNR(signal, noisy):
    snr = 10 * np.log10(signal / noisy)
    return snr

def random_signal(signal, combin_num):
    random_result = []
    for i in range(combin_num):
        random_num = np.random.permutation(signal.shape[0])
        shuffled_dataset = signal[random_num, :]
        shuffled_dataset = shuffled_dataset.reshape(signal.shape[0], signal.shape[1])
        random_result.append(shuffled_dataset)
    random_result = np.array(random_result)
    return random_result

# def prepare_data(file_path, combin_num, train_per, noise_type, snr_range):
#     # ======== 1. 数据读取路径与文件加载 ========
#     file_location = file_path  # <<< 修改为你的本地路径 >>>
#     if noise_type == 'EOG':
#         EEG_all = np.load(file_location + 'EEG_all_epochs.npy')
#         noise_all = np.load(file_location + 'EOG_all_epochs.npy')
#     elif noise_type == 'EMG':
#         EEG_all = np.load(file_location + 'EEG_all_epochs.npy')
#         noise_all = np.load(file_location + 'EMG_all_epochs.npy')

#     # ======== 2. 数据随机重排（单次组合） ========
#     EEG_all_random = np.squeeze(random_signal(signal=EEG_all, combin_num=1))
#     noise_all_random = np.squeeze(random_signal(signal=noise_all, combin_num=1))

#     # ======== 3. 样本对齐处理（重用/截断） ========
#     if noise_type == 'EMG':
#         reuse_num = noise_all_random.shape[0] - EEG_all_random.shape[0]
#         EEG_reuse = EEG_all_random[0:reuse_num, :]
#         EEG_all_random = np.vstack([EEG_reuse, EEG_all_random])
#         print('EEG segments after reuse:', EEG_all_random.shape[0])

#     elif noise_type == 'EOG':
#         EEG_all_random = EEG_all_random[0:noise_all_random.shape[0]]
#         print('EEG segments after drop:', EEG_all_random.shape[0])

#     # ======== 4. 划分训练/测试集 ========
#     timepoint = noise_all_random.shape[1]
#     total_samples = EEG_all_random.shape[0]
#     train_num = round(train_per * total_samples)
#     test_num = total_samples - train_num

#     train_eeg = EEG_all_random[0:train_num, :]
#     test_eeg = EEG_all_random[train_num:train_num + test_num, :]

#     train_noise = noise_all_random[0:train_num, :]
#     test_noise = noise_all_random[train_num:train_num + test_num, :]

#     # ======== 5. 生成组合样本（重复拼接） ========
#     EEG_train = random_signal(train_eeg, combin_num).reshape(combin_num * train_num, timepoint)
#     NOISE_train = random_signal(train_noise, combin_num).reshape(combin_num * train_num, timepoint)

#     EEG_test = random_signal(test_eeg, combin_num).reshape(combin_num * test_num, timepoint)
#     NOISE_test = random_signal(test_noise, combin_num).reshape(combin_num * test_num, timepoint)

#     print("EEG_train shape:", EEG_train.shape)
#     print("NOISE_train shape:", NOISE_train.shape)

#     # ======== 6. 初始化输出容器 ========
#     sn_train = []
#     eeg_train = []
#     all_sn_test = []
#     all_eeg_test = []

#     # ======== 7. 生成训练集 SNR 值（单位：dB） ========
#     SNR_train_dB = np.random.uniform(snr_range[0], snr_range[1], EEG_train.shape[0])
#     print("SNR_train_dB shape:", SNR_train_dB.shape)
    
#     # 计算线性比例 SNR（从 dB 转换）
#     SNR_train = np.sqrt(10 ** (0.1 * SNR_train_dB))
#     for i in range(EEG_train.shape[0]):
#         noise = preprocessing.scale(NOISE_train[i])
#         EEG = preprocessing.scale(EEG_train[i])
#         coe = get_rms(EEG, 0) / (get_rms(noise, 0) * SNR_train[i])
#         noise = noise * coe
#         signal_noise = EEG + noise
#         sn_train.append(signal_noise)
#         eeg_train.append(EEG)

#     SNR_test_dB = np.linspace(snr_range[0], snr_range[1], num=(11)) #原来-7.0到2.0
#     SNR_test = np.sqrt(10 ** (0.1 * (SNR_test_dB)))

#     for i in range(11):

#         sn_test = []
#         eeg_test = []

#         for j in range(EEG_test.shape[0]):
#             noise = preprocessing.scale(NOISE_test[j])
#             EEG = preprocessing.scale(EEG_test[j])

#             coe = get_rms(EEG, 0) / (get_rms(noise, 0) * SNR_test[i])
#             noise = noise * coe
#             signal_noise = EEG + noise

#             sn_test.append(signal_noise)
#             eeg_test.append(EEG)

#         sn_test = np.array(sn_test)
#         eeg_test = np.array(eeg_test)

#         all_sn_test.append(sn_test)
#         all_eeg_test.append(eeg_test)

#         X_train = np.array(sn_train)
#         y_train = np.array(eeg_train)

#         X_test = np.array(all_sn_test)
#         y_test = np.array(all_eeg_test)

#         X_train = np.expand_dims(X_train, axis=1)
#         y_train = np.expand_dims(y_train, axis=1)

#         X_test = np.expand_dims(X_test, axis=2)
#         y_test = np.expand_dims(y_test, axis=2)

#         # X_test = X_test.reshape(-1, 1, X_test.shape[-1])
#         # y_test = y_test.reshape(-1, 1, y_test.shape[-1])

#     # np.save('./data/data_for_test/X_test.npy', X_test)
#     # np.save('./data/data_for_test/y_test.npy', y_test)

#     Dataset = [X_train, y_train, X_test, y_test]

#     print('Dataset ready to use.')
#     return Dataset

# #file_path, combin_num, train_per, noise_type, snr_range
# def get_EEGNDenoiseNet_dataset(config):
#     """
#     构建训练/验证/测试 DataLoader，基于给定配置参数。

#     Args:
#         config (dict): 包含 file_path, combin_num, train_per, noise_type, snr_range, batch_size 等参数。

#     Returns:
#         train_dataset, val_dataset, test_dataset
#     """
#     # === 1. 创建数据集对象并生成数据 ===
#     X_train, y_train, X_test, y_test = prepare_data(
#         file_path=config['file_path'],
#         noise_type=config['noise_type'],
#         snr_range=config['snr_range'],
#         combin_num=config['combin_num'],
#         train_per=config['train_per']
#     )
#     X_train = torch.FloatTensor(X_train)
#     y_train = torch.FloatTensor(y_train)
#     X_test = torch.FloatTensor(X_test)
#     y_test = torch.FloatTensor(y_test)
#     train_val_set = TensorDataset(y_train, X_train)
#     test_set = TensorDataset(y_test, X_test)

#     train_idx, val_idx = train_test_split(list(range(len(train_val_set))), test_size=0.2)
#     train_set = Subset(train_val_set, train_idx)
#     val_set = Subset(train_val_set, val_idx)
#     return train_set,val_set,test_set
    
    import os
import numpy as np
import torch
from torch.utils.data import TensorDataset
from sklearn import preprocessing


def get_rms(records, multi_channels):
    """
    保持你原来的写法，不改数值定义。
    """
    if multi_channels == 1:
        n = records.shape[0]
        rms = 0
        for i in range(n):
            rms_t = np.sum([records[i] ** 2]) / len(records[i])
            rms = rms + rms_t
        return rms / n

    if multi_channels == 0:
        rms = np.sum([records ** 2]) / len(records)
        return rms


def _to_2d(x, name):
    """
    EEGDenoiseNet 通常是 [N, 512]。
    如果读出来是 [N, 1, 512]，这里压成 [N, 512]。
    """
    x = np.asarray(x, dtype=np.float32)

    if x.ndim == 3 and x.shape[1] == 1:
        x = x[:, 0, :]

    if x.ndim != 2:
        raise ValueError(f"{name} expected [N, L] or [N, 1, L], but got {x.shape}")

    return x


def _split_raw_epochs(x, train_per, val_ratio=0.2):
    """
    原始 epoch 层面先切 train / val / test。

    train_per 仍然沿用你的 config。
    val_ratio 写死 0.2，对应你原来：
        train_test_split(..., test_size=0.2)
    """
    n = x.shape[0]
    idx = np.random.permutation(n)
    x = x[idx]

    trainval_num = round(train_per * n)
    trainval_num = min(max(trainval_num, 2), n - 1)

    trainval = x[:trainval_num]
    test = x[trainval_num:]

    val_num = round(val_ratio * trainval_num)
    val_num = min(max(val_num, 1), trainval_num - 1)

    train = trainval[:-val_num]
    val = trainval[-val_num:]

    return train, val, test


def _sample_clean_indices(n_clean, target_len):
    """
    从 clean pool 中取 target_len 个索引。
    如果 clean 数量不够，就在当前 split 内复用。
    不会跨 train / val / test 复用。
    """
    idx_list = []

    while len(idx_list) < target_len:
        idx = np.random.permutation(n_clean).tolist()
        idx_list.extend(idx)

    return np.array(idx_list[:target_len], dtype=np.int64)


def _make_paired_epochs(clean_pool, noise_pool, combin_num):
    """
    在一个 split 内生成 clean-noise 配对。

    以 noise_pool 的数量为基准：
        每个 combin 中，每个 noise epoch 用一次；
        clean 如果不够，就只在当前 split 内复用。

    输出:
        EEG_pair:   [combin_num * len(noise_pool), L]
        NOISE_pair: [combin_num * len(noise_pool), L]
    """
    eeg_pairs = []
    noise_pairs = []

    n_clean = clean_pool.shape[0]
    n_noise = noise_pool.shape[0]

    for _ in range(combin_num):
        noise_idx = np.random.permutation(n_noise)
        clean_idx = _sample_clean_indices(n_clean, n_noise)

        eeg_pairs.append(clean_pool[clean_idx])
        noise_pairs.append(noise_pool[noise_idx])

    EEG_pair = np.concatenate(eeg_pairs, axis=0).astype(np.float32)
    NOISE_pair = np.concatenate(noise_pairs, axis=0).astype(np.float32)

    return EEG_pair, NOISE_pair


def _mix_with_random_snr(EEG_pair, NOISE_pair, snr_range):
    """
    train / val 使用随机 SNR。
    保持你原来的 SNR 生成方式。
    """
    sn_train = []
    eeg_train = []

    SNR_dB = np.random.uniform(snr_range[0], snr_range[1], EEG_pair.shape[0])
    SNR = np.sqrt(10 ** (0.1 * SNR_dB))

    for i in range(EEG_pair.shape[0]):
        noise = preprocessing.scale(NOISE_pair[i])
        EEG = preprocessing.scale(EEG_pair[i])

        coe = get_rms(EEG, 0) / (get_rms(noise, 0) * SNR[i])
        noise = noise * coe

        signal_noise = EEG + noise

        sn_train.append(signal_noise)
        eeg_train.append(EEG)

    X = np.array(sn_train, dtype=np.float32)
    y = np.array(eeg_train, dtype=np.float32)

    X = np.expand_dims(X, axis=1)  # [N, 1, 512]
    y = np.expand_dims(y, axis=1)  # [N, 1, 512]

    return X, y


def _mix_with_fixed_snr_grid(EEG_pair, NOISE_pair, snr_range):
    """
    test 使用固定 11 个 SNR 档位。
    输出保持你现在测试代码可用的 4D 形式：
        X_test: [11, N, 1, 512]
        y_test: [11, N, 1, 512]

    这样你原来 test_model 里选 -7 dB block 的逻辑不用改。
    """
    all_sn_test = []
    all_eeg_test = []

    SNR_test_dB = np.linspace(snr_range[0], snr_range[1], num=11)
    SNR_test = np.sqrt(10 ** (0.1 * SNR_test_dB))

    for i in range(11):
        sn_test = []
        eeg_test = []

        for j in range(EEG_pair.shape[0]):
            noise = preprocessing.scale(NOISE_pair[j])
            EEG = preprocessing.scale(EEG_pair[j])

            coe = get_rms(EEG, 0) / (get_rms(noise, 0) * SNR_test[i])
            noise = noise * coe

            signal_noise = EEG + noise

            sn_test.append(signal_noise)
            eeg_test.append(EEG)

        all_sn_test.append(np.array(sn_test, dtype=np.float32))
        all_eeg_test.append(np.array(eeg_test, dtype=np.float32))

    X_test = np.array(all_sn_test, dtype=np.float32)   # [11, N, 512]
    y_test = np.array(all_eeg_test, dtype=np.float32)  # [11, N, 512]

    X_test = np.expand_dims(X_test, axis=2)  # [11, N, 1, 512]
    y_test = np.expand_dims(y_test, axis=2)  # [11, N, 1, 512]

    return X_test, y_test


def prepare_data(file_path, combin_num, train_per, noise_type, snr_range):
    """
    0 侵入版 EEGDenoiseNet 数据生成。

    和原版相比，关键变化只有一个：
        原始 epoch 先切 train / val / test，再分别合成 noisy。

    返回:
        X_train, y_train, X_val, y_val, X_test, y_test
    """

    if noise_type == "EOG":
        EEG_all = np.load(os.path.join(file_path, "EEG_all_epochs.npy"))
        noise_all = np.load(os.path.join(file_path, "EOG_all_epochs.npy"))

    elif noise_type == "EMG":
        EEG_all = np.load(os.path.join(file_path, "EEG_all_epochs.npy"))
        noise_all = np.load(os.path.join(file_path, "EMG_all_epochs.npy"))

    else:
        raise ValueError(f"Unsupported noise_type: {noise_type}")

    EEG_all = _to_2d(EEG_all, "EEG_all")
    noise_all = _to_2d(noise_all, f"{noise_type}_all")

    print("=" * 60)
    print("Raw EEGDenoiseNet data")
    print("EEG_all:", EEG_all.shape)
    print(f"{noise_type}_all:", noise_all.shape)
    print("=" * 60)

    # 原始 epoch 层面分别切 split
    train_eeg, val_eeg, test_eeg = _split_raw_epochs(
        EEG_all,
        train_per=train_per,
        val_ratio=0.2
    )

    train_noise, val_noise, test_noise = _split_raw_epochs(
        noise_all,
        train_per=train_per,
        val_ratio=0.2
    )

    print("Raw split:")
    print("train_eeg:", train_eeg.shape, "train_noise:", train_noise.shape)
    print("val_eeg:  ", val_eeg.shape, "val_noise:  ", val_noise.shape)
    print("test_eeg: ", test_eeg.shape, "test_noise: ", test_noise.shape)

    # 每个 split 内部单独组合，不跨 split 复用
    EEG_train_pair, NOISE_train_pair = _make_paired_epochs(
        train_eeg,
        train_noise,
        combin_num
    )

    EEG_val_pair, NOISE_val_pair = _make_paired_epochs(
        val_eeg,
        val_noise,
        combin_num
    )

    EEG_test_pair, NOISE_test_pair = _make_paired_epochs(
        test_eeg,
        test_noise,
        combin_num
    )

    print("Paired split:")
    print("EEG_train_pair:", EEG_train_pair.shape, "NOISE_train_pair:", NOISE_train_pair.shape)
    print("EEG_val_pair:  ", EEG_val_pair.shape, "NOISE_val_pair:  ", NOISE_val_pair.shape)
    print("EEG_test_pair: ", EEG_test_pair.shape, "NOISE_test_pair: ", NOISE_test_pair.shape)

    # train / val: 随机 SNR
    X_train, y_train = _mix_with_random_snr(
        EEG_train_pair,
        NOISE_train_pair,
        snr_range
    )

    X_val, y_val = _mix_with_random_snr(
        EEG_val_pair,
        NOISE_val_pair,
        snr_range
    )

    # test: 固定 11 个 SNR
    X_test, y_test = _mix_with_fixed_snr_grid(
        EEG_test_pair,
        NOISE_test_pair,
        snr_range
    )

    print("Final dataset shape:")
    print("X_train:", X_train.shape, "y_train:", y_train.shape)
    print("X_val:  ", X_val.shape, "y_val:  ", y_val.shape)
    print("X_test: ", X_test.shape, "y_test: ", y_test.shape)
    print("Dataset ready to use.")

    return X_train, y_train, X_val, y_val, X_test, y_test


def get_EEGNDenoiseNet_dataset(config):
    """
    外部接口不变：
        train_set, val_set, test_set = get_EEGNDenoiseNet_dataset(config)

    Dataset 顺序不变：
        TensorDataset(clean, noisy)
    """

    X_train, y_train, X_val, y_val, X_test, y_test = prepare_data(
        file_path=config["file_path"],
        noise_type=config["noise_type"],
        snr_range=config["snr_range"],
        combin_num=config["combin_num"],
        train_per=config["train_per"]
    )

    X_train = torch.FloatTensor(X_train)
    y_train = torch.FloatTensor(y_train)

    X_val = torch.FloatTensor(X_val)
    y_val = torch.FloatTensor(y_val)

    X_test = torch.FloatTensor(X_test)
    y_test = torch.FloatTensor(y_test)

    train_set = TensorDataset(y_train, X_train)
    val_set = TensorDataset(y_val, X_val)
    test_set = TensorDataset(y_test, X_test)

    return train_set, val_set, test_set
    
    
    
    
    # DataLoder的Config要单独列出来
    # train_loader = DataLoader(train_set, batch_size=config['train']['batch_size'],
    #                             shuffle=True, drop_last=True, num_workers=8)
    # val_loader = DataLoader(val_set, batch_size=config['train']['batch_size'], drop_last=True, num_workers=8)
    # test_loader = DataLoader(test_set, batch_size=64, num_workers=8)






















# if __name__ == '__main__':
#     import numpy as np
#     import argparse
#     import torch
#     import yaml
#     import os

#     parser = argparse.ArgumentParser()
#     parser.add_argument("--config", type=str, default="base.yaml")
#     parser.add_argument('--device', default='cuda:0', help='Device')
#     parser.add_argument('--n_type', type=str, default='EOG', help='noise version')
#     args = parser.parse_args()
#     print(args)

#     path = "config/" + args.config
#     with open(path, "r") as f:
#         config = yaml.safe_load(f)

#     foldername = "./check_points/noise_type_" + args.n_type + "/"
#     model_path = foldername + "/model.pth"

#     [X_train, y_train, X_test, y_test] = prepare_data(combin_num=11, train_per=0.9, noise_type=args.n_type)
#     print(X_train.shape, y_train.shape, X_test.shape, y_test.shape)
    
#     arser = argparse.ArgumentParser()
# parser.add_argument("--config", type=str, default="base.yaml")
# # parser.add_argument('--device', default='cpu', help='Device')
# parser.add_argument('--n_type', type=str, default='EOG', help='noise version')
# args_eegdfs = parser.parse_args()
# print(args_eegdfs)

# path = "config/" + args_eegdfs.config
# with open(path, "r") as f:
#     config = yaml.safe_load(f)

# foldername = "./check_points/noise_type_" + args_eegdfs.n_type + "/"
# print('folder:', foldername)
# os.makedirs(foldername, exist_ok=True)


