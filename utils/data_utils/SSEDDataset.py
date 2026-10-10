import torch
import torch.nn as nn
import numpy as np
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, Subset


def prepare_data(X_train_path, y_train_path):

    X_train = np.load(X_train_path)
    y_train = np.load(y_train_path)

    eeg_train = []
    noise_train = []

    for i in range(X_train.shape[0]):

        eeg = y_train[i]
        eeg = preprocessing.scale(eeg, axis=1)

        eog = X_train[i] - y_train[i]
        eog = preprocessing.scale(eog, axis=1)

        noise = eeg + eog

        eeg_train.extend(eeg)
        noise_train.extend(noise)


    eeg_train = np.array(eeg_train)
    noise_train = np.array(noise_train)
    print(eeg_train.shape)

    dataset = [eeg_train, noise_train]

    return dataset


def get_SSED_dataset(config):
    """
    构造 SSED 训练 / 验证 / 测试集，返回 PyTorch Dataset 对象。

    Args:
        config (dict): 包含 X_path 和 Y_path 的配置字典

    Returns:
        train_set, val_set, test_set (Subset)
    """
    # === 数据准备 ===
    X_train, y_train = prepare_data(config['X_path'], config['Y_path'])

    # 转换为 Tensor 并加 channel 维度 (N, 1, T)
    X_train = torch.FloatTensor(X_train).unsqueeze(dim=1)
    y_train = torch.FloatTensor(y_train).unsqueeze(dim=1)

    print("X Tensor shape:", X_train.shape)

    # === 打包为 TensorDataset (input, label) ===

    train_val_set = TensorDataset(y_train, X_train)
    train_idx, val_test_idx = train_test_split(list(range(len(train_val_set))), test_size=0.2, random_state=666)
    test_idx, val_idx = train_test_split(list(range(len(val_test_idx))), test_size=0.5, random_state=666)

    train_set = Subset(train_val_set, train_idx)
    val_set = Subset(train_val_set, val_idx)
    test_set = Subset(train_val_set, test_idx)

    # # === 划分训练/验证/测试集合 (64% / 16% / 20%) ===
    # train_idx, val_test_idx = train_test_split(
    #     list(range(len(full_set))),
    #     test_size=0.2,
    #     random_state=666
    # )
    # test_idx, val_idx = train_test_split(
    #     val_test_idx,
    #     test_size=0.5,
    #     random_state=666
    # )

    # # === 构造 Dataset 对象 ===
    # train_set = Subset(full_set, train_idx)
    # val_set = Subset(full_set, val_idx)
    # test_set = Subset(full_set, test_idx)

    # print(X_train.shape)

    train_val_set = TensorDataset(y_train, X_train)
    train_idx, val_test_idx = train_test_split(list(range(len(train_val_set))), test_size=0.2, random_state=666)
    test_idx, val_idx = train_test_split(list(range(len(val_test_idx))), test_size=0.5, random_state=666)

    train_set = Subset(train_val_set, train_idx)
    val_set = Subset(train_val_set, val_idx)
    test_set = Subset(train_val_set, test_idx)
    return train_set, val_set, test_set
