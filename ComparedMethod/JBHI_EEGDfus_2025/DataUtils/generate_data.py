'''
在./data上运行该文件
'''
from .data_input import *

import os
import numpy as np
import random
import math
import torch

from sklearn.model_selection import train_test_split

'''
采样率：256Hz
2s为一个片段
为了保证通用性，所以构建单通道的EEG数据集
'''

def rms(x):
    # root mean square
    return math.sqrt(sum(i ** 2 for i in x) / len(x))

def random_copy(signal, copy_num):
    # 随机打乱，重复num_copy次后合在一起
    random_result = []
    for i in range(copy_num):
        random_no = np.random.permutation(signal.shape[0])
        shullfe_signal = signal[random_no, :]  # 打乱
        random_result.append(shullfe_signal)
        # random_result.append(signal)
    
    random_result = np.array(random_result)
    random_result = random_result.reshape(copy_num*signal.shape[0], signal.shape[1])
    # print(random_result.shape)
    return random_result

def combine_signal(EEG, noise, lr_db):
    # 随机生成信噪比，分贝在l和r之间
    # 眼动伪影一般在-7~-2dB之间，肌动伪影一般在-7~-4dB之间
    db = np.random.uniform(lr_db[0], lr_db[1], EEG.shape[0])
    SNR = 10 ** (0.1 * db)
    noise_EEG = []
    noise_lbd = []

    # 如果噪声比EEG少，则随机重复噪声知道数量达到EEG的数量
    if noise.shape[0] < EEG.shape[0]:
        print('noise.shape:', noise.shape)
        noise_new = []
        for i in range(noise.shape[0]):
            noise_new.append(noise[i])
        cnt = EEG.shape[0] - noise.shape[0]
        numbers = list(range(noise.shape[0]))
        selected = random.sample(numbers, cnt)
        for i in range(cnt):
            noise_new.append(noise[selected[i]])
        noise = np.array(noise_new)
        print('noise_adujust.shape:', noise.shape)

    # 根据信噪比调整噪声，然后叠加到EEG上
    for i in range(EEG.shape[0]):
        lbd = rms(EEG[i]) / (rms(noise[i]) * SNR[i])
        noise_lbd = noise[i] * lbd
        nEEG = EEG[i] + noise_lbd
        noise_EEG.append(nEEG)
    noise_EEG = np.array(noise_EEG)
    # print(noise_EEG.shape)
    # print(noise_lbd.shape)
    return noise_EEG

def data_prepare(EEG_all, noise1_all, noise2_all=None, copy_num=1, test_size=0.1, lr_db=(-7, -2), seed=42):
    # 训练集和测试集分割
    EEG_train, EEG_test = train_test_split(EEG_all, test_size=test_size, random_state=seed, shuffle=True)
    noise1_train, noise1_test = train_test_split(noise1_all, test_size=test_size, random_state=seed, shuffle=True)
    if noise2_all is not None:
        noise2_train, noise2_test = train_test_split(noise2_all, test_size=test_size, random_state=seed, shuffle=True)

    # shuffle+copy
    # 一个EEG可能需要和多个噪声混合，从而生成多个带噪EEG，所以要复制EEG
    EEG_train = random_copy(EEG_train, copy_num)
    # print(EEG_train.shape)
    noise1_train = random_copy(noise1_train, copy_num)
    if noise2_all is not None:
        noise2_train = random_copy(noise2_train, copy_num)
    EEG_test = random_copy(EEG_test, copy_num)
    noise1_test = random_copy(noise1_test, copy_num)
    if noise2_all is not None:
        noise2_test = random_copy(noise2_test, copy_num)
    
    #! combine_signal()可以重复生成带噪EEG，这里只生成一个带噪EEG
    noise_EEG_train = combine_signal(EEG_train, noise1_train, lr_db=lr_db)
    noise_EEG_test = combine_signal(EEG_test, noise1_test, lr_db=lr_db)
    
    return noise_EEG_train, EEG_train, noise_EEG_test, EEG_test

def generate_data(data_root, test_size=0.1, copy_num=10, lr_db=(-7, -2), seed=42):
    EEG_all = np.load(os.path.join(data_root, 'EEG_all_epochs.npy'))  # (epochs, samples) = (4514, 512)
    EOG_all = np.load(os.path.join(data_root, 'EOG_all_epochs.npy'))  # (epochs, samples) = (3400, 512)
    EMG_all = np.load(os.path.join(data_root, 'EMG_all_epochs.npy'))  # (epochs, samples) = (5598, 512)

    X_EOG_train, Y_EOG_train, X_EOG_test, Y_EOG_test = data_prepare(EEG_all, EOG_all, copy_num=copy_num, test_size=test_size, lr_db=lr_db, seed=seed)
    X_EMG_train, Y_EMG_train, X_EMG_test, Y_EMG_test = data_prepare(EEG_all, EMG_all, copy_num=copy_num, test_size=test_size, lr_db=lr_db, seed=seed)

    X_train = np.vstack((X_EOG_train, X_EMG_train))
    Y_train = np.vstack((Y_EOG_train, Y_EMG_train))
    X_test = np.vstack((X_EOG_test, X_EMG_test))
    Y_test = np.vstack((Y_EOG_test, Y_EMG_test))

    # print('X_train.shape:', X_train.shape)
    # print('Y_train.shape:', Y_train.shape)
    # print('X_test.shape:', X_test.shape)
    # print('Y_test.shape:', Y_test.shape)

    return X_train, Y_train, X_test, Y_test

def generate_data_EOG(data_root, test_size=0.1, copy_num=10, lr_db=(-7, -2), seed=42):
    EEG_all = np.load(os.path.join(data_root, 'EEG_all_epochs.npy'))  # (epochs, samples) = (4514, 512)
    EOG_all = np.load(os.path.join(data_root, 'EOG_all_epochs.npy'))  # (epochs, samples) = (3400, 512)
    # EMG_all = np.load(os.path.join(data_root, 'EMG_all_epochs.npy'))  # (epochs, samples) = (5598, 512)

    X_EOG_train, Y_EOG_train, X_EOG_test, Y_EOG_test = data_prepare(EEG_all, EOG_all, copy_num=copy_num, test_size=test_size, lr_db=lr_db, seed=seed)
    # X_EMG_train, Y_EMG_train, X_EMG_test, Y_EMG_test = data_prepare(EEG_all, EMG_all, copy_num=copy_num, test_size=test_size, lr_db=lr_db, seed=seed)

    # X_train = np.vstack((X_EOG_train, X_EMG_train))
    # Y_train = np.vstack((Y_EOG_train, Y_EMG_train))
    # X_test = np.vstack((X_EOG_test, X_EMG_test))
    # Y_test = np.vstack((Y_EOG_test, Y_EMG_test))
    
    X_train = X_EOG_train
    Y_train = Y_EOG_train
    X_test = X_EOG_test
    Y_test = Y_EOG_test

    # print('X_train.shape:', X_train.shape)
    # print('Y_train.shape:', Y_train.shape)
    # print('X_test.shape:', X_test.shape)
    # print('Y_test.shape:', Y_test.shape)

    return X_train, Y_train, X_test, Y_test

def generate_data_EMG(data_root, test_size=0.1, copy_num=10, lr_db=(-7, -2), seed=42):
    EEG_all = np.load(os.path.join(data_root, 'EEG_all_epochs.npy'))  # (epochs, samples) = (4514, 512)
    # EOG_all = np.load(os.path.join(data_root, 'EOG_all_epochs.npy'))  # (epochs, samples) = (3400, 512)
    EMG_all = np.load(os.path.join(data_root, 'EMG_all_epochs.npy'))  # (epochs, samples) = (5598, 512)

    # X_EOG_train, Y_EOG_train, X_EOG_test, Y_EOG_test = data_prepare(EEG_all, EOG_all, copy_num=copy_num, test_size=test_size, lr_db=lr_db, seed=seed)
    X_EMG_train, Y_EMG_train, X_EMG_test, Y_EMG_test = data_prepare(EEG_all, EMG_all, copy_num=copy_num, test_size=test_size, lr_db=lr_db, seed=seed)

    # X_train = np.vstack((X_EOG_train, X_EMG_train))
    # Y_train = np.vstack((Y_EOG_train, Y_EMG_train))
    # X_test = np.vstack((X_EOG_test, X_EMG_test))
    # Y_test = np.vstack((Y_EOG_test, Y_EMG_test))
    
    X_train = X_EMG_train
    Y_train = Y_EMG_train
    X_test = X_EMG_test
    Y_test = Y_EMG_test

    # print('X_train.shape:', X_train.shape)
    # print('Y_train.shape:', Y_train.shape)
    # print('X_test.shape:', X_test.shape)
    # print('Y_test.shape:', Y_test.shape)

    return X_train, Y_train, X_test, Y_test
    

if __name__ == '__main__':
    # signal = np.random.randn(100, 512)
    # noise = np.random.randn(100, 512)
    # # print(signal.shape)
    # # random_copy(signal, 10)
    # noise_EEG_train, EEG_train, noise_EEG_test, EEG_test = data_prepare(signal, noise, copy_num=10, test_size=0.1)
    # print('EEG_train.shape:', EEG_train.shape)
    # print('noise_EEG_train.shape:', noise_EEG_train.shape)
    # print('EEG_test.shape:', EEG_test.shape)
    # print('noise_EEG_test.shape:', noise_EEG_test.shape)
    generate_data(test_size=0.1, copy_num=10, lr_db=(-7, -2))
