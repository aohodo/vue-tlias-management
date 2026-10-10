import numpy as np
import argparse
import torch
import yaml
import os
import argparse
import torch
import yaml
import os
from DDPM import DDPM
from denoising_model_eegdnet import DualBranchDenoisingModel
from utils.data_utils import train
from torch.utils.data import DataLoader, Subset, TensorDataset
import numpy as np
import torch 
import torch.nn as nn 
from torch.utils.data import TensorDataset,Subset
import numpy as np
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from datasets import Dataset
from Data_Preparation.data_prepare_eegdnet import prepare_data
from DDPM import DDPM
from denoising_model_eegdnet import DualBranchDenoisingModel

from torch.utils.data import DataLoader, TensorDataset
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
    snr = 10 * np.log10(signal / noisy) #没有用到 
    return snr

def random_signal(signal, combin_num):
    random_result = []
    for i in range(combin_num):
        random_num = np.random.permutation(signal.shape[0])
        shuffled_dataset = signal[random_num, :,:]
        random_result.append(shuffled_dataset)
    random_result = np.array(random_result)
    return random_result ##三维

def prepare_data(file_path, combin_num, train_per, snr_range):
    # ======== 1. 数据读取路径与文件加载 ========
    file_location = file_path  # <<< 修改为你的本地路径 >>>
    EEG_all = np.load(file_location + 'brain_pool_all_right.npy')
    noise_all = np.load(file_location + 'nonbrain_pool_all_right.npy')
 

    # ======== 2. 数据随机重排（单次组合） ========
    EEG_all_random = np.squeeze(random_signal(signal=EEG_all, combin_num=1))
    noise_all_random = np.squeeze(random_signal(signal=noise_all, combin_num=1))


    EEG_all_random = EEG_all_random[0:noise_all_random.shape[0]]
    print('EEG segments after drop:', EEG_all_random.shape[0])

    # ======== 4. 划分训练/测试集 ========
    channels = noise_all_random.shape[1]
    timepoint = noise_all_random.shape[2]
    total_samples = EEG_all_random.shape[0]
    train_num = round(train_per * total_samples)
    test_num = total_samples - train_num

    train_eeg = EEG_all_random[0:train_num, :]
    test_eeg = EEG_all_random[train_num:train_num + test_num, :]

    train_noise = noise_all_random[0:train_num, :]
    test_noise = noise_all_random[train_num:train_num + test_num, :]

    # ======== 5. 生成组合样本（重复拼接） ========
    EEG_train = random_signal(train_eeg, combin_num).reshape(combin_num * train_num, channels,timepoint)
    NOISE_train = random_signal(train_noise, combin_num).reshape(combin_num * train_num,channels, timepoint)

    EEG_test = random_signal(test_eeg, combin_num).reshape(combin_num * test_num,channels, timepoint)
    NOISE_test = random_signal(test_noise, combin_num).reshape(combin_num * test_num,channels, timepoint)

    print("EEG_train shape:", EEG_train.shape)
    print("NOISE_train shape:", NOISE_train.shape)

    # ======== 6. 初始化输出容器 ========
    sn_train = []
    eeg_train = []
    all_sn_test = []
    all_eeg_test = []

    # ======== 7. 生成训练集 SNR 值（单位：dB） ========
    SNR_train_dB = np.random.uniform(snr_range[0], snr_range[1], EEG_train.shape[0])
    print("SNR_train_dB shape:", SNR_train_dB.shape)
    
    # 计算线性比例 SNR（从 dB 转换）
    SNR_train = np.sqrt(10 ** (0.1 * SNR_train_dB))
    for i in range(EEG_train.shape[0]):
        noise = preprocessing.scale(NOISE_train[i])
        EEG = preprocessing.scale(EEG_train[i])
        coe = get_rms(EEG, 0) / (get_rms(noise, 0) * SNR_train[i])
        noise = noise * coe
        signal_noise = EEG + noise
        sn_train.append(signal_noise)
        eeg_train.append(EEG)

    SNR_test_dB = np.linspace(snr_range[0], snr_range[1], num=(11)) #原来-7.0到2.0
    SNR_test = np.sqrt(10 ** (0.1 * (SNR_test_dB)))

    for i in range(11):

        sn_test = []
        eeg_test = []

        for j in range(EEG_test.shape[0]):
            noise = preprocessing.scale(NOISE_test[j])
            EEG = preprocessing.scale(EEG_test[j])

            coe = get_rms(EEG, 1) / (get_rms(noise, 1) * SNR_test[i])
            noise = noise * coe
            signal_noise = EEG + noise

            sn_test.append(signal_noise)
            eeg_test.append(EEG)

        sn_test = np.array(sn_test)
        eeg_test = np.array(eeg_test)

        all_sn_test.append(sn_test)
        all_eeg_test.append(eeg_test)

    X_train = np.array(sn_train)
    y_train = np.array(eeg_train)

    X_test = np.array(all_sn_test)
    y_test = np.array(all_eeg_test)

    # X_train = np.expand_dims(X_train, axis=1)
    # y_train = np.expand_dims(y_train, axis=1)

    # X_test = np.expand_dims(X_test, axis=2)
    # y_test = np.expand_dims(y_test, axis=2)

    # np.save('./data/data_for_test/X_test.npy', X_test)
    # np.save('./data/data_for_test/y_test.npy', y_test)

    Dataset = [X_train, y_train, X_test, y_test]

    print('Dataset ready to use.')
    return Dataset

#file_path, combin_num, train_per, noise_type, snr_range
def get_MIOpenBCI_dataset(config):
    """
    构建训练/验证/测试 DataLoader，基于给定配置参数。

    Args:
        config (dict): 包含 file_path, combin_num, train_per, noise_type, snr_range, batch_size 等参数。

    Returns:
        train_dataset, val_dataset, test_dataset
    """
    # === 1. 创建数据集对象并生成数据 ===
    X_train, y_train, X_test, y_test = prepare_data(
        file_path=config['file_path'],
        snr_range=config['snr_range'],
        combin_num=config['combin_num'],
        train_per=config['train_per']
    )
    X_train = torch.FloatTensor(X_train)
    y_train = torch.FloatTensor(y_train)
    X_test = torch.FloatTensor(X_test)
    y_test = torch.FloatTensor(y_test)
    train_val_set = TensorDataset(y_train, X_train)
    test_set = TensorDataset(y_test, X_test)

    train_idx, val_idx = train_test_split(list(range(len(train_val_set))), test_size=0.2)
    train_set = Subset(train_val_set, train_idx)
    val_set = Subset(train_val_set, val_idx)
  
    
    return train_set,val_set,test_set
 

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="base.yaml")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--n_type", type=str, default="MI_OPENBCI", help="noise type")
    parser.add_argument("--save_dir", type=str, default="./denoise_results")
    args = parser.parse_args()

    # -----------------------------
    # Load config
    # -----------------------------
    with open(os.path.join("config", args.config), "r") as f:
        config = yaml.safe_load(f)

    # -----------------------------
    # Load data
    # -----------------------------
    # X_train, y_train, X_test, y_test = prepare_data(
    #     combin_num=11,
    #     train_per=0.9,
    #     noise_type=args.n_type
    # )

    # X_test = torch.FloatTensor(X_test)
    # y_test = torch.FloatTensor(y_test)

    # test_set = TensorDataset(X_test, y_test)
    # test_loader = DataLoader(
    #     test_set,
    #     batch_size=64,
    #     shuffle=False,
    #     num_workers=8
    # )
    
    train_set, val_set,test_set = get_MIOpenBCI_dataset(config = {
    "file_path": "./data/MI_openBCI/",
    "snr_range": (-7.0, 2.0),
    "combin_num": 11,
    "train_per": 0.9,
    })
    train_loader = DataLoader(train_set, batch_size=config['train']['batch_size'],
                              shuffle=True, drop_last=True, num_workers=8)
    val_loader = DataLoader(val_set, batch_size=config['train']['batch_size'], drop_last=True, num_workers=8)
    test_loader = DataLoader(test_set, batch_size=64, num_workers=8)

    # -----------------------------
    # Load model
    # -----------------------------
    base_model = DualBranchDenoisingModel(
        config["train"]["feats"]
    ).to(args.device)

    model = DDPM(base_model, config, args.device)

    model_path = f"./check_points/noise_type_{args.n_type}/model.pth"
    model.load_state_dict(torch.load(model_path, map_location=args.device))
    model.to(args.device)
    model.eval()

    # -----------------------------
    # Denoising & save
    # -----------------------------
    all_denoised = []

    with torch.no_grad():
        for contaminated, _ in test_loader:
            contaminated = contaminated.to(args.device)[0]

            # DDPM inference
            denoised = model.denoising(contaminated)

            # remove channel dim if exists
            denoised = denoised.squeeze(1)

            all_denoised.append(denoised.cpu().numpy())

    all_denoised = np.concatenate(all_denoised, axis=0)

    # -----------------------------
    # Save result
    # -----------------------------
    save_dir = os.path.join(args.save_dir, args.n_type)
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, "denoised.npy")
    np.save(save_path, all_denoised)

    print(f"[DONE] Denoised EEG saved to: {save_path}")
    print(f"[INFO] Shape: {all_denoised.shape}")


if __name__ == "__main__":
    main()
