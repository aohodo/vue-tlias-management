

import argparse
import torch
import yaml
import os
from DDPM import DDPM
# from denoising_model_eegdnet1 import DualBranchDenoisingModel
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
import numpy as np
import argparse
import torch
import yaml
import os

from Data_Preparation.data_prepare_eegdnet import prepare_data
from SSEDMultiChDataset import get_SSED_MultiChannel_dataset

from DDPM import DDPM
from denoising_model_eegdnet_19ch import DualBranchDenoisingModel
from utils.data_utils import train

from torch.utils.data import DataLoader, Subset, TensorDataset

from sklearn.model_selection import train_test_split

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

 

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="base.yaml")
    parser.add_argument('--device', default='cuda:0', help='Device')
    parser.add_argument('--n_type', type=str, default='EOG', help='noise version')
    args = parser.parse_args()
    print(args)

    path = "config/" + args.config
    with open(path, "r") as f:
        config = yaml.safe_load(f)

    foldername = "./check_points/noise_type_" + args.n_type + "/"
    model_path = foldername + "/model.pth"
    model_path = "./check_points/noise_type_SSED_M_EOG/final.pth" #SSED EOG

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="base.yaml")
    parser.add_argument('--device', default='cuda:0', help='Device')
    parser.add_argument('--n_type', type=str, default='M_EOG', help='noise version')
    args = parser.parse_args()
    print(args)

    path = "config/" + args.config
    with open(path, "r") as f:
        config = yaml.safe_load(f)

    foldername = "./check_points/noise_type_" + args.n_type + "/"
    print('folder:', foldername)
    os.makedirs(foldername, exist_ok=True)

    # train_set, val_set,test_set = get_MIOpenBCI_dataset(config = {
    # "file_path": "./data/MI_openBCI/",
    # "snr_range": (-7.0, 2.0),
    # "combin_num": 11,
    # "train_per": 0.9,
    # })
    # train_loader = DataLoader(train_set, batch_size=config['train']['batch_size'],
    #                           shuffle=True, drop_last=True, num_workers=8)
    # val_loader = DataLoader(val_set, batch_size=config['train']['batch_size'], drop_last=True, num_workers=8)
    # test_loader = DataLoader(test_set, batch_size=64, num_workers=8)
    # base_model = DualBranchDenoisingModel(config['train']['feats']).to(args.device)
    # model = DDPM(base_model, config, args.device)
    
    config_data = {
    "noise_path": "./data/SSED_multi_channel/Contaminated_Data.mat",
    "EEG_path": "./data/SSED_multi_channel/Pure_Data.mat",

        # 数据形状
        "channels": 19,
        "seq_len": 512,
        "sample_rate": 256,
    }
    train_set, val_set, test_set = get_SSED_MultiChannel_dataset(config_data)
    train_loader = DataLoader(
        train_set,
        batch_size=config["train"]["batch_size"],
        shuffle=True,
        drop_last=True,
        num_workers=8,
    )
    val_loader = DataLoader(val_set, batch_size=config["train"]["batch_size"], drop_last=True, num_workers=8)
    test_loader = DataLoader(test_set, batch_size=64, num_workers=8)

    print('test_loader:', len(test_loader))
    for batch_idx, (contaminated, clean) in enumerate(test_loader):
        print('batch_idx:', batch_idx)
        print('contaminated.shape:', contaminated.shape)
        print('clean.shape:', clean.shape)
        break

    base_model = DualBranchDenoisingModel(feats=64, in_channels=19, seq_len=512).to(args.device)
    model = DDPM(base_model, config, args.device)
    model.load_state_dict(torch.load(model_path))
    model.to(args.device)
    model.eval()

    mse = 0.0
    cc_sum = 0.0
    rrmse_sum = 0.0
    cnt = 0
    
    save_dir = "./eegd_fus_outputs/SSED_19ch"
os.makedirs(save_dir, exist_ok=True)

model.eval()

contaminated_list = []
clean_list = []
denoised_list = []

mse_sum = 0.0
cc_sum = 0.0
rrmse_sum = 0.0
cnt = 0

with torch.no_grad():
    for batch_idx, (clean, contaminated) in enumerate(test_loader):
        contaminated = contaminated.to(args.device)
        clean = clean.to(args.device)

        print("contaminated.shape:", contaminated.shape)
        print("clean.shape:", clean.shape)

        # EEGDfus 推理
        reconstructed = model.denoising(contaminated)

        print("reconstructed.shape:", reconstructed.shape)

        # 如果模型输出多了一个 channel 维度，例如 [B, 1, C, T]，可以 squeeze
        # 但如果本来就是 [B, 19, 512]，不要乱 squeeze
        if reconstructed.dim() == 4 and reconstructed.shape[1] == 1:
            reconstructed = reconstructed.squeeze(1)
        if contaminated.dim() == 4 and contaminated.shape[1] == 1:
            contaminated = contaminated.squeeze(1)
        if clean.dim() == 4 and clean.shape[1] == 1:
            clean = clean.squeeze(1)

        # 保存当前 batch 到 list，最后统一 concat
        contaminated_np = contaminated.detach().cpu().numpy().astype(np.float32)
        clean_np = clean.detach().cpu().numpy().astype(np.float32)
        reconstructed_np = reconstructed.detach().cpu().numpy().astype(np.float32)

        contaminated_list.append(contaminated_np)
        clean_list.append(clean_np)
        denoised_list.append(reconstructed_np)

        # # 指标计算
        # mse = nn.MSELoss()(reconstructed, clean).item()
        # mse_sum += mse

        # cc = CC(reconstructed_np, clean_np)
        # cc_sum += cc

        # rrmse = RRMSE_temporal(reconstructed_np, clean_np)
        # rrmse_sum += rrmse

        # cnt += 1

        # 拼接成完整测试集结果
        contaminated_all = np.concatenate(contaminated_list, axis=0)
        clean_all = np.concatenate(clean_list, axis=0)
        denoised_all = np.concatenate(denoised_list, axis=0)

        print("Final contaminated_all.shape:", contaminated_all.shape)
        print("Final clean_all.shape:", clean_all.shape)
        print("Final denoised_all.shape:", denoised_all.shape)

        # 保存三类数据
        np.save(os.path.join(save_dir, "EEG_contaminated_eegd_fus.npy"), contaminated_all)
        np.save(os.path.join(save_dir, "EEG_clean_eegd_fus.npy"), clean_all)
        np.save(os.path.join(save_dir, "EEG_denoised_eegd_fus.npy"), denoised_all)

    # for batch_idx, (contaminated, clean) in enumerate(val_loader):  # 遍历测试数据集
    #     contaminated, clean = contaminated.to(args.device), clean.to(args.device)  # 将数据和目标转移到GPU
        
    #     #! 不知道模型的推理过程在哪里，可能需要自己写推理代码

    #     # 随机生成噪声
    #     # noise = torch.randn(contaminated.shape).to(args.device)
    #     print('contaminated.shape:', contaminated.shape)
    #     reconstructed = model.denoising(contaminated)  # 进行降噪
    #     print('reconstructed.shape:', reconstructed.shape)
    #     # loss = nn.MSELoss()(reconstructed, clean)  # 计算损失
    #     # mse += loss.data  # 累计MSE
    #     # 计算cc
    #     # cc = torch.corrcoef(torch.stack([reconstructed.view(-1), clean.view(-1)]))[0, 1].item()
    #     reconstructed = reconstructed.squeeze(1)
    #     clean = clean.squeeze(1)
    #     cc = CC(reconstructed.cpu().detach().numpy(), clean.cpu().detach().numpy())
    #     cc_sum += cc  # 累计cc

    #     rrmse = RRMSE_temporal(reconstructed.cpu().detach().numpy(), clean.cpu().detach().numpy())
    #     rrmse_sum += rrmse  # 累计rrmse
        
    #     cnt += 1  # 计数器加1   

    #     # test_loss += loss_fn(probs, target, size_average=False).data  # 计算测试损失

    # mse /=  cnt  # 计算平均MSE
    # cc_avg = cc_sum / cnt  # 计算平均cc
    # rrmse_avg = rrmse_sum / cnt  # 计算平均rrmse
    # print(f'\nTest : Average MSE: {mse}, Average CC: {cc_avg}, Average RRMSE: {rrmse_avg}\n')  # 打印测试集的平均MSE和平均cc