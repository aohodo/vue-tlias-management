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




def load_and_merge_eeg_brain(
    root_dir: str,
    filename: str = "eeg_brain.npy",
    axis: int = 0,
    verbose: bool = True
):
    """
    遍历 root_dir 下的所有子文件夹，读取其中的 eeg_brain.npy，
    并沿指定 axis 合并。

    Parameters
    ----------
    root_dir : str
        数据根目录，例如 "data/OurData"
    filename : str
        目标文件名，默认 "eeg_brain.npy"
    axis : int
        合并维度，默认 0
    verbose : bool
        是否打印日志

    Returns
    -------
    X_all : np.ndarray
        合并后的 EEG 数据
    shapes : dict
        每个子文件夹对应的数据 shape
    """
    all_data = []
    shapes = {}

    for subj in sorted(os.listdir(root_dir)):
        subj_dir = os.path.join(root_dir, subj)
        if not os.path.isdir(subj_dir):
            continue

        file_path = os.path.join(subj_dir, filename)
        if not os.path.exists(file_path):
            if verbose:
                print(f"[SKIP] {subj}: {filename} not found")
            continue

        try:
            x = np.load(file_path)
            all_data.append(x)
            shapes[subj] = x.shape
            if verbose:
                print(f"[OK] {subj}: shape = {x.shape}")
        except Exception as e:
            if verbose:
                print(f"[ERROR] {subj}: {e}")

    if len(all_data) == 0:
        raise RuntimeError(f"No {filename} files found under {root_dir}")

    X_all = np.concatenate(all_data, axis=axis)

    if verbose:
        print("=" * 50)
        print(f"Merged shape: {X_all.shape}")

    return X_all


def prepare_data(file_path, combin_num, train_per, snr_range):
    # ======== 1. 数据读取路径与文件加载 ========
    file_location = file_path  # <<< 修改为你的本地路径 >>>
    # EEG_all = np.load(file_location + 'brain_pool_all_right.npy')
    # noise_all = np.load(file_location + 'nonbrain_pool_all_right.npy')
    EEG_all = load_and_merge_eeg_brain(root_dir = file_location,filename= "eeg_brain.npy")
    noise_all = load_and_merge_eeg_brain(root_dir = file_location,filename= "eeg_nonbrain.npy")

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
def get_Our_dataset(config):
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
    
    # print(y_test.shape)
    train_val_set = TensorDataset(y_train, X_train)
    test_set = TensorDataset(y_test, X_test)

    train_idx, val_idx = train_test_split(list(range(len(train_val_set))), test_size=0.2)
    train_set = Subset(train_val_set, train_idx)
    val_set = Subset(train_val_set, val_idx)
    return train_set,val_set,test_set
    
    
    
    
    
    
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


