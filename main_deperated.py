import os
import json
import yaml
import optuna
from torch.utils.data import DataLoader
from utils.data_utils import *
from models_new import *
from utils.model_utils.trainner import *
from utils.model_utils.test import *
from checkdata_SNR import *
from utils.model_utils.baseline_eval import evaluate_baselines


# === Optuna 超参数搜索目标函数 ===
def objective(trial):
    """
    Optuna 搜索目标函数：用于寻找最佳的 T / scheduler / s 参数组合。
    """
    # 建议参数
    # T = trial.suggest_categorical("T", [50, 65,75, 85]) #for 地震
    T = trial.suggest_categorical("T", [5, 8, 10, 12, 15, 20]) # for  CT
    sampling_steps = trial.suggest_categorical("sampling_steps", [3, 5, 10])
    # rho = trial.suggest_categorical("sampling_rho", [0.5, 0.7, 1.0])
    # S = trial.suggest_categorical("s", [0.0001, 0.0008, 0.001])

    # print(f"Trial {trial.number}: T={T}, scheduler_type=linear, s={S}")

    # 更新 config 中的训练参数
    train_config['T'] = T
    train_config['sampling_steps'] = sampling_steps
    # train_config['rho'] = rho
    # train_config['s'] = S

    # 执行训练
    model_performance = train_model(trial.number,train_config, base_model,train_loader, val_loader,test_loader)

    # 保存当前试验结果
    trial_data = {
        f"Trial {trial.number}": {
            'T': T,
            'sampling_steps': sampling_steps,
            'model_performance': model_performance
        }
    }
    save_results_to_json('trial_results_EOG.json', trial_data)

    return model_performance['cc']

def get_data_loader(dataset_config):
    """
    根据数据集类型构造对应的数据加载器。
    """
    if train_config['dataset_type'] == 'EEGDenoiseNet':
        train_set, val_set, test_set = get_EEGNDenoiseNet_dataset(dataset_config)
    elif train_config['dataset_type'] == 'SSED':
        train_set, val_set, test_set = get_SSED_dataset(dataset_config)
    elif train_config['dataset_type'] == 'Motion':
        train_set, val_set, test_set = get_Motion_dataset(dataset_config) 
    elif train_config['dataset_type'] == 'MIopenBCI':
        train_set, val_set, test_set = get_MIOpenBCI_dataset(dataset_config) 
    elif train_config['dataset_type'] == 'Our':
        train_set, val_set, test_set = get_Our_dataset(dataset_config) 
    elif train_config['dataset_type'] == 'SSED_M':
        train_set, val_set, test_set = get_SSED_MultiChannel_dataset(dataset_config) 
    elif train_config['dataset_type'] == 'SSED_EMG':
        train_set, val_set, test_set = get_SSED_EMG_dataset(dataset_config) 
    else:
        raise ValueError("Unsupported dataset_type: must be 'EEGDenoiseNet' or 'SSED'")

    train_loader = DataLoader(train_set,
                              batch_size=train_config['batch_size'],
                              shuffle=True, drop_last=False, num_workers=8)
    val_loader = DataLoader(val_set,
                            batch_size=train_config['batch_size'],
                            drop_last=False,num_workers=8)
    test_loader = DataLoader(test_set,
                             batch_size=64, num_workers=8)

    return train_loader, val_loader, test_loader


def get_base_model(model_config):
    if train_config['model_type'] == 'OurModel':
        # model =denoising_model_eegdnet.DualBranchReconstructionModel(**model_config)
        model =denoising_model_eegdnet.DualBranchDenoisingModel(1,64)
        # model = denoising_model_giu_convssd_cd.GIUConvSSDColdDenoisingModel()
    else:
        raise ValueError(
            f"Unsupported model_type '{train_config['model_type']}'. "
            "Currently supported: ['Unet']"
        )
    return model 

def save_results_to_json(file_name, trial_data):
    """
    将 trial 搜索结果追加保存至 JSON 文件。
    """
    if os.path.exists(file_name):
        with open(file_name, 'r') as f:
            data = json.load(f)
        data.update(trial_data)
    else:
        data = trial_data

    with open(file_name, 'w') as f:
        json.dump(data, f, indent=4)


# === 加载配置文件 ===
base_path = 'config'
config_file = os.path.join(base_path, 'config.yaml')

with open(config_file, 'r') as f:
    train_config = yaml.safe_load(f)

# === 加载数据集配置 ===
dataset_config_file = os.path.join(base_path, 'config_dataset', train_config['dataset_type'] + ".yaml")

with open(dataset_config_file, 'r') as f:
    dataset_config = yaml.safe_load(f)

data_shape_config = {
    'ori_channels': dataset_config['channels'],      # Number of original input channels
    'seq_len'     : dataset_config['seq_len'],       # Sequence length (time dimension)
    'sample_rate' : dataset_config['sample_rate'],   # Sampling rate in Hz
}


# === 加载数据集配置 ===
model_config_file = os.path.join(base_path, 'config_model', train_config['model_type'] + ".yaml")
with open(model_config_file , 'r') as f:
    model_config = yaml.safe_load(f)

model_config.update(data_shape_config)


# === 构建 DataLoader ===
train_loader, val_loader, test_loader = get_data_loader(dataset_config)

# check_noisy_baseline(val_loader)
# check_noisy_baseline(test_loader)
# evaluate_baselines(
#     test_loader,
#     fs=256,
#     device="cpu"
# )

base_model=get_base_model(model_config)
if train_config['training']:
    if train_config.get('tuning', False):
        # 使用 Optuna 进行超参数搜索
        study = optuna.create_study(direction='minimize')  # 根据实际指标改为 'maximize' 如有需要
        study.optimize(objective, n_trials=50)
        print("Best hyperparameters:", study.best_params)
    else:
        # 常规训练
        train_model(train_config, base_model,train_loader, val_loader,test_loader)
      
else:
    # 测试模式
    test_model(train_config, base_model,test_loader)
