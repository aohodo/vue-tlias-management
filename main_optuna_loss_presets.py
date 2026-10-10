import os
import json
import copy
import yaml
import optuna
from torch.utils.data import DataLoader
from utils.data_utils import *
from models_new import *
from utils.model_utils.trainner import *
from utils.model_utils.test import *


# ============================================================
# Loss weight presets for endpoint-preserving Cold Diffusion
# A/B/C/D format:
#   stage1 / stage2 / endpoint
# ============================================================
LOSS_WEIGHT_PRESETS = {
    "A": {
        "loss_stage1_weight": 0.35,
        "loss_stage2_weight": 0.45,
        "loss_endpoint_weight": 0.20,
    },
    "B": {
        "loss_stage1_weight": 0.40,
        "loss_stage2_weight": 0.40,
        "loss_endpoint_weight": 0.20,
    },
    "C": {
        "loss_stage1_weight": 0.45,
        "loss_stage2_weight": 0.35,
        "loss_endpoint_weight": 0.20,
    },
    "D": {
        "loss_stage1_weight": 0.15,
        "loss_stage2_weight": 0.15,
        "loss_endpoint_weight": 0.70,
    }
}


def objective(trial):
    """
    Optuna 搜索目标函数。

    搜索项：
        1. T
        2. sampling_steps
        3. A/B/C/D loss weight preset

    注意：
        - 每个 trial 都重新创建 base_model，避免上一个 trial 训练过的权重污染下一个 trial。
        - objective 返回 cc，因此 study direction 应该是 maximize。
    """
    # === 搜索空间 ===
    T = trial.suggest_categorical("T", [12])
    sampling_steps = trial.suggest_categorical("sampling_steps", [10])
    loss_preset = trial.suggest_categorical("loss_preset", ["B"])

    # === 每个 trial 使用独立 config，避免污染全局 train_config ===
    trial_config = copy.deepcopy(train_config)

    trial_config["T"] = T
    trial_config["sampling_steps"] = sampling_steps

    # 固定 endpoint-preserving CMPD 版本建议配置
    trial_config["scheduler_type"] = "cosine_alpha"
    trial_config["resample_t_in_loss"] = True
    trial_config["sampling_rho"] = trial_config.get("sampling_rho", 1.0)

    # 写入 A/B/C/D loss 权重
    trial_config.update(LOSS_WEIGHT_PRESETS[loss_preset])
    trial_config["loss_preset"] = loss_preset

    # 为不同 trial 生成可区分名字，避免覆盖日志/模型
    base_file_name = trial_config.get("file_name", "ColdDiffusion")
    trial_config["file_name"] = (
        f"{base_file_name}_trial{trial.number}"
        f"_T{T}_S{sampling_steps}_{loss_preset}"
    )

    print(
        f"\nTrial {trial.number} | "
        f"T={T} | sampling_steps={sampling_steps} | "
        f"preset={loss_preset} | "
        f"stage1={trial_config['loss_stage1_weight']} | "
        f"stage2={trial_config['loss_stage2_weight']} | "
        f"endpoint={trial_config['loss_endpoint_weight']}"
    )

    # === 每个 trial 重新初始化模型 ===
    trial_base_model = get_base_model(model_config)

    # === 执行训练 ===
    model_performance = train_model(
        trial.number,
        trial_config,
        trial_base_model,
        train_loader,
        val_loader,
        test_loader
    )

    # === 保存当前试验结果 ===
    trial_data = {
        f"Trial {trial.number}": {
            "T": T,
            "sampling_steps": sampling_steps,
            "loss_preset": loss_preset,
            "loss_stage1_weight": trial_config["loss_stage1_weight"],
            "loss_stage2_weight": trial_config["loss_stage2_weight"],
            "loss_endpoint_weight": trial_config["loss_endpoint_weight"],
            "model_performance": model_performance,
        }
    }

    save_results_to_json(
        f"trial_results_{trial_config['dataset_type']}_{trial_config.get('file_name', 'ColdDiffusion')}.json",
        trial_data
    )

    # 记录到 Optuna trial attrs，方便 study.best_trial 查看
    trial.set_user_attr("model_performance", model_performance)
    trial.set_user_attr("loss_weights", LOSS_WEIGHT_PRESETS[loss_preset])

    # === 优化目标 ===
    # 这里按 CC 最大化；如果你要按 RRMSE 最小化，需要改 study direction 和 return。
    return model_performance["cc"]


def get_data_loader(dataset_config):
    """
    根据数据集类型构造对应的数据加载器。
    """
    if train_config["dataset_type"] == "EEGDenoiseNet":
        train_set, val_set, test_set = get_EEGNDenoiseNet_dataset(dataset_config)
    elif train_config["dataset_type"] == "SSED":
        train_set, val_set, test_set = get_SSED_dataset(dataset_config)
    elif train_config["dataset_type"] == "Motion":
        train_set, val_set, test_set = get_Motion_dataset(dataset_config)
    elif train_config["dataset_type"] == "MIopenBCI":
        train_set, val_set, test_set = get_MIOpenBCI_dataset(dataset_config)
    elif train_config["dataset_type"] == "Our":
        train_set, val_set, test_set = get_Our_dataset(dataset_config)
    elif train_config["dataset_type"] == "SSED_M":
        train_set, val_set, test_set = get_SSED_MultiChannel_dataset(dataset_config)
    elif train_config["dataset_type"] == "SSED_EMG":
        train_set, val_set, test_set = get_SSED_EMG_dataset(dataset_config)
    else:
        raise ValueError(
            "Unsupported dataset_type: expected one of "
            "['EEGDenoiseNet', 'SSED', 'Motion', 'MIopenBCI', 'Our', 'SSED_M', 'SSED_EMG']"
        )

    train_loader = DataLoader(
        train_set,
        batch_size=train_config["batch_size"],
        shuffle=True,
        drop_last=False,
        num_workers=8
    )
    val_loader = DataLoader(
        val_set,
        batch_size=train_config["batch_size"],
        drop_last=False,
        num_workers=8
    )
    test_loader = DataLoader(
        test_set,
        batch_size=64,
        num_workers=8
    )

    return train_loader, val_loader, test_loader


def get_base_model(model_config):
    if train_config["model_type"] == "OurModel":
        # model = denoising_model_eegdnet.DualBranchReconstructionModel(**model_config)
        model = denoising_model_eegdnet.DualBranchDenoisingModel(19, 64)
        # model = denoising_model_giu_convssd_cd.GIUConvSSDColdDenoisingModel()
    else:
        raise ValueError(
            f"Unsupported model_type '{train_config['model_type']}'. "
            "Currently supported: ['OurModel']"
        )
    return model


def save_results_to_json(file_name, trial_data):
    """
    将 trial 搜索结果追加保存至 JSON 文件。
    """
    if os.path.exists(file_name):
        with open(file_name, "r", encoding="utf-8") as f:
            data = json.load(f)
        data.update(trial_data)
    else:
        data = trial_data

    with open(file_name, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


# ============================================================
# 加载配置文件
# ============================================================
base_path = "config"
config_file = os.path.join(base_path, "config.yaml")

with open(config_file, "r", encoding="utf-8") as f:
    train_config = yaml.safe_load(f)

# === 加载数据集配置 ===
dataset_config_file = os.path.join(
    base_path,
    "config_dataset",
    train_config["dataset_type"] + ".yaml"
)

with open(dataset_config_file, "r", encoding="utf-8") as f:
    dataset_config = yaml.safe_load(f)

data_shape_config = {
    "ori_channels": dataset_config["channels"],
    "seq_len": dataset_config["seq_len"],
    "sample_rate": dataset_config["sample_rate"],
}

# === 加载模型配置 ===
model_config_file = os.path.join(
    base_path,
    "config_model",
    train_config["model_type"] + ".yaml"
)

with open(model_config_file, "r", encoding="utf-8") as f:
    model_config = yaml.safe_load(f)

model_config.update(data_shape_config)

# === 构建 DataLoader ===
train_loader, val_loader, test_loader = get_data_loader(dataset_config)

# ============================================================
# 训练 / 测试入口
# ============================================================
if train_config["training"]:
    if train_config.get("tuning", False):
        # 当前 objective 返回 CC，因此必须 maximize。
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=train_config.get("n_trials", 50))

        print("Best hyperparameters:", study.best_params)
        print("Best value:", study.best_value)
        print("Best trial user attrs:", study.best_trial.user_attrs)
    else:
        base_model = get_base_model(model_config)
        train_model(
            0,
            train_config,
            base_model,
            train_loader,
            val_loader,
            test_loader
        )
else:
    base_model = get_base_model(model_config)
    test_model(train_config, base_model, test_loader)
