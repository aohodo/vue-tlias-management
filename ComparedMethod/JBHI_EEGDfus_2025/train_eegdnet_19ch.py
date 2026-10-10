import argparse
import os

import torch
import yaml
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset, TensorDataset
from SSEDMultiChDataset import get_SSED_MultiChannel_dataset

from Data_Preparation.data_prepare_eegdnet import prepare_data
from DDPM import DDPM
from denoising_model_eegdnet_19ch import DualBranchDenoisingModel
from utils.data_utils import train


def ensure_bct_tensor(x, channels, seq_len, name):
    """Convert data to [B, C, T] without changing values."""
    if x.dim() == 2:
        # single-channel fallback: [B, T] -> [B, 1, T]
        x = x.unsqueeze(1)

    if x.dim() != 3:
        raise ValueError(f"{name} must be [B, C, T] or [B, T, C], got {tuple(x.shape)}")

    if x.shape[1] == channels and x.shape[2] == seq_len:
        return x.contiguous()

    if x.shape[1] == seq_len and x.shape[2] == channels:
        return x.permute(0, 2, 1).contiguous()

    raise ValueError(
        f"{name} has incompatible shape {tuple(x.shape)}. "
        f"Expected [B, {channels}, {seq_len}] or [B, {seq_len}, {channels}]."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="base.yaml")
    parser.add_argument("--device", default="cuda:0", help="Device")
    parser.add_argument("--n_type", type=str, default="SSED_M_EOG", help="noise version")
    parser.add_argument("--channels", type=int, default=19, help="number of EEG channels")
    parser.add_argument("--seq_len", type=int, default=512, help="number of time samples per segment")
    args = parser.parse_args()
    print(args)

    path = "config/" + args.config
    with open(path, "r") as f:
        config = yaml.safe_load(f)

    train_cfg = config.get("train", {})
    channels = int(train_cfg.get("channels", train_cfg.get("in_channels", args.channels)))
    seq_len = int(train_cfg.get("seq_len", train_cfg.get("sample_length", args.seq_len)))

    foldername = "./check_points/noise_type_" + args.n_type + "/"
    print("folder:", foldername)
    os.makedirs(foldername, exist_ok=True)

    # [X_train, y_train, X_test, y_test] = prepare_data(combin_num=11, train_per=0.9, noise_type=args.n_type)

    # import numpy as np
    # np.save("clean_EEG_EOG.npy", y_train[0])
    # np.save("raw_EEG_EOG.npy", X_train[0])

    # X_train = ensure_bct_tensor(torch.FloatTensor(X_train), channels, seq_len, "X_train")
    # y_train = ensure_bct_tensor(torch.FloatTensor(y_train), channels, seq_len, "y_train")
    # X_test = ensure_bct_tensor(torch.FloatTensor(X_test), channels, seq_len, "X_test")
    # y_test = ensure_bct_tensor(torch.FloatTensor(y_test), channels, seq_len, "y_test")

    # print("X_train:", tuple(X_train.shape), "y_train:", tuple(y_train.shape))
    # print("X_test :", tuple(X_test.shape), "y_test :", tuple(y_test.shape))

    # # Keep the original dataset ordering to avoid changing the training logic.
    # train_val_set = TensorDataset(y_train, X_train)
    # test_set = TensorDataset(y_test, X_test)

    # train_idx, val_idx = train_test_split(list(range(len(train_val_set))), test_size=0.2)
    # train_set = Subset(train_val_set, train_idx)
    # val_set = Subset(train_val_set, val_idx)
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

    for b, batch in enumerate(train_loader):
        print("first batch:", b, batch[0].shape, batch[1].shape)
        break

    base_model = DualBranchDenoisingModel(
        feats=config["train"]["feats"],
        in_channels=channels,
        out_channels=channels,
        seq_len=seq_len,
    ).to(args.device)
    model = DDPM(base_model, config, args.device)

    train(
        model,
        config["train"],
        train_loader,
        args.device,
        valid_loader=val_loader,
        valid_epoch_interval=1,
        foldername=foldername,
    )
