import os
import numpy as np
import torch
from torch.utils.data import TensorDataset


def _load_one_split_npz(npz_path):
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"File not found: {npz_path}")
    data = np.load(npz_path, allow_pickle=True)
    for key in ["clean", "noisy"]:
        if key not in data:
            raise KeyError(f"{npz_path} missing key: {key}")
    clean = data["clean"].astype(np.float32)
    noisy = data["noisy"].astype(np.float32)
    if clean.shape != noisy.shape:
        raise ValueError(f"shape mismatch: clean={clean.shape}, noisy={noisy.shape}")
    if clean.ndim not in (2, 3):
        raise ValueError(f"clean/noisy must be [N,T] or [N,C,T], got {clean.shape}")
    return clean, noisy


def get_npz_artifact_dataset(config):
    data_path = config["data_path"]
    train_c, train_n = _load_one_split_npz(os.path.join(data_path, "train.npz"))
    val_c, val_n = _load_one_split_npz(os.path.join(data_path, "val.npz"))
    test_c, test_n = _load_one_split_npz(os.path.join(data_path, "test.npz"))

    print("========== NPZ Dataset Shapes ==========")
    print("train clean/noisy:", train_c.shape, train_n.shape)
    print("val clean/noisy:  ", val_c.shape, val_n.shape)
    print("test clean/noisy: ", test_c.shape, test_n.shape)

    train_set = TensorDataset(torch.from_numpy(train_c).float(), torch.from_numpy(train_n).float())
    val_set = TensorDataset(torch.from_numpy(val_c).float(), torch.from_numpy(val_n).float())
    test_set = TensorDataset(torch.from_numpy(test_c).float(), torch.from_numpy(test_n).float())
    return train_set, val_set, test_set
