import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import TensorDataset,Subset
from sklearn.model_selection import train_test_split

def preprocess_signal_std(X, std):
    """
    X: shape [N, T] 的 numpy 数组（每行一个窗口）
    返回：标准化后的 X
    """
    X = X - np.mean(X, axis=-1, keepdims=True)  # 去均值
    # std = np.std(X, axis=-1, keepdims=True)
    std[std == 0] = 1e-6  # 防止除0
    X = X / std
    return X

def preprocess_signal(X):
    """
    X: shape [N, T] 的 numpy 数组（每行一个窗口）
    返回：标准化后的 X
    """
    X = X - np.mean(X, axis=-1, keepdims=True)  # 去均值
    std = np.std(X, axis=-1, keepdims=True)
    std[std == 0] = 1e-6  # 防止除0
    X = X / std
    return X

def max_min_norm(X):
    """
    X: shape [N, T] 的 numpy 数组（每行一个窗口）
    返回：归一化后的 X
    """
    X_max = np.max(X, axis=-1, keepdims=True)
    X_min = np.min(X, axis=-1, keepdims=True)
    X = (X - X_min) / (X_max - X_min)
    X = X * 2 - 1  # 将范围从 [0, 1] 转换为 [-1, 1]
    return X





class MotionDataset(Dataset):
    def __init__(self, X_path, Y_path):
        """
        Args:
            X_path (str): 路径，npy格式，带伪影信号（脏信号）
            Y_path (str): 路径，npy格式，干净信号
            window_size (int): 每个样本的窗口大小
            stride (int): 滑动窗口的步长
        """
        self.X = np.load(X_path)
        self.Y = np.load(Y_path)

        # std = np.std(self.X, axis=-1, keepdims=True)
        # self.X = preprocess_signal_std(self.X, std)
        # self.Y = preprocess_signal_std(self.Y, std)

        self.X = max_min_norm(self.X)
        self.Y = max_min_norm(self.Y)

        assert len(self.X) == len(self.Y), "X 和 Y 长度不一致"

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.Y[idx]

        # 转为 float32 并添加通道维度（用于1D CNN等）
        x_tensor = torch.tensor(x, dtype=torch.float32).unsqueeze(0)  # shape: [1, window_size]
        y_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(0)  # shape: [1, window_size]

        return x_tensor, y_tensor
    
def get_Motion_dataset(config):
    """
    加载 Motion 数据集并按 train/val/test 划分。
    
    Args:
        config = {
            'X_path': 'xxx.npy',
            'Y_path': 'xxx.npy',
            'val_ratio': 0.2,
            'test_ratio': 0.2,
            'norm': 'minmax'  # or 'zscore'
        }
    """

    # === 1. 载入 X/Y ===
    X = np.load(config['X_path'])   # 脏信号
    Y = np.load(config['Y_path'])   # 干净信号

    assert len(X) == len(Y), "X 和 Y 的样本数量不一致"

    # === 2. 预处理 ===
    X = max_min_norm(X)
    Y = max_min_norm(Y)

    # === 3. 转成 Tensor ===
    X = torch.FloatTensor(X)[:, None, :]  # shape [N, 1, T]
    Y = torch.FloatTensor(Y)[:, None, :]  # shape [N, 1, T]

    full_set = TensorDataset(Y, X)  # 注意：你原版 get_EEGNDN 是 (y, x)

    train_idx, val_test_idx = train_test_split(
        list(range(len(full_set))),
        test_size=0.2,
        random_state=666
    )
    test_idx, val_idx = train_test_split(
        val_test_idx,
        test_size=0.5,
        random_state=666
    )
# --- 打印长度 ---

    train_set = Subset(full_set, train_idx)
    val_set = Subset(full_set, val_idx)
    test_set = Subset(full_set, test_idx)
        # === 构造 Dataset 对象 ===
    return train_set, val_set, test_set


# if __name__ == '__main__':
#     dataset = MotionDataset(X_path='./data/Motion Artifact Contaminated EEG Data/motion-artifact-npy/windowed_X_512Hz.npy', Y_path='./data/Motion Artifact Contaminated EEG Data/motion-artifact-npy/windowed_Y_512Hz.npy')
#     loader = DataLoader(dataset, batch_size=512, shuffle=True)
#     for x, y in loader:
#         print(x.shape, y.shape)