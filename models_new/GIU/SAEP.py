
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
import numpy as np
log = logging.getLogger(__name__)

class Conv1d(nn.Conv1d):
    def __init__(self, *args, **kwargs):
        
        super().__init__(*args, **kwargs)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_normal_(self.weight)
        nn.init.zeros_(self.bias)

# from .gtcnet import EEGTemporalConvUnit
class Conv1d(nn.Conv1d):
    def __init__(self, *args, **kwargs):
        
        super().__init__(*args, **kwargs)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_normal_(self.weight)
        nn.init.zeros_(self.bias)

class EfficientMaskedConv1d(nn.Module):
    """
    1D Convolutional layer with masking.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        mask=None,
        bias=True,
        padding_mode="zeros",
    ):
        super().__init__()
        # print("mask is none",mask)
        if mask is None:
            self.layer = nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size,
                bias=bias,
                padding="same",
                padding_mode=padding_mode,
            )
        else:
            self.layer = MaskedConv1d(
                in_channels,
                out_channels,
                kernel_size,
                mask,
                bias=bias,
                padding_mode=padding_mode,
            )

    def forward(self, x):
        return self.layer.forward(x)


class MaskedConv1d(nn.Module):
    """
    1D Convolutional layer with masking.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        mask,
        bias=True,
        padding_mode="zeros",
    ):
        super().__init__()
        assert (out_channels, in_channels) == mask.shape

        self.padding_mode = "constant" if padding_mode == "zeros" else padding_mode
        total_padding = kernel_size - 1
        left_pad = total_padding // 2
        self.pad = [left_pad, total_padding - left_pad]

        init_k = np.sqrt(1.0 / (in_channels * kernel_size))
        self.weight = nn.Parameter(
            data=torch.FloatTensor(out_channels, in_channels, kernel_size).uniform_(
                -init_k, init_k
            ),
            requires_grad=True,
        )
        self.register_buffer("mask", mask)
        self.bias = (
            nn.Parameter(
                data=torch.FloatTensor(out_channels).uniform_(-init_k, init_k),
                requires_grad=True,
            )
            if bias
            else None
        )

    def forward(self, x):
        return F.conv1d(
            F.pad(x, self.pad, mode=self.padding_mode),
            self.weight * self.mask.unsqueeze(-1),
            self.bias,
        )


### Sparse masks


def get_in_mask(
    signal_channel,
    hidden_channel,
    cond_channel=0,
):
    """
    Returns the input mask for the specified mode.

    Args:
        signal_channel: Number of signal channels.
        hidden_channel: Number of hidden channels.
        time_channel: Number of diffusion time embedding channels.
        cond_channel: Number of conditioning channels.
    Returns:
        Input mask as torch tensor.
    """
    np_mask = np.concatenate(
        (
            get_restricted(signal_channel, 1, hidden_channel),
            get_full(cond_channel, signal_channel * hidden_channel),
        ),
        axis=1,
    )
    return torch.from_numpy(np.float32(np_mask))


def get_out_mask(signal_channel, hidden_channel):
    """
    Returns the output mask for the specified mode.

    Args:
        signal_channel: Number of signal channels.
        hidden_channel: Number of hidden channels.

    Returns:
        Output mask as torch tensor.
    """
    np_mask = get_restricted(signal_channel, hidden_channel, 1)
    return torch.from_numpy(np.float32(np_mask))


def get_full(num_in, num_out):
    """Get full mask containing all ones."""
    return np.ones((num_out, num_in))

def get_restricted(num_signal, num_in, num_out):
    """Get mask with ones only on the block diagonal."""
    return np.repeat(np.repeat(np.eye(num_signal), num_out, axis=0), num_in, axis=1)


class SafeFFTWrapper(nn.Module):
    """安全包装FFT操作，防止数值溢出"""
    def __init__(self):
        super().__init__()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 输入归一化防止幅度过大
        x = F.layer_norm(x, (x.shape[-1],))
        return torch.fft.rfft(x, dim=-1, norm='ortho')

class AperiodicComponent(nn.Module):
    """优化后的非周期性成分提取模块"""
    def __init__(self, in_channel: int, sample_rate: int):
        super().__init__()
        self.channel = in_channel
        self.sample_rate = sample_rate
        
        # 更安全的参数初始化
        # self.log_b = nn.Parameter(torch.zeros(in_channel, 1))  # 使用对数空间
        # self.log_k = nn.Parameter(torch.zeros(in_channel, 1))
        # self.log_exp = nn.Parameter(torch.zeros(in_channel, 1))
        padding_mode="circular"
        self.conv2=EfficientMaskedConv1d(in_channels=self.channel,out_channels=self.channel,kernel_size=65,padding_mode=padding_mode)
        # 带残差连接的前处理网络
        self.pre_net = nn.Sequential( ##
            nn.Conv1d(in_channel, in_channel, 3, padding=1, bias=False),
            nn.SiLU(),
            # nn.InstanceNorm1d(in_channel),  # 改用InstanceNorm #不改更好，主要是这里引起的
            nn.BatchNorm1d(in_channel),
            nn.Conv1d(in_channel, in_channel, 3, padding=1, bias=False)
        )

        
    def safe_power_spectrum(self, x_freq: torch.Tensor) -> torch.Tensor:
        """计算安全的功率谱"""
        power = x_freq.abs().clamp(min=1e-8)
        power=self.conv2(power).pow(2)
        return power + 1e-8  # 确保严格正值

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 前处理
        x = self.pre_net(x)+x  # 残差连接 #不残差
        # 安全FFT
        x_freq = SafeFFTWrapper()(x)
        return self.safe_power_spectrum(x_freq)



class AperiodicComponent(nn.Module):
    """优化后的非周期性成分提取模块"""
    def __init__(self, in_channel: int, sample_rate: int,original_length:int):
        
        super().__init__()
        self.channel = in_channel
        self.sample_rate = sample_rate
        padding_mode="circular"
        self.original_length=original_length
        self.conv2=EfficientMaskedConv1d(in_channels=self.channel,out_channels=self.channel,kernel_size=65,padding_mode=padding_mode)
        # 带残差连接的前处理网络
        self.pre_net = nn.Sequential( ##
            nn.Conv1d(in_channel, in_channel, 3, padding=1, bias=False),
            nn.SiLU(),
            # nn.InstanceNorm1d(in_channel),  # 改用InstanceNorm #不改更好，主要是这里引起的
            nn.BatchNorm1d(in_channel),
            nn.Conv1d(in_channel, in_channel, 3, padding=1, bias=False)
        )

        
    def safe_power_spectrum(self, x_freq: torch.Tensor) -> torch.Tensor:
        """计算安全的功率谱"""
        power = x_freq.abs().clamp(min=1e-8)
        power=self.conv2(power).pow(2)
        return power + 1e-8  # 确保严格正值

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 前处理
        x = self.pre_net(x)+x  # 残差连接 #不残差
        # 安全FFT
        x_freq = SafeFFTWrapper()(x)
        x_angle=x_freq.angle()
        power=self.safe_power_spectrum(x_freq)
        amplitude = power.sqrt()
        reconstructed = torch.polar(amplitude, x_angle)
        # 使用官方逆FFT保证数值稳定
        return torch.fft.irfft(reconstructed, n=self.original_length, dim=-1, norm='ortho')


