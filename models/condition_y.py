##本代码计划引入一些新的结构
import torch 
import torch.nn as nn 
from .wavelet import WaveConv1d
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from einops import rearrange, reduce
from typing import Tuple, Optional
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
log = logging.getLogger(__name__)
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


class SLConv(nn.Module):
    """
    Structured Long Convolutional layer.
    Adapted from https://github.com/ctlllll/SGConv

    Args:
        kernel_size: Kernel size used to build convolution.
        num_channels: Number of channels.
        num_scales: Number of scales.
            Overall length will be: kernel_size * (2 ** (num_scales - 1))
        decay_min: Minimum decay. Advanced option.
        decay_max: Maximum decay. Advanced option.
        heads: Number of heads.
        padding_mode: Padding mode. Either "zeros" or "circular".
        use_fft_conv: Whether to use FFT convolution.
        interpolate_mode: Interpolation mode. Either "nearest" or "linear". Advanced option.
    """

    def __init__(
        self,
        kernel_size,
        num_channels,
        num_scales,
        decay_min=2.0,
        decay_max=2.0,
        heads=1,
        padding_mode="zeros",
        use_fft_conv=False,
        interpolate_mode="nearest",
    ):
        super().__init__()
        assert decay_min <= decay_max

        self.h = num_channels
        self.num_scales = num_scales
        self.kernel_length = kernel_size * (2 ** (num_scales - 1))

        self.heads = heads

        self.padding_mode = "constant" if padding_mode == "zeros" else padding_mode
        self.use_fft_conv = use_fft_conv
        self.interpolate_mode = interpolate_mode

        self.D = nn.Parameter(torch.randn(self.heads, self.h))

        total_padding = self.kernel_length - 1
        left_pad = total_padding // 2
        self.pad = [left_pad, total_padding - left_pad]

        # Init of conv kernels. There are more options here.
        # Full kernel is always normalized by initial kernel norm.
        self.kernel_list = nn.ParameterList()
        for _ in range(self.num_scales):
            kernel = nn.Parameter(torch.randn(self.heads, self.h, kernel_size))
            self.kernel_list.append(kernel)

        # Support multiple scales. Only makes sense in non-sparse setting.
        self.register_buffer(
            "multiplier",
            torch.linspace(decay_min, decay_max, self.h).view(1, -1, 1),
        )
        self.register_buffer("kernel_norm", torch.ones(self.heads, self.h, 1))
        self.register_buffer(
            "kernel_norm_initialized", torch.tensor(0, dtype=torch.bool)
        )

    def forward(self, x):
        signal_length = x.size(-1)

        kernel_list = []
        for i in range(self.num_scales):
            kernel = F.interpolate(
                self.kernel_list[i],
                scale_factor=2 ** (max(0, i - 1)),
                mode=self.interpolate_mode,
            ) * self.multiplier ** (self.num_scales - i - 1)
            kernel_list.append(kernel)
        k = torch.cat(kernel_list, dim=-1)

        if not self.kernel_norm_initialized:
            self.kernel_norm = k.norm(dim=-1, keepdim=True).detach()
            self.kernel_norm_initialized = torch.tensor(
                1, dtype=torch.bool, device=k.device
            )
            log.debug(f"Kernel norm: {self.kernel_norm.mean()}")
            log.debug(f"Kernel size: {k.size()}")

        assert k.size(-1) < signal_length
        if self.use_fft_conv:
            k = F.pad(k, (0, signal_length - k.size(-1)))

        k = k / self.kernel_norm

        # Convolution
        if self.use_fft_conv:
            if self.padding_mode == "constant":
                factor = 2
            elif self.padding_mode == "circular":
                factor = 1

            k_f = torch.fft.rfft(k, n=factor * signal_length)  # (C H L)
            u_f = torch.fft.rfft(x, n=factor * signal_length)  # (B H L)
            y_f = torch.einsum("bhl,chl->bchl", u_f, k_f)
            slice_start = self.kernel_length // 2
            y = torch.fft.irfft(y_f, n=factor * signal_length)

            if self.padding_mode == "constant":
                y = y[..., slice_start : slice_start + signal_length]  # (B C H L)
            elif self.padding_mode == "circular":
                y = torch.roll(y, -slice_start, dims=-1)
            y = rearrange(y, "b c h l -> b (h c) l")
        else:
            # Pytorch implements convolutions as cross-correlations! flip necessary
            y = F.conv1d(
                F.pad(x, self.pad, mode=self.padding_mode),
                rearrange(k.flip(-1), "c h l -> (h c) 1 l"),
                groups=self.h,
            )

        # # Compute D term in state space equation - essentially a skip connection
        y = y + rearrange(
            torch.einsum("bhl,ch->bchl", x, self.D),
            "b c h l -> b (h c) l",
        )

        return y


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


    
class AdaptiveFrequencyAdjustmentModule(nn.Module):
    def __init__(self, channels):
        self.fs = 256  # 输入信号的采样率
        self.theta = 0.1  # 系数 θ
        self.r = 0.5  # 初始比例 r

        # 计算卷积核大小
        super().__init__()
        self.conv_spatial = nn.Conv1d(1,channels, kernel_size=1, bias=True)
        self.conv_freq_in = nn.Conv1d(1, channels, kernel_size=1, bias=True)


        self.freq=AperiodicComponent(in_channel=channels,sample_rate=256,original_length=512)
        # self.time=SLConv(kernel_size=3,num_channels=channels,num_scales=3) ##改成多尺度，建模长时间序列
        # self.time=EEGTemporalConvUnit(in_channels=1,out_channels=channels,fs=256)
        self.time=WaveConv1d(channels=channels,n_heads=8)
        self.alpha=nn.Parameter(torch.tensor(1.0))
        self.beta=nn.Parameter(torch.tensor(1.0))
        
        
    def forward(self,x):
        # x_time=self.time(x)
        # x_time=self.time_2(x_time)
    
        x_time=self.conv_spatial(x)
        x_time=self.time(x_time)
        # x_time,_=self.att(x_time)
        x_freq=self.conv_freq_in(x)
        x_freq=self.freq(x_freq)
        return x_time*self.alpha+x_freq*self.beta
    
if __name__ == '__main__':
    x=torch.randn([32,64,512])
    model=AdaptiveFrequencyAdjustmentModule(channels=64)
    print(model(x).shape)
