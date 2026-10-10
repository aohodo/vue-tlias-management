from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., dim]
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: Optional[int] = None, kernel_size: int = 3,
                 padding: Optional[int] = None, bias: bool = False):
        super().__init__()
        out_channels = out_channels or in_channels
        if padding is None:
            padding = kernel_size // 2
        self.depthwise = nn.Conv1d(in_channels, in_channels, kernel_size=kernel_size,
                                   padding=padding, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class ConvBNPReLU(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 stride: int = 1, groups: int = 1, dropout: float = 0.0):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                      groups=groups, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.PReLU(out_channels),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class LongConvSSDCore(nn.Module):
    """Pure-PyTorch SSD-like temporal core.

    This is the default fallback when mamba-ssm/Mamba2 is unavailable. It keeps the same
    tensor contract as Mamba2: input and output are [B, L, D]. The module combines gated
    projection, local depthwise convolution, and several dilated depthwise convolutions to
    give a fast long-context sequence mixer.
    """

    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.in_proj = nn.Linear(dim, dim * 2)
        self.local = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False)
        self.dilated = nn.ModuleList([
            nn.Conv1d(dim, dim, kernel_size=3, padding=d, dilation=d, groups=dim, bias=False)
            for d in (1, 2, 4, 8)
        ])
        self.mix = nn.Conv1d(dim, dim, kernel_size=1, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D]
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        u_ch = u.transpose(1, 2)  # [B, D, L]
        y = self.local(u_ch)
        for conv in self.dilated:
            y = y + conv(u_ch)
        y = self.mix(y).transpose(1, 2)
        y = F.silu(gate) * y
        y = self.out_proj(y)
        return self.dropout(y)


class Mamba2OrFallback(nn.Module):
    def __init__(self, dim: int, backend: str = "fallback", d_state: int = 16, dropout: float = 0.0):
        super().__init__()
        self.backend = "fallback"
        self.core: nn.Module
        if backend in {"mamba2", "auto"}:
            try:
                from mamba_ssm import Mamba # type: ignore
                self.core = Mamba(d_model=dim, d_state=d_state, d_conv=3, expand=2)
                self.backend = "mamba2"
            except Exception:
                if backend == "mamba2":
                    print("[warning] mamba_ssm.Mamba2 import failed; using LongConvSSDCore fallback.")
                self.core = LongConvSSDCore(dim=dim, dropout=dropout)
        else:
            self.core = LongConvSSDCore(dim=dim, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.core(x))


class SpatialMixingSSD(nn.Module):
    """Channel/spatial-axis mixer for EEG feature maps.

    Input/output: [B, L, D]. For every temporal step, it scans/mixes along the feature
    dimension D using a depthwise-like 1-D convolution over the spatial axis and a gated MLP.
    """

    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.spatial_conv = nn.Conv1d(1, 1, kernel_size=3, padding=1, bias=False)
        self.proj = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, l, d = x.shape
        s = x.reshape(b * l, 1, d)
        s = self.spatial_conv(s).reshape(b, l, d)
        return self.proj(s)
