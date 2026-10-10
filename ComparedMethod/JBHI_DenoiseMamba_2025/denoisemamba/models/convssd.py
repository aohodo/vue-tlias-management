from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import DepthwiseSeparableConv1d, Mamba2OrFallback, RMSNorm, SpatialMixingSSD


class LocalConvBranch(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.PReLU(channels),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.PReLU(channels),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SpatioTemporalSSDBranch(nn.Module):
    def __init__(self, channels: int, backend: str = "fallback", d_state: int = 16, dropout: float = 0.2):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.in_linear = nn.Linear(channels, channels)
        self.temporal_dwconv = nn.Conv1d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.temporal_ssd = Mamba2OrFallback(channels, backend=backend, d_state=d_state, dropout=dropout)
        self.spatial_mixer = SpatialMixingSSD(channels, dropout=dropout)
        self.skip_linear = nn.Linear(channels, channels)
        self.rms_norm = RMSNorm(channels)
        self.out_linear = nn.Linear(channels, channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, L]
        h = x.transpose(1, 2)          # [B, L, C]
        h = self.norm(h)
        h = self.in_linear(h)

        temporal_in = self.temporal_dwconv(h.transpose(1, 2)).transpose(1, 2)
        y_t = self.temporal_ssd(temporal_in)
        y_s = self.spatial_mixer(h)
        y_skip = F.silu(self.skip_linear(h))

        y = self.rms_norm(y_t + y_s + y_skip)
        y = self.out_linear(y)
        return self.dropout(y).transpose(1, 2)


class ConvSSDBlock(nn.Module):
    """ConvSSD block from the DenoiseMamba paper.

    The input channels are split into a local convolution branch and a global
    spatiotemporal SSD/Mamba branch. Two learnable channel-wise parameters scale
    the branches before concatenation and depthwise separable fusion.
    """

    def __init__(self, channels: int, backend: str = "fallback", d_state: int = 16, dropout: float = 0.2):
        super().__init__()
        if channels < 2:
            raise ValueError("ConvSSDBlock requires at least 2 channels")
        c_conv = channels // 2
        c_ssd = channels - c_conv
        self.c_conv = c_conv
        self.c_ssd = c_ssd
        self.local_branch = LocalConvBranch(c_conv, dropout=dropout)
        self.ssd_branch = SpatioTemporalSSDBranch(c_ssd, backend=backend, d_state=d_state, dropout=dropout)
        self.r1 = nn.Parameter(torch.ones(1, c_conv, 1))
        self.r2 = nn.Parameter(torch.ones(1, c_ssd, 1))
        self.fusion = nn.Sequential(
            DepthwiseSeparableConv1d(channels, channels, kernel_size=3, bias=False),
            nn.BatchNorm1d(channels),
            nn.PReLU(channels),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_conv, x_ssd = torch.split(x, [self.c_conv, self.c_ssd], dim=1)
        y_conv = self.local_branch(x_conv) * self.r1
        y_ssd = self.ssd_branch(x_ssd) * self.r2
        y = torch.cat([y_conv, y_ssd], dim=1)
        y = self.fusion(y)
        return x + y
