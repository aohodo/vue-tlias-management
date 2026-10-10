from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .convssd import ConvSSDBlock


class DownsampleBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.PReLU(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UpsampleBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.PReLU(out_channels),
        )

    def forward(self, x: torch.Tensor, target_len: int) -> torch.Tensor:
        x = F.interpolate(x, size=target_len, mode="linear", align_corners=False)
        return self.conv(x)


class LinearProjectionHead(nn.Module):
    """Sequence-preserving projection head.

    The paper describes GAP + linear projection. To keep the required EEG output length,
    this implementation uses a global-context gate from GAP and a per-time-step linear
    head, producing [B, out_channels, L].
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.context = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(in_channels, in_channels, kernel_size=1),
            nn.PReLU(in_channels),
            nn.Conv1d(in_channels, in_channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.linear1 = nn.Linear(in_channels, in_channels)
        self.act = nn.PReLU(in_channels)
        self.norm = nn.LayerNorm(in_channels)
        self.linear2 = nn.Linear(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.context(x)
        x = x * gate
        x = x.transpose(1, 2)  # [B, L, C]
        x = self.linear1(x)
        x = self.act(x.transpose(1, 2)).transpose(1, 2)
        x = self.norm(x)
        x = self.linear2(x)
        return x.transpose(1, 2)


class DenoiseMamba(nn.Module):
    def __init__(self, in_channels: int = 19, out_channels: int = 19, base_dim: int = 64,
                 dropout: float = 0.2, ssd_backend: str = "fallback", d_state: int = 16,
                 residual_output: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.residual_output = residual_output

        dims = [base_dim, base_dim * 2, base_dim * 4, base_dim * 8]

        self.embedding = nn.Sequential(
            nn.Conv1d(in_channels, dims[0], kernel_size=3, padding=1, bias=False),
            nn.PReLU(dims[0]),
            nn.BatchNorm1d(dims[0]),
            nn.Conv1d(dims[0], dims[0], kernel_size=3, padding=1, bias=False),
            nn.PReLU(dims[0]),
            nn.BatchNorm1d(dims[0]),
        )

        self.enc0 = ConvSSDBlock(dims[0], backend=ssd_backend, d_state=d_state, dropout=dropout)
        self.down0 = DownsampleBlock(dims[0], dims[1])
        self.enc1 = ConvSSDBlock(dims[1], backend=ssd_backend, d_state=d_state, dropout=dropout)
        self.down1 = DownsampleBlock(dims[1], dims[2])
        self.enc2 = ConvSSDBlock(dims[2], backend=ssd_backend, d_state=d_state, dropout=dropout)
        self.down2 = DownsampleBlock(dims[2], dims[3])

        self.bottleneck = ConvSSDBlock(dims[3], backend=ssd_backend, d_state=d_state, dropout=dropout)

        self.up2 = UpsampleBlock(dims[3], dims[2])
        self.fuse2 = nn.Conv1d(dims[2] * 2, dims[2], kernel_size=1, bias=False)
        self.dec2 = ConvSSDBlock(dims[2], backend=ssd_backend, d_state=d_state, dropout=dropout)

        self.up1 = UpsampleBlock(dims[2], dims[1])
        self.fuse1 = nn.Conv1d(dims[1] * 2, dims[1], kernel_size=1, bias=False)
        self.dec1 = ConvSSDBlock(dims[1], backend=ssd_backend, d_state=d_state, dropout=dropout)

        self.up0 = UpsampleBlock(dims[1], dims[0])
        self.fuse0 = nn.Conv1d(dims[0] * 2, dims[0], kernel_size=1, bias=False)
        self.dec0 = ConvSSDBlock(dims[0], backend=ssd_backend, d_state=d_state, dropout=dropout)

        self.head = LinearProjectionHead(dims[0], out_channels)

    def forward(self, noisy: torch.Tensor) -> torch.Tensor:
        if noisy.ndim != 3:
            raise ValueError(f"Expected input [B,C,L], got {tuple(noisy.shape)}")
        x = self.embedding(noisy)
        s0 = self.enc0(x)                 # [B, 64, L]
        x = self.down0(s0)                # [B, 128, L/2]
        s1 = self.enc1(x)
        x = self.down1(s1)                # [B, 256, L/4]
        s2 = self.enc2(x)
        x = self.down2(s2)                # [B, 512, L/8]
        x = self.bottleneck(x)

        x = self.up2(x, target_len=s2.shape[-1])
        x = self.dec2(self.fuse2(torch.cat([x, s2], dim=1)))
        x = self.up1(x, target_len=s1.shape[-1])
        x = self.dec1(self.fuse1(torch.cat([x, s1], dim=1)))
        x = self.up0(x, target_len=s0.shape[-1])
        x = self.dec0(self.fuse0(torch.cat([x, s0], dim=1)))

        out = self.head(x)
        if self.residual_output and noisy.shape[1] == out.shape[1]:
            out = noisy + out
        return out


def build_model(config: dict) -> DenoiseMamba:
    m = config.get("model", config)
    return DenoiseMamba(
        in_channels=int(m.get("in_channels", 19)),
        out_channels=int(m.get("out_channels", 19)),
        base_dim=int(m.get("base_dim", 64)),
        dropout=float(m.get("dropout", 0.2)),
        ssd_backend=str(m.get("ssd_backend", "fallback")),
        d_state=int(m.get("d_state", 16)),
        residual_output=bool(m.get("residual_output", False)),
    )
