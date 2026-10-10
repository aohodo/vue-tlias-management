import math
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, hidden, 1),
            nn.GELU(),
            nn.Conv1d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.net(x)


class MultiScaleTemporalBlock(nn.Module):
    """FLANet-style multiscale temporal convolution.

    Original paper is single-channel. This implementation keeps all 19 EEG
    channels as input channels and maps [B, C, T] -> [B, base_channels, T/2].
    Kernel sizes follow the paper's sampling-rate rule roughly: 0.5%, 5%, 50%
    of fs, forced to odd numbers for same padding.
    """
    def __init__(self, in_ch: int = 19, base_channels: int = 64, fs: int = 256, dropout: float = 0.1):
        super().__init__()
        ks = [max(3, int(round(r * fs))) for r in (0.005, 0.05, 0.5)]
        ks = [k + 1 if k % 2 == 0 else k for k in ks]
        self.kernel_sizes = ks
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_ch, base_channels, kernel_size=k, padding=k // 2, bias=False),
                nn.BatchNorm1d(base_channels),
                nn.GELU(),
            ) for k in ks
        ])
        cat_ch = base_channels * 3
        self.fusion_main = nn.Sequential(
            nn.Conv1d(cat_ch, cat_ch, kernel_size=3, padding=1, groups=cat_ch, bias=False),
            nn.GELU(),
            SEBlock1D(cat_ch),
            nn.Conv1d(cat_ch, cat_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(cat_ch),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.reduce = nn.Sequential(
            nn.Conv1d(cat_ch, base_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.GELU(),
        )
        self.down = nn.Sequential(
            nn.Conv1d(base_channels, base_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.GELU(),
        )

    def forward(self, x):
        xs = [b(x) for b in self.branches]
        x_all = torch.cat(xs, dim=1)
        x_all = x_all + self.fusion_main(x_all)
        return self.down(self.reduce(x_all))


class SpatialSpectralAttentionBlock(nn.Module):
    """Parallel attention over temporal tokens and channel/feature tokens.

    Input/Output: [B, C, T]. This is a practical multichannel adaptation of the
    paper's SSAFE block. Temporal attention captures non-local temporal/spatial
    similarity; spectral attention treats feature channels as tokens and models
    dependencies among latent spectral-feature maps.
    """
    def __init__(self, channels: int = 64, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.temporal_attn = nn.MultiheadAttention(channels, num_heads, dropout=dropout, batch_first=True)
        self.norm_t = nn.LayerNorm(channels)
        self.spectral_attn = nn.MultiheadAttention(channels, num_heads, dropout=dropout, batch_first=True)
        self.norm_s = nn.LayerNorm(channels)
        self.map_t = nn.Sequential(nn.Conv1d(channels, channels, 1, bias=False), nn.BatchNorm1d(channels), nn.LeakyReLU(0.2))
        self.map_s = nn.Sequential(nn.Conv1d(channels, channels, 1, bias=False), nn.BatchNorm1d(channels), nn.LeakyReLU(0.2))
        self.out = nn.Sequential(nn.Conv1d(channels, channels, 1, bias=False), nn.BatchNorm1d(channels), nn.GELU(), nn.Dropout(dropout))

    def forward(self, x):
        b, c, t = x.shape
        xt = x.transpose(1, 2)  # [B,T,C]
        at, _ = self.temporal_attn(self.norm_t(xt), self.norm_t(xt), self.norm_t(xt), need_weights=False)
        x_temporal = (xt + at).transpose(1, 2)

        # feature-token attention. To keep embed_dim=channels, interpolate the time dimension to C.
        xs = F.interpolate(x, size=c, mode="linear", align_corners=False).transpose(1, 2)  # [B,C,C]
        ass, _ = self.spectral_attn(self.norm_s(xs), self.norm_s(xs), self.norm_s(xs), need_weights=False)
        x_spec = (xs + ass).transpose(1, 2)
        x_spec = F.interpolate(x_spec, size=t, mode="linear", align_corners=False)

        fused = torch.tanh(self.map_t(x_temporal)) * torch.sigmoid(self.map_s(x_spec))
        return x + self.out(fused)


class CircularDilatedConv1d(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.dilation = dilation
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, dilation=dilation, padding=0, bias=False)
        self.bn = nn.BatchNorm1d(channels)
        self.act = nn.LeakyReLU(0.2)

    def forward(self, x):
        pad = self.dilation
        x = F.pad(x, (pad, pad), mode="circular")
        return self.act(self.bn(self.conv(x)))


class FLANetGenerator(nn.Module):
    def __init__(self, in_ch: int = 19, seq_len: int = 512, base_channels: int = 64,
                 fs: int = 256, ssafe_blocks: int = 3, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.in_ch = in_ch
        self.seq_len = seq_len
        self.temporal = MultiScaleTemporalBlock(in_ch, base_channels, fs, dropout)
        self.ssafe = nn.Sequential(*[SpatialSpectralAttentionBlock(base_channels, heads, dropout) for _ in range(ssafe_blocks)])
        self.recon = nn.Sequential(
            CircularDilatedConv1d(base_channels, 1),
            CircularDilatedConv1d(base_channels, 2),
            CircularDilatedConv1d(base_channels, 4),
        )
        self.head = nn.Sequential(
            nn.Conv1d(base_channels, base_channels, 3, padding=1, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.GELU(),
            nn.Conv1d(base_channels, in_ch, 1),
        )

    def forward(self, noisy):
        x = self.temporal(noisy)
        x = self.ssafe(x)
        x = self.recon(x)
        x = F.interpolate(x, size=self.seq_len, mode="linear", align_corners=False)
        residual = self.head(x)
        return noisy + residual


class PatchDiscriminator(nn.Module):
    """1D discriminator. Returns score and intermediate features for SDD loss."""
    def __init__(self, in_ch: int = 19, base: int = 64):
        super().__init__()
        layers = []
        ch = in_ch
        feats = [base, base * 2, base * 4]
        self.blocks = nn.ModuleList()
        for out in feats:
            self.blocks.append(nn.Sequential(
                nn.Conv1d(ch, out, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm1d(out),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv1d(out, out, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm1d(out),
                nn.LeakyReLU(0.2, inplace=True),
            ))
            ch = out
        self.fc = nn.Linear(ch, 1)

    def forward(self, x, return_features: bool = False):
        feat = x
        intermediates = []
        for block in self.blocks:
            feat = block(feat)
            intermediates.append(feat)
        pooled = feat.mean(dim=-1)
        score = self.fc(pooled).squeeze(-1)
        if return_features:
            return score, intermediates[-1]
        return score
