"""
Cold Diffusion compatible GIU + ConvSSD-lite model.

Rule preserved:
    input : x_t, t
    output: predicted x_0
No fixed noisy condition is used.

Suggested replacement for models_new/denoising_model_eegdnet.py experiments.
"""

import torch
import torch.nn as nn

from .GIU.GIU import GIU
from .mamba_blocks.mamba_encoder import EncoderLayer
from .time_blocks.time_embedding import PositionalEncoding


class Conv1d(nn.Conv1d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_normal_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


class ResidualTCA(nn.Module):
    """
    Safer FiLM-style time conditioning.

    Original TCA:
        y = gamma * x + beta

    This version:
        y = x * (1 + gamma) + beta

    The last linear layer is zero-initialized, so the module starts
    approximately as an identity mapping. This is usually safer for EEG
    denoising because early training will not aggressively perturb clean or
    low-artifact channels.
    """
    def __init__(self, input_dim=512, condition_dim=1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(condition_dim, input_dim * 2),
            nn.GELU(),
            nn.Linear(input_dim * 2, input_dim * 2),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x, t_embed):
        # t_embed: [B, C, 1] from current PositionalEncoding
        film = self.mlp(t_embed)            # [B, C, 2*T]
        gamma, beta = film.chunk(2, dim=-1) # [B, C, T], [B, C, T]
        return x * (1.0 + gamma) + beta


class ConvSSDLiteBlock(nn.Module):
    """
    Lightweight ConvSSD-style block inspired by DenoiseMamba.

    It uses channel segmentation:
      - local branch: depthwise separable convolution for short-time details
      - global branch: one Mamba encoder for long temporal context
      - learnable feature fusion + depthwise separable refinement

    Input/output: [B, C, T]
    """
    def __init__(self, channels=64, dropout=0.1):
        super().__init__()
        assert channels % 2 == 0, "channels must be even for channel split"
        half = channels // 2

        self.local = nn.Sequential(
            nn.Conv1d(half, half, kernel_size=3, padding=1, groups=half, bias=False),
            nn.Conv1d(half, half, kernel_size=1, bias=True),
            nn.BatchNorm1d(half),
            nn.PReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(half, half, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(half),
            nn.PReLU(),
        )

        self.global_block = EncoderLayer(emb_size=half)

        self.r_local = nn.Parameter(torch.ones(1, half, 1))
        self.r_global = nn.Parameter(torch.ones(1, half, 1))

        self.fuse = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv1d(channels, channels, kernel_size=1, bias=True),
            nn.BatchNorm1d(channels),
            nn.PReLU(),
        )

    def forward(self, x):
        x_local, x_global = torch.chunk(x, 2, dim=1)
        y_local = self.local(x_local)
        y_global = self.global_block(x_global)
        y = torch.cat([self.r_local * y_local, self.r_global * y_global], dim=1)
        return self.fuse(y) + x


class TimeScaledResidualGateHead(nn.Module):
    """
    Cold Diffusion compatible residual-gated head.

    It still predicts x_0 from x_t and t only:
        x0_hat = x_t - scale(t) * gate(x_t,t) * artifact(x_t,t)

    No external noisy condition is introduced.
    """
    def __init__(self, feats=64, input_channel=19, max_timesteps=100):
        super().__init__()
        self.max_timesteps = max_timesteps

        self.artifact_head = nn.Sequential(
            Conv1d(feats, feats, kernel_size=3, padding=1),
            nn.PReLU(),
            Conv1d(feats, input_channel, kernel_size=3, padding=1),
        )
        self.gate_head = nn.Sequential(
            Conv1d(feats, feats, kernel_size=3, padding=1),
            nn.PReLU(),
            Conv1d(feats, input_channel, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

        # Start conservatively: artifact prediction near zero.
        nn.init.zeros_(self.artifact_head[-1].weight)
        nn.init.zeros_(self.artifact_head[-1].bias)

    def forward(self, x_t, h, t):
        artifact = self.artifact_head(h)
        gate = self.gate_head(h)

        # Larger t means stronger degradation, so allow larger correction.
        # Shape: [B, 1, 1]
        scale = (t.float().view(-1, 1, 1) + 1.0) / float(max(self.max_timesteps, 1))
        scale = scale.clamp(0.0, 1.0)

        return x_t - scale * gate * artifact


class GIUConvSSDColdDenoisingModel(nn.Module):
    """
    Recommended version:
        GIU -> ConvSSD-lite -> ResidualTCA -> one time-aware Mamba -> residual-gate head

    The first argument is kept for compatibility with your current call:
        model(x_t, x_t, t)
    but it is intentionally ignored, same as your current implementation.
    """
    def __init__(self, input_channel=19, feats=64, seq_len=512, max_timesteps=100, dropout=0.1):
        super().__init__()
        self.GIU = GIU(input_channel=input_channel, hidden_channels=feats)

        # Replace the first pre-time Mamba with a lighter local-global block.
        self.convssd_lite = ConvSSDLiteBlock(channels=feats, dropout=dropout)

        self.t_embed = PositionalEncoding(feats)
        self.bridge2 = ResidualTCA(input_dim=seq_len, condition_dim=1)

        # Keep one Mamba after time conditioning.
        self.time_mamba = EncoderLayer(emb_size=feats)

        self.head = TimeScaledResidualGateHead(
            feats=feats,
            input_channel=input_channel,
            max_timesteps=max_timesteps,
        )

    def forward(self, _, x_t, t):
        t_embed = self.t_embed(t)          # [B, feats, 1]
        h = self.GIU(x_t)                 # [B, feats, T]
        h = self.convssd_lite(h)          # [B, feats, T]
        h = self.bridge2(h, t_embed)      # [B, feats, T]
        h = self.time_mamba(h) + h        # [B, feats, T]
        return self.head(x_t, h, t)       # [B, input_channel, T]
