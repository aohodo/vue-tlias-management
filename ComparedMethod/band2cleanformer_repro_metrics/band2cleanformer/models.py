import math
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_BANDS = (
    (0.0, 4.0),
    (4.0, 8.0),
    (8.0, 13.0),
    (13.0, 30.0),
    (30.0, 50.0),
    (50.0, None),  # None means Nyquist.
)


class FFTBandDecomposer(nn.Module):
    """
    FFT/iFFT band decomposition used by Band2CleanFormer.

    Input:
        x: [B, T]
    Output:
        bands: [B, num_bands, T]

    This module is intentionally stateless except for configuration so it can be
    safely used inside a channel-shared adapter for multi-channel EEG.
    """

    def __init__(
        self,
        sample_rate: float = 256.0,
        bands: Sequence[Tuple[float, Optional[float]]] = DEFAULT_BANDS,
    ) -> None:
        super().__init__()
        self.sample_rate = float(sample_rate)
        self.bands = tuple((float(lo), None if hi is None else float(hi)) for lo, hi in bands)

    def _get_masks(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Return frequency masks with shape [num_bands, F]."""
        # Keep a tiny per-instance cache. This avoids recreating rfftfreq/masks every batch.
        if not hasattr(self, "_mask_cache"):
            self._mask_cache = {}
        key = (seq_len, str(device), str(dtype))
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached

        freqs = torch.fft.rfftfreq(seq_len, d=1.0 / self.sample_rate).to(device)
        nyquist = self.sample_rate / 2.0
        masks = []
        for low, high in self.bands:
            upper = nyquist if high is None else min(high, nyquist)
            if low <= 0:
                mask = (freqs >= low) & (freqs <= upper)
            else:
                mask = (freqs >= low) & (freqs < upper)
            masks.append(mask.to(dtype))
        masks = torch.stack(masks, dim=0)
        self._mask_cache[key] = masks
        return masks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 2:
            raise ValueError(f"FFTBandDecomposer expects [B, T], got {tuple(x.shape)}")

        seq_len = x.shape[-1]
        spec = torch.fft.rfft(x, dim=-1)                       # [B, F]
        masks = self._get_masks(seq_len, x.device, spec.real.dtype).to(spec.dtype)  # [K, F]
        band_spec = spec.unsqueeze(1) * masks.unsqueeze(0)      # [B, K, F]
        bands = torch.fft.irfft(band_spec, n=seq_len, dim=-1)   # [B, K, T]
        return bands


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            raise ValueError(f"seq_len={seq_len} exceeds max_len={self.pe.size(1)}")
        return x + self.pe[:, :seq_len, :].to(x.dtype)


class ResidualConvBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dropout: float = 0.0) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=pad),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=pad),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class Band2CleanFormerCore(nn.Module):
    """
    Single-channel Band2CleanFormer core.

    Expected input is a six-band signal tensor [B, 6, T]. Output is [B, T].
    The architecture follows the paper-level description: residual/CNN encoder,
    sinusoidal positional encoding, Transformer encoder, and 1D CNN decoder.
    """

    def __init__(
        self,
        num_bands: int = 6,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        max_len: int = 4096,
        conv_blocks: int = 2,
        temporal_downsample: int = 1,
    ) -> None:
        super().__init__()
        self.num_bands = int(num_bands)
        self.d_model = int(d_model)
        self.temporal_downsample = max(1, int(temporal_downsample))

        self.input_proj = nn.Sequential(
            nn.Conv1d(num_bands, d_model, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, stride=self.temporal_downsample),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )
        self.res_blocks = nn.Sequential(*[
            ResidualConvBlock1D(d_model, kernel_size=3, dropout=dropout)
            for _ in range(conv_blocks)
        ])
        self.pos = PositionalEncoding(d_model=d_model, max_len=max_len)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.decoder = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Conv1d(d_model, 1, kernel_size=1),
        )

    def forward(self, bands: torch.Tensor) -> torch.Tensor:
        if bands.dim() != 3:
            raise ValueError(f"Band2CleanFormerCore expects [B, 6, T], got {tuple(bands.shape)}")
        if bands.size(1) != self.num_bands:
            raise ValueError(f"Expected {self.num_bands} bands, got {bands.size(1)}")

        orig_len = bands.size(-1)
        x = self.input_proj(bands)      # [B, D, T']
        x = self.res_blocks(x)          # [B, D, T']
        x = x.transpose(1, 2)           # [B, T', D]
        x = self.pos(x)
        x = self.transformer(x)         # [B, T', D]
        x = x.transpose(1, 2)           # [B, D, T']
        if x.size(-1) != orig_len:
            x = F.interpolate(x, size=orig_len, mode="linear", align_corners=False)
        out = self.decoder(x).squeeze(1)  # [B, T]
        return out


class ChannelSharedBand2CleanFormer(nn.Module):
    """
    Adapter wrapper for datasets that return multi-channel EEG [B, C, T].

    No dataset code needs to be changed. The wrapper converts [B, C, T] into
    [B*C, T], applies FFT six-band decomposition, runs the single-channel core,
    and restores [B, C, T].

    It also supports [B, T] single-channel input for EEGDenoiseNet-style data.
    """

    def __init__(
        self,
        sample_rate: float = 256.0,
        bands: Sequence[Tuple[float, Optional[float]]] = DEFAULT_BANDS,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        max_len: int = 4096,
        conv_blocks: int = 2,
        temporal_downsample: int = 1,
    ) -> None:
        super().__init__()
        self.decomposer = FFTBandDecomposer(sample_rate=sample_rate, bands=bands)
        self.core = Band2CleanFormerCore(
            num_bands=len(bands),
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_len=max_len,
            conv_blocks=conv_blocks,
            temporal_downsample=temporal_downsample,
        )

    def forward(self, noisy: torch.Tensor) -> torch.Tensor:
        if noisy.dim() == 2:
            bands = self.decomposer(noisy)
            return self.core(bands)

        if noisy.dim() == 3:
            bsz, channels, seq_len = noisy.shape
            flat = noisy.reshape(bsz * channels, seq_len)
            bands = self.decomposer(flat)
            flat_out = self.core(bands)
            return flat_out.reshape(bsz, channels, seq_len)

        raise ValueError(f"Expected noisy tensor [B,T] or [B,C,T], got {tuple(noisy.shape)}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
