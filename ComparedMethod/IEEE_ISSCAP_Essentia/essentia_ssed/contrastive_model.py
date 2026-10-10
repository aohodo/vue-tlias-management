import torch
import torch.nn as nn


class DeepSeparator(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 4, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(1, 4, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(1, 4, kernel_size=11, padding=5)
        self.conv4 = nn.Conv1d(1, 4, kernel_size=15, padding=7)
        self.act = nn.LeakyReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([
            self.act(self.conv1(x)),
            self.act(self.conv2(x)),
            self.act(self.conv3(x)),
            self.act(self.conv4(x)),
        ], dim=1)


class ContrastiveMLPNew(nn.Module):
    def __init__(self, in_channel: int, out_channel: int):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv1d(in_channel, out_channel, 3, padding=1),
            nn.LeakyReLU(),
            nn.Conv1d(out_channel, out_channel, 3, stride=2, padding=1),
            nn.LeakyReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(x)


class ContrastiveSemanticNew(nn.Module):
    """Dynamic-length version of the original ContrastiveSemantic_New.

    Original Essentia hard-codes signal length 1000. This version keeps the same
    conv/downsample design but derives the final linear size from signal_length.
    """

    def __init__(self, signal_length: int = 512):
        super().__init__()
        if signal_length % 8 != 0:
            raise ValueError('signal_length must be divisible by 8 for the original three-level semantic encoder.')
        self.signal_length = int(signal_length)
        channels = [1, 16, 32, 64]
        self.convs = nn.ModuleList([
            ContrastiveMLPNew(channels[i], channels[i + 1]) for i in range(len(channels) - 1)
        ])
        self.channel_down = nn.Sequential(
            nn.Conv1d(64, 8, 1),
            nn.LeakyReLU(),
        )
        self.l = nn.Sequential(
            nn.Linear(self.signal_length, self.signal_length),
            nn.LeakyReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        for conv in self.convs:
            x = conv(x)
        x = self.channel_down(x)
        x = x.reshape(x.shape[0], -1)
        return self.l(x)


class ContrastiveSemanticF(nn.Module):
    def __init__(self, signal_length: int = 512):
        super().__init__()
        self.signal_length = int(signal_length)
        self.norm = nn.LayerNorm(self.signal_length)

    def temporal2frequency(self, x: torch.Tensor) -> torch.Tensor:
        # Preserve the original implementation choice: cosine transform before FFT.
        x = torch.cos(x)
        x = torch.fft.rfft(x)
        half = self.signal_length // 2
        x = x[:, :half]
        x_m = torch.abs(x)
        x_p = torch.angle(x)
        return torch.cat((x_m, x_p), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.temporal2frequency(x))


class ContrastiveSemanticTFNew(nn.Module):
    """Dynamic-length version of original ContrastiveSemanticTF_New."""

    def __init__(self, signal_length: int = 512):
        super().__init__()
        self.signal_length = int(signal_length)
        self.temporalNet = ContrastiveSemanticNew(signal_length)
        self.t2f = ContrastiveSemanticF(signal_length)
        self.frequencyNet = ContrastiveSemanticNew(signal_length)
        self.tf_fusion = nn.Sequential(
            nn.Linear(self.signal_length * 2, self.signal_length),
            nn.LeakyReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_t = self.temporalNet(x)
        x_f = self.t2f(x)
        x_f = self.frequencyNet(x_f)
        return self.tf_fusion(torch.cat((x_t, x_f), dim=-1))


class ContrastiveSemanticMultiNew(nn.Module):
    """Multi-channel semantic encoder for Essentia-MC.

    Input:  [B, C, L]
    Output: [B, L]

    It keeps the original three-level temporal downsampling design but replaces
    the first single-channel Conv1d input with a C-channel input. The final
    flattened size remains L because 64 -> 8 channels and L -> L/8 samples.
    """

    def __init__(self, signal_length: int = 512, input_channels: int = 19):
        super().__init__()
        if signal_length % 8 != 0:
            raise ValueError('signal_length must be divisible by 8 for the three-level semantic encoder.')
        self.signal_length = int(signal_length)
        self.input_channels = int(input_channels)
        channels = [self.input_channels, 16, 32, 64]
        self.convs = nn.ModuleList([
            ContrastiveMLPNew(channels[i], channels[i + 1]) for i in range(len(channels) - 1)
        ])
        self.channel_down = nn.Sequential(
            nn.Conv1d(64, 8, 1),
            nn.LeakyReLU(),
        )
        self.l = nn.Sequential(
            nn.Linear(self.signal_length, self.signal_length),
            nn.LeakyReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        if x.ndim != 3:
            raise ValueError(f'Expected [B,L] or [B,C,L], got {tuple(x.shape)}')
        for conv in self.convs:
            x = conv(x)
        x = self.channel_down(x)
        x = x.reshape(x.shape[0], -1)
        return self.l(x)


class ContrastiveSemanticFMulti(nn.Module):
    """Frequency transform for multi-channel EEG.

    Input/Output shape is [B, C, L]. The transform follows the original
    Essentia implementation: cosine nonlinearity, rFFT, then magnitude and
    phase concatenation along the temporal/frequency axis.
    """

    def __init__(self, signal_length: int = 512):
        super().__init__()
        self.signal_length = int(signal_length)
        self.norm = nn.LayerNorm(self.signal_length)

    def temporal2frequency(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        x = torch.cos(x)
        x = torch.fft.rfft(x, dim=-1)
        half = self.signal_length // 2
        x = x[..., :half]
        x_m = torch.abs(x)
        x_p = torch.angle(x)
        return torch.cat((x_m, x_p), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.temporal2frequency(x))


class ContrastiveSemanticTFMulti(nn.Module):
    """Multi-channel temporal-frequency semantic encoder for Essentia-MC.

    Input:  [B, C, L]
    Output: [B, L]
    """

    def __init__(self, signal_length: int = 512, input_channels: int = 19):
        super().__init__()
        self.signal_length = int(signal_length)
        self.input_channels = int(input_channels)
        self.temporalNet = ContrastiveSemanticMultiNew(signal_length, input_channels)
        self.t2f = ContrastiveSemanticFMulti(signal_length)
        self.frequencyNet = ContrastiveSemanticMultiNew(signal_length, input_channels)
        self.tf_fusion = nn.Sequential(
            nn.Linear(self.signal_length * 2, self.signal_length),
            nn.LeakyReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_t = self.temporalNet(x)
        x_f = self.t2f(x)
        x_f = self.frequencyNet(x_f)
        return self.tf_fusion(torch.cat((x_t, x_f), dim=-1))
