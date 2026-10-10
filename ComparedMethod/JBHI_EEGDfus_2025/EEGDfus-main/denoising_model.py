"""
Channel- and length-configurable EEGDfus denoising backbone.

The original EEGDfus implementation hard-coded a single input/output channel
and used a module-level d_model equal to the sequence length.  This version keeps
that original computation pattern, but exposes input_channels, output_channels,
and seq_len so the same model can be used for 1-channel EEGDenoiseNet and
19-channel SSED data.
"""

import numpy as np
import torch
import torch.nn as nn
from math import log as ln


class Conv1d(nn.Conv1d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_normal_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


class PositionalEncoding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = int(dim)

    def forward(self, noise_level: torch.Tensor) -> torch.Tensor:
        noise_level = noise_level.view(-1)
        count = max(1, self.dim // 2)
        step = torch.arange(count, dtype=noise_level.dtype, device=noise_level.device) / count
        encoding = noise_level.unsqueeze(1) * torch.exp(-ln(1e4) * step.unsqueeze(0))
        encoding = torch.cat([torch.sin(encoding), torch.cos(encoding)], dim=-1)
        if encoding.shape[1] < self.dim:
            pad = torch.zeros(encoding.shape[0], self.dim - encoding.shape[1], dtype=encoding.dtype, device=encoding.device)
            encoding = torch.cat([encoding, pad], dim=1)
        elif encoding.shape[1] > self.dim:
            encoding = encoding[:, : self.dim]
        return encoding.unsqueeze(-1)


class ScaledDotProductAttention(nn.Module):
    def __init__(self, d_k: int):
        super().__init__()
        self.d_k = int(d_k)

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(Q, K.transpose(-1, -2)) / np.sqrt(self.d_k)
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn, V)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, d_k: int = 64, d_v: int = 64, n_heads: int = 1):
        super().__init__()
        self.d_model = int(d_model)
        self.d_k = int(d_k)
        self.d_v = int(d_v)
        self.n_heads = int(n_heads)
        self.W_Q = nn.Linear(self.d_model, self.d_k * self.n_heads, bias=False)
        self.W_K = nn.Linear(self.d_model, self.d_k * self.n_heads, bias=False)
        self.W_V = nn.Linear(self.d_model, self.d_v * self.n_heads, bias=False)
        self.fc = nn.Linear(self.n_heads * self.d_v, self.d_model, bias=False)
        self.ln = nn.LayerNorm(self.d_model)
        self.attn = ScaledDotProductAttention(self.d_k)

    def forward(self, input_Q: torch.Tensor, input_K: torch.Tensor, input_V: torch.Tensor) -> torch.Tensor:
        residual, batch_size = input_Q, input_Q.size(0)
        Q = self.W_Q(input_Q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_K(input_K).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_V(input_V).view(batch_size, -1, self.n_heads, self.d_v).transpose(1, 2)
        context = self.attn(Q, K, V)
        context = context.transpose(1, 2).reshape(batch_size, -1, self.n_heads * self.d_v)
        output = self.fc(context)
        return self.ln(output + residual)


class PoswiseFeedForwardNet(nn.Module):
    def __init__(self, d_model: int, d_ff: int = 512):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=False),
            nn.ReLU(),
            nn.Linear(d_ff, d_model, bias=False),
        )
        self.ln = nn.LayerNorm(d_model)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = inputs
        output = self.fc(inputs)
        return self.ln(output + residual)


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int = 512, d_k: int = 64, d_v: int = 64, n_heads: int = 1):
        super().__init__()
        self.enc_self_attn = MultiHeadAttention(d_model=d_model, d_k=d_k, d_v=d_v, n_heads=n_heads)
        self.pos_ffn = PoswiseFeedForwardNet(d_model=d_model, d_ff=d_ff)

    def forward(self, enc_inputs: torch.Tensor) -> torch.Tensor:
        enc_outputs = self.enc_self_attn(enc_inputs, enc_inputs, enc_inputs)
        enc_outputs = self.pos_ffn(enc_outputs)
        return enc_outputs


class FiLM(nn.Module):
    def __init__(self, input_dim: int, condition_dim: int):
        super().__init__()
        self.fc_gamma = nn.Linear(condition_dim, input_dim)
        self.fc_beta = nn.Linear(condition_dim, input_dim)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        gamma = self.fc_gamma(condition)
        beta = self.fc_beta(condition)
        return gamma * x + beta


class DualBranchDenoisingModel(nn.Module):
    def __init__(
        self,
        feats: int = 64,
        input_channels: int = 1,
        output_channels: int | None = None,
        seq_len: int = 512,
        d_ff: int = 512,
        d_k: int = 64,
        d_v: int = 64,
        n_heads: int = 1,
    ):
        super().__init__()
        feats = int(feats)
        input_channels = int(input_channels)
        output_channels = int(output_channels if output_channels is not None else input_channels)
        seq_len = int(seq_len)

        self.feats = feats
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.seq_len = seq_len

        self.stream_x = nn.ModuleList([
            nn.Sequential(
                Conv1d(input_channels, feats, 3, padding=1),
                Conv1d(feats, feats, 3, padding=1),
            ),
            EncoderLayer(seq_len, d_ff=d_ff, d_k=d_k, d_v=d_v, n_heads=n_heads),
            EncoderLayer(seq_len, d_ff=d_ff, d_k=d_k, d_v=d_v, n_heads=n_heads),
            EncoderLayer(seq_len, d_ff=d_ff, d_k=d_k, d_v=d_v, n_heads=n_heads),
        ])

        self.stream_cond = nn.ModuleList([
            nn.Sequential(
                Conv1d(input_channels, feats, 3, padding=1),
                Conv1d(feats, feats, 3, padding=1),
            ),
            EncoderLayer(seq_len, d_ff=d_ff, d_k=d_k, d_v=d_v, n_heads=n_heads),
            EncoderLayer(seq_len, d_ff=d_ff, d_k=d_k, d_v=d_v, n_heads=n_heads),
            EncoderLayer(seq_len, d_ff=d_ff, d_k=d_k, d_v=d_v, n_heads=n_heads),
        ])

        self.embed = PositionalEncoding(feats)
        self.bridge = nn.ModuleList([FiLM(seq_len, 1) for _ in range(4)])

        self.conv_out = nn.Sequential(
            Conv1d(feats, feats, 3, padding=1),
            Conv1d(feats, output_channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor, noise_scale: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3 or cond.dim() != 3:
            raise ValueError(f"Expected x and cond with shape [B, C, T], got {x.shape} and {cond.shape}")
        if x.shape[1] != self.input_channels or cond.shape[1] != self.input_channels:
            raise ValueError(
                f"Model was built for {self.input_channels} input channels, "
                f"got x={x.shape[1]}, cond={cond.shape[1]}"
            )
        if x.shape[-1] != self.seq_len or cond.shape[-1] != self.seq_len:
            raise ValueError(
                f"Model was built for seq_len={self.seq_len}, "
                f"got x={x.shape[-1]}, cond={cond.shape[-1]}"
            )

        noise_embed = self.embed(noise_scale)
        xs = []
        for layer, br in zip(self.stream_x, self.bridge):
            x = layer(x)
            xs.append(br(x, noise_embed))

        for skip, layer in zip(xs, self.stream_cond):
            cond = layer(cond) + skip

        return self.conv_out(cond)


if __name__ == "__main__":
    for c in (1, 19):
        net = DualBranchDenoisingModel(feats=32, input_channels=c, output_channels=c, seq_len=512)
        x = torch.randn(2, c, 512)
        t = torch.randn(2, 1)
        y = net(x, x, t)
        print(c, y.shape)
