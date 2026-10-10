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
        nn.init.zeros_(self.bias)


class PositionalEncoding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, noise_level):
        noise_level = noise_level.view(-1)
        count = self.dim // 2
        step = torch.arange(count, dtype=noise_level.dtype,
                            device=noise_level.device) / count
        encoding = noise_level.unsqueeze(1) * torch.exp(-ln(1e4) * step.unsqueeze(0))
        encoding = torch.cat([torch.sin(encoding), torch.cos(encoding)], dim=-1)
        return encoding.unsqueeze(-1)


class ScaledDotProductAttention(nn.Module):
    def __init__(self, d_k):
        super(ScaledDotProductAttention, self).__init__()
        self.d_k = d_k

    def forward(self, Q, K, V):
        scores = torch.matmul(Q, K.transpose(-1, -2)) / np.sqrt(self.d_k)
        attn = nn.Softmax(dim=-1)(scores)
        context = torch.matmul(attn, V)
        return context


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, d_k=64, d_v=64, n_heads=1):
        super(MultiHeadAttention, self).__init__()
        self.d_model = d_model
        self.d_k = d_k
        self.d_v = d_v
        self.n_heads = n_heads

        self.W_Q = nn.Linear(d_model, d_k * n_heads, bias=False)
        self.W_K = nn.Linear(d_model, d_k * n_heads, bias=False)
        self.W_V = nn.Linear(d_model, d_v * n_heads, bias=False)
        self.fc = nn.Linear(n_heads * d_v, d_model, bias=False)
        self.ln = nn.LayerNorm(d_model)
        self.attn = ScaledDotProductAttention(d_k)

    def forward(self, input_Q, input_K, input_V):
        residual, batch_size = input_Q, input_Q.size(0)

        Q = self.W_Q(input_Q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_K(input_K).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_V(input_V).view(batch_size, -1, self.n_heads, self.d_v).transpose(1, 2)

        context = self.attn(Q, K, V)
        context = context.transpose(1, 2).reshape(batch_size, -1, self.n_heads * self.d_v)
        output = self.fc(context)
        output = self.ln(output + residual)
        return output


class PoswiseFeedForwardNet(nn.Module):
    def __init__(self, d_model, d_ff=None):
        super(PoswiseFeedForwardNet, self).__init__()
        if d_ff is None:
            d_ff = d_model
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=False),
            nn.ReLU(),
            nn.Linear(d_ff, d_model, bias=False),
        )
        self.ln = nn.LayerNorm(d_model)

    def forward(self, inputs):
        residual = inputs
        output = self.fc(inputs)
        output = self.ln(output + residual)
        return output


class EncoderLayer(nn.Module):
    def __init__(self, d_model, d_ff=None, d_k=64, d_v=64, n_heads=1):
        super(EncoderLayer, self).__init__()
        self.enc_self_attn = MultiHeadAttention(d_model, d_k=d_k, d_v=d_v, n_heads=n_heads)
        self.pos_ffn = PoswiseFeedForwardNet(d_model, d_ff=d_ff)

    def forward(self, enc_inputs):
        enc_outputs = self.enc_self_attn(enc_inputs, enc_inputs, enc_inputs)
        enc_outputs = self.pos_ffn(enc_outputs)
        return enc_outputs


class FiLM(nn.Module):
    def __init__(self, input_dim, condition_dim):
        super(FiLM, self).__init__()
        self.conv_gamma = nn.Conv1d(in_channels=1, out_channels=input_dim, kernel_size=3, padding=1)
        self.conv_beta = nn.Conv1d(in_channels=1, out_channels=input_dim, kernel_size=3, padding=1)
        self.fc_gamma = nn.Linear(condition_dim, input_dim)
        self.fc_beta = nn.Linear(condition_dim, input_dim)

    def forward(self, x, condition):
        gamma = self.fc_gamma(condition)
        beta = self.fc_beta(condition)
        y = gamma * x + beta
        return y


class DualBranchDenoisingModel(nn.Module):
    """
    EEGDfus dual-branch denoising network adapted to multi-channel EEG.

    The original computation graph is kept unchanged:
    Conv local unit -> 3 Transformer encoder layers -> FiLM bridges -> output Conv.
    Only shape-related constants are parameterized so that [B, 19, T] inputs can be used.
    """
    def __init__(
        self,
        feats=64,
        in_channels=19,
        out_channels=None,
        seq_len=512,
        d_ff=None,
        d_k=64,
        d_v=64,
        n_heads=1,
    ):
        super(DualBranchDenoisingModel, self).__init__()
        if out_channels is None:
            out_channels = in_channels
        if d_ff is None:
            d_ff = seq_len

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.seq_len = seq_len
        self.feats = feats

        self.stream_x = nn.ModuleList([
            nn.Sequential(
                Conv1d(in_channels, feats, 3, padding=1),
                Conv1d(feats, feats, 3, padding=1),
            ),
            EncoderLayer(seq_len, d_ff=d_ff, d_k=d_k, d_v=d_v, n_heads=n_heads),
            EncoderLayer(seq_len, d_ff=d_ff, d_k=d_k, d_v=d_v, n_heads=n_heads),
            EncoderLayer(seq_len, d_ff=d_ff, d_k=d_k, d_v=d_v, n_heads=n_heads),
        ])

        self.stream_cond = nn.ModuleList([
            nn.Sequential(
                Conv1d(in_channels, feats, 3, padding=1),
                Conv1d(feats, feats, 3, padding=1),
            ),
            EncoderLayer(seq_len, d_ff=d_ff, d_k=d_k, d_v=d_v, n_heads=n_heads),
            EncoderLayer(seq_len, d_ff=d_ff, d_k=d_k, d_v=d_v, n_heads=n_heads),
            EncoderLayer(seq_len, d_ff=d_ff, d_k=d_k, d_v=d_v, n_heads=n_heads),
        ])

        self.embed = PositionalEncoding(feats)

        self.bridge = nn.ModuleList([
            FiLM(seq_len, 1),
            FiLM(seq_len, 1),
            FiLM(seq_len, 1),
            FiLM(seq_len, 1),
        ])

        self.conv_out = nn.Sequential(
            Conv1d(feats, feats, 3, padding=1),
            Conv1d(feats, out_channels, 3, padding=1),
        )

    def _check_input_shape(self, x, name):
        if x.dim() != 3:
            raise ValueError(f"{name} must be a 3-D tensor [B, C, T], got shape {tuple(x.shape)}")
        if x.size(1) != self.in_channels:
            raise ValueError(
                f"{name} channel mismatch: expected C={self.in_channels}, got C={x.size(1)}. "
                f"Input should be [B, {self.in_channels}, {self.seq_len}]."
            )
        if x.size(2) != self.seq_len:
            raise ValueError(
                f"{name} sequence length mismatch: expected T={self.seq_len}, got T={x.size(2)}. "
                f"Set seq_len={x.size(2)} when constructing DualBranchDenoisingModel if this is intentional."
            )

    def forward(self, x, cond, noise_scale):
        self._check_input_shape(x, "x")
        self._check_input_shape(cond, "cond")

        noise_embed = self.embed(noise_scale)
        xs = []
        for layer, br in zip(self.stream_x, self.bridge):
            x = layer(x)
            xs.append(br(x, noise_embed))

        for x, layer in zip(xs, self.stream_cond):
            cond = layer(cond) + x

        return self.conv_out(cond)


if __name__ == '__main__':
    net = DualBranchDenoisingModel(feats=80, in_channels=19, seq_len=512)
    x = torch.randn(10, 19, 512)
    y = torch.randn(10, 1)
    z = net(x, x, y)
    print(z.shape)  # expected: torch.Size([10, 19, 512])
