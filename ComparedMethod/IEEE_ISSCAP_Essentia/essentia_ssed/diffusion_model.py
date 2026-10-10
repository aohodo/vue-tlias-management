import math
from functools import partial
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import einsum, nn
from einops import rearrange, reduce
from einops.layers.torch import Rearrange

from .func import default, exists


def Upsample(dim, dim_out=None):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode='nearest'),
        nn.Conv1d(dim, default(dim_out, dim), 3, padding=1),
    )


def Downsample(dim, dim_out=None):
    return nn.Sequential(
        Rearrange('b c (l p1) -> b (c p1) l', p1=2),
        nn.Conv1d(dim * 2, default(dim_out, dim), 1),
    )


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, *args, **kwargs):
        return self.fn(x, *args, **kwargs) + x


class WeightStandardizedConv1d(nn.Conv1d):
    def forward(self, x):
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3
        weight = self.weight
        mean = reduce(weight, 'o ... -> o 1 1', 'mean')
        var = reduce(weight, 'o ... -> o 1 1', partial(torch.var, unbiased=False))
        normalized_weight = (weight - mean) * (var + eps).rsqrt()
        return F.conv1d(x, normalized_weight, self.bias, self.stride, self.padding, self.dilation, self.groups)


class LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.g = nn.Parameter(torch.ones(1, dim, 1))

    def forward(self, x):
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3
        var = torch.var(x, dim=1, unbiased=False, keepdim=True)
        mean = torch.mean(x, dim=1, keepdim=True)
        return (x - mean) * (var + eps).rsqrt() * self.g


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = LayerNorm(dim)

    def forward(self, x, *args):
        return self.fn(self.norm(x), *args)


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / max(half_dim - 1, 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None].float() * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return emb


class Block(nn.Module):
    def __init__(self, dim, dim_out, groups=8):
        super().__init__()
        self.proj = WeightStandardizedConv1d(dim, dim_out, 3, padding=1)
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act = nn.SiLU()

    def forward(self, x, scale_shift=None):
        x = self.proj(x)
        x = self.norm(x)
        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift
        return self.act(x)


class ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, *, time_emb_dim=None, groups=8):
        super().__init__()
        self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, dim_out * 2)) if exists(time_emb_dim) else None
        self.block1 = Block(dim, dim_out, groups=groups)
        self.block2 = Block(dim_out, dim_out, groups=groups)
        self.res_conv = nn.Conv1d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb=None):
        scale_shift = None
        if exists(self.mlp) and exists(time_emb):
            time_emb = self.mlp(time_emb)
            time_emb = rearrange(time_emb, 'b c -> b c 1')
            scale_shift = time_emb.chunk(2, dim=1)
        h = self.block1(x, scale_shift=scale_shift)
        h = self.block2(h)
        return h + self.res_conv(x)


class CrossAttentionEEG(nn.Module):
    def __init__(self, query_dim, context_dim=None, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        query_dim = int(query_dim)
        context_dim = int(default(context_dim, query_dim))
        inner_dim = dim_head * heads
        self.scale = dim_head ** -0.5
        self.heads = heads
        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, query_dim), nn.Dropout(dropout))

    def forward(self, x, context=None, mask=None):
        h = self.heads
        context = default(context, x)
        q = self.to_q(x)
        k = self.to_k(context)
        v = self.to_v(context)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> (b h) n d', h=h), (q, k, v))
        sim = einsum('b i d, b j d -> b i j', q, k) * self.scale
        attn = sim.softmax(dim=-1)
        out = einsum('b i j, b j d -> b i d', attn, v)
        out = rearrange(out, '(b h) n d -> b n (h d)', h=h)
        return self.to_out(out)


class FeedForward(nn.Module):
    def __init__(self, dim, dim_out=None, mult=4, dropout=0.0):
        super().__init__()
        inner_dim = int(dim * mult)
        dim_out = int(default(dim_out, dim))
        self.net = nn.Sequential(
            nn.Linear(int(dim), inner_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(inner_dim, dim_out),
        )

    def forward(self, x):
        return self.net(x)


class BasicTransformerBlock(nn.Module):
    def __init__(self, dim, n_heads=8, d_head=64, dropout=0.0, context_dim=None):
        super().__init__()
        dim = int(dim)
        self.attn1 = CrossAttentionEEG(query_dim=dim, heads=n_heads, dim_head=d_head, dropout=dropout)
        self.ff = FeedForward(dim, dropout=dropout)
        self.attn2 = CrossAttentionEEG(query_dim=dim, context_dim=context_dim, heads=n_heads, dim_head=d_head, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)

    def forward(self, x, context=None):
        x = self.attn1(self.norm1(x)) + x
        x = self.attn2(self.norm2(x), context=context) + x
        x = self.ff(self.norm3(x)) + x
        return x


class LinearAttention1d(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv1d(dim, hidden_dim * 3, 1, bias=False)
        self.to_out = nn.Sequential(nn.Conv1d(hidden_dim, dim, 1), LayerNorm(dim))

    def forward(self, x):
        b, c, l = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(lambda t: rearrange(t, 'b (h c) l -> b h c l', h=self.heads), qkv)
        q = q.softmax(dim=-2)
        k = k.softmax(dim=-1)
        q = q * self.scale
        context = torch.einsum('b h d n, b h e n -> b h d e', k, v)
        out = torch.einsum('b h d e, b h d n -> b h e n', context, q)
        out = rearrange(out, 'b h c l -> b (h c) l', h=self.heads)
        return self.to_out(out)


class Attention1d(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv1d(dim, hidden_dim * 3, 1, bias=False)
        self.to_out = nn.Conv1d(hidden_dim, dim, 1)

    def forward(self, x):
        b, c, l = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(lambda t: rearrange(t, 'b (h c) l -> b h c l', h=self.heads), qkv)
        q = q * self.scale
        sim = einsum('b h d i, b h d j -> b h i j', q, k)
        attn = sim.softmax(dim=-1)
        out = einsum('b h i j, b h d j -> b h i d', attn, v)
        out = rearrange(out, 'b h l c -> b (h c) l', h=self.heads, l=l)
        return self.to_out(out)


class SemanticCA(nn.Module):
    """Dynamic-length semantic channel attention from Essentia.

    Original maps semantic embedding length 1000 to attention weights for each U-Net skip.
    This version maps signal_length to the same channel list.
    """

    def __init__(self, signal_length: int, channel_list=None):
        super().__init__()
        if channel_list is None:
            channel_list = [32, 32, 32, 32, 64, 64, 128, 128]
        hidden = max(signal_length // 2, 16)
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(signal_length, hidden),
                nn.ReLU(),
                nn.Linear(hidden, ch),
                nn.Sigmoid(),
            ) for ch in channel_list
        ])

    def forward(self, x):
        return [layer(x) for layer in self.layers]


class UnetNKDMSem(nn.Module):
    """SSED-adapted dynamic-length version of Essentia's Unet_NKDM_SEM.

    Supports both the faithful single-channel interface [B, L] and the fixed
    multi-channel adaptation [B, C, L]. For the multi-channel adaptation, set
    channels=C when constructing the model.
    """

    def __init__(
        self,
        dim: int = 32,
        signal_length: int = 512,
        dim_mults: Sequence[int] = (1, 2, 4, 8),
        channels: int = 1,
        self_condition: bool = False,
        resnet_block_groups: int = 8,
        learned_variance: bool = False,
        guided_sr3: bool = False,
        latent_diffusion: bool = True,
        attn_heads: int = 8,
        attn_dim_head: int = 64,
    ):
        super().__init__()
        self.guided_sr3 = guided_sr3
        self.latent_diffusion = latent_diffusion
        self.signal_length = int(signal_length)
        if self.signal_length % (2 ** (len(dim_mults) - 1)) != 0:
            raise ValueError('signal_length must be divisible by 2^(len(dim_mults)-1).')

        self.channels = 4 * channels if guided_sr3 else channels
        self.self_condition = self_condition
        input_channels = self.channels * (2 if self_condition else 1)

        init_dim = dim
        self.init_conv = nn.Conv1d(input_channels, init_dim, 7, padding=3)
        dims = [init_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))
        block_klass = partial(ResnetBlock, groups=resnet_block_groups)

        time_dim = dim * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        num_resolutions = len(in_out)
        skip_channel_list = []

        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)
            cur_len = self.signal_length // (2 ** ind)
            attn = BasicTransformerBlock(dim=cur_len, context_dim=self.signal_length, n_heads=attn_heads, d_head=attn_dim_head) \
                if self.latent_diffusion else Residual(PreNorm(dim_in, LinearAttention1d(dim_in)))
            skip_channel_list.extend([dim_in, dim_in])
            self.downs.append(nn.ModuleList([
                block_klass(dim_in, dim_in, time_emb_dim=time_dim),
                block_klass(dim_in, dim_in, time_emb_dim=time_dim),
                attn,
                Downsample(dim_in, dim_out) if not is_last else nn.Conv1d(dim_in, dim_out, 3, padding=1),
            ]))

        mid_dim = dims[-1]
        self.mid_block1 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)
        self.mid_attn = Residual(PreNorm(mid_dim, Attention1d(mid_dim)))
        self.mid_block2 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)

        for ind, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = ind == (len(in_out) - 1)
            cur_len = self.signal_length // (2 ** (len(in_out) - 1 - ind))
            attn = BasicTransformerBlock(dim=cur_len, context_dim=self.signal_length, n_heads=attn_heads, d_head=attn_dim_head) \
                if self.latent_diffusion else Residual(PreNorm(dim_out, LinearAttention1d(dim_out)))
            self.ups.append(nn.ModuleList([
                block_klass(dim_out + dim_in, dim_out, time_emb_dim=time_dim),
                block_klass(dim_out + dim_in, dim_out, time_emb_dim=time_dim),
                attn,
                Upsample(dim_out, dim_in) if not is_last else nn.Conv1d(dim_out, dim_in, 3, padding=1),
            ]))

        default_out_dim = channels * (1 if not learned_variance else 2)
        self.out_dim = default_out_dim
        self.final_res_block = block_klass(dim * 2, dim, time_emb_dim=time_dim)
        self.final_conv = nn.Conv1d(dim, self.out_dim, 1)
        self.semantic_ca = SemanticCA(signal_length=self.signal_length, channel_list=skip_channel_list)

    def forward(self, x, time, guided=None, semantic=None, x_self_cond=None, test=False):
        # Single-channel mode: x, guided are [B, L].
        # Multi-channel mode: x, guided are [B, C, L].
        squeeze_output = False
        if x.ndim == 2:
            x = x.unsqueeze(1)
            squeeze_output = True
        elif x.ndim != 3:
            raise ValueError(f'Expected x with shape [B,L] or [B,C,L], got {tuple(x.shape)}')

        if guided is None:
            guided_embedding = torch.zeros_like(x)
        else:
            if guided.ndim == 2:
                guided_embedding = guided.unsqueeze(1)
            elif guided.ndim == 3:
                guided_embedding = guided
            else:
                raise ValueError(f'Expected guided with shape [B,L] or [B,C,L], got {tuple(guided.shape)}')

        if guided_embedding.shape[0] != x.shape[0] or guided_embedding.shape[-1] != x.shape[-1]:
            raise ValueError(f'x and guided shape mismatch: {tuple(x.shape)} vs {tuple(guided_embedding.shape)}')

        if semantic is None:
            semantic = torch.zeros(x.shape[0], self.signal_length, device=x.device, dtype=x.dtype)
        semantic_embedding = self.semantic_ca(semantic)

        if self.guided_sr3:
            x = torch.cat([x, guided_embedding], dim=1)

        x = self.init_conv(x)
        r = x.clone()
        t = self.time_mlp(time)

        h = []
        for block1, block2, attn, downsample in self.downs:
            x = block1(x, t)
            h.append(x)
            x = block2(x, t)
            x = attn(x, guided_embedding) if self.latent_diffusion else attn(x)
            h.append(x)
            x = downsample(x)

        for i in range(len(h)):
            h[i] = h[i] * semantic_embedding[i].unsqueeze(-1)

        x = self.mid_block1(x, t)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t)

        for block1, block2, attn, upsample in self.ups:
            skip = h.pop()
            if x.shape[-1] != skip.shape[-1]:
                x = F.interpolate(x, size=skip.shape[-1], mode='linear', align_corners=False)
            x = torch.cat((x, skip), dim=1)
            x = block1(x, t)
            skip = h.pop()
            if x.shape[-1] != skip.shape[-1]:
                x = F.interpolate(x, size=skip.shape[-1], mode='linear', align_corners=False)
            x = torch.cat((x, skip), dim=1)
            x = block2(x, t)
            x = attn(x, guided_embedding) if self.latent_diffusion else attn(x)
            x = upsample(x)

        if x.shape[-1] != r.shape[-1]:
            x = F.interpolate(x, size=r.shape[-1], mode='linear', align_corners=False)
        x = torch.cat((x, r), dim=1)
        x = self.final_res_block(x, t)
        x = self.final_conv(x)
        if squeeze_output and x.shape[1] == 1:
            return x.squeeze(1)
        return x
