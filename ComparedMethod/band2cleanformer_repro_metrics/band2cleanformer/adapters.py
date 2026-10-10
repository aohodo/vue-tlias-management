from dataclasses import dataclass
from typing import Tuple

import torch


@dataclass
class ChannelShape:
    batch: int
    channels: int
    seq_len: int
    was_multichannel: bool


def flatten_channels(x: torch.Tensor) -> Tuple[torch.Tensor, ChannelShape]:
    """
    Convert [B, C, T] -> [B*C, T] for single-channel denoisers.
    [B, T] is returned unchanged.
    """
    if x.dim() == 2:
        return x, ChannelShape(batch=x.shape[0], channels=1, seq_len=x.shape[1], was_multichannel=False)
    if x.dim() == 3:
        b, c, t = x.shape
        return x.reshape(b * c, t), ChannelShape(batch=b, channels=c, seq_len=t, was_multichannel=True)
    raise ValueError(f"Expected [B,T] or [B,C,T], got {tuple(x.shape)}")


def restore_channels(x: torch.Tensor, shape: ChannelShape) -> torch.Tensor:
    """Restore [B*C, T] -> [B, C, T] if the input was multi-channel."""
    if not shape.was_multichannel:
        return x
    return x.reshape(shape.batch, shape.channels, shape.seq_len)


def flatten_clean_noisy_batch(clean: torch.Tensor, noisy: torch.Tensor):
    """
    Helper for models that cannot internally handle [B,C,T].

    clean/noisy [B,C,T] -> clean_flat/noisy_flat [B*C,T] plus restore metadata.
    The dataset itself is not changed.
    """
    noisy_flat, shape = flatten_channels(noisy)
    clean_flat, clean_shape = flatten_channels(clean)
    if clean_shape != shape:
        raise ValueError(f"clean/noisy shape metadata mismatch: {clean_shape} vs {shape}")
    return clean_flat, noisy_flat, shape
