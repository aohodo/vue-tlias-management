from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class EEGNet(nn.Module):
    """Compact EEGNet-style evaluator. Input: [B, 1, C, T]."""

    def __init__(self, channels: int = 19, samples: int = 256, n_classes: int = 3, dropout: float = 0.5):
        super().__init__()
        f1 = 8
        d = 2
        f2 = f1 * d
        self.block1 = nn.Sequential(
            nn.Conv2d(1, f1, kernel_size=(1, 64), padding="same", bias=False),
            nn.BatchNorm2d(f1),
            nn.Conv2d(f1, f1 * d, kernel_size=(channels, 1), groups=f1, bias=False),
            nn.BatchNorm2d(f1 * d),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(f1 * d, f1 * d, kernel_size=(1, 16), padding="same", groups=f1 * d, bias=False),
            nn.Conv2d(f1 * d, f2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(dropout),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, channels, samples)
            feat = self.block2(self.block1(dummy))
            n_features = int(np.prod(feat.shape[1:]))
        self.classifier = nn.Linear(n_features, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class PatchEmbedding(nn.Module):
    def __init__(self, channels: int = 19, emb_size: int = 40, dropout: float = 0.5):
        super().__init__()
        self.shallow = nn.Sequential(
            nn.Conv2d(1, emb_size, kernel_size=(1, 25), padding=(0, 12), bias=False),
            nn.Conv2d(emb_size, emb_size, kernel_size=(channels, 1), bias=False),
            nn.BatchNorm2d(emb_size),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4), stride=(1, 4)),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.shallow(x)
        return x.squeeze(2).transpose(1, 2)


class TransformerEncoderBlock(nn.Module):
    def __init__(self, emb_size: int = 40, num_heads: int = 5, ff_mult: int = 4, dropout: float = 0.3):
        super().__init__()
        self.norm1 = nn.LayerNorm(emb_size)
        self.attn = nn.MultiheadAttention(
            embed_dim=emb_size, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(emb_size)
        self.ff = nn.Sequential(
            nn.Linear(emb_size, emb_size * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(emb_size * ff_mult, emb_size),
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.norm1(x)
        attn_out, _ = self.attn(q, q, q, need_weights=False)
        x = x + self.drop1(attn_out)
        x = x + self.drop2(self.ff(self.norm2(x)))
        return x


class EEGConformer(nn.Module):
    """Compact EEG-Conformer-style evaluator reused from the Kaya zero-shot work."""

    def __init__(self, channels: int = 19, n_classes: int = 3, emb_size: int = 40, depth: int = 2, num_heads: int = 5):
        super().__init__()
        self.patch_embedding = PatchEmbedding(channels=channels, emb_size=emb_size, dropout=0.5)
        self.encoder = nn.Sequential(
            *[
                TransformerEncoderBlock(
                    emb_size=emb_size, num_heads=num_heads, ff_mult=4, dropout=0.3
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(emb_size)
        self.classifier = nn.Sequential(
            nn.Linear(emb_size, 64),
            nn.ELU(),
            nn.Dropout(0.5),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embedding(x)
        x = self.encoder(x)
        x = self.norm(x)
        x = x.mean(dim=1)
        return self.classifier(x)


def build_evaluator(name: str, *, channels: int, samples: int, n_classes: int) -> nn.Module:
    name = name.lower().strip()
    if name == "eegnet":
        return EEGNet(channels=channels, samples=samples, n_classes=n_classes)
    if name == "eegconformer":
        return EEGConformer(channels=channels, n_classes=n_classes)
    raise ValueError(f"Unknown evaluator {name!r}; choices=['eegnet','eegconformer']")
