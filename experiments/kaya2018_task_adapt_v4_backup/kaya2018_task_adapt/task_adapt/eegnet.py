from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class EEGNet(nn.Module):
    """
    Same compact EEGNet-style evaluator used by the existing Kaya zero-shot
    experiment, parameterized by sample length.

    Input shape: [B, 1, C, T].
    """

    def __init__(self, channels: int = 19, samples: int = 256, n_classes: int = 2, dropout: float = 0.5):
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
