from __future__ import annotations

from dataclasses import dataclass
from typing import Dict
import torch

EPS = 1e-12
FFT_N = 400


def _rows(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 2:
        return x
    if x.ndim == 3:
        return x.reshape(-1, x.shape[-1])
    raise ValueError(f"Expected [B,T] or [B,C,T], got {tuple(x.shape)}")


@dataclass
class MetricAccumulator:
    cc_sum: float = 0.0
    rrmse_t_sum: float = 0.0
    rrmse_f_sum: float = 0.0
    snr_sum: float = 0.0
    count: int = 0

    @torch.no_grad()
    def update(self, pred: torch.Tensor, clean: torch.Tensor) -> None:
        p = _rows(pred.detach().float())
        c = _rows(clean.detach().float())
        if p.shape != c.shape:
            raise ValueError(f"Metric shape mismatch: {tuple(p.shape)} vs {tuple(c.shape)}")

        pc = p - p.mean(dim=-1, keepdim=True)
        cc = c - c.mean(dim=-1, keepdim=True)
        corr = (pc * cc).sum(dim=-1) / (
            torch.sqrt((pc.square()).sum(dim=-1) * (cc.square()).sum(dim=-1)) + EPS
        )

        rrmse_t = torch.sqrt((p - c).square().mean(dim=-1)) / (
            torch.sqrt(c.square().mean(dim=-1)) + EPS
        )

        p_psd = torch.fft.fft(p, n=FFT_N, dim=-1).abs().square() / FFT_N
        c_psd = torch.fft.fft(c, n=FFT_N, dim=-1).abs().square() / FFT_N
        rrmse_f = torch.sqrt((p_psd - c_psd).square().mean(dim=-1)) / (
            torch.sqrt(c_psd.square().mean(dim=-1)) + EPS
        )

        snr = 10.0 * torch.log10(
            c.square().sum(dim=-1) / ((p - c).square().sum(dim=-1) + EPS)
        )

        n = int(p.shape[0])
        self.cc_sum += float(torch.nan_to_num(corr).sum().cpu())
        self.rrmse_t_sum += float(torch.nan_to_num(rrmse_t).sum().cpu())
        self.rrmse_f_sum += float(torch.nan_to_num(rrmse_f).sum().cpu())
        self.snr_sum += float(torch.nan_to_num(snr).sum().cpu())
        self.count += n

    def compute(self) -> Dict[str, float]:
        n = max(self.count, 1)
        return {
            "cc": self.cc_sum / n,
            "rrmse_t": self.rrmse_t_sum / n,
            "rrmse_f": self.rrmse_f_sum / n,
            "snr": self.snr_sum / n,
        }
