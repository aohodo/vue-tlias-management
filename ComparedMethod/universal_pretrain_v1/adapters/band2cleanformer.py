from __future__ import annotations

from pathlib import Path
import sys
import torch


class Band2CleanFormerAdapter:
    name = "Band2CleanFormer"

    def __init__(self, root: Path, cfg: dict, channels: int, seq_len: int):
        project = root / "ComparedMethod" / "band2cleanformer_repro_metrics"
        if not project.is_dir():
            raise FileNotFoundError(project)
        sys.path.insert(0, str(project))
        from band2cleanformer.models import ChannelSharedBand2CleanFormer

        m = cfg.get("model", {})
        bands = []
        for lo, hi in m.get("bands", [[0, 4], [4, 8], [8, 13], [13, 30], [30, 50], [50, None]]):
            bands.append((float(lo), None if hi is None else float(hi)))
        self.model = ChannelSharedBand2CleanFormer(
            sample_rate=float(m.get("sample_rate", 256)),
            bands=bands,
            d_model=int(m.get("d_model", 64)),
            nhead=int(m.get("nhead", 4)),
            num_layers=int(m.get("num_layers", 3)),
            dim_feedforward=int(m.get("dim_feedforward", 256)),
            dropout=float(m.get("dropout", 0.1)),
            max_len=int(m.get("max_len", 4096)),
            conv_blocks=int(m.get("conv_blocks", 2)),
            temporal_downsample=int(m.get("temporal_downsample", 1)),
        )

    def forward(self, noisy: torch.Tensor) -> torch.Tensor:
        return self.model(noisy)

    def optimizer(self, train_cfg: dict):
        return torch.optim.Adam(
            self.model.parameters(),
            lr=float(train_cfg.get("lr", 1e-3)),
            weight_decay=float(train_cfg.get("weight_decay", 0.0)),
        )

    def scheduler(self, optimizer, train_cfg: dict):
        kind = str(train_cfg.get("scheduler", "none")).lower()
        if kind == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(1, int(train_cfg.get("epochs", 100))),
                eta_min=float(train_cfg.get("min_lr", 1e-5)),
            )
        return None

    @staticmethod
    def scheduler_step(scheduler, val_loss: float) -> None:
        if scheduler is not None:
            scheduler.step()
