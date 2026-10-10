from __future__ import annotations

from pathlib import Path
import sys
import torch


class DenoiseMambaAdapter:
    name = "DenoiseMamba"

    def __init__(self, root: Path, cfg: dict, channels: int, seq_len: int):
        project = root / "ComparedMethod" / "JBHI_DenoiseMamba_2025"
        if not project.is_dir():
            raise FileNotFoundError(project)
        sys.path.insert(0, str(project))
        from denoisemamba.models.denoisemamba import DenoiseMamba

        m = cfg.get("model", {})
        self.model = DenoiseMamba(
            in_channels=channels,
            out_channels=channels,
            base_dim=int(m.get("base_dim", 64)),
            dropout=float(m.get("dropout", 0.2)),
            ssd_backend=str(m.get("ssd_backend", "fallback")),
            d_state=int(m.get("d_state", 16)),
            residual_output=bool(m.get("residual_output", False)),
        )

    def forward(self, noisy: torch.Tensor) -> torch.Tensor:
        return self.model(noisy)

    def optimizer(self, train_cfg: dict):
        return torch.optim.AdamW(
            self.model.parameters(),
            lr=float(train_cfg.get("lr", 1e-3)),
            weight_decay=float(train_cfg.get("weight_decay", 1e-2)),
        )

    def scheduler(self, optimizer, train_cfg: dict):
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(train_cfg.get("lr_factor", 0.5)),
            patience=int(train_cfg.get("lr_patience", 3)),
        )

    @staticmethod
    def scheduler_step(scheduler, val_loss: float) -> None:
        scheduler.step(val_loss)
