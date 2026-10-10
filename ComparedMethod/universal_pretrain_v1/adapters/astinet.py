from __future__ import annotations

from pathlib import Path
import importlib.util
import torch


class ASTINetAdapter:
    name = "ASTI-Net"

    def __init__(self, root: Path, cfg: dict, channels: int, seq_len: int):
        if channels < 1:
            raise ValueError(f"ASTI-Net requires at least one EEG channel, got {channels}.")
        source = root / "ComparedMethod" / "JBHI_ASTINet_2025" / "models" / "ASTI_Net.py"
        if not source.is_file():
            raise FileNotFoundError(source)
        spec = importlib.util.spec_from_file_location("universal_compare_astinet_original", source)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {source}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        m = cfg.get("model", {})
        self.model = module.ASTI_Net(
            eeg_length=seq_len,
            cha_num=channels,
            input_channel=1,
            fea_channel=int(m.get("fea_channel", 32)),
        )

    def forward(self, noisy: torch.Tensor) -> torch.Tensor:
        pred = self.model(noisy.unsqueeze(1))
        if pred.ndim != 4 or pred.shape[1] != 1:
            raise ValueError(f"Unexpected ASTI-Net output: {tuple(pred.shape)}")
        return pred.squeeze(1)

    def optimizer(self, train_cfg: dict):
        return torch.optim.Adam(
            self.model.parameters(),
            lr=float(train_cfg.get("lr", 1e-3)),
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=float(train_cfg.get("weight_decay", 0.0)),
        )

    def scheduler(self, optimizer, train_cfg: dict):
        return None

    @staticmethod
    def scheduler_step(scheduler, val_loss: float) -> None:
        return None
