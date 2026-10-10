from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple
import sys

import torch
from torch.utils.data import DataLoader
import yaml


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        value = yaml.safe_load(f)
    if not isinstance(value, dict):
        raise TypeError(f"YAML root must be a mapping: {path}")
    return value


def resolve_from_root(root: Path, value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (root / p).resolve()


def install_universal_protocol_path(root: Path) -> Path:
    exp = root / "experiments" / "universal_pretrain_v1"
    package = exp / "universal_pretrain"
    if not package.is_dir():
        raise FileNotFoundError(
            "Missing zero-intrusive source protocol: "
            f"{package}. Apply ColdDiffusion_Sprint1A_ZeroIntrusive first."
        )
    if str(exp) not in sys.path:
        sys.path.insert(0, str(exp))
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return exp


def build_protocol_datasets(root: Path, data_config_path: str | Path, deterministic_train: bool = True):
    install_universal_protocol_path(root)
    from universal_pretrain.factory import build_universal_datasets
    from universal_pretrain.dataset import UniversalArtifactDataset
    from universal_pretrain.common import stable_seed

    data_cfg_path = resolve_from_root(root, data_config_path)
    data_cfg = load_yaml(data_cfg_path)
    train, val, test = build_universal_datasets(str(root), data_cfg)

    if not deterministic_train:
        return train, val, test, data_cfg

    class EpochSeededUniversalDataset(UniversalArtifactDataset):
        def __init__(self, base):
            super().__init__(base.banks, base.split, base.cfg)
            self.epoch = 0

        def set_epoch(self, epoch: int) -> None:
            self.epoch = int(epoch)

        def _rng(self, index):
            stream = f"comparison_epoch_{self.epoch}" if self.split == "train" else "comparison_fixed"
            return __import__("numpy").random.default_rng(
                stable_seed(self.seed, self.split, int(index), stream=stream)
            )

    return EpochSeededUniversalDataset(train), val, test, data_cfg


def make_loader(
    dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
    drop_last: bool = False,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        drop_last=bool(drop_last),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
        generator=generator,
    )
