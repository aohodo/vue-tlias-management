from __future__ import annotations

from pathlib import Path
from typing import Any, Dict


def build_adapter(root: Path, cfg: Dict[str, Any], channels: int, seq_len: int):
    key = str(cfg["experiment"]["model"]).lower()
    if key == "denoisemamba":
        from .denoisemamba import DenoiseMambaAdapter
        return DenoiseMambaAdapter(root, cfg, channels, seq_len)
    if key == "band2cleanformer":
        from .band2cleanformer import Band2CleanFormerAdapter
        return Band2CleanFormerAdapter(root, cfg, channels, seq_len)
    if key == "astinet":
        from .astinet import ASTINetAdapter
        return ASTINetAdapter(root, cfg, channels, seq_len)
    raise ValueError(f"Unsupported comparison model: {key}")
