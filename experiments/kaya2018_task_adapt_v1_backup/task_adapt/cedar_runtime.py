from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import yaml

from models_new.denoising_model_eegdnet import DualBranchDenoisingModel


class CEDARCheckpointWrapper(nn.Module):
    """
    Minimal wrapper whose state-dict namespace matches the historical
    ColdDiffusion checkpoint (``model.*``). The trained diffusion schedule is
    not needed for Direct endpoint inference/adaptation; the mature CEDAR
    backbone itself is kept untouched.
    """

    def __init__(self, base_model: nn.Module, endpoint_t: int):
        super().__init__()
        self.model = base_model
        self.endpoint_t = int(endpoint_t)

    def direct(self, x: torch.Tensor) -> torch.Tensor:
        t = torch.full(
            (x.shape[0],),
            self.endpoint_t,
            dtype=torch.long,
            device=x.device,
        )
        return self.model(x, x, t)


def load_cedar(
    config_path: str | Path,
    checkpoint_path: str | Path,
    device: torch.device,
) -> Tuple[CEDARCheckpointWrapper, Dict]:
    config_path = Path(config_path)
    checkpoint_path = Path(checkpoint_path)

    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    base = DualBranchDenoisingModel(
        int(cfg["dataset"]["channels"]),
        int(cfg["model"].get("features", 64)),
    )
    runtime = CEDARCheckpointWrapper(base, endpoint_t=int(cfg["training"]["T"])).to(device)

    state = torch.load(checkpoint_path, map_location=device)
    # Historical training saves a plain state_dict. Fail loudly if a different
    # format is supplied; silent checkpoint surgery is intentionally avoided.
    if not isinstance(state, dict):
        raise TypeError(f"Expected a state_dict mapping, got {type(state)}")
    runtime.load_state_dict(state, strict=True)
    return runtime, cfg


def verify_lora_identity(
    runtime: CEDARCheckpointWrapper,
    x: torch.Tensor,
    inject_fn,
    *,
    atol: float = 1e-7,
):
    """
    Compare Direct output immediately before/after zero-initialized LoRA
    injection. Returns (injected_metadata, max_abs_diff).
    """
    runtime.eval()
    with torch.no_grad():
        before = runtime.direct(x).detach().clone()
    injected = inject_fn(runtime.model)
    runtime.eval()
    with torch.no_grad():
        after = runtime.direct(x).detach().clone()
    diff = float((before - after).abs().max().item())
    if diff > atol:
        raise RuntimeError(
            f"LoRA identity check failed: max_abs_diff={diff:.3e} > atol={atol:.3e}. "
            "The mature CEDAR behavior must not change at adapter insertion."
        )
    return injected, diff
