from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import yaml

from models_new.denoising_model_eegdnet import DualBranchDenoisingModel
from .lora import max_zero_delta_weight_diff, set_lora_enabled


class CEDARCheckpointWrapper(nn.Module):
    """Minimal wrapper matching the historical ``model.*`` checkpoint namespace."""

    def __init__(self, base_model: nn.Module, endpoint_t: int):
        super().__init__()
        self.model = base_model
        self.endpoint_t = int(endpoint_t)

    def direct(self, x: torch.Tensor) -> torch.Tensor:
        t = torch.full(
            (x.shape[0],), self.endpoint_t, dtype=torch.long, device=x.device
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
    if not isinstance(state, dict):
        raise TypeError(f"Expected a state_dict mapping, got {type(state)}")
    runtime.load_state_dict(state, strict=True)
    return runtime, cfg


def _diff_stats(a: torch.Tensor, b: torch.Tensor) -> Dict[str, float]:
    d = (a - b).float()
    max_abs = float(d.abs().max().item())
    rms = float(torch.sqrt(torch.mean(d.square())).item())
    ref_rms = float(torch.sqrt(torch.mean(a.float().square())).item())
    ref_max = float(a.float().abs().max().item())
    return {
        "max_abs": max_abs,
        "rms": rms,
        "nrmse": rms / max(ref_rms, 1e-12),
        "relative_max": max_abs / max(ref_max, 1e-12),
        "ref_rms": ref_rms,
        "ref_max": ref_max,
    }


def verify_lora_identity(
    runtime: CEDARCheckpointWrapper,
    x: torch.Tensor,
    inject_fn,
    *,
    disabled_atol: float = 1e-7,
    active_zero_atol: float = 1e-3,
):
    """
    Verify three separate invariants:

    1. Repeated frozen CEDAR inference has a measured numerical repeatability.
    2. Installing *disabled* LoRA leaves mature CEDAR behavior unchanged.
    3. Enabling zero-initialized LoRA leaves the effective x_proj weights
       exactly unchanged.  A small output drift is tolerated because fused
       Mamba CUDA kernels can take a slightly different numerical path when a
       parametrized weight tensor is supplied, even though the weight values
       are identical.

    Returns (metadata, diagnostics).
    """
    runtime.eval()
    with torch.no_grad():
        before_a = runtime.direct(x).detach().clone()
        before_b = runtime.direct(x).detach().clone()
    repeat = _diff_stats(before_a, before_b)

    injected = inject_fn(runtime.model)  # adapters are disabled by default
    runtime.eval()
    with torch.no_grad():
        disabled_out = runtime.direct(x).detach().clone()
    disabled = _diff_stats(before_a, disabled_out)

    # Allow only measured baseline repeatability plus a tiny absolute margin.
    disabled_limit = max(disabled_atol, repeat["max_abs"] * 4.0 + 1e-8)
    if disabled["max_abs"] > disabled_limit:
        raise RuntimeError(
            "Disabled-LoRA identity check failed: "
            f"max_abs_diff={disabled['max_abs']:.3e} > limit={disabled_limit:.3e}; "
            f"baseline_repeat_diff={repeat['max_abs']:.3e}. "
            "Installing a disabled adapter must not change mature CEDAR behavior."
        )

    # Diagnostic: activate mathematically-zero LoRA and distinguish actual
    # parameter change from fused-kernel numerical drift.
    set_lora_enabled(runtime.model, True)
    zero_weight_diff = max_zero_delta_weight_diff(runtime.model)
    runtime.eval()
    with torch.no_grad():
        active_zero_out = runtime.direct(x).detach().clone()
    active_zero = _diff_stats(before_a, active_zero_out)
    set_lora_enabled(runtime.model, False)

    if zero_weight_diff > 1e-12:
        raise RuntimeError(
            f"Zero-initialized LoRA changed effective pretrained weights: {zero_weight_diff:.3e}"
        )

    # This is a numerical-path guard, not a model-weight identity guard.
    # The observed server drift (~3.8e-4) is below this conservative pilot
    # threshold; larger drift indicates an implementation problem and aborts.
    active_limit = max(active_zero_atol, repeat["max_abs"] * 8.0 + 1e-7)
    if active_zero["max_abs"] > active_limit:
        raise RuntimeError(
            "Active zero-LoRA numerical drift is unexpectedly large: "
            f"max_abs_diff={active_zero['max_abs']:.3e} > limit={active_limit:.3e}; "
            f"zero_weight_diff={zero_weight_diff:.3e}."
        )

    diagnostics = {
        "baseline_repeat_max_abs": repeat["max_abs"],
        "disabled_max_abs": disabled["max_abs"],
        "disabled_nrmse": disabled["nrmse"],
        "active_zero_max_abs": active_zero["max_abs"],
        "active_zero_nrmse": active_zero["nrmse"],
        "active_zero_relative_max": active_zero["relative_max"],
        "zero_weight_max_abs": zero_weight_diff,
    }
    return injected, diagnostics
