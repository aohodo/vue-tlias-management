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


@torch.no_grad()
def pristine_reference(runtime: CEDARCheckpointWrapper, x: torch.Tensor, *, atol: float = 1e-7):
    """Measure deterministic repeatability of the untouched mature CEDAR path."""
    runtime.eval()
    a = runtime.direct(x).detach().clone()
    b = runtime.direct(x).detach().clone()
    repeat = _diff_stats(a, b)
    if repeat["max_abs"] > atol:
        raise RuntimeError(
            "Untouched CEDAR is not repeatable enough for the pilot: "
            f"repeat max_abs={repeat['max_abs']:.3e} > atol={atol:.3e}."
        )
    return a, repeat


def verify_adaptation_runtime(
    runtime: CEDARCheckpointWrapper,
    x: torch.Tensor,
    reference_output: torch.Tensor,
    inject_fn,
    *,
    pristine_atol: float = 1e-7,
    active_zero_atol: float = 1e-3,
):
    """
    Prepare a *separate* CEDAR copy for task adaptation.

    Important design point:
    PyTorch weight parametrization changes how ``Mamba.x_proj.weight`` is
    materialized.  The fused CUDA path can therefore show a tiny numerical
    drift even when the effective weight values are exactly unchanged.  Trying
    to require bit-identical output from a parametrized Mamba conflates a CUDA
    implementation detail with a change in the mature CEDAR model.

    Therefore the experiment keeps two independent runtimes:
      - pristine CEDAR-Base: never parametrized, used for zero-shot outputs;
      - CEDAR-Adapt: freshly loaded from the same checkpoint, then receives
        zero-initialized LoRA parametrizations.

    We require the fresh adaptation runtime to match the pristine runtime before
    injection, and require every effective LoRA target weight to be exactly
    unchanged at step 0.  A small post-parametrization output drift is recorded
    and bounded, but it cannot contaminate the CEDAR-Base baseline because the
    baseline uses the independent pristine runtime.
    """
    runtime.eval()
    with torch.no_grad():
        fresh_before = runtime.direct(x).detach().clone()
    fresh = _diff_stats(reference_output, fresh_before)
    if fresh["max_abs"] > pristine_atol:
        raise RuntimeError(
            "Fresh CEDAR-Adapt copy does not match pristine CEDAR-Base before LoRA: "
            f"max_abs={fresh['max_abs']:.3e} > atol={pristine_atol:.3e}."
        )

    injected = inject_fn(runtime.model)
    # No disabled-adapter mode is used for the actual experiment.  The pristine
    # baseline lives in a separate untouched model instance.  Enable the
    # zero-initialized adapters immediately and verify the mathematical weights.
    set_lora_enabled(runtime.model, True)
    zero_weight_diff = max_zero_delta_weight_diff(runtime.model)
    if zero_weight_diff > 1e-12:
        raise RuntimeError(
            f"Zero-initialized LoRA changed effective pretrained weights: {zero_weight_diff:.3e}"
        )

    runtime.eval()
    with torch.no_grad():
        active_zero_out = runtime.direct(x).detach().clone()
    active_zero = _diff_stats(reference_output, active_zero_out)
    if active_zero["max_abs"] > active_zero_atol:
        raise RuntimeError(
            "Zero-LoRA parametrized Mamba drift is unexpectedly large: "
            f"max_abs={active_zero['max_abs']:.3e} > limit={active_zero_atol:.3e}; "
            f"zero_weight_diff={zero_weight_diff:.3e}."
        )

    diagnostics = {
        "fresh_preinject_max_abs": fresh["max_abs"],
        "active_zero_max_abs": active_zero["max_abs"],
        "active_zero_nrmse": active_zero["nrmse"],
        "active_zero_relative_max": active_zero["relative_max"],
        "zero_weight_max_abs": zero_weight_diff,
    }
    return injected, diagnostics
