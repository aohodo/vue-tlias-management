from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import yaml

from models_new.denoising_model_eegdnet import DualBranchDenoisingModel
from .adaptation import max_zero_delta_weight_diff


class CEDARCheckpointWrapper(nn.Module):
    """Experiment-only wrapper around the mature CEDAR checkpoint.

    ``late_adapter`` is not part of the mature model.  It is added only in the
    V7 ``liu_residual`` condition.  The mature source under ``models_new`` is
    never modified.
    """

    def __init__(self, base_model: nn.Module, endpoint_t: int):
        super().__init__()
        self.model = base_model
        self.endpoint_t = int(endpoint_t)
        self.late_adapter = None

    def _endpoint_t(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full(
            (x.shape[0],), self.endpoint_t, dtype=torch.long, device=x.device
        )

    def mature_direct(self, x: torch.Tensor) -> torch.Tensor:
        t = self._endpoint_t(x)
        return self.model(x, x, t)

    def _manual_mature_path(self, x: torch.Tensor):
        """Exact current-code forward decomposition used only for late residual mode."""
        t = self._endpoint_t(x)
        t_embed = self.model.t_embed(t)
        h = self.model.GIU(x)
        h = self.model.bridge2(h, t_embed)
        h = self.model.stream_x_t(h)
        base = self.model.LIU(h)
        return base, h

    def direct(self, x: torch.Tensor) -> torch.Tensor:
        if self.late_adapter is None:
            return self.mature_direct(x)
        base, h = self._manual_mature_path(x)
        return base + self.late_adapter(h)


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
    runtime.eval()
    a = runtime.direct(x).detach().clone()
    b = runtime.direct(x).detach().clone()
    repeat = _diff_stats(a, b)
    if repeat["max_abs"] > atol:
        raise RuntimeError(
            "Untouched CEDAR is not repeatable enough for V7: "
            f"repeat max_abs={repeat['max_abs']:.3e} > atol={atol:.3e}."
        )
    return a, repeat


@torch.no_grad()
def verify_manual_path(runtime: CEDARCheckpointWrapper, x: torch.Tensor, *, atol: float = 1e-7):
    """Current mature source forward must equal the experiment's decomposed path."""
    runtime.eval()
    native = runtime.mature_direct(x).detach().clone()
    manual, _ = runtime._manual_mature_path(x)
    manual = manual.detach().clone()
    stats = _diff_stats(native, manual)
    if stats["max_abs"] > atol:
        raise RuntimeError(
            "V7 manual current-code path does not match mature model.forward: "
            f"max_abs={stats['max_abs']:.3e} > atol={atol:.3e}."
        )
    return stats


def verify_adaptation_runtime(
    runtime: CEDARCheckpointWrapper,
    x: torch.Tensor,
    reference_output: torch.Tensor,
    inject_fn,
    *,
    pristine_atol: float = 1e-7,
    zero_adapter_atol: float = 1e-6,
):
    """Prepare a separate adaptation runtime and enforce step-0 identity."""
    runtime.eval()
    with torch.no_grad():
        fresh_before = runtime.direct(x).detach().clone()
    fresh = _diff_stats(reference_output, fresh_before)
    if fresh["max_abs"] > pristine_atol:
        raise RuntimeError(
            "Fresh CEDAR-Adapt copy does not match pristine CEDAR-Base before adapter: "
            f"max_abs={fresh['max_abs']:.3e} > atol={pristine_atol:.3e}."
        )

    manual = verify_manual_path(runtime, x, atol=pristine_atol)
    injected = inject_fn(runtime)
    zero_weight_diff = max_zero_delta_weight_diff(runtime)
    if zero_weight_diff > 1e-12:
        raise RuntimeError(
            f"Zero-initialized LIU ConvLoRA changed effective pretrained weights: {zero_weight_diff:.3e}"
        )

    runtime.eval()
    with torch.no_grad():
        zero_out = runtime.direct(x).detach().clone()
    zero_stats = _diff_stats(reference_output, zero_out)
    if zero_stats["max_abs"] > zero_adapter_atol:
        raise RuntimeError(
            "Zero-initialized V7 late adapter is not identity enough: "
            f"max_abs={zero_stats['max_abs']:.3e} > limit={zero_adapter_atol:.3e}."
        )

    diagnostics = {
        "fresh_preinject_max_abs": fresh["max_abs"],
        "manual_path_max_abs": manual["max_abs"],
        "zero_adapter_max_abs": zero_stats["max_abs"],
        "zero_adapter_nrmse": zero_stats["nrmse"],
        "zero_weight_max_abs": zero_weight_diff,
    }
    return injected, diagnostics
