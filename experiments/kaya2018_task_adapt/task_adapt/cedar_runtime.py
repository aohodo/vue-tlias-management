from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import yaml

from models_new.denoising_model_eegdnet import DualBranchDenoisingModel


class CEDARCheckpointWrapper(nn.Module):
    """Experiment-only wrapper around mature CEDAR.

    V7.3 keeps ``self.model`` structurally untouched.  A late adapter lives
    outside the mature model.  When adaptation is active, a temporary forward
    hook only *observes* the input/output of LIU[0]; it does not replace any
    module.  Mature CEDAR itself is executed under ``torch.no_grad``.
    """

    def __init__(self, base_model: nn.Module, endpoint_t: int):
        super().__init__()
        self.model = base_model
        self.endpoint_t = int(endpoint_t)
        self.late_adapter = None

    def _endpoint_t(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full((x.shape[0],), self.endpoint_t, dtype=torch.long, device=x.device)

    def mature_direct(self, x: torch.Tensor) -> torch.Tensor:
        t = self._endpoint_t(x)
        return self.model(x, x, t)

    def _mature_with_liu_features(self, x: torch.Tensor):
        liu = getattr(self.model, "LIU", None)
        if not isinstance(liu, nn.Sequential) or len(liu) < 2:
            raise RuntimeError("V7.3 requires mature model.LIU as a two-layer nn.Sequential")

        cache = {}

        def capture(_module, inputs, output):
            cache["liu_input"] = inputs[0].detach()
            cache["liu_mid"] = output.detach()

        handle = liu[0].register_forward_hook(capture)
        try:
            # The mature model is a fixed feature/restoration generator.  We do
            # not need, and deliberately do not build, a gradient graph through it.
            with torch.no_grad():
                base = self.mature_direct(x)
        finally:
            handle.remove()

        if "liu_input" not in cache or "liu_mid" not in cache:
            raise RuntimeError("Failed to capture LIU late features from mature CEDAR")
        return base, cache["liu_input"], cache["liu_mid"]

    def direct(self, x: torch.Tensor) -> torch.Tensor:
        if self.late_adapter is None:
            return self.mature_direct(x)
        base, liu_input, liu_mid = self._mature_with_liu_features(x)
        delta = self.late_adapter(liu_input, liu_mid)
        return base + delta


def load_cedar(config_path: str | Path, checkpoint_path: str | Path, device: torch.device) -> Tuple[CEDARCheckpointWrapper, Dict]:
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
            "Untouched CEDAR is not repeatable enough for V7.3: "
            f"repeat max_abs={repeat['max_abs']:.3e} > atol={atol:.3e}."
        )
    return a, repeat


def _snapshot_model(model: nn.Module):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


@torch.no_grad()
def _max_model_state_diff(model: nn.Module, before) -> float:
    after = model.state_dict()
    diffs = []
    for k, v0 in before.items():
        v1 = after[k]
        if torch.is_floating_point(v0) or torch.is_complex(v0):
            diffs.append(float((v1 - v0).abs().max().item()))
        else:
            diffs.append(0.0 if torch.equal(v1, v0) else float("inf"))
    return max(diffs) if diffs else 0.0


def verify_adaptation_runtime(
    runtime: CEDARCheckpointWrapper,
    x: torch.Tensor,
    reference_output: torch.Tensor,
    inject_fn,
    *,
    pristine_atol: float = 1e-7,
    zero_adapter_atol: float = 1e-6,
):
    """Install V7.3 adapter and enforce identity without touching mature path."""
    runtime.eval()
    with torch.no_grad():
        fresh_before = runtime.direct(x).detach().clone()
    fresh = _diff_stats(reference_output, fresh_before)
    if fresh["max_abs"] > pristine_atol:
        raise RuntimeError(
            "Fresh CEDAR-Adapt copy does not match pristine CEDAR-Base before adapter: "
            f"max_abs={fresh['max_abs']:.3e} > atol={pristine_atol:.3e}."
        )

    mature_snapshot = _snapshot_model(runtime.model)
    injected = inject_fn(runtime)
    mature_state_diff = _max_model_state_diff(runtime.model, mature_snapshot)
    if mature_state_diff > 0.0:
        raise RuntimeError(
            "V7.3 adapter injection changed mature CEDAR state: "
            f"max_abs={mature_state_diff:.3e}."
        )

    # Critical isolation: first verify that mature forward still matches after
    # adapter allocation/registration, before adding the adapter residual.
    runtime.eval()
    with torch.no_grad():
        mature_after = runtime.mature_direct(x).detach().clone()
    mature_after_stats = _diff_stats(reference_output, mature_after)
    if mature_after_stats["max_abs"] > pristine_atol:
        raise RuntimeError(
            "V7.3 changed mature CEDAR execution despite untouched state: "
            f"max_abs={mature_after_stats['max_abs']:.3e} > atol={pristine_atol:.3e}."
        )

    with torch.no_grad():
        zero_out = runtime.direct(x).detach().clone()
    zero_stats = _diff_stats(reference_output, zero_out)
    if zero_stats["max_abs"] > zero_adapter_atol:
        raise RuntimeError(
            "Zero-initialized V7.3 late adapter is not identity enough: "
            f"max_abs={zero_stats['max_abs']:.3e} > limit={zero_adapter_atol:.3e}."
        )

    diagnostics = {
        "fresh_preinject_max_abs": fresh["max_abs"],
        "mature_after_inject_max_abs": mature_after_stats["max_abs"],
        "zero_adapter_max_abs": zero_stats["max_abs"],
        "zero_adapter_nrmse": zero_stats["nrmse"],
        "mature_state_max_abs": mature_state_diff,
    }
    return injected, diagnostics
