from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn as nn
from torch.nn.utils import parametrize


class ConvLoRAWeight(nn.Module):
    """Low-rank additive parametrization for Conv1d weights.

    Conv1d weight ``[C_out, C_in, K]`` is flattened to a matrix
    ``[C_out, C_in*K]`` and adapted as::

        W_eff = W_frozen + (alpha / rank) * B @ A

    ``B`` is zero initialized, so the mathematical effective weight at step 0
    is exactly the pretrained weight.  This adapter is intended only for the
    final LIU projection head; the mature GIU/TCA/Mamba restoration backbone
    remains frozen.
    """

    def __init__(self, weight_shape, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        if len(weight_shape) != 3:
            raise ValueError(f"ConvLoRAWeight expects Conv1d [out,in,k], got {weight_shape}")
        out_channels, in_channels, kernel_size = [int(v) for v in weight_shape]
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")

        self.weight_shape = (out_channels, in_channels, kernel_size)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank

        flat_in = in_channels * kernel_size
        self.lora_A = nn.Parameter(torch.empty(self.rank, flat_in))
        self.lora_B = nn.Parameter(torch.zeros(out_channels, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)

    def forward(self, frozen_weight: torch.Tensor) -> torch.Tensor:
        delta = torch.matmul(self.lora_B, self.lora_A)
        delta = delta.reshape(self.weight_shape).to(dtype=frozen_weight.dtype)
        return frozen_weight + self.scaling * delta


class LateResidualAdapter(nn.Module):
    """Small zero-initialized residual head from the LIU input feature.

    The mature LIU output is preserved and this module learns only a small
    task-specific correction ``delta_x`` near the final EEG signal space.
    """

    def __init__(self, in_channels: int, out_channels: int, hidden_channels: int = 32):
        super().__init__()
        if hidden_channels <= 0:
            raise ValueError("hidden_channels must be positive")
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(hidden_channels, out_channels, kernel_size=3, padding=1),
        )
        # Exact identity at initialization: delta_x == 0.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


@dataclass(frozen=True)
class AdapterInfo:
    mode: str
    module_name: str
    trainable_params: int
    rank: int | None = None
    alpha: float | None = None


def freeze_module(module: nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad_(False)


def _require_liu(runtime) -> nn.Sequential:
    liu = getattr(runtime.model, "LIU", None)
    if not isinstance(liu, nn.Sequential) or len(liu) < 2:
        raise RuntimeError(
            "V7 expects the current mature CEDAR LIU to be nn.Sequential with "
            "two Conv1d layers (64->64->C)."
        )
    if not isinstance(liu[0], nn.Conv1d) or not isinstance(liu[1], nn.Conv1d):
        raise RuntimeError(
            f"Unexpected LIU modules: {[type(m).__name__ for m in liu]}"
        )
    return liu


def inject_adapter(
    runtime,
    *,
    mode: str,
    rank: int = 8,
    alpha: float = 16.0,
    residual_hidden: int = 32,
) -> List[AdapterInfo]:
    """Freeze mature CEDAR and install a *late-stage* task adapter.

    Supported modes:
      - ``liu_lora_last``: ConvLoRA only on the final 64->C LIU Conv1d.
      - ``liu_lora_both``: ConvLoRA on both LIU Conv1d layers.
      - ``liu_residual``: frozen LIU + zero-initialized residual head from the
        LIU input feature to EEG output.

    No GIU/WCFP/TCA/Mamba parameters are trainable in V7.
    """
    if mode not in {"liu_lora_last", "liu_lora_both", "liu_residual"}:
        raise ValueError(f"Unsupported V7 adapt mode: {mode}")

    freeze_module(runtime.model)
    liu = _require_liu(runtime)
    infos: List[AdapterInfo] = []

    if mode in {"liu_lora_last", "liu_lora_both"}:
        targets = [("model.LIU.1", liu[1])]
        if mode == "liu_lora_both":
            targets.insert(0, ("model.LIU.0", liu[0]))

        for name, conv in targets:
            if parametrize.is_parametrized(conv, "weight"):
                raise RuntimeError(f"Module already parametrized: {name}")
            lora = ConvLoRAWeight(conv.weight.shape, rank=rank, alpha=alpha).to(
                device=conv.weight.device, dtype=conv.weight.dtype
            )
            parametrize.register_parametrization(conv, "weight", lora, unsafe=False)
            infos.append(
                AdapterInfo(
                    mode=mode,
                    module_name=name,
                    trainable_params=lora.lora_A.numel() + lora.lora_B.numel(),
                    rank=rank,
                    alpha=alpha,
                )
            )

    else:  # liu_residual
        if getattr(runtime, "late_adapter", None) is not None:
            raise RuntimeError("late_adapter already exists on runtime")
        first, last = liu[0], liu[-1]
        runtime.late_adapter = LateResidualAdapter(
            in_channels=int(first.in_channels),
            out_channels=int(last.out_channels),
            hidden_channels=int(residual_hidden),
        ).to(device=first.weight.device, dtype=first.weight.dtype)
        n = sum(p.numel() for p in runtime.late_adapter.parameters())
        infos.append(
            AdapterInfo(
                mode=mode,
                module_name="late_adapter(LIU-input->EEG residual)",
                trainable_params=n,
            )
        )

    trainable = [(n, p) for n, p in runtime.named_parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("Adapter injection produced no trainable parameters.")

    unexpected = [
        n
        for n, _ in trainable
        if ("lora_A" not in n and "lora_B" not in n and not n.startswith("late_adapter."))
    ]
    if unexpected:
        raise RuntimeError(f"Unexpected mature CEDAR parameters left trainable: {unexpected}")

    return infos


def adapter_parameters(runtime) -> List[nn.Parameter]:
    return [p for p in runtime.parameters() if p.requires_grad]


def count_trainable(runtime) -> int:
    return sum(p.numel() for p in runtime.parameters() if p.requires_grad)


def count_total_with_adapter(runtime) -> int:
    return sum(p.numel() for p in runtime.parameters())


def count_mature_cedar(runtime) -> int:
    # All mature CEDAR parameters are frozen in V7.  The only trainable
    # parameters belong to the newly installed adapter.
    return count_total_with_adapter(runtime) - count_trainable(runtime)


def adapter_state_dict(runtime) -> Dict[str, torch.Tensor]:
    return {
        name: p.detach().cpu().clone()
        for name, p in runtime.named_parameters()
        if p.requires_grad
    }


def load_adapter_state_dict(runtime, state: Dict[str, torch.Tensor]) -> None:
    current = dict(runtime.named_parameters())
    missing = [name for name in state if name not in current]
    if missing:
        raise KeyError(f"Adapter contains unknown parameters: {missing}")
    with torch.no_grad():
        for name, value in state.items():
            current[name].copy_(value.to(device=current[name].device, dtype=current[name].dtype))


def max_zero_delta_weight_diff(runtime) -> float:
    """Verify zero-initialized ConvLoRA leaves LIU weights unchanged."""
    diffs: List[float] = []
    for module in runtime.model.modules():
        if not isinstance(module, nn.Conv1d):
            continue
        if not parametrize.is_parametrized(module, "weight"):
            continue
        plist = module.parametrizations.weight
        if not any(isinstance(p, ConvLoRAWeight) for p in plist):
            continue
        original = plist.original.detach()
        effective = module.weight.detach()
        diffs.append(float((effective - original).abs().max().item()))
    return max(diffs) if diffs else 0.0
