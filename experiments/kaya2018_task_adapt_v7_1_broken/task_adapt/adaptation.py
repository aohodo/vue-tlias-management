from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn as nn


class ConvLoRAResidual(nn.Module):
    """Exact-identity Conv1d LoRA implemented as a parallel residual branch.

    The pretrained Conv1d itself is kept untouched and is executed through the
    exact same ``self.base(x)`` call as before.  The low-rank update is computed
    in parallel as::

        y = base(x) + (alpha / rank) * B(A(x))

    where A uses the same temporal kernel as the frozen base Conv1d and B is a
    1x1 projection.  B is zero initialized, so the residual branch is exactly
    zero at step 0.

    This avoids ``torch.nn.utils.parametrize`` because merely registering a
    parametrization can change the Conv1d execution/memory-layout path and
    produce small numerical differences even when the effective weight tensor
    is mathematically unchanged.
    """

    def __init__(self, base: nn.Conv1d, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        if not isinstance(base, nn.Conv1d):
            raise TypeError(f"base must be nn.Conv1d, got {type(base)}")
        if base.groups != 1:
            raise ValueError("V7.1 ConvLoRAResidual currently expects groups=1")
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")

        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank

        # A carries the original temporal receptive field; B mixes the rank
        # components into output channels.  This has exactly the same parameter
        # count as flattening [C_out, C_in, K] and factorising it as B @ A.
        self.lora_A = nn.Conv1d(
            base.in_channels,
            self.rank,
            kernel_size=base.kernel_size,
            stride=base.stride,
            padding=base.padding,
            dilation=base.dilation,
            groups=1,
            bias=False,
            padding_mode=base.padding_mode,
        )
        self.lora_B = nn.Conv1d(
            self.rank,
            base.out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )
        nn.init.kaiming_uniform_(self.lora_A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.lora_B.weight)

        # Non-persistent audit snapshot: proves the mature Conv1d weight itself
        # is not changed by adapter injection/training setup.
        self.register_buffer(
            "_base_weight_snapshot", base.weight.detach().clone(), persistent=False
        )
        if base.bias is not None:
            self.register_buffer(
                "_base_bias_snapshot", base.bias.detach().clone(), persistent=False
            )
        else:
            self._base_bias_snapshot = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_y = self.base(x)
        delta_y = self.lora_B(self.lora_A(x))
        return base_y + self.scaling * delta_y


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

        # Replace only the experiment runtime module with a wrapper that calls
        # the original frozen Conv1d unchanged plus a zero-initialized low-rank
        # residual branch.  The mature source/checkpoint remain untouched.
        for name, conv in targets:
            wrapper = ConvLoRAResidual(conv, rank=rank, alpha=alpha).to(
                device=conv.weight.device, dtype=conv.weight.dtype
            )
            if name.endswith("LIU.0"):
                liu[0] = wrapper
            elif name.endswith("LIU.1"):
                liu[1] = wrapper
            else:
                raise RuntimeError(f"Unexpected LIU target name: {name}")
            n = sum(
                p.numel() for n_, p in wrapper.named_parameters()
                if n_.startswith("lora_A") or n_.startswith("lora_B")
            )
            infos.append(
                AdapterInfo(
                    mode=mode,
                    module_name=name + " (parallel residual ConvLoRA)",
                    trainable_params=n,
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
    """Verify mature LIU Conv1d parameters are unchanged after V7.1 injection."""
    diffs: List[float] = []
    for module in runtime.model.modules():
        if not isinstance(module, ConvLoRAResidual):
            continue
        diffs.append(
            float((module.base.weight.detach() - module._base_weight_snapshot).abs().max().item())
        )
        if module.base.bias is not None and module._base_bias_snapshot is not None:
            diffs.append(
                float((module.base.bias.detach() - module._base_bias_snapshot).abs().max().item())
            )
    return max(diffs) if diffs else 0.0
