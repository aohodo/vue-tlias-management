from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class FinalConvLoRAAdapter(nn.Module):
    """LoRA-equivalent residual for the *final* LIU Conv1d without wrapping it.

    Mature CEDAR executes unchanged.  If h1 is the input to the final LIU
    Conv1d, this module learns only

        delta_y = (alpha / rank) * B(A(h1))

    where A uses the same temporal kernel as the frozen final Conv1d and B is
    a 1x1 projection.  B is zero-initialized, so delta_y is exactly zero at
    step 0.  Algebraically this is a low-rank update to the flattened
    [C_out, C_in, K] final-convolution weight, but the original Conv1d module
    and its execution path are never replaced or parametrized.
    """

    def __init__(self, base: nn.Conv1d, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        if not isinstance(base, nn.Conv1d):
            raise TypeError(f"base must be nn.Conv1d, got {type(base)}")
        if base.groups != 1:
            raise ValueError("FinalConvLoRAAdapter expects groups=1")
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")

        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        device, dtype = base.weight.device, base.weight.dtype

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
            device=device,
            dtype=dtype,
        )
        self.lora_B = nn.Conv1d(
            self.rank,
            base.out_channels,
            kernel_size=1,
            bias=False,
            device=device,
            dtype=dtype,
        )
        nn.init.kaiming_uniform_(self.lora_A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, liu_input: torch.Tensor, liu_mid: torch.Tensor) -> torch.Tensor:
        del liu_input
        return self.scaling * self.lora_B(self.lora_A(liu_mid))


class BothConvLoRAAdapter(nn.Module):
    """Functional LoRA updates for both linear LIU convolutions.

    The mature two-convolution LIU remains untouched and computes ``base``.
    Let h be LIU input and h1 = Conv1(h).  With low-rank weight updates dW1
    and dW2, the exact output correction is

        delta1 = dW1 * h
        delta  = W2 * delta1 + dW2 * (h1 + delta1)

    because the LIU contains no nonlinearity between its two convolutions.
    W2 is copied as a non-persistent frozen buffer solely to propagate delta1;
    the mature LIU modules are never replaced.
    """

    def __init__(self, first: nn.Conv1d, last: nn.Conv1d, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        if not isinstance(first, nn.Conv1d) or not isinstance(last, nn.Conv1d):
            raise TypeError("BothConvLoRAAdapter expects two Conv1d modules")
        if first.groups != 1 or last.groups != 1:
            raise ValueError("BothConvLoRAAdapter expects groups=1")
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")

        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        device, dtype = first.weight.device, first.weight.dtype

        self.a1 = nn.Conv1d(
            first.in_channels, self.rank,
            kernel_size=first.kernel_size, stride=first.stride,
            padding=first.padding, dilation=first.dilation,
            groups=1, bias=False, padding_mode=first.padding_mode,
            device=device, dtype=dtype,
        )
        self.b1 = nn.Conv1d(
            self.rank, first.out_channels, kernel_size=1, bias=False,
            device=device, dtype=dtype,
        )
        self.a2 = nn.Conv1d(
            last.in_channels, self.rank,
            kernel_size=last.kernel_size, stride=last.stride,
            padding=last.padding, dilation=last.dilation,
            groups=1, bias=False, padding_mode=last.padding_mode,
            device=device, dtype=dtype,
        )
        self.b2 = nn.Conv1d(
            self.rank, last.out_channels, kernel_size=1, bias=False,
            device=device, dtype=dtype,
        )
        nn.init.kaiming_uniform_(self.a1.weight, a=5 ** 0.5)
        nn.init.kaiming_uniform_(self.a2.weight, a=5 ** 0.5)
        nn.init.zeros_(self.b1.weight)
        nn.init.zeros_(self.b2.weight)

        # Fixed copy used only for the exact linear propagation term W2*delta1.
        self.register_buffer("w2", last.weight.detach().clone(), persistent=False)
        self.last_stride = tuple(last.stride)
        self.last_padding = tuple(last.padding)
        self.last_dilation = tuple(last.dilation)
        self.last_groups = int(last.groups)

    def forward(self, liu_input: torch.Tensor, liu_mid: torch.Tensor) -> torch.Tensor:
        delta1 = self.scaling * self.b1(self.a1(liu_input))
        through_w2 = F.conv1d(
            delta1,
            self.w2,
            bias=None,
            stride=self.last_stride,
            padding=self.last_padding,
            dilation=self.last_dilation,
            groups=self.last_groups,
        )
        delta2 = self.scaling * self.b2(self.a2(liu_mid + delta1))
        return through_w2 + delta2


class LateResidualAdapter(nn.Module):
    """Small zero-initialized residual head from the LIU input feature."""

    def __init__(self, in_channels: int, out_channels: int, hidden_channels: int = 32,
                 *, device=None, dtype=None):
        super().__init__()
        if hidden_channels <= 0:
            raise ValueError("hidden_channels must be positive")
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, kernel_size=1, device=device, dtype=dtype),
            nn.GELU(),
            nn.Conv1d(hidden_channels, out_channels, kernel_size=3, padding=1, device=device, dtype=dtype),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, liu_input: torch.Tensor, liu_mid: torch.Tensor) -> torch.Tensor:
        del liu_mid
        return self.net(liu_input)


@dataclass(frozen=True)
class AdapterInfo:
    mode: str
    module_name: str
    trainable_params: int
    rank: int | None = None
    alpha: float | None = None


def _require_liu(runtime) -> nn.Sequential:
    liu = getattr(runtime.model, "LIU", None)
    if not isinstance(liu, nn.Sequential) or len(liu) < 2:
        raise RuntimeError(
            "V7.3 expects mature CEDAR LIU to be nn.Sequential with two Conv1d layers."
        )
    if not isinstance(liu[0], nn.Conv1d) or not isinstance(liu[1], nn.Conv1d):
        raise RuntimeError(f"Unexpected LIU modules: {[type(m).__name__ for m in liu]}")
    return liu


def inject_adapter(
    runtime,
    *,
    mode: str,
    rank: int = 8,
    alpha: float = 16.0,
    residual_hidden: int = 32,
) -> List[AdapterInfo]:
    """Install a late adapter *outside* mature CEDAR.

    V7.3 deliberately does not freeze, replace, wrap, or parametrize any
    ``runtime.model`` module.  Mature CEDAR is executed under ``torch.no_grad``
    inside the runtime, and the optimizer receives only ``late_adapter``
    parameters.  This preserves the exact pretrained forward path while still
    allowing task gradients to update the late adapter.
    """
    if mode not in {"liu_lora_last", "liu_lora_both", "liu_residual"}:
        raise ValueError(f"Unsupported V7.3 adapt mode: {mode}")
    if getattr(runtime, "late_adapter", None) is not None:
        raise RuntimeError("late_adapter already exists on runtime")

    liu = _require_liu(runtime)
    first, last = liu[0], liu[1]

    if mode == "liu_lora_last":
        adapter = FinalConvLoRAAdapter(last, rank=rank, alpha=alpha)
        module_name = "external LIU.1 ConvLoRA residual"
    elif mode == "liu_lora_both":
        adapter = BothConvLoRAAdapter(first, last, rank=rank, alpha=alpha)
        module_name = "external LIU.0+LIU.1 functional ConvLoRA residual"
    else:
        adapter = LateResidualAdapter(
            in_channels=int(first.in_channels),
            out_channels=int(last.out_channels),
            hidden_channels=int(residual_hidden),
            device=first.weight.device,
            dtype=first.weight.dtype,
        )
        module_name = "external LIU-input -> EEG residual"

    runtime.late_adapter = adapter
    n = sum(p.numel() for p in adapter.parameters())
    return [AdapterInfo(
        mode=mode,
        module_name=module_name,
        trainable_params=n,
        rank=rank if "lora" in mode else None,
        alpha=alpha if "lora" in mode else None,
    )]


def adapter_parameters(runtime) -> List[nn.Parameter]:
    adapter = getattr(runtime, "late_adapter", None)
    if adapter is None:
        return []
    return list(adapter.parameters())


def count_trainable(runtime) -> int:
    return sum(p.numel() for p in adapter_parameters(runtime))


def count_mature_cedar(runtime) -> int:
    return sum(p.numel() for p in runtime.model.parameters())


def count_total_with_adapter(runtime) -> int:
    return count_mature_cedar(runtime) + count_trainable(runtime)


def adapter_state_dict(runtime) -> Dict[str, torch.Tensor]:
    adapter = getattr(runtime, "late_adapter", None)
    if adapter is None:
        return {}
    return {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}


def load_adapter_state_dict(runtime, state: Dict[str, torch.Tensor]) -> None:
    adapter = getattr(runtime, "late_adapter", None)
    if adapter is None:
        raise RuntimeError("No late_adapter exists on runtime")
    adapter.load_state_dict(state, strict=True)
