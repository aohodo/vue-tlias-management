from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn as nn
from torch.nn.utils import parametrize


class LoRAWeight(nn.Module):
    """
    Weight parametrization for a Linear layer:

        W_eff = W_frozen + (alpha / rank) * B @ A

    The adapter is *disabled by default*.  In the disabled state ``forward``
    returns the original frozen weight object directly, so simply installing
    the adapter cannot change mature CEDAR inference.  Task-adaptation code
    explicitly enables adapters immediately before LoRA optimization.

    B is zero-initialized.  Therefore, even after the adapter is enabled, the
    mathematical effective weight at step 0 equals the pretrained weight.
    Some fused CUDA Mamba kernels can nevertheless show tiny floating-point
    drift when a parametrized/computed weight tensor is supplied; the runtime
    performs a separate diagnostic for this case.
    """

    def __init__(self, out_features: int, in_features: int, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank

        self.lora_A = nn.Parameter(torch.empty(self.rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)

        # Critical invariant: installing adapters must not alter CEDAR-Base.
        self.enabled = False

    def forward(self, frozen_weight: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            # Return the exact original tensor, not frozen_weight + 0.
            return frozen_weight
        delta = torch.matmul(self.lora_B, self.lora_A)
        delta = delta.to(dtype=frozen_weight.dtype)
        return frozen_weight + self.scaling * delta


@dataclass(frozen=True)
class InjectedAdapter:
    module_name: str
    in_features: int
    out_features: int
    rank: int
    alpha: float


def freeze_module(module: nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad_(False)


def _iter_target_linear_modules(root: nn.Module, target: str) -> Iterable[Tuple[str, nn.Linear]]:
    if target not in {"mamba_x_proj", "mamba_x_out_proj"}:
        raise ValueError(f"Unsupported target mode: {target}")

    for name, module in root.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if target == "mamba_x_proj" and leaf == "x_proj":
            yield name, module
        elif target == "mamba_x_out_proj" and leaf in {"x_proj", "out_proj"}:
            yield name, module


def inject_lora(
    root: nn.Module,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    target: str = "mamba_x_proj",
) -> List[InjectedAdapter]:
    """Freeze CEDAR and install *disabled* zero-initialized LoRA adapters."""
    freeze_module(root)

    injected: List[InjectedAdapter] = []
    targets = list(_iter_target_linear_modules(root, target))
    if not targets:
        candidates = [name for name, m in root.named_modules() if isinstance(m, nn.Linear)]
        raise RuntimeError(
            "No LoRA target modules were found. Expected Mamba Linear projections "
            "named 'x_proj' (and optionally 'out_proj'). Available Linear modules include:\n  - "
            + "\n  - ".join(candidates[:80])
        )

    for name, module in targets:
        if parametrize.is_parametrized(module, "weight"):
            raise RuntimeError(f"Module already parametrized: {name}")
        out_features, in_features = module.weight.shape
        lora = LoRAWeight(
            out_features=int(out_features),
            in_features=int(in_features),
            rank=rank,
            alpha=alpha,
        ).to(device=module.weight.device, dtype=module.weight.dtype)
        parametrize.register_parametrization(module, "weight", lora, unsafe=False)
        injected.append(
            InjectedAdapter(
                module_name=name,
                in_features=int(in_features),
                out_features=int(out_features),
                rank=rank,
                alpha=alpha,
            )
        )

    trainable = [(n, p) for n, p in root.named_parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("LoRA injection succeeded but no trainable parameters remain.")
    non_lora = [n for n, _ in trainable if "lora_A" not in n and "lora_B" not in n]
    if non_lora:
        raise RuntimeError(f"Unexpected non-LoRA trainable parameters: {non_lora}")

    return injected


def lora_parameters(root: nn.Module) -> List[nn.Parameter]:
    return [p for n, p in root.named_parameters() if p.requires_grad and ("lora_A" in n or "lora_B" in n)]


def count_trainable(root: nn.Module) -> int:
    return sum(p.numel() for p in root.parameters() if p.requires_grad)


def count_total(root: nn.Module) -> int:
    return sum(p.numel() for p in root.parameters())


def adapter_state_dict(root: nn.Module) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for name, p in root.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            out[name] = p.detach().cpu().clone()
    return out


def load_adapter_state_dict(root: nn.Module, state: Dict[str, torch.Tensor]) -> None:
    current = dict(root.named_parameters())
    missing = [name for name in state if name not in current]
    if missing:
        raise KeyError(f"Adapter contains unknown parameters: {missing}")
    with torch.no_grad():
        for name, value in state.items():
            current[name].copy_(value.to(device=current[name].device, dtype=current[name].dtype))


def set_lora_enabled(root: nn.Module, enabled: bool) -> None:
    for module in root.modules():
        if isinstance(module, LoRAWeight):
            module.enabled = bool(enabled)


def max_zero_delta_weight_diff(root: nn.Module) -> float:
    """
    When enabled at initialization, verify that every parametrized effective
    weight is numerically identical to its stored pretrained weight.  This
    checks the model parameters separately from CUDA-kernel output drift.
    """
    diffs: List[float] = []
    for module in root.modules():
        if not isinstance(module, nn.Linear):
            continue
        if not parametrize.is_parametrized(module, "weight"):
            continue
        plist = module.parametrizations.weight
        if not any(isinstance(p, LoRAWeight) for p in plist):
            continue
        original = plist.original.detach()
        effective = module.weight.detach()
        diffs.append(float((effective - original).abs().max().item()))
    return max(diffs) if diffs else 0.0
