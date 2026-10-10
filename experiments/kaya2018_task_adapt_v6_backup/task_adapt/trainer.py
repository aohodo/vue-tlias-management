from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from .eegnet import EEGNet
from .lora import adapter_state_dict, load_adapter_state_dict, lora_parameters


TASK_START = 256  # 1 s pre-onset context occupies [0:256]
TASK_STOP = 512   # task interval is onset..onset+1 s


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def task_slice(x: torch.Tensor) -> torch.Tensor:
    # x: [B, C, 512] -> EEGNet [B, 1, C, 256]
    return x[:, :, TASK_START:TASK_STOP].unsqueeze(1)


def infer_n_classes(y: np.ndarray) -> int:
    labels = np.unique(y.astype(np.int64))
    expected = np.arange(int(labels.max()) + 1, dtype=np.int64)
    if not np.array_equal(labels, expected):
        raise RuntimeError(
            f"Labels must be contiguous 0..K-1; got {labels.tolist()}"
        )
    return len(labels)


def class_weights(y: np.ndarray, device: torch.device, *, n_classes: int) -> torch.Tensor:
    counts = np.bincount(y.astype(np.int64), minlength=n_classes).astype(np.float64)
    if len(counts) != n_classes or np.any(counts == 0):
        raise RuntimeError(f"Class missing from training split: counts={counts.tolist()}")
    weights = counts.sum() / (float(n_classes) * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average="macro")),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
    }


def make_loader(x: np.ndarray, y: np.ndarray, idx: np.ndarray, *, batch_size: int, shuffle: bool, seed: int):
    ds = TensorDataset(
        torch.from_numpy(x[idx]).float(),
        torch.from_numpy(y[idx]).long(),
    )
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=gen if shuffle else None,
    )


def make_adapt_loader(
    x: np.ndarray,
    base_x: np.ndarray,
    y: np.ndarray,
    idx: np.ndarray,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
):
    """Loader for task adaptation with a frozen CEDAR-Base anchor."""
    ds = TensorDataset(
        torch.from_numpy(x[idx]).float(),
        torch.from_numpy(base_x[idx]).float(),
        torch.from_numpy(y[idx]).long(),
    )
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=gen if shuffle else None,
    )


def preservation_nrmse(den: torch.Tensor, base_ref: torch.Tensor) -> torch.Tensor:
    """Mean per-trial NRMSE to the pristine frozen CEDAR-Base output.

    This is intentionally a *trust anchor*, not a clean-reference loss: the
    target is the mature CEDAR output for the same input. It permits task
    adaptation while charging the adapter for large departures from the
    pretrained restoration prior.
    """
    diff = (den - base_ref).flatten(1)
    ref = base_ref.flatten(1)
    num = torch.linalg.vector_norm(diff, ord=2, dim=1)
    denom = torch.linalg.vector_norm(ref, ord=2, dim=1).clamp_min(1e-6)
    return (num / denom).mean()


@torch.no_grad()
def cedar_outputs(runtime, x: np.ndarray, *, batch_size: int, device: torch.device) -> np.ndarray:
    runtime.eval()
    out = []
    for start in range(0, len(x), batch_size):
        xb = torch.from_numpy(x[start:start + batch_size]).float().to(device)
        out.append(runtime.direct(xb).cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


@torch.no_grad()
def eval_classifier(model: nn.Module, x: np.ndarray, y: np.ndarray, idx: np.ndarray, *, batch_size: int, device: torch.device):
    model.eval()
    loader = make_loader(x, y, idx, batch_size=batch_size, shuffle=False, seed=0)
    pred, true = [], []
    for xb, yb in loader:
        xb = xb.to(device)
        logits = model(task_slice(xb))
        pred.append(logits.argmax(dim=1).cpu().numpy())
        true.append(yb.numpy())
    pred = np.concatenate(pred).astype(np.int64)
    true = np.concatenate(true).astype(np.int64)
    return metrics(true, pred), pred


def train_static_classifier(
    x: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    device: torch.device,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float = 1e-4,
    patience: int = 15,
):
    set_seed(seed)
    n_classes = infer_n_classes(y)
    model = EEGNet(channels=x.shape[1], samples=TASK_STOP - TASK_START, n_classes=n_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(y[train_idx], device, n_classes=n_classes))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    train_loader = make_loader(x, y, train_idx, batch_size=batch_size, shuffle=True, seed=seed)

    best_state = None
    best_val = -np.inf
    best_val_shift = np.inf
    bad_epochs = 0
    history = []

    for epoch in range(epochs):
        model.train()
        loss_sum = 0.0
        n = 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(task_slice(xb)), yb)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(yb)
            n += len(yb)
        scheduler.step()

        val_metrics, _ = eval_classifier(model, x, y, val_idx, batch_size=batch_size, device=device)
        history.append({"epoch": epoch, "train_loss": loss_sum / max(n, 1), **{f"val_{k}": v for k, v in val_metrics.items()}})
        score = val_metrics["balanced_accuracy"]
        if score > best_val + 1e-8:
            best_val = score
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is None:
        raise RuntimeError("Static classifier training produced no checkpoint.")
    model.load_state_dict(best_state)
    test_metrics, pred = eval_classifier(model, x, y, test_idx, batch_size=batch_size, device=device)
    return model, test_metrics, pred, history


def _set_requires_grad(module: nn.Module, enabled: bool):
    for p in module.parameters():
        p.requires_grad_(enabled)


@torch.no_grad()
def eval_adapted(runtime, classifier, x, y, idx, *, batch_size, device):
    runtime.eval()
    classifier.eval()
    loader = make_loader(x, y, idx, batch_size=batch_size, shuffle=False, seed=0)
    pred, true = [], []
    for xb, yb in loader:
        xb = xb.to(device)
        den = runtime.direct(xb)
        logits = classifier(task_slice(den))
        pred.append(logits.argmax(dim=1).cpu().numpy())
        true.append(yb.numpy())
    pred = np.concatenate(pred).astype(np.int64)
    true = np.concatenate(true).astype(np.int64)
    return metrics(true, pred), pred


@torch.no_grad()
def eval_adapted_with_anchor(runtime, classifier, x, base_x, y, idx, *, batch_size, device):
    """Evaluate task utility and Base-anchor drift on the same split."""
    runtime.eval()
    classifier.eval()
    loader = make_adapt_loader(
        x, base_x, y, idx, batch_size=batch_size, shuffle=False, seed=0
    )
    pred, true = [], []
    weighted_shift = 0.0
    n = 0
    for xb, baseb, yb in loader:
        xb = xb.to(device)
        baseb = baseb.to(device)
        den = runtime.direct(xb)
        logits = classifier(task_slice(den))
        pred.append(logits.argmax(dim=1).cpu().numpy())
        true.append(yb.numpy())
        batch_shift = preservation_nrmse(den, baseb)
        weighted_shift += float(batch_shift.item()) * len(yb)
        n += len(yb)
    pred = np.concatenate(pred).astype(np.int64)
    true = np.concatenate(true).astype(np.int64)
    return metrics(true, pred), pred, weighted_shift / max(n, 1)


def train_task_adapter(
    runtime,
    x: np.ndarray,
    base_x: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    device: torch.device,
    seed: int,
    epochs: int,
    batch_size: int,
    lora_lr: float = 1e-3,
    evaluator_lr: float = 2e-3,
    preserve_lambda: float = 0.5,
    patience: int = 15,
):
    """
    MTGNet-style classification TACR pilot.

    Evaluator update (Eq. 10 analogue):
        CE(C(raw), y) + CE(C(denoised.detach()), y)

    Adapter update (CEDAR v5):
        CE(C_frozen(denoised), y)
        + preserve_lambda * NRMSE(denoised, CEDAR_Base(raw))

    The preservation term anchors task adaptation to the mature CEDAR-Base
    restoration prior. CEDAR's pretrained parameters remain frozen; only LoRA
    parameters receive the adapter update.
    """
    set_seed(seed)
    n_classes = infer_n_classes(y)
    classifier = EEGNet(channels=x.shape[1], samples=TASK_STOP - TASK_START, n_classes=n_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(y[train_idx], device, n_classes=n_classes))

    adapter_params = lora_parameters(runtime.model)
    if not adapter_params:
        raise RuntimeError("No trainable LoRA parameters found in CEDAR.")

    opt_lora = torch.optim.Adam(adapter_params, lr=lora_lr)
    opt_clf = torch.optim.Adam(classifier.parameters(), lr=evaluator_lr, weight_decay=1e-4)
    sch_lora = torch.optim.lr_scheduler.CosineAnnealingLR(opt_lora, T_max=max(1, epochs))
    sch_clf = torch.optim.lr_scheduler.CosineAnnealingLR(opt_clf, T_max=max(1, epochs))

    train_loader = make_adapt_loader(
        x, base_x, y, train_idx, batch_size=batch_size, shuffle=True, seed=seed
    )

    best_adapter = None
    best_classifier = None
    best_val = -np.inf
    bad_epochs = 0
    history = []

    for epoch in range(epochs):
        # Keep the mature CEDAR backbone in eval mode throughout adaptation so
        # frozen BatchNorm running statistics are not silently modified. Gradients
        # still flow to LoRA parametrizations in eval mode.
        runtime.model.eval()
        classifier.train()
        sum_c = 0.0
        sum_task = 0.0
        sum_preserve = 0.0
        sum_total = 0.0
        n = 0

        for xb, baseb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            baseb = baseb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            # ----------------------------------------------------------
            # A. Update task-aware evaluator; do not update LoRA here.
            # ----------------------------------------------------------
            classifier.train()
            _set_requires_grad(classifier, True)
            opt_clf.zero_grad(set_to_none=True)
            with torch.no_grad():
                den_detached = runtime.direct(xb)
            logits_raw = classifier(task_slice(xb))
            logits_den = classifier(task_slice(den_detached))
            loss_c = criterion(logits_raw, yb) + criterion(logits_den, yb)
            loss_c.backward()
            opt_clf.step()

            # ----------------------------------------------------------
            # B. Update only LoRA through differentiable Direct CEDAR.
            #    The classifier acts as a frozen task evaluator.
            # ----------------------------------------------------------
            _set_requires_grad(classifier, False)
            classifier.eval()
            opt_lora.zero_grad(set_to_none=True)
            den = runtime.direct(xb)
            logits = classifier(task_slice(den))
            loss_task = criterion(logits, yb)
            loss_preserve = preservation_nrmse(den, baseb)
            loss_a = loss_task + preserve_lambda * loss_preserve
            loss_a.backward()
            if epoch == 0 and n == 0:
                grad_sq = 0.0
                for p in adapter_params:
                    if p.grad is not None:
                        grad_sq += float(p.grad.detach().float().pow(2).sum().item())
                grad_norm = grad_sq ** 0.5
                print(
                    f"First LoRA backward grad_norm={grad_norm:.6e}; "
                    f"task={float(loss_task.item()):.6f}; "
                    f"preserve={float(loss_preserve.item()):.6e}; "
                    f"lambda={preserve_lambda:g}"
                )
                if (not np.isfinite(grad_norm)) or grad_norm <= 0.0:
                    raise RuntimeError(
                        "LoRA received no finite gradient through CEDAR/Mamba. "
                        "The current fused Mamba path may not support this parametrization."
                    )
            torch.nn.utils.clip_grad_norm_(adapter_params, 1.0)
            opt_lora.step()
            _set_requires_grad(classifier, True)

            sum_c += float(loss_c.item()) * len(yb)
            sum_task += float(loss_task.item()) * len(yb)
            sum_preserve += float(loss_preserve.item()) * len(yb)
            sum_total += float(loss_a.item()) * len(yb)
            n += len(yb)

        sch_lora.step()
        sch_clf.step()

        val_metrics, _, val_shift = eval_adapted_with_anchor(
            runtime, classifier, x, base_x, y, val_idx,
            batch_size=batch_size, device=device
        )
        row = {
            "epoch": epoch,
            "evaluator_loss": sum_c / max(n, 1),
            "adapter_task_loss": sum_task / max(n, 1),
            "adapter_preserve_loss": sum_preserve / max(n, 1),
            "adapter_total_loss": sum_total / max(n, 1),
            "preserve_lambda": preserve_lambda,
            "val_anchor_nrmse": val_shift,
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(row)

        score = val_metrics["balanced_accuracy"]
        # Primary checkpoint criterion remains task utility. For numerically tied
        # validation utility, prefer the adapter that stays closer to CEDAR-Base.
        better_task = score > best_val + 1e-8
        tied_task_better_anchor = abs(score - best_val) <= 1e-8 and val_shift < best_val_shift - 1e-8
        if better_task or tied_task_better_anchor:
            best_val = score
            best_val_shift = val_shift
            best_adapter = adapter_state_dict(runtime.model)
            best_classifier = copy.deepcopy(classifier.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_adapter is None or best_classifier is None:
        raise RuntimeError("Task adaptation produced no checkpoint.")

    load_adapter_state_dict(runtime.model, best_adapter)
    classifier.load_state_dict(best_classifier)
    test_metrics, pred = eval_adapted(runtime, classifier, x, y, test_idx, batch_size=batch_size, device=device)
    return classifier, test_metrics, pred, history, best_adapter
