from __future__ import annotations

import copy
import random
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from .adaptation import adapter_parameters, adapter_state_dict, load_adapter_state_dict
from .evaluators import build_evaluator


TASK_START = 256
TASK_STOP = 512


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Reproducibility policy for V7.3:
    # - freeze Python/NumPy/PyTorch RNGs and DataLoader generators;
    # - keep cuDNN deterministic where supported;
    # - do NOT enable torch.use_deterministic_algorithms(...), because Mamba,
    #   CuBLAS and memory-efficient attention contain kernels that are not
    #   bitwise deterministic and would otherwise emit a warning on nearly
    #   every forward/backward call. Evaluation variance is measured explicitly
    #   with paired multi-seed runs instead of pretending the whole CUDA stack
    #   is bitwise deterministic.
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def task_slice(x: torch.Tensor) -> torch.Tensor:
    return x[:, :, TASK_START:TASK_STOP].unsqueeze(1)


def infer_n_classes(y: np.ndarray) -> int:
    labels = np.unique(y.astype(np.int64))
    expected = np.arange(int(labels.max()) + 1, dtype=np.int64)
    if not np.array_equal(labels, expected):
        raise RuntimeError(f"Labels must be contiguous 0..K-1; got {labels.tolist()}")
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


def make_loader(x, y, idx, *, batch_size: int, shuffle: bool, seed: int):
    ds = TensorDataset(torch.from_numpy(x[idx]).float(), torch.from_numpy(y[idx]).long())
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


def make_adapt_loader(x, base_x, y, idx, *, batch_size: int, shuffle: bool, seed: int):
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
def eval_classifier(model, x, y, idx, *, batch_size, device):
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


def _optimizer_for(model_name: str, model: nn.Module, lr: float, weight_decay: float):
    if model_name == "eegconformer":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)


def train_static_classifier(
    x,
    y,
    train_idx,
    val_idx,
    test_idx,
    *,
    device,
    seed,
    epochs,
    batch_size,
    lr,
    model_name="eegnet",
    weight_decay=1e-4,
    patience=15,
):
    set_seed(seed)
    n_classes = infer_n_classes(y)
    model = build_evaluator(
        model_name,
        channels=x.shape[1],
        samples=TASK_STOP - TASK_START,
        n_classes=n_classes,
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(y[train_idx], device, n_classes=n_classes))
    optimizer = _optimizer_for(model_name, model, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    train_loader = make_loader(x, y, train_idx, batch_size=batch_size, shuffle=True, seed=seed)

    best_state = None
    best_val = -np.inf
    bad_epochs = 0
    history = []

    for epoch in range(epochs):
        model.train()
        loss_sum, n = 0.0, 0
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
        history.append({
            "epoch": epoch,
            "train_loss": loss_sum / max(n, 1),
            **{f"val_{k}": v for k, v in val_metrics.items()},
        })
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
        raise RuntimeError(f"{model_name} training produced no checkpoint.")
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
    runtime.eval()
    classifier.eval()
    loader = make_adapt_loader(x, base_x, y, idx, batch_size=batch_size, shuffle=False, seed=0)
    pred, true = [], []
    weighted_shift, n = 0.0, 0
    for xb, baseb, yb in loader:
        xb = xb.to(device)
        baseb = baseb.to(device)
        den = runtime.direct(xb)
        logits = classifier(task_slice(den))
        pred.append(logits.argmax(dim=1).cpu().numpy())
        true.append(yb.numpy())
        shift = preservation_nrmse(den, baseb)
        weighted_shift += float(shift.item()) * len(yb)
        n += len(yb)
    pred = np.concatenate(pred).astype(np.int64)
    true = np.concatenate(true).astype(np.int64)
    return metrics(true, pred), pred, weighted_shift / max(n, 1)


def train_task_adapter(
    runtime,
    x,
    base_x,
    y,
    train_idx,
    val_idx,
    test_idx,
    *,
    device,
    seed,
    epochs,
    batch_size,
    adapter_lr=1e-3,
    guidance_lr=2e-3,
    guidance_model="eegnet",
    preserve_lambda=0.1,
    patience=15,
):
    """Task-aware late-stage adaptation.

    The pretrained CEDAR backbone is always frozen. Only the V7.3 late adapter
    receives task gradients. The target-decoder guidance classifier is trained
    jointly, but its own weights are never reused for reported evaluation; V7.3
    evaluates with fresh classifiers of the same architecture.
    """
    set_seed(seed)
    n_classes = infer_n_classes(y)
    classifier = build_evaluator(
        guidance_model,
        channels=x.shape[1],
        samples=TASK_STOP - TASK_START,
        n_classes=n_classes,
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(y[train_idx], device, n_classes=n_classes))

    adapt_params = adapter_parameters(runtime)
    if not adapt_params:
        raise RuntimeError("No trainable V7 adapter parameters found.")

    opt_adapter = torch.optim.Adam(adapt_params, lr=adapter_lr)
    opt_clf = _optimizer_for(guidance_model, classifier, lr=guidance_lr, weight_decay=1e-4)
    sch_adapter = torch.optim.lr_scheduler.CosineAnnealingLR(opt_adapter, T_max=max(1, epochs))
    sch_clf = torch.optim.lr_scheduler.CosineAnnealingLR(opt_clf, T_max=max(1, epochs))

    train_loader = make_adapt_loader(x, base_x, y, train_idx, batch_size=batch_size, shuffle=True, seed=seed)

    best_adapter = None
    best_classifier = None
    best_val = -np.inf
    best_val_shift = np.inf
    bad_epochs = 0
    history = []

    for epoch in range(epochs):
        runtime.eval()  # frozen CEDAR BatchNorm statistics remain untouched
        classifier.train()
        sum_c = sum_task = sum_preserve = sum_total = 0.0
        n = 0

        for xb, baseb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            baseb = baseb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            # A. Guidance classifier update, adapter detached.
            _set_requires_grad(classifier, True)
            classifier.train()
            opt_clf.zero_grad(set_to_none=True)
            with torch.no_grad():
                den_detached = runtime.direct(xb)
            loss_c = criterion(classifier(task_slice(xb)), yb) + criterion(
                classifier(task_slice(den_detached)), yb
            )
            loss_c.backward()
            opt_clf.step()

            # B. Late adapter update through frozen guidance classifier.
            _set_requires_grad(classifier, False)
            classifier.eval()
            opt_adapter.zero_grad(set_to_none=True)
            den = runtime.direct(xb)
            logits = classifier(task_slice(den))
            loss_task = criterion(logits, yb)
            loss_preserve = preservation_nrmse(den, baseb)
            loss_total = loss_task + preserve_lambda * loss_preserve
            loss_total.backward()

            if epoch == 0 and n == 0:
                grad_sq = 0.0
                for p in adapt_params:
                    if p.grad is not None:
                        grad_sq += float(p.grad.detach().float().pow(2).sum().item())
                grad_norm = grad_sq ** 0.5
                print(
                    f"First adapter backward grad_norm={grad_norm:.6e}; "
                    f"task={float(loss_task.item()):.6f}; "
                    f"preserve={float(loss_preserve.item()):.6e}; "
                    f"lambda={preserve_lambda:g}"
                )
                if (not np.isfinite(grad_norm)) or grad_norm <= 0.0:
                    raise RuntimeError("V7 late adapter received no finite task gradient.")

            torch.nn.utils.clip_grad_norm_(adapt_params, 1.0)
            opt_adapter.step()
            _set_requires_grad(classifier, True)

            sum_c += float(loss_c.item()) * len(yb)
            sum_task += float(loss_task.item()) * len(yb)
            sum_preserve += float(loss_preserve.item()) * len(yb)
            sum_total += float(loss_total.item()) * len(yb)
            n += len(yb)

        sch_adapter.step()
        sch_clf.step()

        val_metrics, _, val_shift = eval_adapted_with_anchor(
            runtime, classifier, x, base_x, y, val_idx, batch_size=batch_size, device=device
        )
        history.append({
            "epoch": epoch,
            "guidance_loss": sum_c / max(n, 1),
            "adapter_task_loss": sum_task / max(n, 1),
            "adapter_preserve_loss": sum_preserve / max(n, 1),
            "adapter_total_loss": sum_total / max(n, 1),
            "preserve_lambda": preserve_lambda,
            "val_anchor_nrmse": val_shift,
            **{f"val_{k}": v for k, v in val_metrics.items()},
        })

        score = val_metrics["balanced_accuracy"]
        better_task = score > best_val + 1e-8
        tied_task_better_anchor = abs(score - best_val) <= 1e-8 and val_shift < best_val_shift - 1e-8
        if better_task or tied_task_better_anchor:
            best_val = score
            best_val_shift = val_shift
            best_adapter = adapter_state_dict(runtime)
            best_classifier = copy.deepcopy(classifier.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_adapter is None or best_classifier is None:
        raise RuntimeError("V7 task adaptation produced no checkpoint.")

    load_adapter_state_dict(runtime, best_adapter)
    classifier.load_state_dict(best_classifier)
    test_metrics, pred = eval_adapted(runtime, classifier, x, y, test_idx, batch_size=batch_size, device=device)
    return classifier, test_metrics, pred, history, best_adapter
