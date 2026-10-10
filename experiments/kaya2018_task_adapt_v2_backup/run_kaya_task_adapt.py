#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
import csv
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.kaya2018_task_adapt.task_adapt.cedar_runtime import load_cedar, verify_lora_identity
from experiments.kaya2018_task_adapt.task_adapt.data import (
    KAYA_BINARY_LABEL_NAMES,
    load_subject_trials,
    make_chronological_folds,
    train_val_split,
    validate_split,
)
from experiments.kaya2018_task_adapt.task_adapt.lora import (
    adapter_state_dict,
    count_total,
    count_trainable,
    inject_lora,
    set_lora_enabled,
)
from experiments.kaya2018_task_adapt.task_adapt.trainer import (
    cedar_outputs,
    train_static_classifier,
    train_task_adapter,
)


def parse_args():
    p = argparse.ArgumentParser(
        description="MTGNet-style TACR/LoRA pilot for frozen pretrained CEDAR on Kaya2018."
    )
    p.add_argument("--subject", type=int, default=1, choices=range(1, 8))
    p.add_argument("--fold", default="0", help="0..4 or 'all'")
    p.add_argument(
        "--checkpoint",
        default=str(ROOT / "output/universal_pretrain_v1/multi/epoch_80_T12_trial_number0_cosine_alpha_f10_UniversalMultiV1_.pt"),
    )
    p.add_argument(
        "--config",
        default=str(ROOT / "experiments/universal_pretrain_v1/universal_multi_v1.yaml"),
    )
    p.add_argument(
        "--raw-dir",
        default=str(ROOT / "experiments/kaya2018_zero_shot/raw"),
    )
    p.add_argument(
        "--out-dir",
        default=str(ROOT / "experiments/kaya2018_task_adapt/outputs"),
    )
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--baseline-epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument(
        "--lora-target",
        choices=["mamba_x_proj", "mamba_x_out_proj"],
        default="mamba_x_proj",
        help="Default mirrors MTGNet's Mamba input-dependent projection adaptation.",
    )
    p.add_argument("--lora-lr", type=float, default=1e-3)
    p.add_argument("--evaluator-lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=20260919)
    return p.parse_args()


def save_history(rows, path: Path):
    pd.DataFrame(rows).to_csv(path, index=False)


def run_fold(args, trials, fold_id, train_pool, test_idx, device):
    fold_seed = args.seed + args.subject * 100 + fold_id
    train_idx, val_idx = train_val_split(
        train_pool,
        trials.y,
        val_fraction=args.val_fraction,
        seed=fold_seed,
    )
    validate_split("train", train_idx, trials.y)
    validate_split("val", val_idx, trials.y)
    validate_split("test", test_idx, trials.y)

    print("\n" + "=" * 80)
    print(f"SUBJECT {args.subject} / FOLD {fold_id}")
    print("=" * 80)
    print(f"train/val/test = {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")

    runtime, _ = load_cedar(args.config, args.checkpoint, device)
    runtime.eval()
    print("CEDAR checkpoint strict load: PASS")

    # --------------------------------------------------------------
    # Install and validate adapters immediately, before spending time on
    # baseline classifier training. Adapters are disabled after injection,
    # therefore CEDAR-Base remains the exact frozen checkpoint path.
    # --------------------------------------------------------------
    sample = torch.from_numpy(
        trials.x_norm[: min(args.batch_size, len(trials.x_norm))]
    ).float().to(device)
    injected, identity_diag = verify_lora_identity(
        runtime,
        sample,
        lambda model: inject_lora(
            model,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            target=args.lora_target,
        ),
    )
    print("LoRA installation diagnostics: PASS")
    print(
        "  baseline repeat max_abs       = "
        f"{identity_diag['baseline_repeat_max_abs']:.3e}"
    )
    print(
        "  disabled adapter max_abs      = "
        f"{identity_diag['disabled_max_abs']:.3e}"
    )
    print(
        "  active zero-LoRA max_abs      = "
        f"{identity_diag['active_zero_max_abs']:.3e}"
    )
    print(
        "  active zero-LoRA NRMSE        = "
        f"{identity_diag['active_zero_nrmse']:.3e}"
    )
    print(
        "  zero-delta effective weight Δ = "
        f"{identity_diag['zero_weight_max_abs']:.3e}"
    )
    for a in injected:
        print(
            f"  LoRA target: {a.module_name}  "
            f"[{a.out_features} x {a.in_features}], rank={a.rank}, alpha={a.alpha}"
        )
    print(
        f"CEDAR params total={count_total(runtime.model):,}, "
        f"trainable LoRA={count_trainable(runtime.model):,}"
    )

    # Keep adapters disabled while generating the true CEDAR-Base outputs.
    set_lora_enabled(runtime.model, False)
    print("Generating frozen CEDAR-Base Direct outputs...")
    base_x = cedar_outputs(
        runtime,
        trials.x_norm,
        batch_size=args.batch_size,
        device=device,
    )

    print("Training matched RAW evaluator...")
    raw_model, raw_metrics, raw_pred, raw_history = train_static_classifier(
        trials.x_norm,
        trials.y,
        train_idx,
        val_idx,
        test_idx,
        device=device,
        seed=fold_seed + 1,
        epochs=args.baseline_epochs,
        batch_size=args.batch_size,
        lr=args.evaluator_lr,
        patience=args.patience,
    )

    print("Training matched CEDAR-Base evaluator...")
    base_model, base_metrics, base_pred, base_history = train_static_classifier(
        base_x,
        trials.y,
        train_idx,
        val_idx,
        test_idx,
        device=device,
        seed=fold_seed + 2,
        epochs=args.baseline_epochs,
        batch_size=args.batch_size,
        lr=args.evaluator_lr,
        patience=args.patience,
    )

    # Enable LoRA only for the task-adaptation stage.
    set_lora_enabled(runtime.model, True)

    print("Training MTGNet-style task-aware CEDAR adapter...")
    adapt_model, adapt_metrics, adapt_pred, adapt_history, best_adapter = train_task_adapter(
        runtime,
        trials.x_norm,
        trials.y,
        train_idx,
        val_idx,
        test_idx,
        device=device,
        seed=fold_seed + 3,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lora_lr=args.lora_lr,
        evaluator_lr=args.evaluator_lr,
        patience=args.patience,
    )

    fold_dir = Path(args.out_dir) / f"sub{args.subject}" / f"fold{fold_id}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    metric_rows = []
    for condition, m in (("raw", raw_metrics), ("cedar_base", base_metrics), ("cedar_task_adapt", adapt_metrics)):
        metric_rows.append({"subject": args.subject, "fold": fold_id, "condition": condition, **m})
    pd.DataFrame(metric_rows).to_csv(fold_dir / "metrics.csv", index=False)

    pred_df = pd.DataFrame(
        {
            "trial_index": test_idx,
            "onset_sec": trials.onset_sec[test_idx],
            "value": trials.value[test_idx],
            "trial_type_export": np.asarray(trials.trial_type, dtype=object)[test_idx],
            "y": trials.y[test_idx],
            "y_name": [KAYA_BINARY_LABEL_NAMES[int(v)] for v in trials.y[test_idx]],
            "pred_raw": raw_pred,
            "pred_cedar_base": base_pred,
            "pred_cedar_task_adapt": adapt_pred,
        }
    )
    pred_df.to_csv(fold_dir / "predictions.csv", index=False)

    save_history(raw_history, fold_dir / "history_raw.csv")
    save_history(base_history, fold_dir / "history_cedar_base.csv")
    save_history(adapt_history, fold_dir / "history_cedar_task_adapt.csv")

    torch.save(best_adapter, fold_dir / "cedar_lora_adapter.pt")
    torch.save(adapt_model.state_dict(), fold_dir / "task_evaluator_eegnet.pt")

    report = [
        f"subject={args.subject}",
        f"fold={fold_id}",
        f"checkpoint={Path(args.checkpoint).resolve()}",
        f"config={Path(args.config).resolve()}",
        f"lora_target={args.lora_target}",
        f"lora_rank={args.lora_rank}",
        f"lora_alpha={args.lora_alpha}",
        f"identity_disabled_max_abs={identity_diag['disabled_max_abs']:.12g}",
        f"identity_active_zero_max_abs={identity_diag['active_zero_max_abs']:.12g}",
        f"identity_zero_weight_max_abs={identity_diag['zero_weight_max_abs']:.12g}",
        f"total_cedar_params={count_total(runtime.model)}",
        f"trainable_lora_params={count_trainable(runtime.model)}",
        "adapter_modules=" + ",".join(a.module_name for a in injected),
        f"raw_accuracy={raw_metrics['accuracy']:.6f}",
        f"base_accuracy={base_metrics['accuracy']:.6f}",
        f"adapt_accuracy={adapt_metrics['accuracy']:.6f}",
        f"adapt_minus_base={adapt_metrics['accuracy'] - base_metrics['accuracy']:.6f}",
        f"adapt_minus_raw={adapt_metrics['accuracy'] - raw_metrics['accuracy']:.6f}",
    ]
    (fold_dir / "run.txt").write_text("\n".join(report) + "\n", encoding="utf-8")

    print("RESULT")
    for row in metric_rows:
        print(row)
    print("saved:", fold_dir)
    return metric_rows


def main():
    args = parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("device     :", device)
    print("checkpoint :", args.checkpoint)
    print("config     :", args.config)

    trials, cross_tab = load_subject_trials(Path(args.raw_dir), args.subject)
    print("\nKaya exported value/trial_type cross-tab (audit only):")
    print(cross_tab.to_string())
    print("\nusable binary trials:", len(trials.y))
    print("class counts:", np.bincount(trials.y, minlength=2).tolist())

    folds = make_chronological_folds(len(trials.y), n_folds=5)
    if args.fold == "all":
        selected = folds
    else:
        fold_id = int(args.fold)
        if fold_id < 0 or fold_id >= len(folds):
            raise ValueError("--fold must be 0..4 or 'all'")
        selected = [folds[fold_id]]

    all_rows = []
    for fold_id, train_pool, test_idx in selected:
        all_rows.extend(run_fold(args, trials, fold_id, train_pool, test_idx, device))

    out_root = Path(args.out_dir) / f"sub{args.subject}"
    out_root.mkdir(parents=True, exist_ok=True)
    if len(selected) > 1:
        df = pd.DataFrame(all_rows)
        df.to_csv(out_root / "all_folds_metrics.csv", index=False)
        summary = (
            df.groupby("condition")[["accuracy", "balanced_accuracy", "f1", "kappa"]]
            .agg(["mean", "std"])
        )
        summary.to_csv(out_root / "all_folds_summary.csv")
        print("\nALL-FOLD SUMMARY")
        print(summary)


if __name__ == "__main__":
    main()
