#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.kaya2018_task_adapt.task_adapt.adaptation import (
    adapter_state_dict,
    count_mature_cedar,
    count_total_with_adapter,
    count_trainable,
    inject_adapter,
)
from experiments.kaya2018_task_adapt.task_adapt.cedar_runtime import (
    load_cedar,
    pristine_reference,
    verify_adaptation_runtime,
)
from experiments.kaya2018_task_adapt.task_adapt.data import (
    load_subject_trials,
    make_chronological_folds,
    train_val_split,
    validate_split,
)
from experiments.kaya2018_task_adapt.task_adapt.trainer import (
    cedar_outputs,
    train_static_classifier,
    train_task_adapter,
)


def _csv_list(text: str):
    return [x.strip() for x in text.split(",") if x.strip()]


def _int_csv(text: str):
    return [int(x) for x in _csv_list(text)]


def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "CEDAR V7.3 decoder-matched late-stage task adaptation on Kaya2018. Mature "
            "GIU/TCA/Mamba is frozen; the task adapter is trained and evaluated with the same "
            "decoder architecture (fresh evaluator weights). Cross-classifier mismatch is disabled."
        )
    )
    p.add_argument("--subject", type=int, default=1, choices=range(1, 8))
    p.add_argument("--task", choices=["three_class", "binary_lr"], default="three_class")
    p.add_argument("--fold", default="0", help="0..4 or 'all'")
    p.add_argument(
        "--checkpoint",
        default=str(ROOT / "output/universal_pretrain_v1/multi/epoch_80_T12_trial_number0_cosine_alpha_f10_UniversalMultiV1_.pt"),
    )
    p.add_argument(
        "--config",
        default=str(ROOT / "experiments/universal_pretrain_v1/universal_multi_v1.yaml"),
    )
    p.add_argument("--raw-dir", default=str(ROOT / "experiments/kaya2018_zero_shot/raw"))
    p.add_argument("--out-dir", default=str(ROOT / "experiments/kaya2018_task_adapt/outputs_v7_3"))

    # Adapter design: V7 intentionally has no GIU/WCFP/Mamba LoRA mode.
    p.add_argument(
        "--adapt-mode",
        choices=["liu_lora_last", "liu_lora_both", "liu_residual"],
        default="liu_lora_last",
        help=(
            "liu_lora_last: ConvLoRA on final 64->C LIU conv (main); "
            "liu_lora_both: ConvLoRA on both LIU convs; "
            "liu_residual: zero-init residual head from LIU input feature to EEG output."
        ),
    )
    p.add_argument("--adapter-rank", type=int, default=8)
    p.add_argument("--adapter-alpha", type=float, default=16.0)
    p.add_argument("--residual-hidden", type=int, default=32)
    p.add_argument("--adapter-lr", type=float, default=1e-3)
    p.add_argument("--preserve-lambda", type=float, default=0.1)

    # V7.3 uses a decoder-matched protocol. The target decoder architecture trains
    # the adapter and is also the only architecture used for fresh external evaluation.
    # ``--guidance-evaluator`` remains as a backwards-compatible alias.
    p.add_argument(
        "--target-evaluator",
        "--guidance-evaluator",
        dest="target_evaluator",
        choices=["eegnet", "eegconformer"],
        default="eegnet",
        help=(
            "Target BCI decoder. The adapter is optimized through this architecture and "
            "final Raw/Base/Adapt evaluation uses a fresh model of the same architecture. "
            "V7.3 does not run mismatched cross-classifier evaluation."
        ),
    )
    p.add_argument(
        "--guidance-lr",
        type=float,
        default=None,
        help=(
            "Optional override for the task-guidance classifier LR. If omitted, V7.3 uses "
            "--eegnet-lr for EEGNet and --eegconformer-lr for EEGConformer."
        ),
    )

    # Fresh matched evaluation. Multiple paired seeds quantify classifier variance.
    p.add_argument(
        "--eval-seeds",
        default="500",
        help=(
            "Comma-separated seed offsets added to fold_seed. Use e.g. "
            "500,501,502,503,504 for a 5-seed stability audit."
        ),
    )
    p.add_argument("--eegnet-lr", type=float, default=2e-3)
    p.add_argument("--eegconformer-lr", type=float, default=1e-3)

    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--baseline-epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=20260919)
    return p.parse_args()


def save_history(rows, path: Path):
    pd.DataFrame(rows).to_csv(path, index=False)


def _evaluator_lr(args, name: str) -> float:
    if name == "eegconformer":
        return args.eegconformer_lr
    return args.eegnet_lr


def _waveform_shift(base_x, adapt_x, test_idx):
    test_base = base_x[test_idx].astype(np.float64)
    test_adapt = adapt_x[test_idx].astype(np.float64)
    diff = test_adapt - test_base
    num = np.linalg.norm(diff.reshape(len(test_idx), -1), axis=1)
    den = np.linalg.norm(test_base.reshape(len(test_idx), -1), axis=1) + 1e-12
    trial_nrmse = num / den
    return {
        "trial_nrmse": trial_nrmse,
        "nrmse_mean": float(trial_nrmse.mean()),
        "nrmse_std": float(trial_nrmse.std(ddof=1)) if len(trial_nrmse) > 1 else 0.0,
        "mae": float(np.mean(np.abs(diff))),
    }


def run_fold(args, trials, fold_id, train_pool, test_idx, device):
    fold_seed = args.seed + args.subject * 100 + fold_id
    train_idx, val_idx = train_val_split(
        train_pool, trials.y, val_fraction=args.val_fraction, seed=fold_seed
    )
    validate_split("train", train_idx, trials.y, n_classes=trials.n_classes)
    validate_split("val", val_idx, trials.y, n_classes=trials.n_classes)
    validate_split("test", test_idx, trials.y, n_classes=trials.n_classes)

    print("\n" + "=" * 80)
    print(f"SUBJECT {args.subject} / FOLD {fold_id} / V7.3 {args.adapt_mode} / target={args.target_evaluator}")
    print("=" * 80)
    print(f"train/val/test = {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")

    # Pristine mature CEDAR-Base.
    base_runtime, _ = load_cedar(args.config, args.checkpoint, device)
    base_runtime.eval()
    print("CEDAR-Base checkpoint strict load: PASS")

    sample = torch.from_numpy(trials.x_norm[: min(args.batch_size, len(trials.x_norm))]).float().to(device)
    reference_sample, repeat_diag = pristine_reference(base_runtime, sample)
    print(f"Pristine CEDAR repeatability: PASS (max_abs={repeat_diag['max_abs']:.3e})")

    # Independent identical checkpoint copy for task adaptation.
    runtime, _ = load_cedar(args.config, args.checkpoint, device)
    runtime.eval()
    print("CEDAR-Adapt checkpoint strict load: PASS")
    injected, identity_diag = verify_adaptation_runtime(
        runtime,
        sample,
        reference_sample,
        lambda rt: inject_adapter(
            rt,
            mode=args.adapt_mode,
            rank=args.adapter_rank,
            alpha=args.adapter_alpha,
            residual_hidden=args.residual_hidden,
        ),
    )
    print("V7.3 late-adaptation runtime diagnostics: PASS")
    print(f"  fresh pre-inject max_abs = {identity_diag['fresh_preinject_max_abs']:.3e}")
    print(f"  zero-adapter max_abs     = {identity_diag['zero_adapter_max_abs']:.3e}")
    print(f"  zero-adapter NRMSE       = {identity_diag['zero_adapter_nrmse']:.3e}")
    print(f"  mature-after max_abs     = {identity_diag['mature_after_inject_max_abs']:.3e}")
    print(f"  mature-state delta       = {identity_diag['mature_state_max_abs']:.3e}")
    for info in injected:
        extra = ""
        if info.rank is not None:
            extra = f", rank={info.rank}, alpha={info.alpha}"
        print(f"  adapter: {info.module_name}, trainable={info.trainable_params:,}{extra}")
    print(
        f"mature CEDAR params={count_mature_cedar(runtime):,}; "
        f"trainable adapter={count_trainable(runtime):,}; "
        f"runtime total={count_total_with_adapter(runtime):,}"
    )

    print("Generating pristine frozen CEDAR-Base Direct outputs...")
    base_x = cedar_outputs(base_runtime, trials.x_norm, batch_size=args.batch_size, device=device)
    del base_runtime
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    guidance_lr = (
        args.guidance_lr
        if args.guidance_lr is not None
        else _evaluator_lr(args, args.target_evaluator)
    )
    print(
        f"Training V7.3 task adapter ({args.adapt_mode}) for target={args.target_evaluator}, "
        f"guidance_lr={guidance_lr:g}, Base-anchor lambda={args.preserve_lambda:g}..."
    )
    guidance_model, guidance_metrics, guidance_pred, adapt_history, best_adapter = train_task_adapter(
        runtime,
        trials.x_norm,
        base_x,
        trials.y,
        train_idx,
        val_idx,
        test_idx,
        device=device,
        seed=fold_seed + 3,
        epochs=args.epochs,
        batch_size=args.batch_size,
        adapter_lr=args.adapter_lr,
        guidance_lr=guidance_lr,
        guidance_model=args.target_evaluator,
        preserve_lambda=args.preserve_lambda,
        patience=args.patience,
    )

    print("Generating frozen CEDAR-Adapt Direct outputs at best adapter checkpoint...")
    adapt_x = cedar_outputs(runtime, trials.x_norm, batch_size=args.batch_size, device=device)
    shift = _waveform_shift(base_x, adapt_x, test_idx)
    print(
        "CEDAR Adapt-vs-Base waveform shift: "
        f"trial_NRMSE={shift['nrmse_mean']:.6e}±{shift['nrmse_std']:.6e}, "
        f"MAE={shift['mae']:.6e}"
    )

    fold_dir = Path(args.out_dir) / f"sub{args.subject}" / f"fold{fold_id}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    save_history(adapt_history, fold_dir / "history_task_adapter_internal.csv")
    torch.save(best_adapter, fold_dir / "cedar_v7_3_adapter.pt")
    torch.save(guidance_model.state_dict(), fold_dir / f"task_guidance_{args.target_evaluator}.pt")

    pd.DataFrame({
        "trial_index": test_idx,
        "adapt_vs_base_nrmse": shift["trial_nrmse"],
    }).to_csv(fold_dir / "adapt_waveform_shift.csv", index=False)

    # V7.3 matched-only evaluation. The guidance model itself is never reused as
    # the reported evaluator: every Raw/Base/Adapt condition trains a fresh model
    # from scratch, but the architecture is forced to match the target decoder.
    evaluator = args.target_evaluator
    eval_offsets = _int_csv(args.eval_seeds)
    if not eval_offsets:
        raise ValueError("--eval-seeds must contain at least one integer offset")

    metric_rows = []
    pred_rows = []
    histories_dir = fold_dir / "matched_histories"
    histories_dir.mkdir(exist_ok=True)

    conditions = {
        "raw": trials.x_norm,
        "cedar_base": base_x,
        "cedar_task_adapt": adapt_x,
    }

    lr = _evaluator_lr(args, evaluator)
    for offset in eval_offsets:
        eval_seed = fold_seed + offset
        print(
            f"Matched evaluator={evaluator}, seed={eval_seed} "
            "(fresh paired Raw/Base/Adapt)"
        )
        for condition, x_condition in conditions.items():
            model, m, pred, hist = train_static_classifier(
                x_condition,
                trials.y,
                train_idx,
                val_idx,
                test_idx,
                device=device,
                seed=eval_seed,
                epochs=args.baseline_epochs,
                batch_size=args.batch_size,
                lr=lr,
                model_name=evaluator,
                patience=args.patience,
            )
            metric_rows.append({
                "subject": args.subject,
                "fold": fold_id,
                "adapt_mode": args.adapt_mode,
                "target_evaluator": args.target_evaluator,
                "evaluator": evaluator,
                "protocol": "matched",
                "eval_seed": eval_seed,
                "condition": condition,
                **m,
            })
            for trial_i, yy, pp in zip(test_idx, trials.y[test_idx], pred):
                pred_rows.append({
                    "subject": args.subject,
                    "fold": fold_id,
                    "adapt_mode": args.adapt_mode,
                    "target_evaluator": args.target_evaluator,
                    "evaluator": evaluator,
                    "protocol": "matched",
                    "eval_seed": eval_seed,
                    "condition": condition,
                    "trial_index": int(trial_i),
                    "y": int(yy),
                    "pred": int(pp),
                })
            save_history(
                hist,
                histories_dir / f"{evaluator}_seed{eval_seed}_{condition}.csv",
            )
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(fold_dir / "matched_metrics.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(fold_dir / "matched_predictions.csv", index=False)

    summary = (
        metrics_df.groupby(["evaluator", "condition"])[
            ["accuracy", "balanced_accuracy", "f1", "kappa"]
        ]
        .agg(["mean", "std"])
    )
    summary.to_csv(fold_dir / "matched_summary.csv")
    print("\nMATCHED EVALUATION SUMMARY")
    print(summary)

    report = [
        f"subject={args.subject}",
        f"fold={fold_id}",
        f"task={trials.task}",
        f"n_classes={trials.n_classes}",
        f"checkpoint={Path(args.checkpoint).resolve()}",
        f"config={Path(args.config).resolve()}",
        f"adapt_mode={args.adapt_mode}",
        f"adapter_rank={args.adapter_rank}",
        f"adapter_alpha={args.adapter_alpha}",
        f"residual_hidden={args.residual_hidden}",
        f"adapter_lr={args.adapter_lr}",
        f"preserve_lambda={args.preserve_lambda}",
        f"target_evaluator={args.target_evaluator}",
        "evaluation_protocol=matched_only",
        f"guidance_lr={guidance_lr}",
        f"eval_seed_offsets={','.join(str(x) for x in eval_offsets)}",
        f"identity_fresh_preinject_max_abs={identity_diag['fresh_preinject_max_abs']:.12g}",
        f"identity_mature_after_inject_max_abs={identity_diag['mature_after_inject_max_abs']:.12g}",
        f"identity_mature_state_max_abs={identity_diag['mature_state_max_abs']:.12g}",
        f"identity_zero_adapter_max_abs={identity_diag['zero_adapter_max_abs']:.12g}",
        f"identity_zero_adapter_nrmse={identity_diag['zero_adapter_nrmse']:.12g}",
        f"mature_cedar_params={count_mature_cedar(runtime)}",
        f"trainable_adapter_params={count_trainable(runtime)}",
        "adapter_modules=" + ",".join(info.module_name for info in injected),
        f"internal_guidance_accuracy={guidance_metrics['accuracy']:.6f}",
        f"adapt_waveform_shift_trial_nrmse_mean={shift['nrmse_mean']:.12g}",
        f"adapt_waveform_shift_trial_nrmse_std={shift['nrmse_std']:.12g}",
        f"adapt_waveform_shift_mae={shift['mae']:.12g}",
    ]
    (fold_dir / "run.txt").write_text("\n".join(report) + "\n", encoding="utf-8")

    # Return seed-level rows so the all-fold summary preserves evaluator variance.
    return metric_rows


def main():
    args = parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("device      :", device)
    print("checkpoint  :", args.checkpoint)
    print("config      :", args.config)
    print("adapt mode  :", args.adapt_mode)
    print("target eval :", args.target_evaluator)
    print("protocol    : matched-only (fresh same-architecture evaluator)")

    trials, cross_tab = load_subject_trials(Path(args.raw_dir), args.subject, task=args.task)
    print("\nKaya exported value/trial_type cross-tab (audit only):")
    print(cross_tab.to_string())
    print(f"\ntask             : {trials.task}")
    print(f"usable trials    : {len(trials.y)}")
    print(f"label names      : {trials.label_names}")
    print("class counts     :", np.bincount(trials.y, minlength=trials.n_classes).tolist())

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
    df = pd.DataFrame(all_rows)
    df.to_csv(out_root / "all_matched_metrics.csv", index=False)
    if len(selected) > 1:
        summary = (
            df.groupby(["evaluator", "condition"])[
                ["accuracy", "balanced_accuracy", "f1", "kappa"]
            ]
            .agg(["mean", "std"])
        )
        summary.to_csv(out_root / "all_matched_summary.csv")
        print("\nALL-FOLD / ALL-SEED MATCHED SUMMARY")
        print(summary)


if __name__ == "__main__":
    main()
