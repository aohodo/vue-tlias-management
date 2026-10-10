#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def _metrics_path(root: Path, subject: int) -> Path:
    sub = root / f"sub{subject}"
    v73 = sub / "all_matched_metrics.csv"
    if v73.exists():
        return v73
    # Backwards-compatible reading of V7/V7.2 results.
    legacy = sub / "all_external_metrics.csv"
    if legacy.exists():
        return legacy
    raise FileNotFoundError(f"Neither {v73} nor {legacy} exists")


def load_mode(root: Path, subject: int):
    path = _metrics_path(root, subject)
    df = pd.read_csv(path)
    if df.empty:
        raise RuntimeError(f"Empty metrics: {path}")
    mode = str(df["adapt_mode"].iloc[0])
    df["root"] = str(root)
    if "target_evaluator" not in df.columns:
        df["target_evaluator"] = df["evaluator"]
    return mode, df


def main():
    p = argparse.ArgumentParser(description="Summarize V7/V7.3 late-adapter experiments.")
    p.add_argument("roots", nargs="+", help="Output roots, one per experiment")
    p.add_argument("--subject", type=int, default=1)
    p.add_argument("--save", default=None)
    args = p.parse_args()

    rows = []
    delta_rows = []
    for root_text in args.roots:
        root = Path(root_text)
        mode, df = load_mode(root, args.subject)
        for evaluator, edf in df.groupby("evaluator"):
            target = str(edf["target_evaluator"].iloc[0])
            grouped = edf.groupby("condition")[["accuracy", "balanced_accuracy", "f1", "kappa"]].agg(["mean", "std"])
            for condition in grouped.index:
                row = {
                    "adapt_mode": mode,
                    "target_evaluator": target,
                    "evaluator": evaluator,
                    "condition": condition,
                }
                for metric in ["accuracy", "balanced_accuracy", "f1", "kappa"]:
                    row[f"{metric}_mean"] = grouped.loc[condition, (metric, "mean")]
                    row[f"{metric}_std"] = grouped.loc[condition, (metric, "std")]
                rows.append(row)

            wide = edf.pivot_table(
                index=["fold", "eval_seed"],
                columns="condition",
                values=["accuracy", "balanced_accuracy", "f1", "kappa"],
                aggfunc="first",
            )
            drow = {
                "adapt_mode": mode,
                "target_evaluator": target,
                "evaluator": evaluator,
            }
            for metric in ["accuracy", "balanced_accuracy", "f1", "kappa"]:
                if (metric, "cedar_task_adapt") in wide and (metric, "cedar_base") in wide:
                    d = wide[(metric, "cedar_task_adapt")] - wide[(metric, "cedar_base")]
                    drow[f"adapt_minus_base_{metric}_mean"] = d.mean()
                    drow[f"adapt_minus_base_{metric}_std"] = d.std()
                    drow[f"adapt_minus_base_{metric}_positive_frac"] = (d > 0).mean()
                if (metric, "cedar_task_adapt") in wide and (metric, "raw") in wide:
                    d = wide[(metric, "cedar_task_adapt")] - wide[(metric, "raw")]
                    drow[f"adapt_minus_raw_{metric}_mean"] = d.mean()
                    drow[f"adapt_minus_raw_{metric}_std"] = d.std()
                    drow[f"adapt_minus_raw_{metric}_positive_frac"] = (d > 0).mean()
            delta_rows.append(drow)

    summary = pd.DataFrame(rows)
    deltas = pd.DataFrame(delta_rows)
    print("\nCONDITION SUMMARY")
    print(summary.to_string(index=False))
    print("\nPAIRED DELTAS")
    print(deltas.to_string(index=False))

    if args.save:
        out = Path(args.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(out, index=False)
        delta_path = out.with_name(out.stem + "_paired_deltas.csv")
        deltas.to_csv(delta_path, index=False)
        print("\nsaved:", out)
        print("saved:", delta_path)


if __name__ == "__main__":
    main()
