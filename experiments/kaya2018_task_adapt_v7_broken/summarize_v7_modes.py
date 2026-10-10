#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def load_mode(root: Path, subject: int):
    path = root / f"sub{subject}" / "all_external_metrics.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    if df.empty:
        raise RuntimeError(f"Empty metrics: {path}")
    mode = str(df["adapt_mode"].iloc[0])
    df["root"] = str(root)
    return mode, df


def main():
    p = argparse.ArgumentParser(description="Summarize V7 late-adapter position ablation.")
    p.add_argument("roots", nargs="+", help="V7 output roots, one per adapt mode")
    p.add_argument("--subject", type=int, default=1)
    p.add_argument("--save", default=None)
    args = p.parse_args()

    rows = []
    delta_rows = []
    for root_text in args.roots:
        root = Path(root_text)
        mode, df = load_mode(root, args.subject)
        for evaluator, edf in df.groupby("evaluator"):
            grouped = edf.groupby("condition")[["accuracy", "balanced_accuracy", "f1", "kappa"]].agg(["mean", "std"])
            for condition in grouped.index:
                row = {"adapt_mode": mode, "evaluator": evaluator, "condition": condition}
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
            drow = {"adapt_mode": mode, "evaluator": evaluator}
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
        deltas.to_csv(out.with_name(out.stem + "_paired_deltas.csv"), index=False)
        print("\nsaved:", out)
        print("saved:", out.with_name(out.stem + "_paired_deltas.csv"))


if __name__ == "__main__":
    main()
