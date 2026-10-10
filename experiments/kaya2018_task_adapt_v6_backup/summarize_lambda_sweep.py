#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(
        description="Summarize subject-level Kaya task-adaptation lambda sweep runs."
    )
    p.add_argument(
        "runs",
        nargs="+",
        help="Output roots, e.g. outputs_3class_lam0 outputs_3class_lam001 ...",
    )
    p.add_argument("--subject", type=int, default=1)
    p.add_argument("--save", default=None)
    return p.parse_args()


def read_lambda(sub_root: Path) -> float:
    for run_txt in sorted(sub_root.glob("fold*/run.txt")):
        txt = run_txt.read_text(encoding="utf-8")
        m = re.search(r"^preserve_lambda=([^\n]+)$", txt, flags=re.M)
        if m:
            return float(m.group(1))
    raise RuntimeError(f"Could not find preserve_lambda in {sub_root}")


def main():
    args = parse_args()
    rows = []
    for run in args.runs:
        root = Path(run)
        sub_root = root / f"sub{args.subject}"
        metrics_path = sub_root / "all_folds_metrics.csv"
        if not metrics_path.exists():
            raise FileNotFoundError(metrics_path)

        lam = read_lambda(sub_root)
        df = pd.read_csv(metrics_path)
        piv = df.groupby("condition")[["accuracy", "balanced_accuracy", "f1", "kappa"]].mean()
        needed = {"raw", "cedar_base", "cedar_task_adapt"}
        if not needed.issubset(set(piv.index)):
            raise RuntimeError(f"Missing conditions in {metrics_path}: {piv.index.tolist()}")

        shifts = []
        for shift_path in sorted(sub_root.glob("fold*/adapt_waveform_shift.csv")):
            s = pd.read_csv(shift_path)
            shifts.extend(s["adapt_vs_base_nrmse"].astype(float).tolist())
        shift_mean = float(np.mean(shifts)) if shifts else float("nan")
        shift_p95 = float(np.quantile(shifts, 0.95)) if shifts else float("nan")

        raw = piv.loc["raw"]
        base = piv.loc["cedar_base"]
        adapt = piv.loc["cedar_task_adapt"]
        rows.append({
            "lambda": lam,
            "raw_acc": raw["accuracy"],
            "base_acc": base["accuracy"],
            "adapt_acc": adapt["accuracy"],
            "adapt_minus_base_acc": adapt["accuracy"] - base["accuracy"],
            "adapt_minus_raw_acc": adapt["accuracy"] - raw["accuracy"],
            "raw_bal_acc": raw["balanced_accuracy"],
            "base_bal_acc": base["balanced_accuracy"],
            "adapt_bal_acc": adapt["balanced_accuracy"],
            "adapt_minus_base_bal_acc": adapt["balanced_accuracy"] - base["balanced_accuracy"],
            "adapt_minus_raw_bal_acc": adapt["balanced_accuracy"] - raw["balanced_accuracy"],
            "adapt_macro_f1": adapt["f1"],
            "adapt_kappa": adapt["kappa"],
            "adapt_vs_base_nrmse_mean": shift_mean,
            "adapt_vs_base_nrmse_p95": shift_p95,
        })

    out = pd.DataFrame(rows).sort_values("lambda").reset_index(drop=True)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.save, index=False)
        print(f"saved: {args.save}")


if __name__ == "__main__":
    main()
