from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.stats import binomtest

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
)
from mne.decoding import CSP


ROOT = Path(__file__).resolve().parents[3]

OUT_DIR = (
    ROOT
    / "experiments"
    / "kaya2018_zero_shot"
    / "outputs"
    / "zero_shot_epoch80"
)

NPZ_PATH = OUT_DIR / "sub1_run0_epoch80_0_full.npz"
AUDIT_CSV = OUT_DIR / "sub1_run0_epoch80_0_full_mi_audit.csv"

OUTPUT_SUMMARY = OUT_DIR / "sub1_run0_epoch80_0_full_csp_lda_summary.csv"
OUTPUT_FOLDS = OUT_DIR / "sub1_run0_epoch80_0_full_csp_lda_folds.csv"
OUTPUT_OOF = OUT_DIR / "sub1_run0_epoch80_0_full_csp_lda_oof.csv"
OUTPUT_TXT = OUT_DIR / "sub1_run0_epoch80_0_full_csp_lda.txt"

FS = 256
TASK_START_SEC = 0.0
TASK_END_SEC = 1.0

BAND_LOW = 8.0
BAND_HIGH = 30.0
FILTER_ORDER = 4

N_CSP = 6
N_FOLDS = 10

SIGNAL_KEYS = {
    "raw": "processed_input_v",
    "direct": "direct_ola_centered_v",
    "sample": "sample_ola_centered_v",
}


def bandpass_continuous(x, fs=FS):
    sos = butter(
        FILTER_ORDER,
        [BAND_LOW, BAND_HIGH],
        btype="bandpass",
        fs=fs,
        output="sos",
    )
    return sosfiltfilt(
        sos,
        x,
        axis=-1,
    ).astype(np.float64, copy=False)


def load_events():
    df = pd.read_csv(AUDIT_CSV)

    required = {
        "signal",
        "event_index",
        "onset",
        "condition",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise RuntimeError(
            f"Missing event columns in audit CSV: {missing}"
        )

    events = (
        df[
            (df["signal"] == "raw")
            & (df["condition"].isin(["left_hand", "right_hand"]))
        ][
            [
                "event_index",
                "onset",
                "condition",
            ]
        ]
        .drop_duplicates(subset=["event_index"])
        .sort_values("onset")
        .reset_index(drop=True)
    )

    if len(events) == 0:
        raise RuntimeError("No left/right hand events found.")

    events["label"] = (
        events["condition"]
        .map(
            {
                "left_hand": 0,
                "right_hand": 1,
            }
        )
        .astype(int)
    )

    return events


def extract_epochs(continuous, events):
    start_offset = int(round(TASK_START_SEC * FS))
    end_offset = int(round(TASK_END_SEC * FS))
    n_times = end_offset - start_offset

    if n_times <= 0:
        raise ValueError("Invalid task window.")

    epochs = []
    keep_rows = []

    for row_idx, row in events.iterrows():
        onset_sample = int(round(float(row["onset"]) * FS))
        start = onset_sample + start_offset
        end = onset_sample + end_offset

        if start < 0 or end > continuous.shape[-1]:
            continue

        epoch = continuous[:, start:end]

        if epoch.shape != (continuous.shape[0], n_times):
            continue

        if not np.all(np.isfinite(epoch)):
            continue

        epochs.append(epoch)
        keep_rows.append(row_idx)

    if not epochs:
        raise RuntimeError("No valid epochs extracted.")

    X = np.stack(epochs, axis=0)
    kept = events.loc[keep_rows].reset_index(drop=True)
    y = kept["label"].to_numpy(dtype=np.int64)

    return X, y, kept


def make_chronological_folds(n_trials, n_folds=N_FOLDS):
    """
    Contiguous blocked CV.

    Each trial is test data exactly once.
    This is intentionally not random StratifiedKFold, so nearby trials
    are not scattered between train and test solely by randomization.
    """
    indices = np.arange(n_trials)
    chunks = np.array_split(indices, n_folds)

    folds = []

    for fold_id, test_idx in enumerate(chunks):
        train_mask = np.ones(n_trials, dtype=bool)
        train_mask[test_idx] = False
        train_idx = indices[train_mask]

        folds.append(
            (
                fold_id,
                train_idx,
                test_idx,
            )
        )

    return folds


def validate_fold_classes(y, folds):
    for fold_id, train_idx, test_idx in folds:
        train_classes = np.unique(y[train_idx])
        test_classes = np.unique(y[test_idx])

        if len(train_classes) != 2:
            raise RuntimeError(
                f"Fold {fold_id}: training set does not contain both classes."
            )

        if len(test_classes) != 2:
            raise RuntimeError(
                f"Fold {fold_id}: test set does not contain both classes. "
                "Reduce N_FOLDS or inspect event ordering."
            )


def fit_predict_csp_lda(X, y, folds, signal_name):
    oof_pred = np.full(
        len(y),
        fill_value=-1,
        dtype=np.int64,
    )

    fold_rows = []

    for fold_id, train_idx, test_idx in folds:
        X_train = X[train_idx]
        X_test = X[test_idx]
        y_train = y[train_idx]
        y_test = y[test_idx]

        csp = CSP(
            n_components=N_CSP,
            reg=None,
            log=True,
            norm_trace=False,
            cov_est="epoch",
            transform_into="average_power",
        )

        X_train_csp = csp.fit_transform(
            X_train,
            y_train,
        )
        X_test_csp = csp.transform(
            X_test,
        )

        lda = LinearDiscriminantAnalysis(
            solver="lsqr",
            shrinkage="auto",
        )
        lda.fit(
            X_train_csp,
            y_train,
        )

        pred = lda.predict(
            X_test_csp,
        ).astype(np.int64)

        oof_pred[test_idx] = pred

        fold_rows.append(
            {
                "signal": signal_name,
                "fold": fold_id,
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "accuracy": accuracy_score(
                    y_test,
                    pred,
                ),
                "balanced_accuracy": balanced_accuracy_score(
                    y_test,
                    pred,
                ),
                "kappa": cohen_kappa_score(
                    y_test,
                    pred,
                ),
            }
        )

    if np.any(oof_pred < 0):
        raise RuntimeError(
            f"{signal_name}: some OOF predictions were not filled."
        )

    return oof_pred, fold_rows


def summarize_oof(y, pred):
    return {
        "accuracy": float(
            accuracy_score(
                y,
                pred,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                y,
                pred,
            )
        ),
        "kappa": float(
            cohen_kappa_score(
                y,
                pred,
            )
        ),
    }


def mcnemar_exact(y_true, pred_a, pred_b):
    """
    Exact paired McNemar test based on trial-level correctness.

    b = A correct, B wrong
    c = A wrong, B correct

    If c > b, B improves on more trials than it harms.
    """
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true

    b = int(
        np.sum(
            correct_a
            & (~correct_b)
        )
    )
    c = int(
        np.sum(
            (~correct_a)
            & correct_b
        )
    )

    discordant = b + c

    if discordant == 0:
        p = 1.0
    else:
        p = float(
            binomtest(
                min(b, c),
                n=discordant,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )

    return {
        "a_correct_b_wrong": b,
        "a_wrong_b_correct": c,
        "discordant": discordant,
        "p_value": p,
    }


def main():
    events = load_events()

    print("=" * 92)
    print("KAYA2018 SUB-1 LEFT vs RIGHT MI: 8-30 Hz CSP + LDA")
    print("=" * 92)
    print(
        f"events     : {len(events)} "
        f"(left={(events['label'] == 0).sum()}, "
        f"right={(events['label'] == 1).sum()})"
    )
    print(
        f"task window: [{TASK_START_SEC:.1f}, {TASK_END_SEC:.1f}) s "
        f"relative to event onset"
    )
    print(
        f"band       : {BAND_LOW:.1f}-{BAND_HIGH:.1f} Hz"
    )
    print(
        f"CSP        : {N_CSP} components"
    )
    print(
        f"CV         : {N_FOLDS}-fold chronological blocked CV"
    )

    npz = np.load(
        NPZ_PATH,
        allow_pickle=False,
    )

    missing_keys = [
        key
        for key in SIGNAL_KEYS.values()
        if key not in npz.files
    ]
    if missing_keys:
        raise RuntimeError(
            f"Missing NPZ keys: {missing_keys}"
        )

    X_by_signal = {}
    common_events = None
    common_y = None

    for signal_name, key in SIGNAL_KEYS.items():
        continuous = np.asarray(
            npz[key],
            dtype=np.float64,
        )

        if continuous.ndim != 2 or continuous.shape[0] != 19:
            raise RuntimeError(
                f"{signal_name}: expected [19,T], got {continuous.shape}"
            )

        print()
        print(
            f"{signal_name:7s}: filtering continuous signal..."
        )

        filtered = bandpass_continuous(
            continuous,
        )

        X, y, kept_events = extract_epochs(
            filtered,
            events,
        )

        if common_events is None:
            common_events = kept_events
            common_y = y
        else:
            if not np.array_equal(
                kept_events["event_index"].to_numpy(),
                common_events["event_index"].to_numpy(),
            ):
                raise RuntimeError(
                    f"{signal_name}: epoch/event alignment differs from RAW."
                )

            if not np.array_equal(
                y,
                common_y,
            ):
                raise RuntimeError(
                    f"{signal_name}: labels differ from RAW."
                )

        X_by_signal[signal_name] = X

        print(
            f"{signal_name:7s}: epochs={X.shape}"
        )

    y = common_y
    events = common_events

    folds = make_chronological_folds(
        len(y),
        N_FOLDS,
    )
    validate_fold_classes(
        y,
        folds,
    )

    predictions = {}
    all_fold_rows = []
    summary_rows = []

    print()
    print("=" * 92)
    print("OOF RESULTS")
    print("=" * 92)

    for signal_name in (
        "raw",
        "direct",
        "sample",
    ):
        pred, fold_rows = fit_predict_csp_lda(
            X_by_signal[signal_name],
            y,
            folds,
            signal_name,
        )

        predictions[signal_name] = pred
        all_fold_rows.extend(fold_rows)

        metrics = summarize_oof(
            y,
            pred,
        )

        fold_df = pd.DataFrame(fold_rows)

        summary_rows.append(
            {
                "signal": signal_name,
                "n_trials": len(y),
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "kappa": metrics["kappa"],
                "fold_balanced_accuracy_mean": float(
                    fold_df["balanced_accuracy"].mean()
                ),
                "fold_balanced_accuracy_std": float(
                    fold_df["balanced_accuracy"].std(ddof=1)
                ),
            }
        )

        print(
            f"{signal_name.upper():7s} | "
            f"Acc={metrics['accuracy']:.4f} | "
            f"BAcc={metrics['balanced_accuracy']:.4f} | "
            f"Kappa={metrics['kappa']:.4f} | "
            f"fold BAcc={fold_df['balanced_accuracy'].mean():.4f}"
            f"±{fold_df['balanced_accuracy'].std(ddof=1):.4f}"
        )

    print()
    print("=" * 92)
    print("PAIRED OOF COMPARISON")
    print("=" * 92)

    comparisons = []

    for den_signal in (
        "direct",
        "sample",
    ):
        stats = mcnemar_exact(
            y,
            predictions["raw"],
            predictions[den_signal],
        )

        raw_bacc = balanced_accuracy_score(
            y,
            predictions["raw"],
        )
        den_bacc = balanced_accuracy_score(
            y,
            predictions[den_signal],
        )

        comparison = {
            "comparison": f"{den_signal}_vs_raw",
            "balanced_accuracy_delta": float(
                den_bacc - raw_bacc
            ),
            **stats,
        }
        comparisons.append(comparison)

        print(
            f"{den_signal.upper():7s} vs RAW | "
            f"ΔBAcc={comparison['balanced_accuracy_delta']:+.4f} | "
            f"RAW-only correct={stats['a_correct_b_wrong']:3d} | "
            f"{den_signal.upper()}-only correct={stats['a_wrong_b_correct']:3d} | "
            f"McNemar p={stats['p_value']:.6f}"
        )

    summary_df = pd.DataFrame(summary_rows)
    fold_df = pd.DataFrame(all_fold_rows)
    comparison_df = pd.DataFrame(comparisons)

    summary_df.to_csv(
        OUTPUT_SUMMARY,
        index=False,
    )
    fold_df.to_csv(
        OUTPUT_FOLDS,
        index=False,
    )

    oof_df = events[
        [
            "event_index",
            "onset",
            "condition",
        ]
    ].copy()

    oof_df["label"] = y

    for signal_name in (
        "raw",
        "direct",
        "sample",
    ):
        oof_df[f"{signal_name}_pred"] = predictions[
            signal_name
        ]
        oof_df[f"{signal_name}_correct"] = (
            predictions[signal_name] == y
        ).astype(int)

    oof_df.to_csv(
        OUTPUT_OOF,
        index=False,
    )

    text = [
        "KAYA2018 SUB-1 LEFT vs RIGHT MI CLASSIFICATION",
        "",
        f"Band: {BAND_LOW}-{BAND_HIGH} Hz",
        f"Task window: [{TASK_START_SEC}, {TASK_END_SEC}) s",
        f"CSP components: {N_CSP}",
        f"CV: {N_FOLDS}-fold chronological blocked CV",
        "",
        "Summary:",
        summary_df.to_string(index=False),
        "",
        "Paired OOF comparison:",
        comparison_df.to_string(index=False),
        "",
        "Important:",
        "- The same event set and chronological folds are used for RAW, DIRECT, and SAMPLE.",
        "- CSP and LDA are fitted independently inside each training fold for each signal.",
        "- Classification improvement is evidence of increased task separability, not by itself proof that every neural feature is physiologically preserved.",
        "- This is a single-subject result and must not be interpreted as population-level performance.",
    ]

    OUTPUT_TXT.write_text(
        "\n".join(text),
        encoding="utf-8",
    )

    print()
    print("=" * 92)
    print("SAVED")
    print("=" * 92)
    print(OUTPUT_SUMMARY)
    print(OUTPUT_FOLDS)
    print(OUTPUT_OOF)
    print(OUTPUT_TXT)


if __name__ == "__main__":
    main()
