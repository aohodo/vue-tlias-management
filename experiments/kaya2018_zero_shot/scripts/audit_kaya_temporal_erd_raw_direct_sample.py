import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.stats import spearmanr, pearsonr
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = ROOT / "experiments" / "kaya2018_zero_shot"
RAW_DIR = EXP_DIR / "raw"
OUTPUT_DIR = EXP_DIR / "outputs" / "zero_shot_epoch80"
OUT_DIR = OUTPUT_DIR / "temporal_erd_raw_direct_sample"

FS = 256

CHANNELS = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz",
]

CHANNEL_IDX = {
    "C3": CHANNELS.index("C3"),
    "C4": CHANNELS.index("C4"),
}

# Frozen Kaya original event mapping.
# NEMAR trial_type is retained only for traceability, not used for labels.
KAYA_VALUE_MAP = {
    1: "left_hand",
    2: "right_hand",
    3: "passive",
}

BANDS = {
    "mu": (8.0, 12.0),
    "beta": (13.0, 30.0),
}

EPOCH_START_SEC = -2.0
EPOCH_END_SEC = 4.0

BASELINE_START_SEC = -1.0
BASELINE_END_SEC = 0.0

SMOOTH_SEC = 0.25

SIGNALS = {
    "raw": "processed_input_v",
    "direct": "direct_ola_centered_v",
    "sample": "sample_ola_centered_v",
}


def moving_average(x, win):
    if win <= 1:
        return x

    kernel = np.ones(win, dtype=np.float64) / win
    return np.convolve(x, kernel, mode="same")


def analytic_band_power(x, low, high):
    """
    Same estimator as the RAW temporal audit:
      bandpass -> Hilbert envelope power -> 250 ms smoothing
    """
    sos = butter(
        4,
        [low, high],
        btype="bandpass",
        fs=FS,
        output="sos",
    )

    filtered = sosfiltfilt(sos, x)
    power = np.abs(hilbert(filtered)) ** 2

    smooth_n = max(
        1,
        int(round(SMOOTH_SEC * FS)),
    )

    return moving_average(
        power,
        smooth_n,
    )


def epoch_trialwise_db(power, events):
    """
    Each trial uses its own -1..0 s baseline:

        ERD/ERS(t) = 10 log10(P(t) / mean(Pbaseline))

    Negative = ERD
    Positive = ERS
    """
    start_n = int(
        round(EPOCH_START_SEC * FS)
    )
    end_n = int(
        round(EPOCH_END_SEC * FS)
    )

    epoch_len = end_n - start_n

    baseline_start_n = int(
        round(
            (
                BASELINE_START_SEC
                - EPOCH_START_SEC
            )
            * FS
        )
    )

    baseline_end_n = int(
        round(
            (
                BASELINE_END_SEC
                - EPOCH_START_SEC
            )
            * FS
        )
    )

    grouped = {
        "left_hand": [],
        "right_hand": [],
        "passive": [],
    }

    eps = 1e-30

    for _, event in events.iterrows():
        try:
            value = int(event["value"])
        except Exception:
            continue

        condition = KAYA_VALUE_MAP.get(
            value
        )

        if condition is None:
            continue

        onset = int(
            round(
                float(event["onset"])
                * FS
            )
        )

        i0 = onset + start_n
        i1 = onset + end_n

        if i0 < 0 or i1 > len(power):
            continue

        epoch_power = power[i0:i1]

        if len(epoch_power) != epoch_len:
            continue

        baseline = epoch_power[
            baseline_start_n:baseline_end_n
        ]

        baseline_mean = float(
            np.mean(baseline)
        )

        if (
            not np.isfinite(baseline_mean)
            or baseline_mean <= eps
        ):
            continue

        db_curve = 10.0 * np.log10(
            np.maximum(
                epoch_power,
                eps,
            )
            / baseline_mean
        )

        grouped[
            condition
        ].append(
            db_curve.astype(
                np.float32
            )
        )

    out = {}

    for condition, trials in grouped.items():
        if trials:
            out[condition] = np.stack(
                trials,
                axis=0,
            )
        else:
            out[condition] = np.empty(
                (0, epoch_len),
                dtype=np.float32,
            )

    return out


def interval_mean(
    time_s,
    curve,
    start,
    end,
):
    mask = (
        (time_s >= start)
        & (time_s < end)
    )

    if not np.any(mask):
        return np.nan

    return float(
        np.mean(curve[mask])
    )


def corr_safe(x, y):
    x = np.asarray(
        x,
        dtype=np.float64,
    )
    y = np.asarray(
        y,
        dtype=np.float64,
    )

    mask = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    x = x[mask]
    y = y[mask]

    if len(x) < 3:
        return (
            np.nan,
            np.nan,
        )

    if (
        np.std(x) < 1e-12
        or np.std(y) < 1e-12
    ):
        return (
            np.nan,
            np.nan,
        )

    s = spearmanr(
        x,
        y,
    ).statistic

    p = pearsonr(
        x,
        y,
    ).statistic

    return (
        float(s),
        float(p),
    )


def curve_summary(
    subject,
    signal_name,
    condition,
    band,
    channel,
    time_s,
    median_curve,
    n_trials,
):
    task_mask = (
        (time_s >= 0.0)
        & (time_s <= 3.0)
    )

    task_curve = median_curve[
        task_mask
    ]
    task_time = time_s[
        task_mask
    ]

    min_idx = int(
        np.argmin(
            task_curve
        )
    )

    return {
        "subject": int(subject),
        "signal": signal_name,
        "condition": condition,
        "band": band,
        "channel": channel,
        "n_trials": int(n_trials),
        "mean_db_0_1s": interval_mean(
            time_s,
            median_curve,
            0.0,
            1.0,
        ),
        "mean_db_1_2s": interval_mean(
            time_s,
            median_curve,
            1.0,
            2.0,
        ),
        "mean_db_2_3s": interval_mean(
            time_s,
            median_curve,
            2.0,
            3.0,
        ),
        "min_db_0_3s": float(
            task_curve[min_idx]
        ),
        "min_time_0_3s": float(
            task_time[min_idx]
        ),
    }


def process_subject(subject):
    npz_path = (
        OUTPUT_DIR
        / f"sub{subject}_run0_epoch80_0_full.npz"
    )

    events_path = (
        RAW_DIR
        / f"sub-{subject}_ses-0_task-imagery_run-0_events.tsv"
    )

    if not npz_path.exists():
        raise FileNotFoundError(
            npz_path
        )

    if not events_path.exists():
        raise FileNotFoundError(
            events_path
        )

    npz = np.load(
        npz_path,
        allow_pickle=True,
    )

    events = pd.read_csv(
        events_path,
        sep="\t",
    )

    signals = {}

    for name, key in SIGNALS.items():
        if key not in npz.files:
            raise KeyError(
                f"{key} not found in {npz_path.name}; "
                f"available={npz.files}"
            )

        arr = np.asarray(
            npz[key],
            dtype=np.float64,
        )

        if (
            arr.ndim != 2
            or arr.shape[0] != 19
        ):
            raise RuntimeError(
                f"{name}: expected [19,T], got {arr.shape}"
            )

        if not np.all(
            np.isfinite(arr)
        ):
            raise RuntimeError(
                f"{name}: contains NaN/Inf"
            )

        signals[name] = arr

    lengths = {
        arr.shape[1]
        for arr in signals.values()
    }

    if len(lengths) != 1:
        raise RuntimeError(
            f"continuous lengths mismatch: "
            f"{ {k: v.shape for k, v in signals.items()} }"
        )

    epoch_len = int(
        round(
            (
                EPOCH_END_SEC
                - EPOCH_START_SEC
            )
            * FS
        )
    )

    time_s = (
        np.arange(
            epoch_len
        )
        / FS
        + EPOCH_START_SEC
    )

    print()
    print("=" * 100)
    print(
        f"SUBJECT {subject}: "
        "RAW vs DIRECT vs SAMPLE TEMPORAL ERD/ERS"
    )
    print("=" * 100)

    curves = {}
    curve_rows = []
    summary_rows = []

    for band, (low, high) in BANDS.items():
        for channel in (
            "C3",
            "C4",
        ):
            for signal_name, signal in signals.items():
                power = analytic_band_power(
                    signal[
                        CHANNEL_IDX[
                            channel
                        ]
                    ],
                    low,
                    high,
                )

                grouped = epoch_trialwise_db(
                    power,
                    events,
                )

                for condition in (
                    "left_hand",
                    "right_hand",
                    "passive",
                ):
                    trials = grouped[
                        condition
                    ]

                    if len(trials) == 0:
                        continue

                    median_curve = np.median(
                        trials,
                        axis=0,
                    )

                    key = (
                        signal_name,
                        condition,
                        band,
                        channel,
                    )

                    curves[
                        key
                    ] = median_curve

                    summary_rows.append(
                        curve_summary(
                            subject,
                            signal_name,
                            condition,
                            band,
                            channel,
                            time_s,
                            median_curve,
                            len(trials),
                        )
                    )

                    for t, value in zip(
                        time_s,
                        median_curve,
                    ):
                        curve_rows.append(
                            {
                                "subject": int(subject),
                                "signal": signal_name,
                                "condition": condition,
                                "band": band,
                                "channel": channel,
                                "time_s": float(t),
                                "median_erd_db": float(value),
                                "n_trials": int(
                                    len(trials)
                                ),
                            }
                        )

    summary_df = pd.DataFrame(
        summary_rows
    )

    # ------------------------------------------------------------
    # Apples-to-apples temporal preservation statistics.
    # Only compare 0..3 s task-period curve shape.
    # ------------------------------------------------------------
    task_mask = (
        (time_s >= 0.0)
        & (time_s <= 3.0)
    )

    preservation_rows = []

    for condition in (
        "left_hand",
        "right_hand",
        "passive",
    ):
        for band in (
            "mu",
            "beta",
        ):
            for channel in (
                "C3",
                "C4",
            ):
                raw_key = (
                    "raw",
                    condition,
                    band,
                    channel,
                )

                if raw_key not in curves:
                    continue

                raw_curve = curves[
                    raw_key
                ][task_mask]

                for den_name in (
                    "direct",
                    "sample",
                ):
                    den_key = (
                        den_name,
                        condition,
                        band,
                        channel,
                    )

                    if den_key not in curves:
                        continue

                    den_curve = curves[
                        den_key
                    ][task_mask]

                    spearman_rho, pearson_r = (
                        corr_safe(
                            raw_curve,
                            den_curve,
                        )
                    )

                    delta = (
                        den_curve
                        - raw_curve
                    )

                    preservation_rows.append(
                        {
                            "subject": int(subject),
                            "comparison": (
                                f"raw_vs_{den_name}"
                            ),
                            "condition": condition,
                            "band": band,
                            "channel": channel,
                            "spearman_rho_0_3s": spearman_rho,
                            "pearson_r_0_3s": pearson_r,
                            "mean_abs_diff_db_0_3s": float(
                                np.mean(
                                    np.abs(
                                        delta
                                    )
                                )
                            ),
                            "mean_bias_db_0_3s": float(
                                np.mean(
                                    delta
                                )
                            ),
                            "raw_mean_db_0_3s": float(
                                np.mean(
                                    raw_curve
                                )
                            ),
                            "den_mean_db_0_3s": float(
                                np.mean(
                                    den_curve
                                )
                            ),
                        }
                    )

    preservation_df = pd.DataFrame(
        preservation_rows
    )

    print()
    print(
        "0-3 s temporal curve preservation:"
    )
    print(
        preservation_df.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------
    # Diagnostic plots:
    # one plot per band × channel, 9 curves max.
    # ------------------------------------------------------------
    subject_dir = (
        OUT_DIR
        / f"sub{subject}"
    )

    subject_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for band in (
        "mu",
        "beta",
    ):
        for channel in (
            "C3",
            "C4",
        ):
            fig = plt.figure(
                figsize=(10, 6),
                dpi=160,
            )

            for condition in (
                "left_hand",
                "right_hand",
                "passive",
            ):
                for signal_name in (
                    "raw",
                    "direct",
                    "sample",
                ):
                    key = (
                        signal_name,
                        condition,
                        band,
                        channel,
                    )

                    if key not in curves:
                        continue

                    plt.plot(
                        time_s,
                        curves[key],
                        linewidth=1.4,
                        label=(
                            f"{signal_name} "
                            f"{condition}"
                        ),
                    )

            plt.axvline(
                0.0,
                linewidth=1.0,
                linestyle="--",
            )

            plt.axhline(
                0.0,
                linewidth=0.8,
                linestyle=":",
            )

            plt.xlabel(
                "Time relative to event onset (s)"
            )

            plt.ylabel(
                "ERD/ERS (dB vs -1..0 s baseline)"
            )

            plt.title(
                f"Kaya2018 sub-{subject} "
                f"{band.upper()} {channel}: "
                "RAW vs DIRECT vs SAMPLE"
            )

            plt.xlim(
                EPOCH_START_SEC,
                EPOCH_END_SEC,
            )

            plt.legend(
                fontsize=7,
                ncol=3,
            )

            plt.tight_layout()

            plot_path = (
                subject_dir
                / (
                    f"sub{subject}_"
                    f"{band}_{channel}_"
                    "raw_direct_sample.png"
                )
            )

            fig.savefig(
                plot_path,
                bbox_inches="tight",
            )

            plt.close(fig)

            print(
                "saved plot:",
                plot_path,
            )

    summary_csv = (
        subject_dir
        / (
            f"sub{subject}_"
            "temporal_erd_summary.csv"
        )
    )

    preservation_csv = (
        subject_dir
        / (
            f"sub{subject}_"
            "temporal_erd_preservation.csv"
        )
    )

    curve_csv = (
        subject_dir
        / (
            f"sub{subject}_"
            "temporal_erd_curves.csv"
        )
    )

    summary_df.to_csv(
        summary_csv,
        index=False,
    )

    preservation_df.to_csv(
        preservation_csv,
        index=False,
    )

    pd.DataFrame(
        curve_rows
    ).to_csv(
        curve_csv,
        index=False,
    )

    print()
    print("saved:")
    print(summary_csv)
    print(preservation_csv)
    print(curve_csv)

    return preservation_df


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--subjects",
        nargs="+",
        type=int,
        default=[1],
        help=(
            "Subjects to inspect. "
            "Default: 1"
        ),
    )

    args = parser.parse_args()

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_preservation = []

    for subject in args.subjects:
        df = process_subject(
            subject
        )

        all_preservation.append(
            df
        )

    if all_preservation:
        all_df = pd.concat(
            all_preservation,
            ignore_index=True,
        )

        all_csv = (
            OUT_DIR
            / (
                "kaya_temporal_erd_"
                "preservation_all_requested_subjects.csv"
            )
        )

        all_df.to_csv(
            all_csv,
            index=False,
        )

        print()
        print("=" * 100)
        print("DONE")
        print("=" * 100)
        print(all_csv)


if __name__ == "__main__":
    main()
