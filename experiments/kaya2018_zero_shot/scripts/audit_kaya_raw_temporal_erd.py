import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, hilbert
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = ROOT / "experiments" / "kaya2018_zero_shot"
RAW_DIR = EXP_DIR / "raw"
OUTPUT_DIR = EXP_DIR / "outputs" / "zero_shot_epoch80"
TEMPORAL_DIR = OUTPUT_DIR / "raw_temporal_erd"

FS = 256

CHANNELS = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz",
]

CHANNEL_IDX = {
    "C3": CHANNELS.index("C3"),
    "C4": CHANNELS.index("C4"),
}

# Frozen Kaya original numeric event mapping.
# Do NOT use NEMAR trial_type for condition assignment.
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


def moving_average(x, win):
    if win <= 1:
        return x

    kernel = np.ones(win, dtype=np.float64) / win
    return np.convolve(x, kernel, mode="same")


def analytic_band_power(x, low, high):
    """
    x: continuous 1-D signal in physical volts.

    Returns smoothed analytic-signal power.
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

    smooth_n = max(1, int(round(SMOOTH_SEC * FS)))
    power = moving_average(power, smooth_n)

    return power


def epoch_trialwise_db(power, events):
    """
    Convert continuous band power to trial-wise ERD/ERS time series.

    Each trial is normalized to its own -1..0 s baseline:
        10*log10(P(t) / mean(P_baseline))

    Returns:
        dict condition -> ndarray [n_trials, n_times]
    """
    start_n = int(round(EPOCH_START_SEC * FS))
    end_n = int(round(EPOCH_END_SEC * FS))

    epoch_len = end_n - start_n

    baseline_start_n = int(
        round((BASELINE_START_SEC - EPOCH_START_SEC) * FS)
    )
    baseline_end_n = int(
        round((BASELINE_END_SEC - EPOCH_START_SEC) * FS)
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

        condition = KAYA_VALUE_MAP.get(value)
        if condition is None:
            continue

        onset = int(round(float(event["onset"]) * FS))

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

        baseline_mean = float(np.mean(baseline))

        if (
            not np.isfinite(baseline_mean)
            or baseline_mean <= eps
        ):
            continue

        db_curve = 10.0 * np.log10(
            np.maximum(epoch_power, eps)
            / baseline_mean
        )

        grouped[condition].append(
            db_curve.astype(np.float32)
        )

    result = {}

    for condition, trials in grouped.items():
        if trials:
            result[condition] = np.stack(
                trials,
                axis=0,
            )
        else:
            result[condition] = np.empty(
                (0, epoch_len),
                dtype=np.float32,
            )

    return result


def interval_mean(time_s, curve, start, end):
    mask = (time_s >= start) & (time_s < end)

    if not np.any(mask):
        return np.nan

    return float(np.mean(curve[mask]))


def make_summary_row(
    subject,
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

    if np.any(task_mask):
        task_curve = median_curve[task_mask]
        task_time = time_s[task_mask]

        min_idx = int(np.argmin(task_curve))

        min_db = float(task_curve[min_idx])
        min_time = float(task_time[min_idx])
    else:
        min_db = np.nan
        min_time = np.nan

    return {
        "subject": int(subject),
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
        "min_db_0_3s": min_db,
        "min_time_0_3s": min_time,
    }


def plot_subject_band(
    subject,
    band,
    time_s,
    curve_rows,
):
    fig = plt.figure(
        figsize=(9, 5.5),
        dpi=160,
    )

    for row in curve_rows:
        plt.plot(
            time_s,
            row["median_curve"],
            linewidth=1.6,
            label=(
                f'{row["condition"]} '
                f'{row["channel"]} '
                f'(n={row["n_trials"]})'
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

    plt.xlabel("Time relative to event onset (s)")
    plt.ylabel("ERD/ERS (dB vs -1 to 0 s baseline)")
    plt.title(
        f"Kaya2018 RAW temporal {band.upper()} ERD/ERS - sub-{subject}"
    )

    plt.xlim(
        EPOCH_START_SEC,
        EPOCH_END_SEC,
    )

    plt.legend(
        fontsize=8,
        ncol=2,
    )

    plt.tight_layout()

    out = (
        TEMPORAL_DIR
        / f"sub{subject}_raw_{band}_temporal_erd.png"
    )

    fig.savefig(
        out,
        bbox_inches="tight",
    )

    plt.close(fig)

    return out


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
        raise FileNotFoundError(npz_path)

    if not events_path.exists():
        raise FileNotFoundError(events_path)

    data = np.load(
        npz_path,
        allow_pickle=True,
    )

    raw = np.asarray(
        data["processed_input_v"],
        dtype=np.float64,
    )

    if (
        raw.ndim != 2
        or raw.shape[0] != 19
    ):
        raise RuntimeError(
            f"Expected raw [19,T], got {raw.shape}"
        )

    events = pd.read_csv(
        events_path,
        sep="\t",
    )

    time_s = (
        np.arange(
            int(
                round(
                    (
                        EPOCH_END_SEC
                        - EPOCH_START_SEC
                    )
                    * FS
                )
            )
        )
        / FS
        + EPOCH_START_SEC
    )

    temporal_rows = []
    summary_rows = []
    plot_rows_by_band = {
        "mu": [],
        "beta": [],
    }

    print()
    print("=" * 88)
    print(f"SUBJECT {subject}")
    print("=" * 88)

    for band, (low, high) in BANDS.items():
        for channel in ("C3", "C4"):
            signal = raw[
                CHANNEL_IDX[channel]
            ]

            power = analytic_band_power(
                signal,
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
                trials = grouped[condition]

                if len(trials) == 0:
                    continue

                # Median across trials is more robust to residual artifacts.
                median_curve = np.median(
                    trials,
                    axis=0,
                )

                for t, v in zip(
                    time_s,
                    median_curve,
                ):
                    temporal_rows.append(
                        {
                            "subject": int(subject),
                            "condition": condition,
                            "band": band,
                            "channel": channel,
                            "time_s": float(t),
                            "median_erd_db": float(v),
                            "n_trials": int(
                                len(trials)
                            ),
                        }
                    )

                summary = make_summary_row(
                    subject,
                    condition,
                    band,
                    channel,
                    time_s,
                    median_curve,
                    len(trials),
                )

                summary_rows.append(
                    summary
                )

                plot_rows_by_band[
                    band
                ].append(
                    {
                        "condition": condition,
                        "channel": channel,
                        "median_curve": median_curve,
                        "n_trials": len(
                            trials
                        ),
                    }
                )

    for band in BANDS:
        out = plot_subject_band(
            subject,
            band,
            time_s,
            plot_rows_by_band[band],
        )
        print("saved plot:", out)

    summary_df = pd.DataFrame(
        summary_rows
    )

    print()
    print(
        summary_df[
            [
                "condition",
                "band",
                "channel",
                "n_trials",
                "mean_db_0_1s",
                "mean_db_1_2s",
                "mean_db_2_3s",
                "min_db_0_3s",
                "min_time_0_3s",
            ]
        ].to_string(index=False)
    )

    return (
        pd.DataFrame(temporal_rows),
        summary_df,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--subjects",
        nargs="+",
        type=int,
        default=[1, 2],
        help="Subjects to inspect. Default: 1 2",
    )

    args = parser.parse_args()

    TEMPORAL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_temporal = []
    all_summary = []

    for subject in args.subjects:
        temporal_df, summary_df = (
            process_subject(subject)
        )

        all_temporal.append(
            temporal_df
        )
        all_summary.append(
            summary_df
        )

    temporal_df = pd.concat(
        all_temporal,
        ignore_index=True,
    )

    summary_df = pd.concat(
        all_summary,
        ignore_index=True,
    )

    temporal_csv = (
        TEMPORAL_DIR
        / "kaya_raw_temporal_erd_curves.csv"
    )

    summary_csv = (
        TEMPORAL_DIR
        / "kaya_raw_temporal_erd_summary.csv"
    )

    temporal_df.to_csv(
        temporal_csv,
        index=False,
    )

    summary_df.to_csv(
        summary_csv,
        index=False,
    )

    print()
    print("=" * 88)
    print("SAVED")
    print("=" * 88)
    print(temporal_csv)
    print(summary_csv)


if __name__ == "__main__":
    main()
