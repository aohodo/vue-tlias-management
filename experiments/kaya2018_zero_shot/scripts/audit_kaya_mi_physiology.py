from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, resample, welch


# ============================================================
# Paths
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

EXP_DIR = ROOT / "experiments" / "kaya2018_zero_shot"
RAW_DIR = EXP_DIR / "raw"
OUTPUT_DIR = EXP_DIR / "outputs"

BDF_PATH = RAW_DIR / "sub-1_ses-0_task-imagery_run-0_eeg.bdf"
EVENTS_PATH = RAW_DIR / "sub-1_ses-0_task-imagery_run-0_events.tsv"

OUTPUT_CSV = OUTPUT_DIR / "sub1_run0_mi_physiology_protocol_corrected.csv"


# ============================================================
# Universal / SSED-compatible EEG settings
# ============================================================

CHANNELS = [
    "Fp1", "Fp2", "F3", "F4",
    "C3", "C4",
    "P3", "P4",
    "O1", "O2",
    "F7", "F8",
    "T3", "T4", "T5", "T6",
    "Fz", "Cz", "Pz",
]

ORIGINAL_FS = 200
TARGET_FS = 256

LOWCUT = 0.5
HIGHCUT = 40.0
FILTER_ORDER = 5


# ============================================================
# Kaya original protocol mapping
#
# Do NOT use NEMAR trial_type for condition assignment.
#
# value:
#   1 -> left hand
#   2 -> right hand
#   3 -> passive
# ============================================================

KAYA_VALUE_MAP = {
    1: "left_hand",
    2: "right_hand",
    3: "passive",
}


# ============================================================
# Frequency bands
# ============================================================

BANDS = {
    "mu": (8.0, 12.0),
    "beta": (13.0, 30.0),
}


# ============================================================
# Epoch definition
#
# baseline: [-1, 0) s
# task:     [ 0, 1) s
# ============================================================

BASELINE_SEC = 1.0
TASK_SEC = 1.0


# ============================================================
# Preprocessing
# ============================================================

def resample_signal(x: np.ndarray) -> np.ndarray:
    """
    Match SSED / Universal preprocessing style.

    Input:
        x: [C, T] at 200 Hz

    Output:
        [C, T_new] at 256 Hz
    """

    n_samples = int(
        x.shape[1] * TARGET_FS / ORIGINAL_FS
    )

    out = np.zeros(
        (x.shape[0], n_samples),
        dtype=np.float32,
    )

    for c in range(x.shape[0]):
        out[c] = resample(
            x[c],
            n_samples,
        ).astype(np.float32)

    return out


def filter_signal(x: np.ndarray) -> np.ndarray:
    """
    5th-order Butterworth bandpass 0.5-40 Hz,
    followed by filtfilt.

    Same basic filtering convention as SSED preprocessing.
    """

    b, a = butter(
        FILTER_ORDER,
        [
            LOWCUT / TARGET_FS * 2,
            HIGHCUT / TARGET_FS * 2,
        ],
        btype="bandpass",
    )

    out = np.zeros_like(
        x,
        dtype=np.float32,
    )

    for c in range(x.shape[0]):
        out[c] = filtfilt(
            b,
            a,
            x[c],
        ).astype(np.float32)

    return out


# ============================================================
# Spectral metrics
# ============================================================

def bandpower(
    signal: np.ndarray,
    f_low: float,
    f_high: float,
) -> float:
    """
    Welch PSD -> band power.

    One trial segment is 1 second = 256 samples,
    giving approximately 1-Hz frequency resolution.
    """

    freqs, psd = welch(
        signal,
        fs=TARGET_FS,
        nperseg=len(signal),
        noverlap=0,
        detrend="constant",
        scaling="density",
    )

    mask = (
        (freqs >= f_low)
        & (freqs <= f_high)
    )

    if not np.any(mask):
        return np.nan

    return float(
        np.trapz(
            psd[mask],
            freqs[mask],
        )
    )


def task_vs_baseline_db(
    task_power: float,
    baseline_power: float,
) -> float:
    """
    10 log10(P_task / P_baseline)

    < 0 dB:
        task power decreased relative to baseline
        -> ERD-like suppression

    > 0 dB:
        task power increased relative to baseline
    """

    eps = 1e-20

    return float(
        10.0
        * np.log10(
            (task_power + eps)
            / (baseline_power + eps)
        )
    )


# ============================================================
# Reporting helpers
# ============================================================

def print_condition_stats(
    df: pd.DataFrame,
    condition: str,
):
    sub = df[
        df["condition"] == condition
    ]

    metrics = [
        "C3_mu_db",
        "C4_mu_db",
        "C3_beta_db",
        "C4_beta_db",
    ]

    print()
    print(condition)

    for metric in metrics:
        values = (
            sub[metric]
            .dropna()
            .to_numpy()
        )

        if len(values) == 0:
            print(
                f"{metric:12s}: no valid trials"
            )
            continue

        q25 = np.percentile(
            values,
            25,
        )

        median = np.median(values)

        q75 = np.percentile(
            values,
            75,
        )

        print(
            f"{metric:12s}: "
            f"median={median:7.3f} dB  "
            f"IQR=[{q25:7.3f}, {q75:7.3f}]"
        )


def median_metric(
    df: pd.DataFrame,
    condition: str,
    metric: str,
) -> float:

    values = (
        df.loc[
            df["condition"] == condition,
            metric,
        ]
        .dropna()
        .to_numpy()
    )

    if len(values) == 0:
        return np.nan

    return float(
        np.median(values)
    )


# ============================================================
# Main
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load BDF
    # --------------------------------------------------------

    raw = mne.io.read_raw_bdf(
        BDF_PATH,
        preload=False,
        verbose="ERROR",
    )

    print("=" * 72)
    print("KAYA2018 MI PHYSIOLOGY AUDIT")
    print("=" * 72)

    print()
    print("BDF:")
    print("channels :", raw.info["nchan"])
    print("sfreq    :", raw.info["sfreq"])
    print("n_times  :", raw.n_times)

    if raw.ch_names != CHANNELS:
        raise RuntimeError(
            "\nChannel order mismatch.\n"
            f"Expected:\n{CHANNELS}\n"
            f"Actual:\n{raw.ch_names}"
        )

    if float(raw.info["sfreq"]) != ORIGINAL_FS:
        raise RuntimeError(
            f"Expected {ORIGINAL_FS} Hz, "
            f"got {raw.info['sfreq']} Hz"
        )

    # --------------------------------------------------------
    # Load entire continuous EEG
    # --------------------------------------------------------

    print()
    print("Loading continuous EEG...")

    x = raw.get_data().astype(
        np.float32
    )

    print("Raw:", x.shape)

    # --------------------------------------------------------
    # Universal-compatible preprocessing
    # --------------------------------------------------------

    print(
        f"Resampling "
        f"{ORIGINAL_FS} -> {TARGET_FS} Hz..."
    )

    x = resample_signal(x)

    print(
        f"Filtering "
        f"{LOWCUT}-{HIGHCUT} Hz..."
    )

    x = filter_signal(x)

    print(
        "Processed:",
        x.shape,
    )

    if not np.all(
        np.isfinite(x)
    ):
        raise RuntimeError(
            "Processed EEG contains NaN/Inf."
        )

    # --------------------------------------------------------
    # Load events
    # --------------------------------------------------------

    events = pd.read_csv(
        EVENTS_PATH,
        sep="\t",
    )

    required_columns = {
        "onset",
        "value",
        "trial_type",
    }

    missing = (
        required_columns
        - set(events.columns)
    )

    if missing:
        raise RuntimeError(
            f"Missing event columns: {missing}"
        )

    # --------------------------------------------------------
    # Explicitly show BIDS vs Kaya protocol mapping
    # --------------------------------------------------------

    print()
    print("=" * 72)
    print("EVENT LABEL AUDIT")
    print("=" * 72)

    mapping_table = (
        events[
            ["value", "trial_type"]
        ]
        .drop_duplicates()
        .sort_values("value")
    )

    print()
    print("NEMAR BIDS mapping:")
    print(
        mapping_table.to_string(
            index=False
        )
    )

    print()
    print("Kaya protocol mapping used in this analysis:")

    for value, condition in KAYA_VALUE_MAP.items():
        print(
            f"value={value} -> {condition}"
        )

    corrected_condition = (
        events["value"]
        .map(KAYA_VALUE_MAP)
    )

    print()
    print("Corrected event counts:")

    print(
        corrected_condition
        .value_counts()
    )

    # --------------------------------------------------------
    # C3/C4 indices
    # --------------------------------------------------------

    channel_idx = {
        "C3": CHANNELS.index("C3"),
        "C4": CHANNELS.index("C4"),
    }

    baseline_len = int(
        round(
            BASELINE_SEC
            * TARGET_FS
        )
    )

    task_len = int(
        round(
            TASK_SEC
            * TARGET_FS
        )
    )

    rows = []

    # --------------------------------------------------------
    # Trial-level analysis
    # --------------------------------------------------------

    for event_index, event in events.iterrows():

        try:
            value = int(
                event["value"]
            )
        except Exception:
            continue

        if value not in KAYA_VALUE_MAP:
            continue

        condition = (
            KAYA_VALUE_MAP[value]
        )

        onset_sec = float(
            event["onset"]
        )

        onset_sample = int(
            round(
                onset_sec
                * TARGET_FS
            )
        )

        baseline_start = (
            onset_sample
            - baseline_len
        )

        baseline_end = (
            onset_sample
        )

        task_start = (
            onset_sample
        )

        task_end = (
            onset_sample
            + task_len
        )

        if baseline_start < 0:
            continue

        if task_end > x.shape[1]:
            continue

        row = {
            "event_index": int(
                event_index
            ),
            "onset": onset_sec,
            "value": value,

            # Keep original NEMAR label for traceability
            "nemar_trial_type": str(
                event["trial_type"]
            ),

            # Corrected condition used in analysis
            "condition": condition,
        }

        for ch in [
            "C3",
            "C4",
        ]:

            signal = x[
                channel_idx[ch]
            ]

            baseline = signal[
                baseline_start:
                baseline_end
            ]

            task = signal[
                task_start:
                task_end
            ]

            for (
                band_name,
                (f1, f2),
            ) in BANDS.items():

                p_base = bandpower(
                    baseline,
                    f1,
                    f2,
                )

                p_task = bandpower(
                    task,
                    f1,
                    f2,
                )

                change_db = (
                    task_vs_baseline_db(
                        p_task,
                        p_base,
                    )
                )

                row[
                    f"{ch}_{band_name}_baseline_power"
                ] = p_base

                row[
                    f"{ch}_{band_name}_task_power"
                ] = p_task

                row[
                    f"{ch}_{band_name}_db"
                ] = change_db

        rows.append(row)

    df = pd.DataFrame(
        rows
    )

    if len(df) == 0:
        raise RuntimeError(
            "No valid trials were extracted."
        )

    # --------------------------------------------------------
    # Trial counts
    # --------------------------------------------------------

    print()
    print("=" * 72)
    print("VALID TRIAL COUNTS")
    print("=" * 72)

    print(
        df["condition"]
        .value_counts()
    )

    # --------------------------------------------------------
    # Main band-power results
    # --------------------------------------------------------

    print()
    print("=" * 72)
    print(
        "MEDIAN TASK-vs-BASELINE CHANGE (dB)"
    )
    print(
        "negative = ERD-like suppression"
    )
    print("=" * 72)

    for condition in [
        "left_hand",
        "right_hand",
        "passive",
    ]:
        print_condition_stats(
            df,
            condition,
        )

    # --------------------------------------------------------
    # Contralateral MI check
    # --------------------------------------------------------

    print()
    print("=" * 72)
    print("CONTRALATERAL MI CHECK")
    print("=" * 72)

    for band in [
        "mu",
        "beta",
    ]:

        left_c3 = median_metric(
            df,
            "left_hand",
            f"C3_{band}_db",
        )

        left_c4 = median_metric(
            df,
            "left_hand",
            f"C4_{band}_db",
        )

        right_c3 = median_metric(
            df,
            "right_hand",
            f"C3_{band}_db",
        )

        right_c4 = median_metric(
            df,
            "right_hand",
            f"C4_{band}_db",
        )

        passive_c3 = median_metric(
            df,
            "passive",
            f"C3_{band}_db",
        )

        passive_c4 = median_metric(
            df,
            "passive",
            f"C4_{band}_db",
        )

        print()
        print(
            f"[{band.upper()}]"
        )

        print(
            "Left hand : "
            f"C3={left_c3:7.3f} dB, "
            f"C4={left_c4:7.3f} dB, "
            f"C4-C3={left_c4-left_c3:7.3f} dB"
        )

        print(
            "  expected direction: "
            "C4 relatively more negative"
        )

        print(
            "Right hand: "
            f"C3={right_c3:7.3f} dB, "
            f"C4={right_c4:7.3f} dB, "
            f"C3-C4={right_c3-right_c4:7.3f} dB"
        )

        print(
            "  expected direction: "
            "C3 relatively more negative"
        )

        print(
            "Passive   : "
            f"C3={passive_c3:7.3f} dB, "
            f"C4={passive_c4:7.3f} dB"
        )

    # --------------------------------------------------------
    # Simple directional summary
    # --------------------------------------------------------

    print()
    print("=" * 72)
    print("DIRECTIONAL SUMMARY")
    print("=" * 72)

    for band in [
        "mu",
        "beta",
    ]:

        left_c3 = median_metric(
            df,
            "left_hand",
            f"C3_{band}_db",
        )

        left_c4 = median_metric(
            df,
            "left_hand",
            f"C4_{band}_db",
        )

        right_c3 = median_metric(
            df,
            "right_hand",
            f"C3_{band}_db",
        )

        right_c4 = median_metric(
            df,
            "right_hand",
            f"C4_{band}_db",
        )

        left_ok = (
            left_c4 < left_c3
        )

        right_ok = (
            right_c3 < right_c4
        )

        print(
            f"{band.upper():4s} | "
            f"left-hand contralateral: "
            f"{'YES' if left_ok else 'NO '} | "
            f"right-hand contralateral: "
            f"{'YES' if right_ok else 'NO '}"
        )

    # --------------------------------------------------------
    # Save trial-level results
    # --------------------------------------------------------

    df.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    print()
    print("=" * 72)
    print("OUTPUT")
    print("=" * 72)

    print(
        f"Saved {len(df)} trials:"
    )

    print(
        OUTPUT_CSV
    )


if __name__ == "__main__":
    main()