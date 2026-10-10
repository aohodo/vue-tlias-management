from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch


ROOT = Path(__file__).resolve().parents[3]

EXP_DIR = ROOT / "experiments" / "kaya2018_zero_shot"
RAW_DIR = EXP_DIR / "raw"
OUTPUT_DIR = EXP_DIR / "outputs" / "zero_shot_epoch80"

FS = 256
SEQ_LEN = 512
STRIDE = 256
START_SEC = 0.0

CHANNELS = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz",
]

# IMPORTANT:
# Preserve the mapping used by the previously validated single-subject audit.
# The NEMAR trial_type text is inconsistent with the original Kaya value coding,
# so physiology analysis uses the numeric "value" column.
KAYA_VALUE_MAP = {
    1: "left_hand",
    2: "right_hand",
    3: "passive",
}

BANDS = {
    "mu": (8.0, 12.0),
    "beta": (13.0, 30.0),
}

BASELINE_SEC = 1.0
TASK_SEC = 1.0


def pick_array(npz, candidates):
    for key in candidates:
        if key in npz.files:
            return np.asarray(npz[key], dtype=np.float32), key
    raise KeyError(
        f"None of the candidate keys exist: {candidates}\n"
        f"Available keys: {npz.files}"
    )


def bandpower(x, f_low, f_high):
    freqs, psd = welch(
        x,
        fs=FS,
        nperseg=len(x),
        noverlap=0,
        detrend="constant",
        scaling="density",
    )
    mask = (freqs >= f_low) & (freqs <= f_high)
    if not np.any(mask):
        return np.nan
    return float(np.trapz(psd[mask], freqs[mask]))


def db_change(task_power, baseline_power):
    eps = 1e-20
    return float(
        10.0 * np.log10(
            (task_power + eps) / (baseline_power + eps)
        )
    )


def stats(x):
    x = np.asarray(x)
    a = np.abs(x)
    return {
        "shape": list(x.shape),
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "abs_p99": float(np.percentile(a, 99)),
        "abs_p999": float(np.percentile(a, 99.9)),
        "max_abs": float(np.max(a)),
        "nan": int(np.isnan(x).sum()),
        "inf": int(np.isinf(x).sum()),
    }


def analyze_signal(signal, events, signal_name, subject, end_sec):
    """
    signal: [19, T] aligned to START_SEC...end_sec at 256 Hz
    """
    idx = {ch: CHANNELS.index(ch) for ch in ("C3", "C4")}
    baseline_len = int(round(BASELINE_SEC * FS))
    task_len = int(round(TASK_SEC * FS))

    rows = []

    for event_index, event in events.iterrows():
        try:
            value = int(event["value"])
        except Exception:
            continue

        if value not in KAYA_VALUE_MAP:
            continue

        onset_sec = float(event["onset"])
        if onset_sec < START_SEC or onset_sec >= end_sec:
            continue

        onset_local = onset_sec - START_SEC
        onset = int(round(onset_local * FS))

        b0 = onset - baseline_len
        b1 = onset
        t0 = onset
        t1 = onset + task_len

        if b0 < 0 or t1 > signal.shape[1]:
            continue

        row = {
            "subject": int(subject),
            "signal": signal_name,
            "event_index": int(event_index),
            "onset": onset_sec,
            "value": value,
            "condition": KAYA_VALUE_MAP[value],
            "nemar_trial_type": str(event["trial_type"]),
        }

        for ch in ("C3", "C4"):
            sig = signal[idx[ch]]
            baseline = sig[b0:b1]
            task = sig[t0:t1]

            for band_name, (f1, f2) in BANDS.items():
                p_base = bandpower(baseline, f1, f2)
                p_task = bandpower(task, f1, f2)

                row[f"{ch}_{band_name}_baseline_power"] = p_base
                row[f"{ch}_{band_name}_task_power"] = p_task
                row[f"{ch}_{band_name}_db"] = db_change(
                    p_task,
                    p_base,
                )

        rows.append(row)

    return pd.DataFrame(rows)


def median_metric(df, condition, metric):
    vals = (
        df.loc[df["condition"] == condition, metric]
        .dropna()
        .to_numpy()
    )
    return float(np.median(vals)) if len(vals) else np.nan


def summary_block(df, subject, signal_name):
    lines = []
    lines.append("=" * 80)
    lines.append(f"SUBJECT {subject} | {signal_name.upper()}")
    lines.append("=" * 80)
    lines.append("trial counts:")
    lines.append(df["condition"].value_counts().to_string())

    metrics = [
        "C3_mu_db",
        "C4_mu_db",
        "C3_beta_db",
        "C4_beta_db",
    ]

    for cond in ("left_hand", "right_hand", "passive"):
        lines.append("")
        lines.append(cond)
        sub = df[df["condition"] == cond]

        for metric in metrics:
            vals = sub[metric].dropna().to_numpy()
            if len(vals) == 0:
                lines.append(
                    f"{metric:12s}: no valid trials"
                )
                continue

            q25, med, q75 = np.percentile(
                vals,
                [25, 50, 75],
            )

            lines.append(
                f"{metric:12s}: median={med:7.3f} dB  "
                f"IQR=[{q25:7.3f}, {q75:7.3f}]"
            )

    lines.append("")
    lines.append("lateralization:")

    for band in ("mu", "beta"):
        left_c3 = median_metric(
            df, "left_hand", f"C3_{band}_db"
        )
        left_c4 = median_metric(
            df, "left_hand", f"C4_{band}_db"
        )
        right_c3 = median_metric(
            df, "right_hand", f"C3_{band}_db"
        )
        right_c4 = median_metric(
            df, "right_hand", f"C4_{band}_db"
        )

        left_lat = left_c4 - left_c3
        right_lat = right_c3 - right_c4

        lines.append(
            f"{band.upper():4s} | "
            f"left C4-C3={left_lat:7.3f} dB | "
            f"right C3-C4={right_lat:7.3f} dB | "
            f"left={'PASS' if left_lat < 0 else 'FAIL'} | "
            f"right={'PASS' if right_lat < 0 else 'FAIL'}"
        )

    return "\n".join(lines)


def subject_summary_rows(df, subject, signal_name):
    rows = []

    for band in ("mu", "beta"):
        left_c3 = median_metric(
            df, "left_hand", f"C3_{band}_db"
        )
        left_c4 = median_metric(
            df, "left_hand", f"C4_{band}_db"
        )
        right_c3 = median_metric(
            df, "right_hand", f"C3_{band}_db"
        )
        right_c4 = median_metric(
            df, "right_hand", f"C4_{band}_db"
        )

        left_lat = left_c4 - left_c3
        right_lat = right_c3 - right_c4

        rows.append(
            {
                "subject": int(subject),
                "signal": signal_name,
                "band": band,
                "left_C3_median_db": left_c3,
                "left_C4_median_db": left_c4,
                "left_lateralization_C4_minus_C3_db": left_lat,
                "left_pass": bool(left_lat < 0),
                "right_C3_median_db": right_c3,
                "right_C4_median_db": right_c4,
                "right_lateralization_C3_minus_C4_db": right_lat,
                "right_pass": bool(right_lat < 0),
            }
        )

    return rows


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

    npz = np.load(
        npz_path,
        allow_pickle=True,
    )

    print()
    print("#" * 88)
    print(f"SUBJECT {subject}")
    print("#" * 88)
    print("NPZ:", npz_path)
    print("NPZ keys:", npz.files)

    raw_cont, raw_key = pick_array(
        npz,
        ["processed_input_v"],
    )
    direct_cont, direct_key = pick_array(
        npz,
        ["direct_ola_centered_v"],
    )
    sample_cont, sample_key = pick_array(
        npz,
        ["sample_ola_centered_v"],
    )

    print("selected physical-scale keys:")
    print("  raw   :", raw_key, raw_cont.shape)
    print("  direct:", direct_key, direct_cont.shape)
    print("  sample:", sample_key, sample_cont.shape)

    for name, arr in (
        ("raw", raw_cont),
        ("direct", direct_cont),
        ("sample", sample_cont),
    ):
        if arr.ndim != 2 or arr.shape[0] != 19:
            raise RuntimeError(
                f"{name} expected [19,T], got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(
                f"{name} contains NaN/Inf"
            )

    if not (
        raw_cont.shape[1]
        == direct_cont.shape[1]
        == sample_cont.shape[1]
    ):
        raise RuntimeError(
            "raw/direct/sample continuous lengths do not match"
        )

    end_sec = raw_cont.shape[1] / FS

    print("effective range:")
    print(f"  {START_SEC:.3f} - {end_sec:.3f} s")

    print("global stats:")
    for name, arr in (
        ("raw", raw_cont),
        ("direct", direct_cont),
        ("sample", sample_cont),
    ):
        print(f"{name:7s}:", stats(arr))

    events = pd.read_csv(
        events_path,
        sep="\t",
    )

    frames = []
    text_blocks = []
    summary_rows = []

    for name, arr in (
        ("raw", raw_cont),
        ("direct", direct_cont),
        ("sample", sample_cont),
    ):
        df = analyze_signal(
            arr,
            events,
            name,
            subject,
            end_sec,
        )

        frames.append(df)

        block = summary_block(
            df,
            subject,
            name,
        )

        text_blocks.append(block)
        print()
        print(block)

        summary_rows.extend(
            subject_summary_rows(
                df,
                subject,
                name,
            )
        )

    subject_df = pd.concat(
        frames,
        ignore_index=True,
    )

    subject_csv = (
        OUTPUT_DIR
        / f"sub{subject}_run0_epoch80_0_full_mi_audit.csv"
    )
    subject_txt = (
        OUTPUT_DIR
        / f"sub{subject}_run0_epoch80_0_full_mi_audit.txt"
    )

    subject_df.to_csv(
        subject_csv,
        index=False,
    )

    report = [
        "KAYA2018 ZERO-SHOT MI PRESERVATION AUDIT",
        "",
        f"Subject: {subject}",
        f"NPZ: {npz_path}",
        f"Windowing: seq_len={SEQ_LEN}, stride={STRIDE}",
        f"Range: {START_SEC:.3f}-{end_sec:.3f} s",
        (
            "Physiology scale: physical volts; denoised outputs "
            "are de-normalized centered volts"
        ),
        (
            "Condition labels use original Kaya numeric value map: "
            "1=left_hand, 2=right_hand, 3=passive"
        ),
        "",
        *text_blocks,
    ]

    subject_txt.write_text(
        "\n\n".join(report),
        encoding="utf-8",
    )

    return (
        subject_df,
        summary_rows,
        text_blocks,
    )


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_frames = []
    all_summary_rows = []
    all_text_blocks = []

    for subject in range(1, 8):
        (
            subject_df,
            summary_rows,
            text_blocks,
        ) = process_subject(subject)

        all_frames.append(subject_df)
        all_summary_rows.extend(summary_rows)
        all_text_blocks.extend(text_blocks)

    all_df = pd.concat(
        all_frames,
        ignore_index=True,
    )

    summary_df = pd.DataFrame(
        all_summary_rows
    )

    all_csv = (
        OUTPUT_DIR
        / "kaya_all_subjects_mi_audit.csv"
    )
    summary_csv = (
        OUTPUT_DIR
        / "kaya_all_subjects_mi_subject_summary.csv"
    )
    all_txt = (
        OUTPUT_DIR
        / "kaya_all_subjects_mi_audit.txt"
    )

    all_df.to_csv(
        all_csv,
        index=False,
    )

    summary_df.to_csv(
        summary_csv,
        index=False,
    )

    all_txt.write_text(
        "\n\n".join(
            [
                "KAYA2018 ALL-SUBJECT ZERO-SHOT MI PRESERVATION AUDIT",
                "",
                "Subjects: 1-7, ses-0",
                (
                    "Condition labels use original Kaya numeric value map: "
                    "1=left_hand, 2=right_hand, 3=passive"
                ),
                "",
                *all_text_blocks,
            ]
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 88)
    print("SAVED")
    print("=" * 88)
    print(all_csv)
    print(summary_csv)
    print(all_txt)


if __name__ == "__main__":
    main()
