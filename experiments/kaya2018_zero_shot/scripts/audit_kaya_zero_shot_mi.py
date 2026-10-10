from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch


ROOT = Path(__file__).resolve().parents[3]

EXP_DIR = ROOT / "experiments" / "kaya2018_zero_shot"
RAW_DIR = EXP_DIR / "raw"
OUTPUT_DIR = EXP_DIR / "outputs" / "zero_shot_epoch80"

NPZ_PATH = OUTPUT_DIR / "sub1_run0_epoch80_0_full.npz"
EVENTS_PATH = RAW_DIR / "sub-1_ses-0_task-imagery_run-0_events.tsv"

OUT_CSV = OUTPUT_DIR / "sub1_run0_epoch80_0_full_mi_audit.csv"
OUT_TXT = OUTPUT_DIR / "sub1_run0_epoch80_0_full_mi_audit.txt"

FS = 256
SEQ_LEN = 512
STRIDE = 256
START_SEC = 0.0
END_SEC = 3358.0

CHANNELS = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz",
]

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


def overlap_add(windows, stride):
    """
    windows: [N, C, L]
    returns continuous [C, T]
    """
    windows = np.asarray(windows, dtype=np.float32)
    n, c, l = windows.shape
    total = stride * (n - 1) + l

    acc = np.zeros((c, total), dtype=np.float64)
    weight = np.zeros(total, dtype=np.float64)

    # Simple rectangular overlap-add is intentional here:
    # every window has already been independently normalized/inferred.
    # We average overlapping samples instead of introducing another window shape.
    for i in range(n):
        s = i * stride
        e = s + l
        acc[:, s:e] += windows[i]
        weight[s:e] += 1.0

    weight[weight == 0] = 1.0
    return (acc / weight[None, :]).astype(np.float32)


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
    return float(10.0 * np.log10((task_power + eps) / (baseline_power + eps)))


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


def analyze_signal(signal, events, signal_name):
    """
    signal: [19, T] aligned to START_SEC...END_SEC at 256 Hz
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
        if onset_sec < START_SEC or onset_sec >= END_SEC:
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
                row[f"{ch}_{band_name}_db"] = db_change(p_task, p_base)

        rows.append(row)

    return pd.DataFrame(rows)


def median_metric(df, condition, metric):
    vals = df.loc[df["condition"] == condition, metric].dropna().to_numpy()
    return float(np.median(vals)) if len(vals) else np.nan


def summary_block(df, signal_name):
    lines = []
    lines.append("=" * 72)
    lines.append(signal_name.upper())
    lines.append("=" * 72)
    lines.append("trial counts:")
    lines.append(df["condition"].value_counts().to_string())

    metrics = ["C3_mu_db", "C4_mu_db", "C3_beta_db", "C4_beta_db"]

    for cond in ("left_hand", "right_hand", "passive"):
        lines.append("")
        lines.append(cond)
        sub = df[df["condition"] == cond]
        for metric in metrics:
            vals = sub[metric].dropna().to_numpy()
            if len(vals) == 0:
                lines.append(f"{metric:12s}: no valid trials")
                continue
            q25, med, q75 = np.percentile(vals, [25, 50, 75])
            lines.append(
                f"{metric:12s}: median={med:7.3f} dB  "
                f"IQR=[{q25:7.3f}, {q75:7.3f}]"
            )

    lines.append("")
    lines.append("lateralization:")

    for band in ("mu", "beta"):
        left_c3 = median_metric(df, "left_hand", f"C3_{band}_db")
        left_c4 = median_metric(df, "left_hand", f"C4_{band}_db")
        right_c3 = median_metric(df, "right_hand", f"C3_{band}_db")
        right_c4 = median_metric(df, "right_hand", f"C4_{band}_db")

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


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    npz = np.load(NPZ_PATH, allow_pickle=True)

    print("NPZ keys:", npz.files)

    # IMPORTANT:
    # Do physiology in physical scale, not on independently normalized
    # [19,512] windows. Window-wise normalization changes scale from one
    # window to the next and can distort task-vs-baseline power ratios when
    # an event crosses window boundaries.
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
            raise RuntimeError(f"{name} contains NaN/Inf")

    if not (
        raw_cont.shape[1]
        == direct_cont.shape[1]
        == sample_cont.shape[1]
    ):
        raise RuntimeError(
            "raw/direct/sample continuous lengths do not match"
        )

    print()
    print("continuous shapes:")
    print("raw   :", raw_cont.shape)
    print("direct:", direct_cont.shape)
    print("sample:", sample_cont.shape)

    print()
    print("global stats:")
    for name, arr in (
        ("raw", raw_cont),
        ("direct", direct_cont),
        ("sample", sample_cont),
    ):
        print(f"{name:7s}:", stats(arr))

    events = pd.read_csv(EVENTS_PATH, sep="\t")

    frames = []
    text_blocks = []

    for name, arr in (
        ("raw", raw_cont),
        ("direct", direct_cont),
        ("sample", sample_cont),
    ):
        df = analyze_signal(arr, events, name)
        frames.append(df)
        block = summary_block(df, name)
        text_blocks.append(block)
        print()
        print(block)

    all_df = pd.concat(frames, ignore_index=True)
    all_df.to_csv(OUT_CSV, index=False)

    report = [
        "KAYA2018 ZERO-SHOT MI PRESERVATION AUDIT",
        "",
        f"NPZ: {NPZ_PATH}",
        f"Windowing: seq_len={SEQ_LEN}, stride={STRIDE}",
        f"Range: {START_SEC}-{END_SEC} s",
        "Physiology scale: physical volts; denoised outputs are de-normalized centered volts",
        "",
        *text_blocks,
    ]
    OUT_TXT.write_text("\n\n".join(report), encoding="utf-8")

    print()
    print("=" * 72)
    print("SAVED")
    print("=" * 72)
    print(OUT_CSV)
    print(OUT_TXT)


if __name__ == "__main__":
    main()
