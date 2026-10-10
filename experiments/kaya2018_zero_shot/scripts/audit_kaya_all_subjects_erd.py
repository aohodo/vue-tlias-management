import numpy as np
import pandas as pd
from pathlib import Path
from scipy.signal import welch


ROOT = Path("experiments/kaya2018_zero_shot")
OUTPUT_DIR = ROOT / "outputs" / "zero_shot_epoch80"
RAW_DIR = ROOT / "raw"

FS = 256

# Kaya 19-channel layout used previously
# Adjust only if your channel order differs
C3_IDX = 10
C4_IDX = 12


def band_power(epoch, low, high):
    """
    epoch: [channels, time]
    return: [channels]
    """
    f, pxx = welch(
        epoch,
        fs=FS,
        nperseg=min(256, epoch.shape[-1]),
        axis=-1
    )

    mask = (f >= low) & (f <= high)

    return np.mean(
        pxx[:, mask],
        axis=-1
    )


def erd_db(task_power, baseline_power):
    """
    ERD/ERS:
    10*log10(task/baseline)
    negative = ERD
    positive = ERS
    """
    eps = 1e-12
    return 10 * np.log10(
        np.maximum(task_power, eps) /
        np.maximum(baseline_power, eps)
    )


def extract_trial_features(signal, events):
    """
    signal:
        [channels,time]

    Events are converted into:
        baseline: onset-1s ~ onset
        MI: onset ~ onset+1s
    """

    rows = []

    for _, e in events.iterrows():

        label = str(e.get("trial_type", ""))

        if label not in [
            "left_hand",
            "right_hand",
            "passive"
        ]:
            continue

        onset = int(float(e["onset"]) * FS)

        b0 = onset - FS
        b1 = onset

        t0 = onset
        t1 = onset + FS

        if b0 < 0 or t1 > signal.shape[1]:
            continue

        baseline = signal[:, b0:b1]
        task = signal[:, t0:t1]

        result = {
            "condition": label
        }

        for name, lo, hi in [
            ("mu", 8, 13),
            ("beta", 13, 30)
        ]:
            bp_base = band_power(
                baseline,
                lo,
                hi
            )

            bp_task = band_power(
                task,
                lo,
                hi
            )

            erd = erd_db(
                bp_task,
                bp_base
            )

            result[f"{name}_C3_ERD"] = erd[C3_IDX]
            result[f"{name}_C4_ERD"] = erd[C4_IDX]

            result[f"{name}_lateralization"] = (
                erd[C4_IDX] - erd[C3_IDX]
            )

        rows.append(result)

    return pd.DataFrame(rows)


def process_subject(subject):

    npz = OUTPUT_DIR / (
        f"sub{subject}_run0_epoch80_0_full.npz"
    )

    events_file = RAW_DIR / (
        f"sub-{subject}_ses-0_task-imagery_run-0_events.tsv"
    )

    print("processing:", subject)

    data = np.load(
        npz,
        allow_pickle=True
    )

    events = pd.read_csv(
        events_file,
        sep="\t"
    )

    signals = {
        "raw": data["processed_input_v"],
        "direct": data["direct_ola_centered_v"],
        "sample": data["sample_ola_centered_v"],
    }

    all_rows = []

    for method, signal in signals.items():

        df = extract_trial_features(
            signal,
            events
        )

        df["subject"] = subject
        df["method"] = method

        all_rows.append(df)

    return pd.concat(
        all_rows,
        ignore_index=True
    )


def main():

    results = []

    for subject in range(1, 8):
        results.append(
            process_subject(subject)
        )

    df = pd.concat(
        results,
        ignore_index=True
    )

    out = OUTPUT_DIR / (
        "kaya_all_subjects_erd_audit.csv"
    )

    df.to_csv(
        out,
        index=False
    )

    print(df.groupby(
        ["method", "condition"]
    ).mean(numeric_only=True))

    print("saved:", out)


if __name__ == "__main__":
    main()
