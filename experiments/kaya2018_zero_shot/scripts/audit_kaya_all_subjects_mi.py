import numpy as np
import pandas as pd
from pathlib import Path
from scipy.signal import welch


ROOT = Path("experiments/kaya2018_zero_shot")
OUTPUT_DIR = ROOT / "outputs" / "zero_shot_epoch80"
RAW_DIR = ROOT / "raw"

FS = 256

# Kaya 10-20 channel index (0-based, based on previous single-subject audit)
C3_IDX = 10
C4_IDX = 12


def band_power(x, low, high):
    """
    x: [channels, time]
    """
    f, pxx = welch(
        x,
        fs=FS,
        nperseg=256,
        axis=-1,
    )

    mask = (f >= low) & (f <= high)

    return np.mean(
        pxx[:, mask],
        axis=-1,
    )


def power_db(x):
    return 10 * np.log10(np.maximum(x, 1e-12))


def calc_erd_ers(signal, events):
    """
    Keep consistent with previous Kaya audit idea:
    - segment trials from events
    - calculate mu/beta power
    - output C3/C4 and lateralization

    signal:
        [channels, time]
    """

    rows = []

    for _, event in events.iterrows():

        if "trial_type" not in events.columns:
            continue

        label = str(event["trial_type"])

        if label not in [
            "left_hand",
            "right_hand",
            "passive",
        ]:
            continue

        onset = int(float(event["onset"]) * FS)

        # one second imagery window
        start = onset
        end = onset + FS

        if start < 0 or end > signal.shape[1]:
            continue

        epoch = signal[:, start:end]

        mu = power_db(
            band_power(epoch, 8, 13)
        )

        beta = power_db(
            band_power(epoch, 13, 30)
        )

        rows.append(
            {
                "condition": label,

                "C3_mu_db": mu[C3_IDX],
                "C4_mu_db": mu[C4_IDX],

                "C3_beta_db": beta[C3_IDX],
                "C4_beta_db": beta[C4_IDX],

                "mu_lateralization":
                    mu[C4_IDX] - mu[C3_IDX],

                "beta_lateralization":
                    beta[C4_IDX] - beta[C3_IDX],
            }
        )

    return pd.DataFrame(rows)


def process_subject(subject):

    npz_path = OUTPUT_DIR / (
        f"sub{subject}_run0_epoch80_0_full.npz"
    )

    events_path = RAW_DIR / (
        f"sub-{subject}_ses-0_task-imagery_run-0_events.tsv"
    )

    print("=" * 80)
    print("SUBJECT:", subject)

    data = np.load(
        npz_path,
        allow_pickle=True,
    )

    events = pd.read_csv(
        events_path,
        sep="\t",
    )

    signals = {
        "raw": data["processed_input_v"],
        "direct": data["direct_ola_centered_v"],
        "sample": data["sample_ola_centered_v"],
    }

    result = []

    for method, signal in signals.items():

        df = calc_erd_ers(
            signal,
            events,
        )

        df["subject"] = subject
        df["method"] = method

        result.append(df)

    return pd.concat(
        result,
        ignore_index=True,
    )


def main():

    all_results = []

    for subject in range(1, 8):

        result = process_subject(subject)
        all_results.append(result)

    final = pd.concat(
        all_results,
        ignore_index=True,
    )

    csv_path = OUTPUT_DIR / (
        "kaya_all_subjects_mi_audit.csv"
    )

    txt_path = OUTPUT_DIR / (
        "kaya_all_subjects_mi_audit.txt"
    )

    final.to_csv(
        csv_path,
        index=False,
    )

    with open(txt_path, "w") as f:
        f.write(
            final.to_string(index=False)
        )

    print("=" * 80)
    print(final)

    print("saved:")
    print(csv_path)
    print(txt_path)


if __name__ == "__main__":
    main()
