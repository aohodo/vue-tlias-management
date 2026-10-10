from pathlib import Path
import sys

import mne
import numpy as np
import torch
import yaml
from scipy.signal import butter, filtfilt, resample
from scipy.stats import kurtosis


# ============================================================
# Paths
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

UNIVERSAL_DIR = ROOT / "experiments" / "universal_pretrain_v1"
UNIVERSAL_CFG = UNIVERSAL_DIR / "universal_multi_v1.yaml"

KAYA_BDF = (
    ROOT
    / "experiments"
    / "kaya2018_zero_shot"
    / "raw"
    / "sub-1_ses-0_task-imagery_run-0_eeg.bdf"
)

# ColdDiffusion project root
sys.path.insert(0, str(ROOT))

# Universal experiment package
sys.path.insert(0, str(UNIVERSAL_DIR))

from universal_pretrain.factory import build_universal_datasets


# ============================================================
# Constants
# ============================================================

CHANNELS = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz",
]

ORIGINAL_FS = 200
TARGET_FS = 256
WINDOW_LEN = 512

N_UNIVERSAL = 512


# ============================================================
# Kaya preprocessing
# ============================================================

def resample_signal(x, original_fs=200, target_fs=256):
    n = int(x.shape[1] * target_fs / original_fs)

    out = np.zeros((x.shape[0], n), dtype=np.float32)

    for c in range(x.shape[0]):
        out[c] = resample(x[c], n)

    return out


def filter_signal(x, fs=256):
    b, a = butter(
        5,
        [0.5 / fs * 2, 40.0 / fs * 2],
        btype="bandpass",
    )

    out = np.zeros_like(x, dtype=np.float32)

    for c in range(x.shape[0]):
        out[c] = filtfilt(b, a, x[c]).astype(np.float32)

    return out


def normalize_universal(x):
    """
    Exact input-side equivalent of Universal:
        noisy -= mean(noisy)
        noisy /= std(noisy)

    x shape: [19, 512]
    """

    x = np.asarray(x, dtype=np.float32)

    x = x - float(np.mean(x))

    denominator = float(np.std(x))

    if (not np.isfinite(denominator)) or denominator < 1e-8:
        denominator = 1.0

    return (x / denominator).astype(np.float32)


def load_kaya():
    raw = mne.io.read_raw_bdf(
        KAYA_BDF,
        preload=False,
        verbose="ERROR",
    )

    assert raw.ch_names == CHANNELS
    assert float(raw.info["sfreq"]) == 200.0

    # 与上一轮 audit 保持一致：180-300 s
    start = int(180 * ORIGINAL_FS)
    stop = int(300 * ORIGINAL_FS)

    x = raw.get_data(
        start=start,
        stop=stop,
    ).astype(np.float32)

    x = resample_signal(x)
    x = filter_signal(x)

    windows = []

    # 暂时保持上一轮 audit 的 non-overlap
    for start in range(0, x.shape[1] - WINDOW_LEN + 1, WINDOW_LEN):
        win = x[:, start:start + WINDOW_LEN]
        windows.append(normalize_universal(win))

    return np.stack(windows).astype(np.float32)


# ============================================================
# Universal real training pipeline
# ============================================================

def load_universal():
    with open(UNIVERSAL_CFG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # 固定本次 audit
    torch.manual_seed(12345)
    np.random.seed(12345)

    train_set, _, _ = build_universal_datasets(
        str(ROOT),
        cfg,
    )

    n = min(N_UNIVERSAL, len(train_set))

    samples = []

    for i in range(n):
        _, noisy = train_set[i]

        x = noisy.detach().cpu().numpy().astype(np.float32)

        assert x.shape == (19, 512)

        samples.append(x)

    return np.stack(samples).astype(np.float32)


# ============================================================
# Statistics
# ============================================================

def summarize(name, x):
    flat = x.reshape(-1)
    abs_flat = np.abs(flat)

    window_peak = np.max(np.abs(x), axis=(1, 2))

    # RMS per channel
    channel_rms = np.sqrt(np.mean(x ** 2, axis=2))

    # Because every window has global std≈1,
    # channel RMS directly reflects spatial relative amplitude.
    channel_rms_median = np.median(channel_rms, axis=0)

    print()
    print("=" * 70)
    print(name)
    print("=" * 70)

    print("shape:", x.shape)

    print()
    print("Global:")
    print("mean     :", float(np.mean(flat)))
    print("std      :", float(np.std(flat)))
    print("kurtosis :", float(kurtosis(flat, fisher=False, bias=False)))

    print()
    print("|x| percentiles:")

    for p in [50, 90, 95, 99, 99.5, 99.9, 100]:
        print(
            f"p{p:<5}:",
            float(np.percentile(abs_flat, p)),
        )

    print()
    print("Window peak distribution:")

    for p in [50, 75, 90, 95, 99, 100]:
        print(
            f"p{p:<5}:",
            float(np.percentile(window_peak, p)),
        )

    print()
    print("Median channel RMS:")

    for ch, value in zip(CHANNELS, channel_rms_median):
        print(
            f"{ch:>3s}: {float(value):.4f}"
        )

    return {
        "abs_p99": float(np.percentile(abs_flat, 99)),
        "abs_p999": float(np.percentile(abs_flat, 99.9)),
        "kurtosis": float(kurtosis(flat, fisher=False, bias=False)),
        "peak_median": float(np.median(window_peak)),
        "peak_p95": float(np.percentile(window_peak, 95)),
        "channel_rms": channel_rms_median,
    }


def compare(kaya_stats, universal_stats):
    print()
    print("=" * 70)
    print("KAYA / UNIVERSAL RATIOS")
    print("=" * 70)

    for key in [
        "abs_p99",
        "abs_p999",
        "kurtosis",
        "peak_median",
        "peak_p95",
    ]:
        k = kaya_stats[key]
        u = universal_stats[key]

        print(
            f"{key:15s}: "
            f"Kaya={k:.4f}  "
            f"Universal={u:.4f}  "
            f"ratio={k / (u + 1e-12):.3f}"
        )

    print()
    print("Channel RMS ratio Kaya / Universal:")

    ratios = (
        kaya_stats["channel_rms"]
        / (universal_stats["channel_rms"] + 1e-12)
    )

    for ch, ratio in zip(CHANNELS, ratios):
        print(
            f"{ch:>3s}: {float(ratio):.3f}"
        )


# ============================================================
# Main
# ============================================================

def main():

    print("Loading Kaya...")
    kaya = load_kaya()

    print("Kaya loaded:", kaya.shape)

    print()
    print("Loading actual Universal training samples...")

    universal = load_universal()

    print("Universal loaded:", universal.shape)

    kaya_stats = summarize(
        "KAYA2018",
        kaya,
    )

    universal_stats = summarize(
        "UNIVERSAL TRAIN INPUT",
        universal,
    )

    compare(
        kaya_stats,
        universal_stats,
    )


if __name__ == "__main__":
    main()