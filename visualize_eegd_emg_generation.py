"""
visualize_eegd_emg_generation.py

Visualize EEGDenoiseNet-style generated EOG/EMG noisy samples.

Usage:
    python visualize_eegd_emg_generation.py \
        --file_path data/EEGDenoiseNet \
        --noise_type EMG \
        --snr_db -3.5 \
        --num_examples 12 \
        --seed 42 \
        --out_dir ./vis_emg_minus7

What it does:
    1. Loads EEG_all_epochs.npy and EOG/EMG_all_epochs.npy.
    2. Generates noisy samples using the common EEGDenoiseNet GitHub-style rule:
           coeff = RMS(eeg) / (RMS(noise) * snr_linear)
           noisy = eeg + coeff * noise
           feature = noisy / std(noisy)
           target  = eeg   / std(noisy)
    3. Saves waveform panels:
           clean / scaled artifact / noisy / overlay(clean, noisy)
    4. Saves distribution histograms for:
           noisy CC, effective SNR, artifact peak ratio, artifact RMS ratio
    5. Prints summary percentiles.

This is a diagnostic script. It does not modify training code or config.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import math
import random

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr


EPS = 1e-12


def as_2d(x: np.ndarray, name: str) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    x = np.squeeze(x)
    if x.ndim != 2:
        raise ValueError(f"{name} should be 2D after squeeze, got {x.shape}")
    return x.astype(np.float32)


def rms(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return math.sqrt(float(np.sum(x ** 2)) / len(x) + EPS)


def safe_cc(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) < 1e-8 or np.std(y) < 1e-8:
        return 0.0
    cc, _ = pearsonr(x, y)
    if not np.isfinite(cc):
        return 0.0
    return float(cc)


def mix_github_style(eeg: np.ndarray, noise: np.ndarray, snr_db: float):
    """
    Match the common EEGDenoiseNet GitHub-style formulation:
        snr_linear = 10 ** (0.1 * snr_db)
        coeff = RMS(eeg) / (RMS(noise) * snr_linear)
        noisy = eeg + coeff * noise
        feature = noisy / std(noisy)
        target  = eeg   / std(noisy)
        artifact_scaled = coeff * noise / std(noisy)
    """
    snr_linear = 10.0 ** (0.1 * float(snr_db))
    coeff = rms(eeg) / (rms(noise) * snr_linear + EPS)

    artifact_scaled_raw = coeff * noise
    noisy_raw = eeg + artifact_scaled_raw

    std_noisy = float(np.std(noisy_raw))
    if not np.isfinite(std_noisy) or std_noisy < 1e-8:
        std_noisy = 1.0

    clean = eeg / std_noisy
    artifact_scaled = artifact_scaled_raw / std_noisy
    noisy = noisy_raw / std_noisy

    eff_snr = 20.0 * np.log10((rms(clean) + EPS) / (rms(artifact_scaled) + EPS))
    peak_ratio = np.max(np.abs(artifact_scaled)) / (np.max(np.abs(clean)) + EPS)
    rms_ratio = rms(artifact_scaled) / (rms(clean) + EPS)
    cc = safe_cc(clean, noisy)

    return {
        "clean": clean.astype(np.float32),
        "artifact": artifact_scaled.astype(np.float32),
        "noisy": noisy.astype(np.float32),
        "cc": float(cc),
        "effective_snr": float(eff_snr),
        "peak_ratio": float(peak_ratio),
        "rms_ratio": float(rms_ratio),
    }


def load_arrays(file_path: Path, noise_type: str):
    eeg = as_2d(np.load(file_path / "EEG_all_epochs.npy", allow_pickle=True), "EEG")

    if noise_type.upper() == "EOG":
        noise = as_2d(np.load(file_path / "EOG_all_epochs.npy", allow_pickle=True), "EOG")
    elif noise_type.upper() == "EMG":
        # Prefer 512Hz files if present, following some public EEGDenoiseNet code.
        eeg_512 = file_path / "EEG_all_epochs_512hz.npy"
        emg_512 = file_path / "EMG_all_epochs_512hz.npy"
        if eeg_512.exists() and emg_512.exists():
            eeg = as_2d(np.load(eeg_512, allow_pickle=True), "EEG_512hz")
            noise = as_2d(np.load(emg_512, allow_pickle=True), "EMG_512hz")
        else:
            noise = as_2d(np.load(file_path / "EMG_all_epochs.npy", allow_pickle=True), "EMG")
    else:
        raise ValueError("noise_type must be EOG or EMG")

    return eeg, noise


def plot_examples(results, out_path: Path, title: str, max_examples: int = 12):
    n = min(len(results), max_examples)
    fig, axes = plt.subplots(n, 1, figsize=(14, 2.2 * n), sharex=True)

    if n == 1:
        axes = [axes]

    for i in range(n):
        r = results[i]
        ax = axes[i]
        t = np.arange(len(r["clean"]))

        ax.plot(t, r["clean"], linewidth=1.0, label="Clean")
        ax.plot(t, r["noisy"], linewidth=0.8, alpha=0.85, label="Noisy")
        ax.plot(t, r["artifact"], linewidth=0.7, alpha=0.65, label="Scaled artifact")

        ax.set_title(
            f"Example {i} | Noisy CC={r['cc']:.3f} | "
            f"effSNR={r['effective_snr']:.2f} dB | "
            f"peakRatio={r['peak_ratio']:.2f}",
            fontsize=10,
        )
        ax.grid(True, linewidth=0.3, alpha=0.4)
        if i == 0:
            ax.legend(loc="upper right", fontsize=9)

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_hist(values, name: str, out_path: Path, title: str):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(values, bins=50)
    ax.set_title(title)
    ax.set_xlabel(name)
    ax.set_ylabel("Count")
    ax.grid(True, linewidth=0.3, alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def print_summary(name: str, x: np.ndarray):
    print(f"{name}: {np.percentile(x, [0, 1, 5, 25, 50, 75, 95, 99, 100])}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file_path", type=str, required=True)
    parser.add_argument("--noise_type", type=str, default="EMG", choices=["EOG", "EMG"])
    parser.add_argument("--snr_db", type=float, default=-7.0)
    parser.add_argument("--num_examples", type=int, default=12)
    parser.add_argument("--num_stats", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="./vis_eegd_generation")
    args = parser.parse_args()

    file_path = Path(args.file_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    eeg, noise = load_arrays(file_path, args.noise_type)

    print("=" * 70)
    print("Visualizing EEGDenoiseNet generation")
    print(f"file_path: {file_path}")
    print(f"noise_type: {args.noise_type}")
    print(f"snr_db: {args.snr_db}")
    print(f"EEG shape: {eeg.shape}")
    print(f"Noise shape: {noise.shape}")
    print("=" * 70)

    n_stats = min(args.num_stats, max(len(eeg), len(noise)))
    results = []

    for _ in range(n_stats):
        i = int(rng.integers(0, len(eeg)))
        j = int(rng.integers(0, len(noise)))
        results.append(mix_github_style(eeg[i], noise[j], args.snr_db))

    cc = np.array([r["cc"] for r in results], dtype=np.float32)
    eff_snr = np.array([r["effective_snr"] for r in results], dtype=np.float32)
    peak_ratio = np.array([r["peak_ratio"] for r in results], dtype=np.float32)
    rms_ratio = np.array([r["rms_ratio"] for r in results], dtype=np.float32)

    print_summary("Noisy CC", cc)
    print_summary("Effective SNR", eff_snr)
    print_summary("Artifact peak / clean peak", peak_ratio)
    print_summary("Artifact RMS / clean RMS", rms_ratio)

    # Pick examples across difficulty: low CC, median, and random samples.
    order = np.argsort(cc)
    chosen_idx = []
    chosen_idx.extend(order[: max(2, args.num_examples // 3)].tolist())
    q_mid = order[len(order) // 2 - max(1, args.num_examples // 6): len(order) // 2 + max(1, args.num_examples // 6)]
    chosen_idx.extend(q_mid.tolist())
    chosen_idx.extend(rng.choice(len(results), size=args.num_examples, replace=False).tolist())

    # Deduplicate and limit.
    seen = set()
    chosen = []
    for idx in chosen_idx:
        if idx not in seen:
            chosen.append(results[int(idx)])
            seen.add(idx)
        if len(chosen) >= args.num_examples:
            break

    base = f"{args.noise_type}_snr{args.snr_db:g}".replace("-", "minus").replace(".", "p")
    plot_examples(
        chosen,
        out_dir / f"{base}_waveforms.png",
        title=f"{args.noise_type} generated samples at {args.snr_db:g} dB",
        max_examples=args.num_examples,
    )
    plot_hist(cc, "Noisy CC", out_dir / f"{base}_noisy_cc_hist.png", f"{args.noise_type} noisy CC at {args.snr_db:g} dB")
    plot_hist(peak_ratio, "Artifact peak / clean peak", out_dir / f"{base}_peak_ratio_hist.png", f"{args.noise_type} local peak dominance at {args.snr_db:g} dB")
    plot_hist(rms_ratio, "Artifact RMS / clean RMS", out_dir / f"{base}_rms_ratio_hist.png", f"{args.noise_type} RMS dominance at {args.snr_db:g} dB")

    print("=" * 70)
    print("Saved:")
    print(out_dir / f"{base}_waveforms.png")
    print(out_dir / f"{base}_noisy_cc_hist.png")
    print(out_dir / f"{base}_peak_ratio_hist.png")
    print(out_dir / f"{base}_rms_ratio_hist.png")
    print("=" * 70)


if __name__ == "__main__":
    main()
