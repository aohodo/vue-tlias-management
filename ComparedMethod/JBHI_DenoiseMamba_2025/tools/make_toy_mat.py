from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import scipy.io


def make_record(channels: int, samples: int, fs: int, rng: np.random.Generator):
    t = np.arange(samples) / fs
    clean = []
    for c in range(channels):
        alpha = np.sin(2 * np.pi * (8 + 0.2 * c) * t + rng.uniform(0, 2*np.pi))
        beta = 0.4 * np.sin(2 * np.pi * (18 + 0.1 * c) * t + rng.uniform(0, 2*np.pi))
        theta = 0.3 * np.sin(2 * np.pi * (5 + 0.05 * c) * t + rng.uniform(0, 2*np.pi))
        clean.append(alpha + beta + theta + 0.05 * rng.standard_normal(samples))
    clean = np.asarray(clean, dtype=np.float32)
    eog = 2.0 * np.sin(2 * np.pi * 1.0 * t + rng.uniform(0, 2*np.pi))
    eog += 0.5 * np.sign(np.sin(2 * np.pi * 0.35 * t))
    mixing = rng.uniform(0.05, 0.4, size=(channels, 1)).astype(np.float32)
    noisy = clean + mixing * eog[None, :].astype(np.float32) + 0.08 * rng.standard_normal(clean.shape).astype(np.float32)
    return clean.astype(np.float32), noisy.astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="./data/SSED_multi_channel")
    parser.add_argument("--records", type=int, default=54)
    parser.add_argument("--channels", type=int, default=19)
    parser.add_argument("--original_fs", type=int, default=200)
    parser.add_argument("--duration_sec", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    samples = int(args.original_fs * args.duration_sec)
    pure, contaminated = {}, {}
    for i in range(1, args.records + 1):
        clean, noisy = make_record(args.channels, samples, args.original_fs, rng)
        pure[f"sim{i}_resampled"] = clean
        contaminated[f"sim{i}_con"] = noisy
    scipy.io.savemat(out_dir / "Pure_Data.mat", pure)
    scipy.io.savemat(out_dir / "Contaminated_Data.mat", contaminated)
    print("saved", out_dir / "Pure_Data.mat", out_dir / "Contaminated_Data.mat")


if __name__ == "__main__":
    main()
