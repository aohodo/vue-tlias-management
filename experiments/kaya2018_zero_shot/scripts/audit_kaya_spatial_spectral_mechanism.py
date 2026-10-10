#!/usr/bin/env python3
"""Spatial-spectral audit for Kaya2018 zero-shot CEDAR outputs.

This audit deliberately separates two questions:
1. Artifact suppression: frontal low-frequency EOG proxies and lateral
   high-frequency EMG proxies.
2. Neural preservation: central mu/beta activity and detrended mu peaks.

It operates on physical-scale continuous signals stored in the zero-shot NPZs.
No independently normalized windows are used.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, Iterable, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import coherence, find_peaks, welch


FS = 256
CHANNELS = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz",
]
SIGNALS = {
    "raw": "processed_input_v",
    "direct": "direct_ola_centered_v",
    "sample": "sample_ola_centered_v",
}
BANDS = {
    "delta_0p5_4": (0.5, 4.0),
    "theta_4_8": (4.0, 8.0),
    "mu_8_12": (8.0, 12.0),
    "beta_13_30": (13.0, 30.0),
    "low_beta_13_20": (13.0, 20.0),
    "high_beta_20_30": (20.0, 30.0),
    "emg_20_40": (20.0, 40.0),
    "high_30_40": (30.0, 40.0),
    "full_0p5_40": (0.5, 40.0),
}
GROUPS = {
    "eog_frontal": ["Fp1", "Fp2", "F7", "F8"],
    "emg_lateral": ["F7", "F8", "T3", "T4", "T5", "T6"],
    "mi_central": ["C3", "C4", "Cz"],
    "posterior_alpha": ["P3", "P4", "O1", "O2", "Pz"],
    "all_channels": CHANNELS,
}
EPS = np.finfo(np.float64).tiny


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit whether CEDAR attenuation occurs in plausible channels/bands."
    )
    parser.add_argument("--subjects", nargs="+", type=int, default=list(range(1, 8)))
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--fs", type=float, default=FS)
    parser.add_argument("--nperseg", type=int, default=1024)
    parser.add_argument(
        "--mu-prominence-db",
        type=float,
        default=0.5,
        help="Minimum 1/f-detrended mu peak prominence in dB.",
    )
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument(
        "--no-zip",
        action="store_true",
        help="Do not create the final shareable ZIP bundle.",
    )
    return parser.parse_args()


def discover_project_root(script: Path) -> Path:
    for parent in (script.parent, *script.parents):
        candidate = parent / "experiments" / "kaya2018_zero_shot"
        if candidate.is_dir():
            return parent
    raise RuntimeError(
        "Cannot discover project root. Pass --project-root or explicit --input-dir."
    )


def resolve_dirs(args: argparse.Namespace) -> Tuple[Path, Path]:
    if args.input_dir is not None:
        input_dir = args.input_dir.resolve()
    else:
        root = args.project_root.resolve() if args.project_root else discover_project_root(Path(__file__).resolve())
        input_dir = root / "experiments" / "kaya2018_zero_shot" / "outputs" / "zero_shot_epoch80"
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else input_dir / "spatial_spectral_mechanism_audit"
    )
    return input_dir, output_dir


def load_subject(input_dir: Path, subject: int) -> Dict[str, np.ndarray]:
    path = input_dir / f"sub{subject}_run0_epoch80_0_full.npz"
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as archive:
        missing = [key for key in SIGNALS.values() if key not in archive]
        if missing:
            raise KeyError(f"{path.name}: missing keys {missing}")
        signals = {name: np.asarray(archive[key]) for name, key in SIGNALS.items()}
    lengths = set()
    for name, array in signals.items():
        if array.ndim != 2 or array.shape[0] != len(CHANNELS):
            raise RuntimeError(f"sub{subject} {name}: expected [19, T], got {array.shape}")
        if not np.all(np.isfinite(array)):
            raise RuntimeError(f"sub{subject} {name}: contains NaN or infinity")
        lengths.add(array.shape[1])
    if len(lengths) != 1:
        raise RuntimeError(f"sub{subject}: signal length mismatch")
    return signals


def compute_psd(x: np.ndarray, fs: float, nperseg: int) -> Tuple[np.ndarray, np.ndarray]:
    segment = min(int(nperseg), int(x.size))
    if segment < 16:
        raise RuntimeError(f"Signal is too short for PSD: {x.size} samples")
    f, p = welch(
        np.asarray(x, dtype=np.float64),
        fs=fs,
        nperseg=segment,
        noverlap=segment // 2,
        detrend="constant",
        scaling="density",
        average="median",
    )
    mask = (f >= 0.5) & (f <= 40.0)
    return f[mask], p[mask]


def compute_coherence(
    x: np.ndarray, y: np.ndarray, fs: float, nperseg: int
) -> Tuple[np.ndarray, np.ndarray]:
    segment = min(int(nperseg), int(x.size), int(y.size))
    f, cxy = coherence(
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
        fs=fs,
        nperseg=segment,
        noverlap=segment // 2,
        detrend="constant",
    )
    mask = (f >= 0.5) & (f <= 40.0)
    return f[mask], cxy[mask]


def band_mask(f: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (f >= lo) & (f <= hi)


def integrate_band(f: np.ndarray, p: np.ndarray, lo: float, hi: float) -> float:
    mask = band_mask(f, lo, hi)
    if np.count_nonzero(mask) < 2:
        return np.nan
    return float(np.trapz(p[mask], f[mask]))


def mean_band(f: np.ndarray, value: np.ndarray, lo: float, hi: float) -> float:
    mask = band_mask(f, lo, hi)
    return float(np.nanmean(value[mask])) if np.any(mask) else np.nan


def detrended_mu_peak(
    f: np.ndarray, p: np.ndarray, min_prominence_db: float
) -> Dict[str, object]:
    """Detect an interior 8-12 Hz peak after removing an aperiodic log-log fit."""
    p_db = 10.0 * np.log10(np.maximum(p, EPS))
    fit_mask = (f >= 3.0) & (f <= 30.0) & ~((f >= 7.0) & (f <= 13.0))
    mu_mask = (f >= 8.0) & (f <= 12.0)
    if np.count_nonzero(fit_mask) < 8 or np.count_nonzero(mu_mask) < 3:
        return {
            "mu_peak_detected": False,
            "mu_peak_hz": np.nan,
            "mu_peak_prominence_db": np.nan,
            "mu_peak_above_aperiodic_db": np.nan,
        }
    slope, intercept = np.polyfit(np.log10(f[fit_mask]), p_db[fit_mask], 1)
    residual_db = p_db - (slope * np.log10(f) + intercept)
    mu_f = f[mu_mask]
    mu_residual = residual_db[mu_mask]
    peaks, properties = find_peaks(mu_residual, prominence=min_prominence_db)
    if peaks.size == 0:
        return {
            "mu_peak_detected": False,
            "mu_peak_hz": np.nan,
            "mu_peak_prominence_db": np.nan,
            "mu_peak_above_aperiodic_db": float(np.max(mu_residual)),
        }
    selected = int(np.argmax(properties["prominences"]))
    peak_index = int(peaks[selected])
    return {
        "mu_peak_detected": True,
        "mu_peak_hz": float(mu_f[peak_index]),
        "mu_peak_prominence_db": float(properties["prominences"][selected]),
        "mu_peak_above_aperiodic_db": float(mu_residual[peak_index]),
    }


def channel_groups(channel: str) -> Iterable[str]:
    for group, members in GROUPS.items():
        if channel in members:
            yield group


def analyse_subject(
    subject: int,
    signals: Dict[str, np.ndarray],
    fs: float,
    nperseg: int,
    min_mu_prominence_db: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    band_rows = []
    curve_rows = []
    peak_rows = []
    time_rows = []

    raw_all = np.asarray(signals["raw"], dtype=np.float64)
    for den_name in ("direct", "sample"):
        den_all = np.asarray(signals[den_name], dtype=np.float64)
        raw_std = float(np.std(raw_all))
        den_std = float(np.std(den_all))
        raw_rms = float(np.sqrt(np.mean(raw_all * raw_all)))
        den_rms = float(np.sqrt(np.mean(den_all * den_all)))
        time_rows.append(
            {
                "subject": subject,
                "channel": "ALL19",
                "comparison": f"raw_vs_{den_name}",
                "raw_std_v": raw_std,
                "den_std_v": den_std,
                "std_ratio": den_std / raw_std,
                "power_ratio_from_std": (den_std / raw_std) ** 2,
                "raw_rms_v": raw_rms,
                "den_rms_v": den_rms,
                "rms_ratio": den_rms / raw_rms,
                "pearson_r": float(np.corrcoef(raw_all.ravel(), den_all.ravel())[0, 1]),
            }
        )

    for channel_index, channel in enumerate(CHANNELS):
        cache = {
            name: compute_psd(array[channel_index], fs, nperseg)
            for name, array in signals.items()
        }
        for signal_name, (f, p) in cache.items():
            peak_rows.append(
                {
                    "subject": subject,
                    "channel": channel,
                    "signal": signal_name,
                    **detrended_mu_peak(f, p, min_mu_prominence_db),
                }
            )

        raw = np.asarray(signals["raw"][channel_index], dtype=np.float64)
        raw_f, raw_p = cache["raw"]
        for den_name in ("direct", "sample"):
            den = np.asarray(signals[den_name][channel_index], dtype=np.float64)
            den_f, den_p = cache[den_name]
            if not np.array_equal(raw_f, den_f):
                raise RuntimeError(f"sub{subject} {channel}: PSD frequency mismatch")
            residual_f, residual_p = compute_psd(raw - den, fs, nperseg)
            coh_f, coh = compute_coherence(raw, den, fs, nperseg)
            comparison = f"raw_vs_{den_name}"

            raw_std = float(np.std(raw))
            den_std = float(np.std(den))
            time_rows.append(
                {
                    "subject": subject,
                    "channel": channel,
                    "comparison": comparison,
                    "raw_std_v": raw_std,
                    "den_std_v": den_std,
                    "std_ratio": den_std / raw_std,
                    "power_ratio_from_std": (den_std / raw_std) ** 2,
                    "raw_rms_v": float(np.sqrt(np.mean(raw * raw))),
                    "den_rms_v": float(np.sqrt(np.mean(den * den))),
                    "rms_ratio": float(np.sqrt(np.mean(den * den)) / np.sqrt(np.mean(raw * raw))),
                    "pearson_r": float(np.corrcoef(raw, den)[0, 1]),
                }
            )

            gain_db = 10.0 * np.log10(np.maximum(den_p, EPS) / np.maximum(raw_p, EPS))
            for frequency, gain in zip(raw_f, gain_db):
                curve_rows.append(
                    {
                        "subject": subject,
                        "channel": channel,
                        "comparison": comparison,
                        "frequency_hz": float(frequency),
                        "psd_gain_db": float(gain),
                    }
                )

            for band, (lo, hi) in BANDS.items():
                raw_power = integrate_band(raw_f, raw_p, lo, hi)
                den_power = integrate_band(den_f, den_p, lo, hi)
                residual_power = integrate_band(residual_f, residual_p, lo, hi)
                ratio = den_power / raw_power
                for group in channel_groups(channel):
                    band_rows.append(
                        {
                            "subject": subject,
                            "channel": channel,
                            "channel_group": group,
                            "comparison": comparison,
                            "band": band,
                            "raw_band_power_v2": raw_power,
                            "den_band_power_v2": den_power,
                            "den_over_raw_ratio": ratio,
                            "gain_db": 10.0 * np.log10(max(ratio, EPS)),
                            "signed_power_change_ratio": ratio - 1.0,
                            "residual_band_power_v2": residual_power,
                            "residual_over_raw_ratio": residual_power / raw_power,
                            "mean_magnitude_squared_coherence": mean_band(coh_f, coh, lo, hi),
                        }
                    )

    return (
        pd.DataFrame(band_rows),
        pd.DataFrame(curve_rows),
        pd.DataFrame(peak_rows),
        pd.DataFrame(time_rows),
    )


def peak_preservation_table(peaks: pd.DataFrame) -> pd.DataFrame:
    raw = peaks[peaks.signal == "raw"].drop(columns="signal").rename(
        columns={column: f"raw_{column}" for column in peaks.columns if column not in ("subject", "channel", "signal")}
    )
    frames = []
    for den_name in ("direct", "sample"):
        den = peaks[peaks.signal == den_name].drop(columns="signal").rename(
            columns={column: f"den_{column}" for column in peaks.columns if column not in ("subject", "channel", "signal")}
        )
        merged = raw.merge(den, on=["subject", "channel"], validate="one_to_one")
        merged.insert(2, "comparison", f"raw_vs_{den_name}")
        both = merged.raw_mu_peak_detected & merged.den_mu_peak_detected
        merged["both_detected"] = both
        merged["mu_peak_shift_hz"] = np.where(
            both, merged.den_mu_peak_hz - merged.raw_mu_peak_hz, np.nan
        )
        merged["abs_mu_peak_shift_hz"] = np.abs(merged.mu_peak_shift_hz)
        frames.append(merged)
    return pd.concat(frames, ignore_index=True)


def save_heatmap(table: pd.DataFrame, title: str, path: Path) -> None:
    channel_order = [channel for channel in CHANNELS if channel in table.channel.unique()]
    band_order = [band for band in BANDS if band in table.band.unique()]
    matrix = table.pivot_table(index="channel", columns="band", values="gain_db", aggfunc="median")
    matrix = matrix.reindex(index=channel_order, columns=band_order)
    finite = np.abs(matrix.to_numpy()[np.isfinite(matrix.to_numpy())])
    limit = max(1.0, float(np.percentile(finite, 95))) if finite.size else 1.0
    limit = min(limit, 8.0)
    fig, ax = plt.subplots(figsize=(12, 7), dpi=160)
    image = ax.imshow(matrix.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set_xticks(np.arange(len(band_order)), labels=band_order, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(channel_order)), labels=channel_order)
    ax.set_title(title)
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Denoised / RAW PSD gain (dB)")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_group_gain_plot(curves: pd.DataFrame, comparison: str, path: Path) -> None:
    subset = curves[curves.comparison == comparison]
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=160)
    colors = {
        "eog_frontal": "tab:red",
        "emg_lateral": "tab:orange",
        "mi_central": "tab:blue",
        "posterior_alpha": "tab:green",
    }
    for group in ("eog_frontal", "emg_lateral", "mi_central", "posterior_alpha"):
        members = GROUPS[group]
        group_data = subset[subset.channel.isin(members)]
        summary = group_data.groupby("frequency_hz").psd_gain_db.agg(
            median="median", q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75)
        ).reset_index()
        ax.plot(summary.frequency_hz, summary["median"], label=group, color=colors[group])
        ax.fill_between(
            summary.frequency_hz,
            summary.q25,
            summary.q75,
            color=colors[group],
            alpha=0.13,
        )
    ax.axhline(0.0, color="black", linestyle=":", linewidth=1)
    ax.axvspan(0.5, 8.0, color="tab:red", alpha=0.05)
    ax.axvspan(8.0, 12.0, color="tab:blue", alpha=0.06)
    ax.axvspan(20.0, 40.0, color="tab:orange", alpha=0.04)
    ax.set_xlim(0.5, 40.0)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Denoised / RAW PSD gain (dB)")
    ax.set_title(f"Cohort spatial-spectral gain: {comparison}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def median_metric(
    bands: pd.DataFrame, comparison: str, group: str, band_names: Iterable[str], column: str
) -> float:
    subset = bands[
        (bands.comparison == comparison)
        & (bands.channel_group == group)
        & (bands.band.isin(list(band_names)))
    ]
    return float(subset[column].median()) if not subset.empty else np.nan


def build_text_report(
    bands: pd.DataFrame,
    time_metrics: pd.DataFrame,
    peak_preservation: pd.DataFrame,
) -> str:
    lines = [
        "Kaya2018 CEDAR spatial-spectral mechanism audit",
        "Physical-scale continuous signals; cohort values are subject/channel medians.",
        "Residual power is not a removed-power fraction because denoised and residual signals are not orthogonal.",
        "",
    ]
    for comparison in ("raw_vs_direct", "raw_vs_sample"):
        overall = time_metrics[
            (time_metrics.comparison == comparison) & (time_metrics.channel == "ALL19")
        ]
        std_ratio = float(overall.std_ratio.median())
        power_ratio = float(overall.power_ratio_from_std.median())
        eog_low = median_metric(
            bands, comparison, "eog_frontal", ["delta_0p5_4", "theta_4_8"], "gain_db"
        )
        emg_high = median_metric(bands, comparison, "emg_lateral", ["emg_20_40"], "gain_db")
        central_mu = median_metric(bands, comparison, "mi_central", ["mu_8_12"], "gain_db")
        central_beta = median_metric(bands, comparison, "mi_central", ["beta_13_30"], "gain_db")
        peak_subset = peak_preservation[
            (peak_preservation.comparison == comparison)
            & (peak_preservation.channel.isin(GROUPS["mi_central"]))
        ]
        raw_rate = float(peak_subset.raw_mu_peak_detected.mean())
        den_rate = float(peak_subset.den_mu_peak_detected.mean())
        shift = float(peak_subset.abs_mu_peak_shift_hz.median())
        lines.extend(
            [
                comparison,
                f"  whole-record std ratio: {std_ratio:.4f}; variance ratio: {power_ratio:.4f}",
                f"  frontal 0.5-8 Hz median gain: {eog_low:+.3f} dB",
                f"  lateral 20-40 Hz median gain: {emg_high:+.3f} dB",
                f"  central mu median gain: {central_mu:+.3f} dB",
                f"  central beta median gain: {central_beta:+.3f} dB",
                f"  central detrended mu-peak detection: RAW {raw_rate:.1%}, denoised {den_rate:.1%}",
                f"  median absolute mu-peak shift when both exist: {shift:.3f} Hz",
                "  descriptive checks (0.5 dB is an audit flag, not a clinical threshold):",
                f"    EOG-proxy low-frequency suppression: {'YES' if eog_low < -0.5 else 'NO'}",
                f"    EMG-proxy high-frequency suppression: {'YES' if emg_high < -0.5 else 'NO'}",
                f"    central mu within +/-0.5 dB: {'YES' if abs(central_mu) <= 0.5 else 'NO'}",
                f"    central beta within +/-0.5 dB: {'YES' if abs(central_beta) <= 0.5 else 'NO'}",
                "",
            ]
        )
    lines.append(
        "Interpret attenuation as artifact removal only when it is concentrated in plausible artifact channels/bands while central neural bands remain stable."
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    input_dir, output_dir = resolve_dirs(args)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Input:  {input_dir}")
    print(f"Output: {output_dir}")

    band_frames = []
    curve_frames = []
    peak_frames = []
    time_frames = []
    for subject in args.subjects:
        print("\n" + "=" * 88)
        print(f"SUBJECT {subject}")
        print("=" * 88)
        signals = load_subject(input_dir, subject)
        bands, curves, peaks, time_metrics = analyse_subject(
            subject,
            signals,
            args.fs,
            args.nperseg,
            args.mu_prominence_db,
        )
        band_frames.append(bands)
        curve_frames.append(curves)
        peak_frames.append(peaks)
        time_frames.append(time_metrics)
        if not args.skip_plots:
            for comparison in ("raw_vs_direct", "raw_vs_sample"):
                save_heatmap(
                    bands[
                        (bands.comparison == comparison)
                        & (bands.channel_group == "all_channels")
                    ],
                    f"sub-{subject}: {comparison}",
                    output_dir / f"sub{subject}_{comparison}_band_gain_heatmap.png",
                )
        del signals

    band_table = pd.concat(band_frames, ignore_index=True)
    curve_table = pd.concat(curve_frames, ignore_index=True)
    peak_table = pd.concat(peak_frames, ignore_index=True)
    time_table = pd.concat(time_frames, ignore_index=True)
    peak_preservation = peak_preservation_table(peak_table)

    cohort_band = band_table.groupby(
        ["channel_group", "channel", "comparison", "band"], as_index=False
    ).agg(
        gain_db_median=("gain_db", "median"),
        gain_db_q25=("gain_db", lambda x: x.quantile(0.25)),
        gain_db_q75=("gain_db", lambda x: x.quantile(0.75)),
        den_over_raw_ratio_median=("den_over_raw_ratio", "median"),
        residual_over_raw_ratio_median=("residual_over_raw_ratio", "median"),
        coherence_median=("mean_magnitude_squared_coherence", "median"),
    )
    group_summary = band_table.groupby(
        ["channel_group", "comparison", "band"], as_index=False
    ).agg(
        n=("gain_db", "size"),
        gain_db_median=("gain_db", "median"),
        gain_db_q25=("gain_db", lambda x: x.quantile(0.25)),
        gain_db_q75=("gain_db", lambda x: x.quantile(0.75)),
        den_over_raw_ratio_median=("den_over_raw_ratio", "median"),
        coherence_median=("mean_magnitude_squared_coherence", "median"),
    )

    band_table.to_csv(output_dir / "kaya_spatial_spectral_band_metrics.csv", index=False)
    cohort_band.to_csv(output_dir / "kaya_spatial_spectral_channel_summary.csv", index=False)
    group_summary.to_csv(output_dir / "kaya_spatial_spectral_group_summary.csv", index=False)
    curve_table.to_csv(output_dir / "kaya_spatial_spectral_psd_gain_curves.csv", index=False)
    peak_table.to_csv(output_dir / "kaya_detrended_mu_peaks.csv", index=False)
    peak_preservation.to_csv(output_dir / "kaya_detrended_mu_peak_preservation.csv", index=False)
    time_table.to_csv(output_dir / "kaya_channel_time_domain_scale.csv", index=False)

    report = build_text_report(band_table, time_table, peak_preservation)
    (output_dir / "kaya_spatial_spectral_audit_summary.txt").write_text(report, encoding="utf-8")

    config = {
        "subjects": args.subjects,
        "sampling_rate_hz": args.fs,
        "welch_nperseg": args.nperseg,
        "mu_peak_min_prominence_db": args.mu_prominence_db,
        "input_directory": str(input_dir),
        "output_directory": str(output_dir),
        "signal_keys": SIGNALS,
        "channels": CHANNELS,
        "bands_hz": BANDS,
        "channel_groups": GROUPS,
    }
    (output_dir / "audit_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    shutil.copy2(Path(__file__).resolve(), output_dir / Path(__file__).name)

    if not args.skip_plots:
        for comparison in ("raw_vs_direct", "raw_vs_sample"):
            save_heatmap(
                band_table[
                    (band_table.comparison == comparison)
                    & (band_table.channel_group == "all_channels")
                ],
                f"Cohort median: {comparison}",
                output_dir / f"cohort_{comparison}_band_gain_heatmap.png",
            )
            save_group_gain_plot(
                curve_table,
                comparison,
                output_dir / f"cohort_{comparison}_group_psd_gain.png",
            )

    print("\n" + report)
    print(f"Saved to: {output_dir}")
    if not args.no_zip:
        archive_base = input_dir / "kaya_spatial_spectral_audit_bundle"
        archive_path = Path(
            shutil.make_archive(
                str(archive_base),
                "zip",
                root_dir=output_dir.parent,
                base_dir=output_dir.name,
            )
        )
        print(f"Share this ZIP for analysis: {archive_path}")


if __name__ == "__main__":
    main()
