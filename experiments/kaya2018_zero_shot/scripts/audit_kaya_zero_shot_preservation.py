from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[3]

OUT_DIR = (
    ROOT
    / "experiments"
    / "kaya2018_zero_shot"
    / "outputs"
    / "zero_shot_epoch80"
)

INPUT_CSV = OUT_DIR / "sub1_run0_epoch80_0_full_mi_audit.csv"
OUTPUT_CSV = OUT_DIR / "sub1_run0_epoch80_0_full_preservation_stats.csv"
OUTPUT_TXT = OUT_DIR / "sub1_run0_epoch80_0_full_preservation_stats.txt"

SIGNALS = ("direct", "sample")
CONDITIONS = ("left_hand", "right_hand")
BANDS = ("mu", "beta")


def finite_pair(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    mask = np.isfinite(x) & np.isfinite(y)

    return x[mask], y[mask]


def lateralization(frame, condition, band):
    c3 = frame[f"C3_{band}_db"].to_numpy(dtype=np.float64)
    c4 = frame[f"C4_{band}_db"].to_numpy(dtype=np.float64)

    if condition == "left_hand":
        # Expected contralateral direction: C4 < C3, so negative.
        return c4 - c3

    if condition == "right_hand":
        # Expected contralateral direction: C3 < C4, so negative.
        return c3 - c4

    raise ValueError(condition)


def correlation_metrics(x, y):
    x, y = finite_pair(x, y)

    if len(x) < 3:
        return {
            "n": len(x),
            "spearman_rho": np.nan,
            "spearman_p": np.nan,
            "pearson_r": np.nan,
            "pearson_p": np.nan,
        }

    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return {
            "n": len(x),
            "spearman_rho": np.nan,
            "spearman_p": np.nan,
            "pearson_r": np.nan,
            "pearson_p": np.nan,
        }

    rho, rho_p = spearmanr(x, y)
    r, r_p = pearsonr(x, y)

    return {
        "n": len(x),
        "spearman_rho": float(rho),
        "spearman_p": float(rho_p),
        "pearson_r": float(r),
        "pearson_p": float(r_p),
    }


def sign_metrics(raw_lat, den_lat):
    raw_lat, den_lat = finite_pair(raw_lat, den_lat)

    if len(raw_lat) == 0:
        return {
            "sign_agreement": np.nan,
            "sign_flip_rate": np.nan,
            "raw_expected_n": 0,
            "expected_direction_retention": np.nan,
            "raw_opposite_n": 0,
            "opposite_to_expected_rate": np.nan,
        }

    raw_sign = np.sign(raw_lat)
    den_sign = np.sign(den_lat)

    sign_agreement = float(np.mean(raw_sign == den_sign))
    sign_flip_rate = float(np.mean(raw_sign != den_sign))

    raw_expected = raw_lat < 0
    raw_opposite = raw_lat > 0

    if np.any(raw_expected):
        expected_direction_retention = float(
            np.mean(den_lat[raw_expected] < 0)
        )
    else:
        expected_direction_retention = np.nan

    if np.any(raw_opposite):
        opposite_to_expected_rate = float(
            np.mean(den_lat[raw_opposite] < 0)
        )
    else:
        opposite_to_expected_rate = np.nan

    return {
        "sign_agreement": sign_agreement,
        "sign_flip_rate": sign_flip_rate,
        "raw_expected_n": int(np.sum(raw_expected)),
        "expected_direction_retention": expected_direction_retention,
        "raw_opposite_n": int(np.sum(raw_opposite)),
        "opposite_to_expected_rate": opposite_to_expected_rate,
    }


def aligned_condition_frames(df, den_signal, condition):
    raw = (
        df[
            (df["signal"] == "raw")
            & (df["condition"] == condition)
        ]
        .copy()
        .set_index("event_index")
        .sort_index()
    )

    den = (
        df[
            (df["signal"] == den_signal)
            & (df["condition"] == condition)
        ]
        .copy()
        .set_index("event_index")
        .sort_index()
    )

    common = raw.index.intersection(den.index)

    raw = raw.loc[common]
    den = den.loc[common]

    if len(raw) == 0:
        raise RuntimeError(
            f"No aligned trials for signal={den_signal}, condition={condition}"
        )

    return raw, den


def main():
    df = pd.read_csv(INPUT_CSV)

    required = {
        "signal",
        "condition",
        "event_index",
        "C3_mu_db",
        "C4_mu_db",
        "C3_beta_db",
        "C4_beta_db",
    }

    missing = sorted(required - set(df.columns))
    if missing:
        raise RuntimeError(f"Missing columns: {missing}")

    rows = []

    print("=" * 104)
    print("KAYA2018 SUB-1: RAW ↔ DENOISED MI PRESERVATION")
    print("Lateralization is trial-level and negative means expected contralateral direction.")
    print("=" * 104)

    for den_signal in SIGNALS:
        print()
        print("#" * 104)
        print(f"RAW ↔ {den_signal.upper()}")
        print("#" * 104)

        for condition in CONDITIONS:
            raw, den = aligned_condition_frames(
                df,
                den_signal,
                condition,
            )

            print()
            print(condition)

            for band in BANDS:
                raw_lat = lateralization(
                    raw,
                    condition,
                    band,
                )
                den_lat = lateralization(
                    den,
                    condition,
                    band,
                )

                corr = correlation_metrics(
                    raw_lat,
                    den_lat,
                )
                signs = sign_metrics(
                    raw_lat,
                    den_lat,
                )

                rows.append(
                    {
                        "comparison": f"raw_vs_{den_signal}",
                        "condition": condition,
                        "band": band,
                        "feature": "lateralization",
                        **corr,
                        **signs,
                    }
                )

                print(
                    f"{band.upper():4s} lateralization | "
                    f"n={corr['n']:3d} | "
                    f"Spearman={corr['spearman_rho']:+.3f} | "
                    f"Pearson={corr['pearson_r']:+.3f} | "
                    f"sign agree={signs['sign_agreement']:.3f} | "
                    f"retain raw-expected={signs['expected_direction_retention']:.3f} | "
                    f"raw-opposite→expected={signs['opposite_to_expected_rate']:.3f}"
                )

                # Also track channel-wise ERD/ERS preservation.
                for channel in ("C3", "C4"):
                    raw_feature = raw[
                        f"{channel}_{band}_db"
                    ].to_numpy(dtype=np.float64)

                    den_feature = den[
                        f"{channel}_{band}_db"
                    ].to_numpy(dtype=np.float64)

                    ch_corr = correlation_metrics(
                        raw_feature,
                        den_feature,
                    )

                    rows.append(
                        {
                            "comparison": f"raw_vs_{den_signal}",
                            "condition": condition,
                            "band": band,
                            "feature": f"{channel}_erd_ers",
                            **ch_corr,
                            "sign_agreement": np.nan,
                            "sign_flip_rate": np.nan,
                            "raw_expected_n": np.nan,
                            "expected_direction_retention": np.nan,
                            "raw_opposite_n": np.nan,
                            "opposite_to_expected_rate": np.nan,
                        }
                    )

                    print(
                        f"     {channel} ERD/ERS     | "
                        f"Spearman={ch_corr['spearman_rho']:+.3f} | "
                        f"Pearson={ch_corr['pearson_r']:+.3f}"
                    )

    out = pd.DataFrame(rows)
    out.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    notes = [
        "KAYA2018 SUB-1 RAW ↔ DENOISED MI PRESERVATION",
        "",
        "Definitions:",
        "- left-hand lateralization = C4 - C3",
        "- right-hand lateralization = C3 - C4",
        "- negative lateralization = expected contralateral direction",
        "- sign_agreement = raw and denoised trial-level lateralization have the same sign",
        "- expected_direction_retention = among trials already negative in RAW, fraction still negative after denoising",
        "- opposite_to_expected_rate = among RAW-positive trials, fraction becoming negative after denoising",
        "",
        "Interpretation:",
        "- high correlation + high sign agreement: strong preservation",
        "- lower correlation but improved downstream classification: possible task-relevant transformation/enhancement",
        "- high opposite_to_expected_rate with weak RAW↔denoised correlation: investigate model-induced spatial bias",
        "- do not treat any single threshold as a pass/fail criterion before cross-subject analysis",
        "",
        out.to_string(index=False),
    ]

    OUTPUT_TXT.write_text(
        "\n".join(notes),
        encoding="utf-8",
    )

    print()
    print("=" * 104)
    print("SAVED")
    print("=" * 104)
    print(OUTPUT_CSV)
    print(OUTPUT_TXT)


if __name__ == "__main__":
    main()
