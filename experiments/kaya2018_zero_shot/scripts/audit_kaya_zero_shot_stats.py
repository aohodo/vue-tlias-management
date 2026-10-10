from pathlib import Path
import zlib

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

OUT_DIR = (
    ROOT
    / "experiments"
    / "kaya2018_zero_shot"
    / "outputs"
    / "zero_shot_epoch80"
)

INPUT_CSV = OUT_DIR / "sub1_run0_epoch80_0_full_mi_audit.csv"
OUTPUT_CSV = OUT_DIR / "sub1_run0_epoch80_0_full_bootstrap_stats.csv"
OUTPUT_TXT = OUT_DIR / "sub1_run0_epoch80_0_full_bootstrap_stats.txt"

BOOTSTRAP_N = 20000
PERMUTATION_N = 20000
BASE_SEED = 3407


def stable_seed(label: str) -> int:
    return (BASE_SEED + zlib.crc32(label.encode("utf-8"))) % (2**32)


def clean_values(x):
    x = np.asarray(x, dtype=np.float64)
    return x[np.isfinite(x)]


def bootstrap_median_ci(x, n_boot=BOOTSTRAP_N, seed=BASE_SEED):
    """
    Percentile bootstrap CI for the median.

    Returns:
        observed median, lower 95% CI, upper 95% CI
    """
    x = clean_values(x)

    if len(x) == 0:
        return np.nan, np.nan, np.nan

    rng = np.random.default_rng(seed)
    n = len(x)

    medians = np.empty(n_boot, dtype=np.float64)

    # Chunked to keep memory bounded.
    chunk = 1000
    written = 0

    while written < n_boot:
        m = min(chunk, n_boot - written)
        idx = rng.integers(0, n, size=(m, n))
        medians[written:written + m] = np.median(x[idx], axis=1)
        written += m

    observed = float(np.median(x))
    lo, hi = np.percentile(medians, [2.5, 97.5])

    return observed, float(lo), float(hi)


def paired_signflip_permutation(
    x,
    alternative="less",
    n_perm=PERMUTATION_N,
    seed=BASE_SEED,
):
    """
    Paired randomization test using channel-label/sign swaps.

    x is a within-trial paired difference.

    For MI lateralization:
        expected direction is x < 0.

    Under H0, the sign of each paired difference is exchangeable.

    Statistic:
        median(x)
    """
    x = clean_values(x)

    if len(x) == 0:
        return np.nan

    observed = float(np.median(x))
    rng = np.random.default_rng(seed)

    extreme = 0
    total = 0

    chunk = 1000

    while total < n_perm:
        m = min(chunk, n_perm - total)

        signs = rng.integers(
            0,
            2,
            size=(m, len(x)),
            dtype=np.int8,
        )
        signs = signs * 2 - 1

        perm_stats = np.median(
            signs * x[None, :],
            axis=1,
        )

        if alternative == "less":
            extreme += int(
                np.sum(perm_stats <= observed)
            )
        elif alternative == "greater":
            extreme += int(
                np.sum(perm_stats >= observed)
            )
        elif alternative == "two-sided":
            extreme += int(
                np.sum(
                    np.abs(perm_stats)
                    >= abs(observed)
                )
            )
        else:
            raise ValueError(
                f"Unsupported alternative: {alternative}"
            )

        total += m

    # +1 correction avoids zero p-values.
    return float(
        (extreme + 1)
        / (n_perm + 1)
    )


def trial_lateralization(df, condition, band):
    """
    Negative is the expected contralateral direction.

    left hand:
        C4 - C3

    right hand:
        C3 - C4
    """
    sub = (
        df.loc[
            df["condition"] == condition,
            [
                "event_index",
                f"C3_{band}_db",
                f"C4_{band}_db",
            ],
        ]
        .dropna()
        .copy()
    )

    if condition == "left_hand":
        sub["lat_db"] = (
            sub[f"C4_{band}_db"]
            - sub[f"C3_{band}_db"]
        )
    elif condition == "right_hand":
        sub["lat_db"] = (
            sub[f"C3_{band}_db"]
            - sub[f"C4_{band}_db"]
        )
    else:
        raise ValueError(
            "Lateralization is defined only for left_hand/right_hand."
        )

    return sub[
        ["event_index", "lat_db"]
    ].reset_index(drop=True)


def ci_direction_label(lo, hi):
    if hi < 0:
        return "CONTRALATERAL_CONFIRMED"
    if lo > 0:
        return "OPPOSITE_CONFIRMED"
    return "INCONCLUSIVE"


def enhancement_label(lo, hi):
    """
    delta = denoised lateralization - raw lateralization

    delta < 0:
        stronger contralateral lateralization after denoising.
    """
    if hi < 0:
        return "ENHANCED"
    if lo > 0:
        return "WEAKENED"
    return "NO_CLEAR_CHANGE"


def main():
    df = pd.read_csv(INPUT_CSV)

    required_signals = {
        "raw",
        "direct",
        "sample",
    }

    found_signals = set(
        df["signal"].dropna().unique()
    )

    if not required_signals.issubset(
        found_signals
    ):
        raise RuntimeError(
            f"Expected signals {required_signals}, "
            f"found {found_signals}"
        )

    results = []

    # --------------------------------------------------------
    # 1. Within-signal lateralization
    # --------------------------------------------------------

    print("=" * 92)
    print("TRIAL-LEVEL LATERALIZATION: BOOTSTRAP 95% CI + SIGN-FLIP TEST")
    print("negative = expected contralateral direction")
    print("=" * 92)

    lat_cache = {}

    for signal in (
        "raw",
        "direct",
        "sample",
    ):
        signal_df = df[
            df["signal"] == signal
        ]

        print()
        print(signal.upper())

        for band in (
            "mu",
            "beta",
        ):
            for condition in (
                "left_hand",
                "right_hand",
            ):
                lat = trial_lateralization(
                    signal_df,
                    condition,
                    band,
                )

                cache_key = (
                    signal,
                    band,
                    condition,
                )
                lat_cache[cache_key] = lat

                values = lat[
                    "lat_db"
                ].to_numpy()

                seed_label = (
                    f"within:{signal}:"
                    f"{band}:{condition}"
                )

                med, lo, hi = (
                    bootstrap_median_ci(
                        values,
                        seed=stable_seed(
                            seed_label
                            + ":bootstrap"
                        ),
                    )
                )

                p_less = (
                    paired_signflip_permutation(
                        values,
                        alternative="less",
                        seed=stable_seed(
                            seed_label
                            + ":perm"
                        ),
                    )
                )

                status = (
                    ci_direction_label(
                        lo,
                        hi,
                    )
                )

                results.append(
                    {
                        "analysis": "within_signal",
                        "signal": signal,
                        "comparison": "",
                        "band": band,
                        "condition": condition,
                        "n_trials": len(values),
                        "median_db": med,
                        "ci95_low_db": lo,
                        "ci95_high_db": hi,
                        "p_value": p_less,
                        "alternative": "less_than_zero",
                        "status": status,
                    }
                )

                print(
                    f"{band.upper():4s} "
                    f"{condition:10s} | "
                    f"n={len(values):3d} | "
                    f"median={med:+7.3f} dB | "
                    f"95% CI=[{lo:+7.3f}, {hi:+7.3f}] | "
                    f"p={p_less:.5f} | "
                    f"{status}"
                )

    # --------------------------------------------------------
    # 2. Paired change relative to RAW
    # --------------------------------------------------------

    print()
    print("=" * 92)
    print("PAIRED CHANGE VS RAW")
    print(
        "delta = denoised lateralization - raw lateralization; "
        "negative = stronger expected lateralization"
    )
    print("=" * 92)

    for signal in (
        "direct",
        "sample",
    ):
        print()
        print(signal.upper(), "vs RAW")

        for band in (
            "mu",
            "beta",
        ):
            for condition in (
                "left_hand",
                "right_hand",
            ):
                raw_lat = lat_cache[
                    (
                        "raw",
                        band,
                        condition,
                    )
                ].rename(
                    columns={
                        "lat_db": "raw_lat_db"
                    }
                )

                den_lat = lat_cache[
                    (
                        signal,
                        band,
                        condition,
                    )
                ].rename(
                    columns={
                        "lat_db": "den_lat_db"
                    }
                )

                paired = raw_lat.merge(
                    den_lat,
                    on="event_index",
                    how="inner",
                    validate="one_to_one",
                )

                paired["delta_db"] = (
                    paired["den_lat_db"]
                    - paired["raw_lat_db"]
                )

                values = paired[
                    "delta_db"
                ].to_numpy()

                seed_label = (
                    f"delta:{signal}:"
                    f"{band}:{condition}"
                )

                med, lo, hi = (
                    bootstrap_median_ci(
                        values,
                        seed=stable_seed(
                            seed_label
                            + ":bootstrap"
                        ),
                    )
                )

                # Two-sided here: this is a model-induced change test,
                # not merely confirmation of the expected direction.
                p_two = (
                    paired_signflip_permutation(
                        values,
                        alternative="two-sided",
                        seed=stable_seed(
                            seed_label
                            + ":perm"
                        ),
                    )
                )

                status = (
                    enhancement_label(
                        lo,
                        hi,
                    )
                )

                results.append(
                    {
                        "analysis": "paired_vs_raw",
                        "signal": signal,
                        "comparison": f"{signal}_minus_raw",
                        "band": band,
                        "condition": condition,
                        "n_trials": len(values),
                        "median_db": med,
                        "ci95_low_db": lo,
                        "ci95_high_db": hi,
                        "p_value": p_two,
                        "alternative": "two_sided",
                        "status": status,
                    }
                )

                print(
                    f"{band.upper():4s} "
                    f"{condition:10s} | "
                    f"n={len(values):3d} | "
                    f"median delta={med:+7.3f} dB | "
                    f"95% CI=[{lo:+7.3f}, {hi:+7.3f}] | "
                    f"p={p_two:.5f} | "
                    f"{status}"
                )

    out_df = pd.DataFrame(results)
    out_df.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    lines = [
        "KAYA2018 SUB-1 ZERO-SHOT LATERALIZATION STATISTICS",
        "",
        "Primary statistic: median within-trial lateralization.",
        "Bootstrap: percentile 95% CI, 20,000 resamples.",
        "Permutation: paired sign-flip / channel-label randomization, 20,000 permutations.",
        "Expected lateralization is negative by construction.",
        "This is within-subject trial-level inference; it is not population-level evidence.",
        "",
        out_df.to_string(index=False),
    ]

    OUTPUT_TXT.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print()
    print("=" * 92)
    print("SAVED")
    print("=" * 92)
    print(OUTPUT_CSV)
    print(OUTPUT_TXT)


if __name__ == "__main__":
    main()
