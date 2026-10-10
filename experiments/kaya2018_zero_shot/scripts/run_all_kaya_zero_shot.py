from pathlib import Path
import subprocess


ROOT = Path("experiments/kaya2018_zero_shot")

RAW_DIR = ROOT / "raw"

CHECKPOINT = (
    "output/universal_pretrain_v1/multi/"
    "epoch_80_T12_trial_number0_cosine_alpha_f10_UniversalMultiV1_.pt"
)


def main():
    bdfs = sorted(RAW_DIR.glob("sub-*_ses-0_task-imagery_run-0_eeg.bdf"))

    print("found:", len(bdfs))

    for bdf in bdfs:
        name = bdf.name
        subject = name.split("_")[0].replace("sub-", "")

        print("=" * 80)
        print("RUN subject:", subject)
        print("BDF:", bdf)

        cmd = [
            "python",
            "experiments/kaya2018_zero_shot/scripts/run_kaya_zero_shot.py",
            "--checkpoint",
            CHECKPOINT,
            "--bdf",
            str(bdf),
            "--mode",
            "both",
            "--start-sec",
            "0",
            "--end-sec",
            "-1",
        ]

        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()