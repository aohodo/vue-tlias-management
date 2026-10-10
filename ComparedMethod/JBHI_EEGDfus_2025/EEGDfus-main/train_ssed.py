"""Backward-compatible launcher for SSED_EOG and SSED_EMG.

Examples:
  python train_ssed.py --dataset ssed_eog --mode train
  python train_ssed.py --dataset ssed_emg --mode test --checkpoint check_points/ssed_emg_C19_L512/model.pth
"""

from __future__ import annotations

import argparse
import sys
from run_experiment import main as run_main


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=str, default="base_multi.yaml")
    parser.add_argument("--dataset", type=str, default="ssed_eog", choices=["ssed_eog", "ssed_emg"])
    parser.add_argument("--dataset_config", type=str, default=None)
    parser.add_argument("--n_type", type=str, default=None, help="Kept only for old CLI compatibility; ignored.")
    known, rest = parser.parse_known_args()

    model_config = known.config
    if not (model_config.startswith("/") or model_config.startswith("config/")):
        model_config = "config/" + model_config

    dataset_config = known.dataset_config
    if dataset_config is None:
        dataset_config = "config/dataset/SSED_M.yaml" if known.dataset == "ssed_eog" else "config/dataset/SSED_EMG.yaml"

    sys.argv = [
        sys.argv[0],
        "--dataset", known.dataset,
        "--dataset_config", dataset_config,
        "--model_config", model_config,
    ] + rest
    run_main()
