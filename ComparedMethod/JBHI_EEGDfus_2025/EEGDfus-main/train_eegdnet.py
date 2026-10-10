"""Backward-compatible launcher for EEGDenoiseNet V5.0.

Examples:
  python train_eegdnet.py --mode train --device cuda:0
  python train_eegdnet.py --mode test --checkpoint check_points/eegdnet_C1_L512/model.pth
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import yaml

from run_experiment import main as run_main


ROOT = Path(__file__).resolve().parent


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=str, default="base.yaml")
    parser.add_argument("--dataset_config", type=str, default="config/dataset/EEGDenoiseNet.yaml")
    parser.add_argument("--n_type", type=str, default=None, help="Override noise_type in EEGDenoiseNet dataset config.")
    known, rest = parser.parse_known_args()

    dataset_config = Path(known.dataset_config)
    if not dataset_config.is_absolute():
        dataset_config = ROOT / dataset_config

    # Keep the old --n_type switch useful without modifying the tracked YAML.
    if known.n_type is not None:
        with open(dataset_config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        cfg["noise_type"] = known.n_type
        tmp = ROOT / "config" / "dataset" / f"_tmp_EEGDenoiseNet_{known.n_type}.yaml"
        with open(tmp, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
        dataset_config = tmp

    model_config = known.config
    if not (model_config.startswith("/") or model_config.startswith("config/")):
        model_config = "config/" + model_config

    sys.argv = [
        sys.argv[0],
        "--dataset", "eegdnet",
        "--dataset_config", str(dataset_config),
        "--model_config", model_config,
    ] + rest
    run_main()
