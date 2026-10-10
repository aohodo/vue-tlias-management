"""Thin test-only launcher.

Example:
  python test_model.py --dataset eegdnet --dataset_config config/dataset/EEGDenoiseNet.yaml --checkpoint check_points/eegdnet_C1_L512/model.pth
"""

from __future__ import annotations

import sys
from run_experiment import main as run_main

if __name__ == "__main__":
    if "--mode" not in sys.argv:
        sys.argv += ["--mode", "test"]
    run_main()
