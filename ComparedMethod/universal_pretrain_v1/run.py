#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from common.data_bridge import build_protocol_datasets, load_yaml, resolve_from_root
from common.trainer import model_report, run_training
from adapters import build_adapter


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-intrusive universal-pretraining comparison harness")
    parser.add_argument("--config", required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    cfg_path = resolve_from_root(ROOT, args.config)
    cfg = load_yaml(cfg_path)
    data_path = cfg["experiment"]["data_config"]
    train_set, val_set, test_set, data_cfg = build_protocol_datasets(
        ROOT, data_path, deterministic_train=bool(cfg["experiment"].get("deterministic_train", True))
    )
    channels = int(data_cfg["dataset"]["channels"])
    seq_len = int(data_cfg["dataset"]["seq_len"])
    print("protocol:", data_path)
    print("datasets:", len(train_set), len(val_set), len(test_set))
    sample_clean, sample_noisy = val_set[0]
    print("sample:", tuple(sample_clean.shape), tuple(sample_noisy.shape))

    adapter = build_adapter(ROOT, cfg, channels, seq_len)
    print("model:", adapter.name)
    print("model_report:", json.dumps(model_report(adapter.model), indent=2))
    if args.check_only:
        return
    run_training(ROOT, cfg, adapter, train_set, val_set, test_set, channels)


if __name__ == "__main__":
    main()
