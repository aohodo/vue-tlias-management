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

from common.data_bridge import build_protocol_datasets, load_yaml, make_loader, resolve_from_root
from specialized_trainers import run_art, run_eegdfus, run_essentia, run_flannet


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-intrusive specialized comparison models on UniversalPretrainV1")
    parser.add_argument("--config", required=True)
    parser.add_argument("--check-only", action="store_true", help="Load protocol data and perform one model shape check.")
    parser.add_argument("--model-only", action="store_true", help="Skip data loading and instantiate from channels/seq_len in config.")
    args = parser.parse_args()

    cfg_path = resolve_from_root(ROOT, args.config)
    cfg = load_yaml(cfg_path)
    data_path = str(cfg["experiment"]["data_config"])

    if args.model_only:
        channels = int(cfg["experiment"]["channels"])
        seq_len = int(cfg["experiment"].get("seq_len", 512))
        train_set = val_set = test_set = None
        check_only = True
        print("model-only check:", channels, seq_len)
    else:
        train_set, val_set, test_set, data_cfg = build_protocol_datasets(
            ROOT,
            data_path,
            deterministic_train=bool(cfg["experiment"].get("deterministic_train", False)),
        )
        channels = int(data_cfg["dataset"]["channels"])
        seq_len = int(data_cfg["dataset"]["seq_len"])
        print("protocol:", data_path)
        print("datasets:", len(train_set), len(val_set), len(test_set))
        clean, noisy = val_set[0]
        print("sample:", tuple(clean.shape), tuple(noisy.shape))
        check_only = bool(args.check_only)

    key = str(cfg["experiment"]["model"]).lower()
    runners = {
        "eegdfus": run_eegdfus,
        "flannet": run_flannet,
        "art": run_art,
        "essentia": run_essentia,
    }
    if key not in runners:
        raise ValueError(f"Unsupported specialized model: {key}")
    runners[key](
        ROOT, cfg, train_set, val_set, test_set, channels, seq_len, make_loader,
        check_only=check_only,
    )


if __name__ == "__main__":
    main()
