from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_config(config: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)


def apply_overrides(config: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    # Data overrides
    if getattr(args, "noise_path", None):
        config.setdefault("data", {})["noise_path"] = args.noise_path
    if getattr(args, "EEG_path", None):
        config.setdefault("data", {})["EEG_path"] = args.EEG_path
    if getattr(args, "fold", None) is not None:
        config.setdefault("data", {})["fold"] = int(args.fold)

    # Train overrides
    if getattr(args, "device", None):
        config.setdefault("train", {})["device"] = args.device
    if getattr(args, "epochs", None) is not None:
        config.setdefault("train", {})["epochs"] = int(args.epochs)
    if getattr(args, "batch_size", None) is not None:
        config.setdefault("train", {})["batch_size"] = int(args.batch_size)
    if getattr(args, "num_workers", None) is not None:
        config.setdefault("train", {})["num_workers"] = int(args.num_workers)
    if getattr(args, "save_dir", None):
        config.setdefault("train", {})["save_dir"] = args.save_dir
    if getattr(args, "lr", None) is not None:
        config.setdefault("train", {})["lr"] = float(args.lr)

    # Model overrides
    if getattr(args, "ssd_backend", None):
        config.setdefault("model", {})["ssd_backend"] = args.ssd_backend

    return config


def common_arg_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=str, default="configs/ssed_mch_EMG.yaml")
    parser.add_argument("--device", type=str, default=None, help="auto | cpu | cuda | cuda:0")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--noise_path", type=str, default=None)
    parser.add_argument("--EEG_path", type=str, default=None)
    parser.add_argument("--ssd_backend", type=str, default=None, choices=["fallback", "mamba2", "auto"])
    return parser
