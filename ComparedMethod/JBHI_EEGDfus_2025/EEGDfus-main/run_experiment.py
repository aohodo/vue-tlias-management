from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import yaml

from DDPM import DDPM
from dataset_loader import load_dataset, load_yaml, infer_signal_shape
from denoising_model import DualBranchDenoisingModel
from evaluate import print_overall_report, print_eegdnet_snr_table, parameter_count_m
from utils import train


ROOT = Path(__file__).resolve().parent


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    return path


def _make_loader(dataset, batch_size: int, shuffle: bool, drop_last: bool, num_workers: int):
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
    )


def build_model(model_config: dict, channels: int, seq_len: int, device: str):
    train_cfg = model_config.get("train", {})
    model_cfg = model_config.get("model", {})
    feats = int(model_cfg.get("feats", train_cfg.get("feats", 64)))
    d_ff = int(model_cfg.get("d_ff", 512))
    d_k = int(model_cfg.get("d_k", 64))
    d_v = int(model_cfg.get("d_v", d_k))
    n_heads = int(model_cfg.get("n_heads", 1))

    base_model = DualBranchDenoisingModel(
        feats=feats,
        input_channels=int(channels),
        output_channels=int(channels),
        seq_len=int(seq_len),
        d_ff=d_ff,
        d_k=d_k,
        d_v=d_v,
        n_heads=n_heads,
    ).to(device)
    model = DDPM(base_model, model_config, device).to(device)
    return model


def main():
    parser = argparse.ArgumentParser(description="Train/test adapted EEGDfus on EEGDenoiseNet, SSED_EOG, or SSED_EMG.")
    parser.add_argument("--dataset", type=str, required=True, choices=["eegdnet", "ssed_eog", "ssed_emg"])
    parser.add_argument("--dataset_config", type=str, required=True)
    parser.add_argument("--model_config", type=str, default="config/base.yaml")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "test", "train_test"])
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint for test mode. If omitted after training, best checkpoint is used when available.")
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--test_batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--valid_epoch_interval", type=int, default=10)
    parser.add_argument("--no_sampling", action="store_true", help="Only evaluate Direct/NFE=1 and skip iterative Sampling.")
    args = parser.parse_args()

    device = args.device
    model_config = load_yaml(args.model_config)
    train_cfg = model_config.setdefault("train", {})

    train_set, val_set, test_set, dataset_cfg = load_dataset(args.dataset, args.dataset_config)
    channels, seq_len = infer_signal_shape(train_set)
    print(f"Inferred signal shape: channels={channels}, seq_len={seq_len}")

    model = build_model(model_config, channels=channels, seq_len=seq_len, device=device)
    print(f"Parameter count: {parameter_count_m(model):.4f} M")

    batch_size = int(args.batch_size or train_cfg.get("batch_size", 64))
    save_dir = args.save_dir
    if save_dir is None:
        save_dir = f"check_points/{args.dataset}_C{channels}_L{seq_len}"
    save_dir = str(_resolve(save_dir))

    if args.mode in {"train", "train_test"}:
        train_loader = _make_loader(train_set, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=args.num_workers)
        val_loader = _make_loader(val_set, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=args.num_workers)
        result = train(
            model,
            train_cfg,
            train_loader,
            device,
            valid_loader=val_loader,
            valid_epoch_interval=args.valid_epoch_interval,
            foldername=save_dir,
        )
        if args.checkpoint is None:
            args.checkpoint = result.get("best_path") or result.get("final_path")

    if args.mode in {"test", "train_test"}:
        if args.checkpoint is not None:
            ckpt_path = _resolve(args.checkpoint)
            state = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(state, strict=True)
            print(f"Loaded checkpoint: {ckpt_path}")
        else:
            print("No checkpoint was provided; evaluating current randomly initialized/trained-in-memory weights.")

        test_loader = _make_loader(test_set, batch_size=args.test_batch_size, shuffle=False, drop_last=False, num_workers=args.num_workers)
        print_overall_report(model, test_loader, device, run_sampling=not args.no_sampling)

        if args.dataset == "eegdnet":
            snr_mode = str(dataset_cfg.get("test_snr_mode", "grid")).lower()
            snr_grid = dataset_cfg.get("test_snr_grid", None)
            if snr_mode in {"grid", "fixed", "fixed_grid"} and snr_grid:
                print_eegdnet_snr_table(
                    model,
                    test_set,
                    snr_grid=snr_grid,
                    batch_size=args.test_batch_size,
                    num_workers=args.num_workers,
                    device=device,
                    run_sampling=not args.no_sampling,
                )


if __name__ == "__main__":
    main()
