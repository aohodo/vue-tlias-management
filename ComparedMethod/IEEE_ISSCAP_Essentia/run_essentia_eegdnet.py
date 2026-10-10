#!/usr/bin/env python3
"""
Zero-intrusion EEGDenoiseNet runner for IEEE_ISSCAP_Essentia.

This script adds EEGDenoiseNet V5.0 support without modifying any existing
Essentia/SSED source files. It imports the existing model implementation from
`essentia_ssed` and imports dataset/metrics only from `eegdnet_adapter/`.

Evaluation policy:
- Essentia is treated as a diffusion/sampling model.
- No direct-denoising branch is reported.
- Test output includes Noisy and Sampling metrics only.
- EEGDenoiseNet fixed-grid test prints per-SNR results.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent
ADAPTER_DIR = ROOT_DIR / "eegdnet_adapter"
if str(ADAPTER_DIR) not in sys.path:
    sys.path.insert(0, str(ADAPTER_DIR))

from EEGDenoiseNetDataset_V5_0 import get_EEGDenoiseNet_dataset  # noqa: E402
from metrics_eegdnet import CC, RRMSE, RRMSE_s, SNR, SNR_improvement  # noqa: E402
from essentia_ssed import ContrastiveSemanticTFNew, GaussianDiffusionE2ELoss, InfoNCELoss, UnetNKDMSem  # noqa: E402


# ============================================================
# Basic utilities
# ============================================================
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_yaml(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        raise ValueError(f"Empty YAML config: {path}")
    if not isinstance(cfg, dict):
        raise TypeError(f"YAML config must be a mapping, got {type(cfg)}")
    return cfg


def count_params_m(module: torch.nn.Module) -> float:
    return sum(p.numel() for p in module.parameters() if p.requires_grad) / 1_000_000.0


def ensure_1ch_batch(clean: torch.Tensor, noisy: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int, int]]:
    """Return Essentia single-channel tensors [B,L] and original [B,C,L] shape."""
    if clean.ndim == 2:
        clean = clean.unsqueeze(1)
    if noisy.ndim == 2:
        noisy = noisy.unsqueeze(1)
    if clean.ndim != 3 or noisy.ndim != 3:
        raise ValueError(f"Expected clean/noisy [B,L] or [B,C,L], got {tuple(clean.shape)}, {tuple(noisy.shape)}")
    if clean.shape != noisy.shape:
        raise ValueError(f"clean/noisy shape mismatch: {tuple(clean.shape)} vs {tuple(noisy.shape)}")
    if clean.shape[1] != 1:
        raise ValueError(
            "This zero-intrusion runner is EEGDenoiseNet-only and expects one channel. "
            f"Got C={clean.shape[1]}. SSED adapters are intentionally not handled here."
        )
    b, c, l = clean.shape
    return clean[:, 0, :], noisy[:, 0, :], (b, c, l)


def restore_1ch_batch(x: torch.Tensor, original_shape: Tuple[int, int, int]) -> torch.Tensor:
    b, c, l = original_shape
    if x.ndim == 2:
        return x.reshape(b, c, l)
    if x.ndim == 3 and x.shape[1] == 1:
        return x.reshape(b, c, l)
    raise ValueError(f"Cannot restore output shape from {tuple(x.shape)} to {original_shape}")


def get_negative_batch(noisy_1c: torch.Tensor) -> torch.Tensor:
    if noisy_1c.shape[0] <= 1:
        return noisy_1c
    perm = torch.randperm(noisy_1c.shape[0], device=noisy_1c.device)
    if torch.equal(perm, torch.arange(noisy_1c.shape[0], device=noisy_1c.device)):
        perm = torch.roll(perm, shifts=1, dims=0)
    return noisy_1c[perm]


# ============================================================
# Model / loss
# ============================================================
def build_models(args: argparse.Namespace, seq_len: int, device: torch.device):
    unet = UnetNKDMSem(
        dim=args.base_dim,
        signal_length=seq_len,
        dim_mults=tuple(args.dim_mults),
        channels=1,
        guided_sr3=False,
        latent_diffusion=not args.disable_ldm_attention,
        attn_heads=args.attn_heads,
        attn_dim_head=args.attn_dim_head,
    ).to(device)
    diffusion = GaussianDiffusionE2ELoss(
        model=unet,
        signal_length=seq_len,
        timesteps=args.timesteps,
        sampling_timesteps=args.sampling_timesteps,
        beta_schedule=args.beta_schedule,
        ddim_sampling_eta=args.ddim_eta,
    ).to(device)
    contrastive_model = ContrastiveSemanticTFNew(signal_length=seq_len).to(device)
    info_loss = InfoNCELoss(temperature=args.temperature).to(device)
    return diffusion, contrastive_model, info_loss


def compute_train_loss(
    diffusion: GaussianDiffusionE2ELoss,
    contrastive_model: torch.nn.Module,
    info_loss: torch.nn.Module,
    clean_1c: torch.Tensor,
    noisy_1c: torch.Tensor,
    contrastive_weight: float,
):
    semantic_noisy = contrastive_model(noisy_1c)
    semantic_clean = contrastive_model(clean_1c)
    semantic_neg = contrastive_model(get_negative_batch(noisy_1c))

    noise, pred_noise = diffusion.contrastive_forward(noisy_1c, clean_1c, semantic_noisy)
    nkdm_loss = F.mse_loss(pred_noise, noise)
    contrastive_loss = info_loss(semantic_noisy, semantic_clean, semantic_neg)
    loss = nkdm_loss + contrastive_weight * contrastive_loss
    return loss, nkdm_loss.detach(), contrastive_loss.detach()


# ============================================================
# Evaluation
# ============================================================
def metrics_dict(clean_np: np.ndarray, noisy_np: np.ndarray, den_np: np.ndarray) -> Dict[str, float]:
    return {
        "cc": float(CC(clean_np, den_np)),
        "rrmse_t": float(RRMSE(den_np, clean_np)),
        "rrmse_f": float(RRMSE_s(den_np, clean_np)),
        "snr": float(SNR(clean_np, den_np)),
        "snr_improvement": float(SNR_improvement(noisy_np, den_np, clean_np)),
        "mse": float(np.mean((den_np - clean_np) ** 2)),
    }


def noisy_metrics_dict(clean_np: np.ndarray, noisy_np: np.ndarray) -> Dict[str, float]:
    return {
        "cc": float(CC(clean_np, noisy_np)),
        "rrmse_t": float(RRMSE(noisy_np, clean_np)),
        "rrmse_f": float(RRMSE_s(noisy_np, clean_np)),
        "snr": float(SNR(clean_np, noisy_np)),
        "mse": float(np.mean((noisy_np - clean_np) ** 2)),
    }


@torch.no_grad()
def evaluate_loader(
    diffusion: GaussianDiffusionE2ELoss,
    contrastive_model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    show_sampling_progress: bool = False,
    desc: str = "eval",
):
    diffusion.eval()
    contrastive_model.eval()
    clean_all: List[np.ndarray] = []
    noisy_all: List[np.ndarray] = []
    den_all: List[np.ndarray] = []
    total_elapsed = 0.0
    total_n = 0

    for clean, noisy in tqdm(loader, ncols=100, desc=desc, leave=False):
        clean = clean.float().to(device, non_blocking=True)
        noisy = noisy.float().to(device, non_blocking=True)
        clean_1c, noisy_1c, original_shape = ensure_1ch_batch(clean, noisy)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        semantic = contrastive_model(noisy_1c)
        pred_1c = diffusion.contrastive_sample(
            noisy_1c,
            semantic,
            show_progress=show_sampling_progress,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start

        pred = restore_1ch_batch(pred_1c, original_shape)
        total_elapsed += float(elapsed)
        total_n += int(clean.shape[0])

        clean_all.append(clean.detach().cpu().numpy().astype(np.float32))
        noisy_all.append(noisy.detach().cpu().numpy().astype(np.float32))
        den_all.append(pred.detach().cpu().numpy().astype(np.float32))

    clean_np = np.concatenate(clean_all, axis=0).astype(np.float32)
    noisy_np = np.concatenate(noisy_all, axis=0).astype(np.float32)
    den_np = np.concatenate(den_all, axis=0).astype(np.float32)
    sampling_ms = (total_elapsed / max(total_n, 1)) * 1000.0
    sampling_metrics = metrics_dict(clean_np, noisy_np, den_np)
    noisy_metrics = noisy_metrics_dict(clean_np, noisy_np)
    return {
        "clean": clean_np,
        "noisy": noisy_np,
        "denoised": den_np,
        "sampling": sampling_metrics,
        "noisy_metrics": noisy_metrics,
        "sampling_time_ms_per_sample": float(sampling_ms),
        "sampling_time_total_s": float(total_elapsed),
        "num_samples": int(total_n),
    }


def tensor_subset(dataset: TensorDataset, start: int, end: int) -> TensorDataset:
    clean, noisy = dataset.tensors
    return TensorDataset(clean[start:end], noisy[start:end])


@torch.no_grad()
def evaluate_fixed_snr_grid(
    diffusion: GaussianDiffusionE2ELoss,
    contrastive_model: torch.nn.Module,
    test_set: TensorDataset,
    config: Dict,
    args: argparse.Namespace,
    device: torch.device,
):
    if not isinstance(test_set, TensorDataset) or not hasattr(test_set, "tensors"):
        raise TypeError("Fixed-grid SNR evaluation requires TensorDataset test_set from EEGDenoiseNet V5.0 loader.")
    snr_grid = [float(x) for x in config.get("test_snr_grid", [-7.0, -5.0, -2.0, 0.0, 2.0, 6.0, 12.0])]
    total = int(test_set.tensors[0].shape[0])
    if total % len(snr_grid) != 0:
        raise ValueError(f"test_set length {total} is not divisible by number of SNR blocks {len(snr_grid)}")
    n_per = total // len(snr_grid)

    block_rows = []
    clean_all: List[np.ndarray] = []
    noisy_all: List[np.ndarray] = []
    den_all: List[np.ndarray] = []
    time_blocks = []
    total_elapsed = 0.0
    total_n = 0

    for idx, snr_db in enumerate(snr_grid):
        block = tensor_subset(test_set, idx * n_per, (idx + 1) * n_per)
        block_loader = DataLoader(
            block,
            batch_size=args.test_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
        result = evaluate_loader(
            diffusion,
            contrastive_model,
            block_loader,
            device,
            show_sampling_progress=args.show_sampling_progress,
            desc=f"test {snr_db:g}dB",
        )
        clean_all.append(result["clean"])
        noisy_all.append(result["noisy"])
        den_all.append(result["denoised"])
        time_blocks.append(float(result["sampling_time_ms_per_sample"]))
        total_elapsed += float(result["sampling_time_total_s"])
        total_n += int(result["num_samples"])
        block_rows.append({
            "snr_db": snr_db,
            "noisy": result["noisy_metrics"],
            "sampling": result["sampling"],
            "sampling_time_ms_per_sample": float(result["sampling_time_ms_per_sample"]),
        })

    clean_np = np.concatenate(clean_all, axis=0).astype(np.float32)
    noisy_np = np.concatenate(noisy_all, axis=0).astype(np.float32)
    den_np = np.concatenate(den_all, axis=0).astype(np.float32)
    overall = {
        "noisy": noisy_metrics_dict(clean_np, noisy_np),
        "sampling": metrics_dict(clean_np, noisy_np, den_np),
        "sampling_time_ms_per_sample": float((total_elapsed / max(total_n, 1)) * 1000.0),
        "sampling_time_total_s": float(total_elapsed),
        "num_samples": int(total_n),
        "sampling_time_mean_over_snr_blocks_ms_per_sample": float(np.mean(time_blocks)) if time_blocks else 0.0,
    }
    return overall, block_rows, {"clean": clean_np, "noisy": noisy_np, "denoised": den_np}


def print_overall(overall: Dict, param_total_m: float, param_diff_m: float, param_sem_m: float) -> None:
    print("=" * 96)
    print(f"Parameter count: {param_total_m:.4f} M (diffusion={param_diff_m:.4f} M, contrastive={param_sem_m:.4f} M)")
    nm = overall["noisy"]
    sm = overall["sampling"]
    print(
        f"Noisy    CC={nm['cc']:.4f}, RRMSE_t={nm['rrmse_t']:.4f}, "
        f"RRMSE_f={nm['rrmse_f']:.4f}, SNR={nm['snr']:.4f}"
    )
    print(
        f"Sampling CC={sm['cc']:.4f}, RRMSE_t={sm['rrmse_t']:.4f}, "
        f"RRMSE_f={sm['rrmse_f']:.4f}, SNR={sm['snr']:.4f}, "
        f"SNRi={sm['snr_improvement']:.4f}"
    )
    print(
        f"Sampling inference time: {overall['sampling_time_ms_per_sample']:.4f} ms/sample, "
        f"total={overall['sampling_time_total_s']:.4f}s, N={overall['num_samples']}"
    )
    print("=" * 96)


def print_snr_table(block_rows: List[Dict], mean_block_time: float) -> None:
    print("=" * 128)
    print("SNR(dB) | Noisy CC Noisy RRMSE_t Noisy RRMSE_f Noisy SNR | Sampling CC Sampling RRMSE_t Sampling RRMSE_f Sampling SNR")
    print("-" * 128)
    for row in block_rows:
        n = row["noisy"]
        s = row["sampling"]
        print(
            f"{row['snr_db']:7.1f} | "
            f"{n['cc']:8.4f} {n['rrmse_t']:13.4f} {n['rrmse_f']:13.4f} {n['snr']:9.4f} | "
            f"{s['cc']:11.4f} {s['rrmse_t']:16.4f} {s['rrmse_f']:16.4f} {s['snr']:12.4f}"
        )
    print("=" * 128)
    print(f"Sampling inference time mean over SNR blocks: {mean_block_time:.4f} ms/sample")


# ============================================================
# Checkpoint helpers
# ============================================================
def save_checkpoint(path: Path, diffusion, contrastive_model, optimizer, epoch: int, metrics: Dict, args, config: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "diffusion": diffusion.state_dict(),
        "contrastive": contrastive_model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "epoch": int(epoch),
        "metrics": metrics,
        "args": vars(args),
        "config": config,
    }, path)


def load_checkpoint(path: str, diffusion, contrastive_model, optimizer=None, device=None) -> Dict:
    load_kwargs = {"map_location": device}
    try:
        ckpt = torch.load(path, weights_only=False, **load_kwargs)
    except TypeError:
        ckpt = torch.load(path, **load_kwargs)
    diffusion.load_state_dict(ckpt["diffusion"])
    contrastive_model.load_state_dict(ckpt["contrastive"])
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt


# ============================================================
# Main
# ============================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-intrusion Essentia runner for EEGDenoiseNet V5.0.")
    parser.add_argument("--mode", default="train_test", choices=["train", "test", "train_test"])
    parser.add_argument("--config", default=str(ADAPTER_DIR / "EEGDenoiseNet.yaml"), type=str)
    parser.add_argument("--checkpoint", default="", type=str)
    parser.add_argument("--output_dir", default="runs/Essentia_EEGDenoiseNet", type=str)
    parser.add_argument("--device", default="cuda:0", type=str)
    parser.add_argument("--seed", default=None, type=int)
    parser.add_argument("--num_workers", default=0, type=int)
    parser.add_argument("--num_threads", default=4, type=int)

    parser.add_argument("--epochs", default=300, type=int)
    parser.add_argument("--batch_size", default=128, type=int)
    parser.add_argument("--test_batch_size", default=128, type=int)
    parser.add_argument("--lr", default=1e-5, type=float)
    parser.add_argument("--weight_decay", default=0.0, type=float)
    parser.add_argument("--valid_epoch_interval", default=5, type=int)
    parser.add_argument("--valid_max_batches", default=0, type=int, help="0 means full validation set.")
    parser.add_argument("--contrastive_weight", default=0.1, type=float)
    parser.add_argument("--grad_clip", default=1.0, type=float)

    parser.add_argument("--timesteps", default=1000, type=int)
    parser.add_argument("--sampling_timesteps", default=10, type=int)
    parser.add_argument("--beta_schedule", default="linear", choices=["linear", "cosine", "sigmoid"])
    parser.add_argument("--ddim_eta", default=0.5, type=float)
    parser.add_argument("--temperature", default=1.0, type=float)
    parser.add_argument("--base_dim", default=32, type=int)
    parser.add_argument("--dim_mults", default=[1, 2, 4, 8], nargs="+", type=int)
    parser.add_argument("--attn_heads", default=8, type=int)
    parser.add_argument("--attn_dim_head", default=64, type=int)
    parser.add_argument("--disable_ldm_attention", action="store_true")
    parser.add_argument("--show_sampling_progress", action="store_true")
    parser.add_argument("--save_predictions", action="store_true")
    args = parser.parse_args()

    if args.num_threads and args.num_threads > 0:
        torch.set_num_threads(args.num_threads)

    config = load_yaml(args.config)
    seed = int(args.seed if args.seed is not None else config.get("seed", config.get("SEED", 42)))
    set_seed(seed)

    if args.device.startswith("cuda") and torch.cuda.is_available():
        device = torch.device(args.device)
    else:
        device = torch.device("cpu")

    out_dir = Path(args.output_dir)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)

    train_set, val_set, test_set = get_EEGDenoiseNet_dataset(config)
    sample_clean, sample_noisy = train_set[0]
    seq_len = int(sample_clean.shape[-1])
    channels = int(sample_clean.shape[-2]) if sample_clean.ndim == 2 else 1
    if channels != 1:
        raise ValueError(f"EEGDenoiseNet runner expects one channel, got C={channels}")

    diffusion, contrastive_model, info_loss = build_models(args, seq_len, device)
    optimizer = torch.optim.Adam(
        list(diffusion.parameters()) + list(contrastive_model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.99),
    )

    param_diff_m = count_params_m(diffusion)
    param_sem_m = count_params_m(contrastive_model)
    param_total_m = param_diff_m + param_sem_m

    print("========== Essentia EEGDenoiseNet zero-intrusion setup ==========")
    print("device:", device)
    print("config:", args.config)
    print("seq_len:", seq_len)
    print("channels:", channels)
    print(f"Parameter count: {param_total_m:.4f} M (diffusion={param_diff_m:.4f} M, contrastive={param_sem_m:.4f} M)")
    print("mode:", args.mode)
    print("output_dir:", out_dir)
    print("No direct-denoising branch will be evaluated; Sampling only.")

    start_epoch = 0
    best_val = float("inf")
    if args.checkpoint and args.mode in ("train", "train_test", "test"):
        if Path(args.checkpoint).exists():
            ckpt = load_checkpoint(args.checkpoint, diffusion, contrastive_model, optimizer if args.mode != "test" else None, device)
            start_epoch = int(ckpt.get("epoch", -1)) + 1 if args.mode != "test" else 0
            best_val = float(ckpt.get("metrics", {}).get("mse", best_val))
            print(f"Loaded checkpoint: {args.checkpoint}")
        elif args.mode == "test":
            raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    if args.mode in ("train", "train_test"):
        train_loader = DataLoader(
            train_set,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            drop_last=False,
        )
        val_loader = DataLoader(
            val_set,
            batch_size=args.test_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
        log_path = out_dir / "train_log.jsonl"

        for epoch in range(start_epoch, args.epochs):
            diffusion.train()
            contrastive_model.train()
            losses, nkdm_losses, cl_losses = [], [], []
            pbar = tqdm(train_loader, ncols=100, desc=f"epoch {epoch + 1}/{args.epochs}")
            for clean, noisy in pbar:
                clean = clean.float().to(device, non_blocking=True)
                noisy = noisy.float().to(device, non_blocking=True)
                clean_1c, noisy_1c, _ = ensure_1ch_batch(clean, noisy)

                optimizer.zero_grad(set_to_none=True)
                loss, nkdm_loss, cl_loss = compute_train_loss(
                    diffusion,
                    contrastive_model,
                    info_loss,
                    clean_1c,
                    noisy_1c,
                    args.contrastive_weight,
                )
                loss.backward()
                if args.grad_clip and args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        list(diffusion.parameters()) + list(contrastive_model.parameters()),
                        max_norm=float(args.grad_clip),
                    )
                optimizer.step()

                losses.append(float(loss.detach().cpu()))
                nkdm_losses.append(float(nkdm_loss.cpu()))
                cl_losses.append(float(cl_loss.cpu()))
                pbar.set_postfix(loss=np.mean(losses), nkdm=np.mean(nkdm_losses), cl=np.mean(cl_losses))

            row = {
                "epoch": epoch + 1,
                "train_loss": float(np.mean(losses)),
                "train_nkdm_loss": float(np.mean(nkdm_losses)),
                "train_contrastive_loss": float(np.mean(cl_losses)),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }

            do_valid = args.valid_epoch_interval > 0 and ((epoch + 1) % args.valid_epoch_interval == 0 or (epoch + 1) == args.epochs)
            if do_valid:
                if args.valid_max_batches and args.valid_max_batches > 0:
                    limited_items = []
                    max_items = int(args.valid_max_batches) * int(args.test_batch_size)
                    clean_val, noisy_val = val_set.tensors
                    limited_items = [clean_val[:max_items], noisy_val[:max_items]]
                    val_eval_set = TensorDataset(*limited_items)
                else:
                    val_eval_set = val_set
                val_loader_eval = DataLoader(
                    val_eval_set,
                    batch_size=args.test_batch_size,
                    shuffle=False,
                    num_workers=args.num_workers,
                    pin_memory=device.type == "cuda",
                )
                val_result = evaluate_loader(
                    diffusion,
                    contrastive_model,
                    val_loader_eval,
                    device,
                    show_sampling_progress=False,
                    desc="valid sampling",
                )
                row.update({f"val_sampling_{k}": v for k, v in val_result["sampling"].items()})
                row["val_sampling_time_ms_per_sample"] = val_result["sampling_time_ms_per_sample"]

                print("========== Epoch summary ==========")
                print(json.dumps(row, indent=2))
                save_checkpoint(out_dir / "checkpoints" / "last_model.pt", diffusion, contrastive_model, optimizer, epoch, val_result["sampling"], args, config)
                if val_result["sampling"]["mse"] < best_val:
                    best_val = float(val_result["sampling"]["mse"])
                    save_checkpoint(out_dir / "checkpoints" / "best_model.pt", diffusion, contrastive_model, optimizer, epoch, val_result["sampling"], args, config)
                    print("Saved best checkpoint.")
            else:
                print("========== Epoch summary ==========")
                print(json.dumps(row, indent=2))
                save_checkpoint(out_dir / "checkpoints" / "last_model.pt", diffusion, contrastive_model, optimizer, epoch, row, args, config)

            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

    if args.mode == "train":
        return

    if args.mode == "train_test":
        best_path = out_dir / "checkpoints" / "best_model.pt"
        last_path = out_dir / "checkpoints" / "last_model.pt"
        ckpt_path = best_path if best_path.exists() else last_path
        if ckpt_path.exists():
            load_checkpoint(str(ckpt_path), diffusion, contrastive_model, None, device)
            print(f"Loaded checkpoint for test: {ckpt_path}")
    elif args.mode == "test":
        if not args.checkpoint:
            default_ckpt = out_dir / "checkpoints" / "best_model.pt"
            if not default_ckpt.exists():
                raise ValueError("--mode test requires --checkpoint, or output_dir/checkpoints/best_model.pt must exist")
            load_checkpoint(str(default_ckpt), diffusion, contrastive_model, None, device)
            print(f"Loaded checkpoint: {default_ckpt}")

    test_mode = str(config.get("test_snr_mode", "grid")).lower()
    if test_mode in ("grid", "fixed", "fixed_grid"):
        overall, block_rows, arrays = evaluate_fixed_snr_grid(diffusion, contrastive_model, test_set, config, args, device)
        print_overall(overall, param_total_m, param_diff_m, param_sem_m)
        print_snr_table(block_rows, overall["sampling_time_mean_over_snr_blocks_ms_per_sample"])
        result_json = {"overall": overall, "snr_blocks": block_rows}
    else:
        test_loader = DataLoader(
            test_set,
            batch_size=args.test_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
        result = evaluate_loader(diffusion, contrastive_model, test_loader, device, args.show_sampling_progress, desc="test")
        overall = {
            "noisy": result["noisy_metrics"],
            "sampling": result["sampling"],
            "sampling_time_ms_per_sample": result["sampling_time_ms_per_sample"],
            "sampling_time_total_s": result["sampling_time_total_s"],
            "num_samples": result["num_samples"],
        }
        arrays = {"clean": result["clean"], "noisy": result["noisy"], "denoised": result["denoised"]}
        print_overall(overall, param_total_m, param_diff_m, param_sem_m)
        result_json = {"overall": overall}

    with open(out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(result_json, f, indent=2)
    if args.save_predictions:
        np.savez(out_dir / "predictions" / "test_predictions.npz", **arrays)
        print("Saved predictions to", out_dir / "predictions" / "test_predictions.npz")


if __name__ == "__main__":
    main()
