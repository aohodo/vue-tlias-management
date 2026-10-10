from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from art_ssed_utils import RunConfig, art_forward, art_loss, build_art_model, count_parameters, set_seed
from eegdnet_adapter.EEGDenoiseNetDataset_V5_0 import get_EEGDenoiseNet_dataset
from eegdnet_adapter.metrics_eegdnet import CC, RRMSE, RRMSE_s, SNR, SNR_improvement


def load_yaml(path: str | os.PathLike) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg or {}


def infer_shape(dataset) -> Tuple[int, int]:
    clean, _ = dataset[0]
    if clean.ndim == 2:
        return int(clean.shape[0]), int(clean.shape[1])
    if clean.ndim == 1:
        return 1, int(clean.shape[0])
    raise ValueError(f"Unsupported sample shape: {tuple(clean.shape)}")


def make_loaders(config_path: str, batch_size: int, test_batch_size: int, num_workers: int):
    cfg = load_yaml(config_path)
    train_set, val_set, test_set = get_EEGDenoiseNet_dataset(cfg)
    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin, drop_last=False)
    val_loader = DataLoader(val_set, batch_size=test_batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin, drop_last=False)
    test_loader = DataLoader(test_set, batch_size=test_batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin, drop_last=False)
    channels, seq_len = infer_shape(train_set)
    cfg["channels"] = int(channels)
    cfg["seq_len"] = int(seq_len)
    return cfg, train_loader, val_loader, test_loader


def metric_dict(clean_np: np.ndarray, noisy_np: np.ndarray, pred_np: np.ndarray) -> Dict[str, float]:
    return {
        "noisy_cc": float(CC(clean_np, noisy_np)),
        "noisy_rrmse_t": float(RRMSE(noisy_np, clean_np)),
        "noisy_rrmse_f": float(RRMSE_s(noisy_np, clean_np)),
        "noisy_snr": float(SNR(clean_np, noisy_np)),
        "pred_cc": float(CC(clean_np, pred_np)),
        "pred_rrmse_t": float(RRMSE(pred_np, clean_np)),
        "pred_rrmse_f": float(RRMSE_s(pred_np, clean_np)),
        "pred_snr": float(SNR(clean_np, pred_np)),
        "snr_improvement": float(SNR_improvement(noisy_np, pred_np, clean_np)),
        "mse": float(np.mean((pred_np - clean_np) ** 2)),
    }


@torch.no_grad()
def predict_all(model, loader, device, target_sequence: str, append_mode: str,
                measure_time: bool = False):
    model.eval()
    clean_list: List[np.ndarray] = []
    noisy_list: List[np.ndarray] = []
    pred_list: List[np.ndarray] = []
    total_loss = 0.0
    total_count = 0
    total_samples = 0

    if measure_time and device.type == "cuda":
        torch.cuda.synchronize(device)
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        t0 = None
    elif measure_time:
        t0 = time.perf_counter()
        start_event = end_event = None
    else:
        t0 = None
        start_event = end_event = None

    for clean, noisy in loader:
        clean = clean.to(device, non_blocking=True).float()
        noisy = noisy.to(device, non_blocking=True).float()
        pred = art_forward(model, noisy, clean=None, target_sequence=target_sequence, append_mode=append_mode)
        loss = art_loss(pred, clean, ignore_last=True)
        total_loss += float(loss.item()) * int(clean.shape[0])
        total_count += int(clean.shape[0])
        total_samples += int(clean.shape[0])
        clean_list.append(clean.detach().cpu().numpy().astype(np.float32))
        noisy_list.append(noisy.detach().cpu().numpy().astype(np.float32))
        pred_list.append(pred.detach().cpu().numpy().astype(np.float32))

    elapsed_ms = None
    if measure_time and device.type == "cuda":
        end_event.record()
        torch.cuda.synchronize(device)
        elapsed_ms = float(start_event.elapsed_time(end_event))
    elif measure_time:
        elapsed_ms = float((time.perf_counter() - t0) * 1000.0)

    clean_np = np.concatenate(clean_list, axis=0)
    noisy_np = np.concatenate(noisy_list, axis=0)
    pred_np = np.concatenate(pred_list, axis=0)
    loss_avg = total_loss / max(total_count, 1)
    return clean_np, noisy_np, pred_np, loss_avg, elapsed_ms, total_samples


@torch.no_grad()
def evaluate_loader(model, loader, device, target_sequence: str, append_mode: str) -> Dict[str, float]:
    clean_np, noisy_np, pred_np, loss, _, _ = predict_all(
        model, loader, device, target_sequence, append_mode, measure_time=False
    )
    metrics = metric_dict(clean_np, noisy_np, pred_np)
    metrics["loss"] = float(loss)
    return metrics


def save_json(obj: Dict, path: str | os.PathLike) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def print_overall(metrics: Dict[str, float], method_name: str) -> None:
    print("=" * 96)
    print(f"Noisy   CC={metrics['noisy_cc']:.4f}, RRMSE_t={metrics['noisy_rrmse_t']:.4f}, "
          f"RRMSE_f={metrics['noisy_rrmse_f']:.4f}, SNR={metrics['noisy_snr']:.4f}")
    print(f"{method_name:<7} CC={metrics['pred_cc']:.4f}, RRMSE_t={metrics['pred_rrmse_t']:.4f}, "
          f"RRMSE_f={metrics['pred_rrmse_f']:.4f}, SNR={metrics['pred_snr']:.4f}, "
          f"SNRi={metrics['snr_improvement']:.4f}")
    print("=" * 96)


def print_snr_table(clean_np: np.ndarray, noisy_np: np.ndarray, pred_np: np.ndarray,
                    snr_grid: List[float], method_name: str) -> List[Dict[str, float]]:
    n_total = int(clean_np.shape[0])
    n_snr = len(snr_grid)
    if n_snr <= 0 or n_total % n_snr != 0:
        print(f"[WARN] Cannot print SNR table: total={n_total}, num_snr={n_snr}")
        return []
    block = n_total // n_snr
    rows = []
    print("=" * 112)
    print(f"SNR(dB) | Noisy CC Noisy RRMSE_t Noisy RRMSE_f Noisy SNR | {method_name} CC {method_name} RRMSE_t {method_name} RRMSE_f {method_name} SNR")
    print("-" * 112)
    for i, snr_db in enumerate(snr_grid):
        s, e = i * block, (i + 1) * block
        m = metric_dict(clean_np[s:e], noisy_np[s:e], pred_np[s:e])
        row = {"snr_db": float(snr_db), **m}
        rows.append(row)
        print(f"{float(snr_db):7.1f} | "
              f"{m['noisy_cc']:8.4f} {m['noisy_rrmse_t']:14.4f} {m['noisy_rrmse_f']:14.4f} {m['noisy_snr']:9.4f} | "
              f"{m['pred_cc']:8.4f} {m['pred_rrmse_t']:14.4f} {m['pred_rrmse_f']:14.4f} {m['pred_snr']:9.4f}")
    print("=" * 112)
    return rows


def build_model_from_args(args, channels: int, seq_len: int, device: torch.device):
    run_cfg = RunConfig(
        channels=int(channels),
        seq_len=int(seq_len),
        target_sequence=args.target_sequence,
        num_layers=int(args.num_layers),
        d_model=int(args.d_model),
        d_ff=int(args.d_ff),
        heads=int(args.heads),
        dropout=float(args.dropout),
    )
    return build_art_model(run_cfg).to(device)


def train(args) -> None:
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")
    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    data_cfg, train_loader, val_loader, test_loader = make_loaders(
        args.config, args.batch_size, args.test_batch_size, args.num_workers
    )
    channels, seq_len = int(data_cfg["channels"]), int(data_cfg["seq_len"])
    model = build_model_from_args(args, channels, seq_len, device)
    param_info = count_parameters(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print("========== ART EEGDenoiseNet Training ==========")
    print("Zero-intrusion adapter: original ART/SSED files are not modified.")
    print(f"device={device}, channels={channels}, seq_len={seq_len}")
    print(f"epochs={args.epochs}, batch_size={args.batch_size}, test_batch_size={args.test_batch_size}, lr={args.lr}")
    print(f"target_sequence={args.target_sequence}, append_mode={args.append_mode}, num_layers={args.num_layers}, d_model={args.d_model}")
    print(f"Parameter count: {param_info['parameters_million']:.4f} M")

    best_val = float("inf")
    best_epoch = -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        count = 0
        for clean, noisy in train_loader:
            clean = clean.to(device, non_blocking=True).float()
            noisy = noisy.to(device, non_blocking=True).float()
            optimizer.zero_grad(set_to_none=True)
            pred = art_forward(model, noisy, clean=clean, target_sequence=args.target_sequence, append_mode=args.append_mode)
            loss = art_loss(pred, clean, ignore_last=args.ignore_last_loss)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            loss_sum += float(loss.item()) * int(clean.shape[0])
            count += int(clean.shape[0])
        train_loss = loss_sum / max(count, 1)

        if epoch % args.valid_epoch_interval == 0 or epoch == args.epochs:
            val_metrics = evaluate_loader(model, val_loader, device, args.target_sequence, args.append_mode)
            val_loss = float(val_metrics["loss"])
            print(f"Epoch {epoch:04d}/{args.epochs} | train_loss={train_loss:.6f} | "
                  f"val_loss={val_loss:.6f} | val_cc={val_metrics['pred_cc']:.4f} | "
                  f"val_rrmse_t={val_metrics['pred_rrmse_t']:.4f} | val_snr={val_metrics['pred_snr']:.4f}")
            if val_loss < best_val:
                best_val = val_loss
                best_epoch = epoch
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_loss": best_val,
                    "args": vars(args),
                    "data_cfg": data_cfg,
                }, ckpt_dir / "best_model.pt")
                print(f"Best validation loss updated to {best_val:.6f} at epoch {best_epoch}")
        else:
            print(f"Epoch {epoch:04d}/{args.epochs} | train_loss={train_loss:.6f}")

    torch.save({
        "epoch": args.epochs,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
        "args": vars(args),
        "data_cfg": data_cfg,
    }, ckpt_dir / "last_model.pt")

    if args.mode == "train_test":
        args.checkpoint = str(ckpt_dir / "best_model.pt")
        test(args, model=model, data_cfg=data_cfg, test_loader=test_loader, device=device, param_info=param_info)


def load_state(model, checkpoint_path: str, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt
    model.load_state_dict(state, strict=True)
    return ckpt


def test(args, model=None, data_cfg=None, test_loader=None, device=None, param_info=None) -> None:
    if device is None:
        set_seed(args.seed)
        device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")
    if data_cfg is None or test_loader is None:
        data_cfg, _, _, test_loader = make_loaders(args.config, args.batch_size, args.test_batch_size, args.num_workers)
    channels, seq_len = int(data_cfg["channels"]), int(data_cfg["seq_len"])
    if model is None:
        model = build_model_from_args(args, channels, seq_len, device)
    if param_info is None:
        param_info = count_parameters(model)
    if args.checkpoint:
        load_state(model, args.checkpoint, device)
        print(f"Loaded checkpoint: {args.checkpoint}")

    print("========== ART EEGDenoiseNet Testing ==========")
    print(f"Parameter count: {param_info['parameters_million']:.4f} M")
    clean_np, noisy_np, pred_np, loss, elapsed_ms, samples = predict_all(
        model, test_loader, device, args.target_sequence, args.append_mode, measure_time=True
    )
    metrics = metric_dict(clean_np, noisy_np, pred_np)
    metrics["loss"] = float(loss)
    metrics.update(param_info)
    metrics["inference_time_ms_total"] = float(elapsed_ms or 0.0)
    metrics["inference_time_ms_per_sample"] = float((elapsed_ms or 0.0) / max(samples, 1))
    metrics["test_samples"] = int(samples)
    metrics["timing_note"] = "No warm-up; timing covers ART forward path over the test loader."

    print_overall(metrics, args.method_name)
    print(f"{args.method_name} inference time: {metrics['inference_time_ms_per_sample']:.4f} ms/sample, "
          f"total={metrics['inference_time_ms_total'] / 1000.0:.4f}s, N={samples}, no warm-up")

    snr_grid = data_cfg.get("test_snr_grid", [-7.0, -5.0, -2.0, 0.0, 2.0, 6.0, 12.0])
    snr_rows = print_snr_table(clean_np, noisy_np, pred_np, [float(x) for x in snr_grid], args.method_name)
    metrics["snr_rows"] = snr_rows
    save_json(metrics, Path(args.output_dir) / "test_metrics.json")


def parse_args():
    p = argparse.ArgumentParser(description="Zero-intrusion ART adapter for EEGDenoiseNet V5.0.")
    p.add_argument("--mode", type=str, default="train_test", choices=["train", "test", "train_test"])
    p.add_argument("--config", type=str, default="eegdnet_adapter/EEGDenoiseNet.yaml")
    p.add_argument("--checkpoint", type=str, default="")
    p.add_argument("--output_dir", type=str, default="runs/ART_EEGDenoiseNet_ep20")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--test_batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--valid_epoch_interval", type=int, default=5)
    p.add_argument("--target_sequence", type=str, default="noise", choices=["noise", "null", "clean"])
    p.add_argument("--append_mode", type=str, default="zero", choices=["zero", "noisy", "repeat"])
    p.add_argument("--ignore_last_loss", action="store_true", default=True)
    p.add_argument("--no_ignore_last_loss", action="store_false", dest="ignore_last_loss")
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--d_ff", type=int, default=2048)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--method_name", type=str, default="ART")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode in {"train", "train_test"}:
        train(args)
    else:
        test(args)


if __name__ == "__main__":
    main()
