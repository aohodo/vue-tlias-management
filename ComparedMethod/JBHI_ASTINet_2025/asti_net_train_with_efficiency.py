import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from models import ASTI_Net
# from SSEDMutiChDataset import get_SSED_MultiChannel_dataset
from SSED_EMGDataset import get_SSED_MultiChannel_dataset


EPS = 1e-8


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_config(config_path: str) -> dict:
    path = Path(config_path).expanduser().resolve()
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg["_config_path"] = str(path)
    cfg["_config_dir"] = str(path.parent)
    return cfg


def resolve_path(path_value: str, config_dir: str) -> str:
    p = Path(path_value).expanduser()
    if p.is_absolute():
        return str(p)
    # First keep the original project-root relative path. If it does not exist,
    # fall back to relative-to-yaml, which is convenient when config is moved.
    if p.exists():
        return str(p)
    q = Path(config_dir) / p
    return str(q)


def normalize_batch(batch):
    """Dataset returns (clean, noisy) with shape [B, C, L]. Model expects [B, 1, C, L]."""
    clean, noisy = batch
    if noisy.ndim == 3:
        noisy = noisy.unsqueeze(1)
    if clean.ndim == 3:
        clean = clean.unsqueeze(1)
    return clean.float(), noisy.float()


def mse_metric(pred, target):
    return torch.mean((pred - target) ** 2)


def cc_metric(pred, target):
    p = pred.reshape(pred.shape[0], -1)
    t = target.reshape(target.shape[0], -1)
    p = p - p.mean(dim=1, keepdim=True)
    t = t - t.mean(dim=1, keepdim=True)
    cc = torch.sum(p * t, dim=1) / (torch.sqrt(torch.sum(p ** 2, dim=1)) * torch.sqrt(torch.sum(t ** 2, dim=1)) + EPS)
    return cc.mean()


def rrmse_temporal_metric(pred, target):
    p = pred.reshape(pred.shape[0], -1)
    t = target.reshape(target.shape[0], -1)
    num = torch.sqrt(torch.mean((p - t) ** 2, dim=1))
    den = torch.sqrt(torch.mean(t ** 2, dim=1)) + EPS
    return (num / den).mean()


def rrmse_spectral_metric(pred, target):
    pred_f = torch.fft.rfft(pred.squeeze(1), dim=-1).abs()
    target_f = torch.fft.rfft(target.squeeze(1), dim=-1).abs()
    p = pred_f.reshape(pred_f.shape[0], -1)
    t = target_f.reshape(target_f.shape[0], -1)
    num = torch.sqrt(torch.mean((p - t) ** 2, dim=1))
    den = torch.sqrt(torch.mean(t ** 2, dim=1)) + EPS
    return (num / den).mean()


def snr_metric(pred, target):
    p = pred.reshape(pred.shape[0], -1)
    t = target.reshape(target.shape[0], -1)
    signal_power = torch.sum(t ** 2, dim=1)
    noise_power = torch.sum((p - t) ** 2, dim=1) + EPS
    return (10.0 * torch.log10(signal_power / noise_power + EPS)).mean()


def compute_metrics(pred, target):
    return {
        "mse": mse_metric(pred, target),
        "rrmse_t": rrmse_temporal_metric(pred, target),
        "rrmse_f": rrmse_spectral_metric(pred, target),
        "cc": cc_metric(pred, target),
        "snr": snr_metric(pred, target),
    }


def tensor_to_float_dict(metrics):
    return {k: float(v.detach().cpu().item() if torch.is_tensor(v) else v) for k, v in metrics.items()}


def count_model_report(model: nn.Module) -> dict:
    """Return parameter counts and approximate state size for reporting."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params
    buffer_elements = sum(b.numel() for b in model.buffers())

    param_size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
    buffer_size_mb = sum(b.numel() * b.element_size() for b in model.buffers()) / (1024 ** 2)

    return {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "non_trainable_params": int(non_trainable_params),
        "buffer_elements": int(buffer_elements),
        "parameters_million": float(total_params / 1e6),
        "trainable_parameters_million": float(trainable_params / 1e6),
        "param_size_mb": float(param_size_mb),
        "buffer_size_mb": float(buffer_size_mb),
        "model_state_size_mb": float(param_size_mb + buffer_size_mb),
    }


def cuda_synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_forward_time(
    model: nn.Module,
    loader,
    device: torch.device,
    warmup_batches: int = 1,
    benchmark_batches: int = 30,
    amp: bool = False,
) -> dict:
    """
    Benchmark model(noisy) only. It excludes metric computation, CPU transfer, and file saving.
    Each sample/window is one multi-channel EEG segment. channel-segment = one channel in one window.
    """
    model.eval()
    use_amp = bool(amp and device.type == "cuda")

    total_time_ms = 0.0
    measured_batches = 0
    measured_samples = 0
    measured_channel_segments = 0
    input_shape_first_batch = None
    peak_cuda_memory_mb = 0.0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, desc="Benchmark", leave=False)):
            clean, noisy = normalize_batch(batch)
            noisy = noisy.to(device, non_blocking=True)

            if input_shape_first_batch is None:
                input_shape_first_batch = list(noisy.shape)

            bs = noisy.shape[0]
            # noisy shape is usually [B, 1, C, L].
            if noisy.ndim >= 4:
                channels = noisy.shape[2]
            elif noisy.ndim >= 3:
                channels = noisy.shape[1]
            else:
                channels = 1

            # Warmup batches are executed but not counted.
            if batch_idx < warmup_batches:
                with torch.autocast(device_type="cuda", enabled=use_amp):
                    _ = model(noisy)
                continue

            if measured_batches >= benchmark_batches:
                break

            cuda_synchronize(device)
            start = time.perf_counter()

            with torch.autocast(device_type="cuda", enabled=use_amp):
                _ = model(noisy)

            cuda_synchronize(device)
            end = time.perf_counter()

            elapsed_ms = (end - start) * 1000.0
            total_time_ms += elapsed_ms
            measured_batches += 1
            measured_samples += bs
            measured_channel_segments += bs * channels

    if device.type == "cuda":
        peak_cuda_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    if measured_batches > 0 and measured_samples > 0:
        per_batch_ms = total_time_ms / measured_batches
        per_sample_ms = total_time_ms / measured_samples
        throughput_samples = measured_samples / (total_time_ms / 1000.0)
    else:
        per_batch_ms = 0.0
        per_sample_ms = 0.0
        throughput_samples = 0.0

    if measured_channel_segments > 0:
        per_channel_segment_ms = total_time_ms / measured_channel_segments
        throughput_channel_segments = measured_channel_segments / (total_time_ms / 1000.0)
    else:
        per_channel_segment_ms = 0.0
        throughput_channel_segments = 0.0

    return {
        "device": str(device),
        "amp": bool(use_amp),
        "input_shape_first_batch": input_shape_first_batch,
        "warmup_batches": int(warmup_batches),
        "benchmark_batches": int(measured_batches),
        "benchmark_samples": int(measured_samples),
        "benchmark_channel_segments": int(measured_channel_segments),
        "inference_backend": "cuda_synchronize_perf_counter" if device.type == "cuda" else "perf_counter",
        "forward_time_total_sec": float(total_time_ms / 1000.0),
        "forward_time_total_ms": float(total_time_ms),
        "forward_time_per_batch_ms": float(per_batch_ms),
        "forward_time_per_sample_ms": float(per_sample_ms),
        "forward_time_per_window_ms": float(per_sample_ms),
        "throughput_windows_per_sec": float(throughput_samples),
        "forward_time_per_channel_segment_ms": float(per_channel_segment_ms),
        "throughput_channel_segments_per_sec": float(throughput_channel_segments),
        "peak_cuda_memory_mb": float(peak_cuda_memory_mb),
    }


def run_one_epoch(model, loader, optimizer, criterion, device, train_mode: bool, amp: bool):
    model.train(train_mode)
    total_loss = 0.0
    total_metrics = {"mse": 0.0, "rrmse_t": 0.0, "rrmse_f": 0.0, "cc": 0.0, "snr": 0.0}
    num_batches = 0
    scaler = None
    if train_mode and amp and device.type == "cuda":
        if run_one_epoch.scaler is None:
            try:
                run_one_epoch.scaler = torch.amp.GradScaler("cuda", enabled=True)
            except Exception:
                run_one_epoch.scaler = None
        scaler = run_one_epoch.scaler

    context = torch.enable_grad() if train_mode else torch.no_grad()
    with context:
        for batch in tqdm(loader, desc="Train" if train_mode else "Eval", leave=False):
            clean, noisy = normalize_batch(batch)
            clean = clean.to(device, non_blocking=True)
            noisy = noisy.to(device, non_blocking=True)

            if train_mode:
                optimizer.zero_grad(set_to_none=True)

            if amp and device.type == "cuda":
                try:
                    autocast_context = torch.amp.autocast("cuda")
                except Exception:
                    autocast_context = torch.cuda.amp.autocast()
                with autocast_context:
                    pred = model(noisy)
                    loss = criterion(pred, clean)
                if train_mode:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
            else:
                pred = model(noisy)
                loss = criterion(pred, clean)
                if train_mode:
                    loss.backward()
                    optimizer.step()

            metrics = compute_metrics(pred.detach(), clean.detach())
            total_loss += float(loss.detach().cpu().item())
            for k, v in metrics.items():
                total_metrics[k] += float(v.detach().cpu().item())
            num_batches += 1

    out = {k: v / max(num_batches, 1) for k, v in total_metrics.items()}
    out["loss"] = total_loss / max(num_batches, 1)
    return out


run_one_epoch.scaler = None


def evaluate_and_save(
    model,
    loader,
    device,
    out_dir: Path,
    benchmark_warmup_batches: int = 1,
    benchmark_batches: int = 30,
    amp: bool = False,
):
    model.eval()
    all_clean, all_noisy, all_pred = [], [], []
    metric_sums = {"mse": 0.0, "rrmse_t": 0.0, "rrmse_f": 0.0, "cc": 0.0, "snr": 0.0}
    n = 0

    # Parameter report is fixed for the model and independent of the dataset split.
    model_report = count_model_report(model)

    # Benchmark only the actual forward path model(noisy).
    inference_report = benchmark_forward_time(
        model=model,
        loader=loader,
        device=device,
        warmup_batches=benchmark_warmup_batches,
        benchmark_batches=benchmark_batches,
        amp=amp,
    )

    with torch.no_grad():
        for batch in tqdm(loader, desc="Test"):
            clean, noisy = normalize_batch(batch)
            clean = clean.to(device, non_blocking=True)
            noisy = noisy.to(device, non_blocking=True)

            use_amp = bool(amp and device.type == "cuda")
            with torch.autocast(device_type="cuda", enabled=use_amp):
                pred = model(noisy)

            metrics = compute_metrics(pred, clean)
            bs = clean.shape[0]
            for k, v in metrics.items():
                metric_sums[k] += float(v.detach().cpu().item()) * bs
            n += bs
            all_clean.append(clean.squeeze(1).cpu().numpy())
            all_noisy.append(noisy.squeeze(1).cpu().numpy())
            all_pred.append(pred.squeeze(1).cpu().numpy())

    final_metrics = {k: v / max(n, 1) for k, v in metric_sums.items()}

    final_metrics.update({
        "total_params": model_report["total_params"],
        "trainable_params": model_report["trainable_params"],
        "non_trainable_params": model_report["non_trainable_params"],
        "parameters_million": model_report["parameters_million"],
        "trainable_parameters_million": model_report["trainable_parameters_million"],
        "model_state_size_mb": model_report["model_state_size_mb"],
        "inference": inference_report,
    })

    clean_np = np.concatenate(all_clean, axis=0)
    noisy_np = np.concatenate(all_noisy, axis=0)
    pred_np = np.concatenate(all_pred, axis=0)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "test_predictions.npz", clean=clean_np, noisy=noisy_np, denoised=pred_np)
    with open(out_dir / "model_report.json", "w", encoding="utf-8") as f:
        json.dump(model_report, f, indent=2, ensure_ascii=False)
    with open(out_dir / "inference_report.json", "w", encoding="utf-8") as f:
        json.dump(inference_report, f, indent=2, ensure_ascii=False)
    with open(out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2, ensure_ascii=False)

    return final_metrics


def build_loaders(cfg: dict, batch_size: int, num_workers: int):
    train_set, val_set, test_set = get_SSED_MultiChannel_dataset(cfg)
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    return train_loader, val_loader, test_loader


def parse_args():
    parser = argparse.ArgumentParser(description="Train ASTI-Net on SSED multi-channel EEG dataset.")
    parser.add_argument("--config", default="SSED_M.yaml", help="Path to SSED yaml config.")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu", help="cpu, cuda, cuda:0, cuda:1, ...")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs in yaml. Default: yaml epochs or 50.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch_size in yaml. Default: yaml batch_size or 16.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning_rate in yaml. Default: yaml learning_rate or 5e-5.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--amp", action="store_true", help="Use mixed precision on CUDA.")
    parser.add_argument("--test-only", action="store_true", help="Only run testing after loading --resume.")
    parser.add_argument("--resume", default=None, help="Checkpoint path for resume/test-only.")
    parser.add_argument("--out-dir", default="runs/ASTI_SSED", help="Directory for checkpoints, metrics and predictions.")
    parser.add_argument("--benchmark-warmup-batches", type=int, default=1, help="Warmup batches excluded from inference-time measurement.")
    parser.add_argument("--benchmark-batches", type=int, default=30, help="Number of batches used for inference-time measurement.")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    # cfg["noise_path"] = resolve_path(cfg["noise_path"], cfg["_config_dir"])
    # cfg["EEG_path"] = resolve_path(cfg["EEG_path"], cfg["_config_dir"])

    seed = int(cfg.get("split_seed", 3407))
    setup_seed(seed)

    batch_size = int(args.batch_size if args.batch_size is not None else cfg.get("batch_size", 16))
    epochs = int(args.epochs if args.epochs is not None else cfg.get("epochs", 50))
    lr = float(args.lr if args.lr is not None else cfg.get("learning_rate", 5e-5))
    channels = int(cfg.get("channels", 19))
    seq_len = int(cfg.get("seq_len", 512))

    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("========== ASTI-Net SSED Runner ==========")
    print("config:", cfg["_config_path"])
    # print("EEG_path:", cfg["EEG_path"])
    # print("noise_path:", cfg["noise_path"])
    print("device:", device)
    print("channels:", channels, "seq_len:", seq_len)
    print("batch_size:", batch_size, "epochs:", epochs, "lr:", lr)

    train_loader, val_loader, test_loader = build_loaders(cfg, batch_size, args.num_workers)

    model = ASTI_Net(eeg_length=seq_len, cha_num=channels).to(device)
    model_report = count_model_report(model)
    print("Model report:", model_report)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)

    start_epoch = 0
    best_val = float("inf")
    best_path = ckpt_dir / "best.pth"
    last_path = ckpt_dir / "last.pth"

    if args.resume is not None:
        state = torch.load(args.resume, map_location=device)
        model.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state)
        if isinstance(state, dict):
            optimizer_state = state.get("optimizer")
            if optimizer_state is not None and not args.test_only:
                optimizer.load_state_dict(optimizer_state)
            start_epoch = int(state.get("epoch", 0))
            best_val = float(state.get("best_val", best_val))
        print("Loaded checkpoint:", args.resume)

    if not args.test_only:
        history = []
        for epoch in range(start_epoch, epochs):
            train_metrics = run_one_epoch(model, train_loader, optimizer, criterion, device, train_mode=True, amp=args.amp)
            val_metrics = run_one_epoch(model, val_loader, optimizer, criterion, device, train_mode=False, amp=False)
            record = {"epoch": epoch + 1, "train": train_metrics, "val": val_metrics}
            history.append(record)

            print(
                f"Epoch {epoch + 1:03d}/{epochs:03d} | "
                f"train loss {train_metrics['loss']:.6f} cc {train_metrics['cc']:.4f} rrmse_t {train_metrics['rrmse_t']:.4f} snr {train_metrics['snr']:.4f} | "
                f"val loss {val_metrics['loss']:.6f} cc {val_metrics['cc']:.4f} rrmse_t {val_metrics['rrmse_t']:.4f} rrmse_f {val_metrics['rrmse_f']:.4f} snr {val_metrics['snr']:.4f} "
            )

            state = {
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_val": best_val,
                "config": cfg,
            }
            torch.save(state, last_path)
            if val_metrics["loss"] < best_val:
                best_val = val_metrics["loss"]
                state["best_val"] = best_val
                torch.save(state, best_path)
                print("Saved best checkpoint:", best_path)

        with open(out_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

    if best_path.exists() and not args.test_only:
        state = torch.load(best_path, map_location=device)
        model.load_state_dict(state["model"])
        print("Loaded best checkpoint for final test:", best_path)

    test_metrics = evaluate_and_save(
        model,
        test_loader,
        device,
        out_dir,
        benchmark_warmup_batches=args.benchmark_warmup_batches,
        benchmark_batches=args.benchmark_batches,
        amp=args.amp,
    )
    print("========== Test metrics ==========")
    print(test_metrics)
    print("========== Efficiency summary ==========")
    print(f"Params: {test_metrics['trainable_parameters_million']:.4f} M")
    print(f"Model state size: {test_metrics['model_state_size_mb']:.4f} MB")
    print(f"Time per window: {test_metrics['inference']['forward_time_per_window_ms']:.4f} ms")
    print(f"Time per channel-segment: {test_metrics['inference']['forward_time_per_channel_segment_ms']:.4f} ms")
    print(f"Throughput windows/s: {test_metrics['inference']['throughput_windows_per_sec']:.4f}")
    print("Saved predictions:", out_dir / "test_predictions.npz")
    print("Saved metrics:", out_dir / "test_metrics.json")


if __name__ == "__main__":
    main()
