from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
from torch.utils.data import DataLoader
# from .data import get_ssed_dataloaders
from .models.denoisemamba import build_model
from .utils.checkpoint import save_checkpoint
from .utils.config import apply_overrides, common_arg_parser, load_config, save_config
from .utils.metrics import MetricAccumulator
from .utils.seed import set_seed
from .data.ssed_multi_channel import get_SSED_MultiChannel_dataset
from .data.ssed_multi_channel_EMG import get_SSED_EMG_dataset


def resolve_device(device: str | None) -> torch.device:
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def train_one_epoch(model: nn.Module, loader, optimizer, criterion, device, scaler=None,
                    amp: bool = True, grad_clip: float | None = None, log_interval: int = 20) -> Tuple[float, Dict[str, float]]:
    model.train()
    total_loss = 0.0
    n = 0
    pbar = tqdm(loader, desc="train", leave=False)
    for step, (clean, noisy) in enumerate(pbar, start=1):
        clean = clean.to(device, non_blocking=True)
        noisy = noisy.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        use_amp = bool(amp and device.type == "cuda")
        with torch.autocast(device_type="cuda", enabled=use_amp):
            pred = model(noisy)
            loss = criterion(pred, clean)
        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            if grad_clip is not None and grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip is not None and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        bs = clean.shape[0]
        total_loss += float(loss.detach().cpu()) * bs
        n += bs
        if step % log_interval == 0:
            pbar.set_postfix(loss=total_loss / max(n, 1))
    return total_loss / max(n, 1), {"loss": total_loss / max(n, 1)}


# @torch.no_grad()
# def evaluate(model: nn.Module, loader, criterion, device, amp: bool = True) -> Tuple[float, Dict[str, float]]:
#     model.eval()
#     total_loss = 0.0
#     n = 0
#     acc = MetricAccumulator()
#     for clean, noisy in tqdm(loader, desc="eval", leave=False):
#         clean = clean.to(device, non_blocking=True)
#         noisy = noisy.to(device, non_blocking=True)
#         use_amp = bool(amp and device.type == "cuda")
#         with torch.autocast(device_type="cuda", enabled=use_amp):
#             pred = model(noisy)
#             loss = criterion(pred, clean)
#         bs = clean.shape[0]
#         total_loss += float(loss.detach().cpu()) * bs
#         n += bs
#         acc.update(pred, clean)
#     metrics = acc.compute()
#     metrics["loss"] = total_loss / max(n, 1)
#     return metrics["loss"], metrics
import time
from typing import Dict, Tuple

import torch
import torch.nn as nn
from tqdm.auto import tqdm


def count_model_parameters(model: nn.Module) -> Dict[str, float]:
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "parameters": total_params,
        "trainable_parameters": trainable_params,
        "parameters_million": total_params / 1e6,
        "trainable_parameters_million": trainable_params / 1e6,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    criterion,
    device,
    amp: bool = True,
    benchmark_warmup_batches: int = 1,
    benchmark_batches: int = 30,
) -> Tuple[float, Dict[str, float]]:

    model.eval()

    if not isinstance(device, torch.device):
        device = torch.device(device)

    use_amp = bool(amp and device.type == "cuda")
    use_cuda_event = device.type == "cuda"

    total_loss = 0.0
    n = 0
    acc = MetricAccumulator()

    # =========================
    # 参数量统计
    # =========================
    param_report = count_model_parameters(model)

    # =========================
    # 推理时间统计变量
    # =========================
    benchmark_time_ms_total = 0.0
    benchmark_batch_count = 0
    benchmark_sample_count = 0

    for batch_idx, (clean, noisy) in enumerate(tqdm(loader, desc="eval", leave=False)):
        clean = clean.to(device, non_blocking=True)
        noisy = noisy.to(device, non_blocking=True)

        bs = clean.shape[0]

        # 前 benchmark_warmup_batches 个 batch 只做预热，不计时
        timing_this_batch = (
            batch_idx >= benchmark_warmup_batches
            and benchmark_batch_count < benchmark_batches
        )

        # =========================
        # 只统计 model(noisy) 的前向时间
        # 不把 loss、metrics、cpu/numpy、保存文件算进去
        # =========================
        if timing_this_batch and use_cuda_event:
            starter = torch.cuda.Event(enable_timing=True)
            ender = torch.cuda.Event(enable_timing=True)

            with torch.autocast(device_type="cuda", enabled=use_amp):
                starter.record()
                pred = model(noisy)
                ender.record()

            torch.cuda.synchronize(device)
            elapsed_ms = starter.elapsed_time(ender)

            benchmark_time_ms_total += elapsed_ms
            benchmark_batch_count += 1
            benchmark_sample_count += bs

            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = criterion(pred, clean)

        elif timing_this_batch:
            start = time.perf_counter()

            with torch.autocast(device_type="cuda", enabled=False):
                pred = model(noisy)

            end = time.perf_counter()
            elapsed_ms = (end - start) * 1000.0

            benchmark_time_ms_total += elapsed_ms
            benchmark_batch_count += 1
            benchmark_sample_count += bs

            loss = criterion(pred, clean)

        else:
            with torch.autocast(device_type="cuda", enabled=use_amp):
                pred = model(noisy)
                loss = criterion(pred, clean)

        total_loss += float(loss.detach().cpu()) * bs
        n += bs

        acc.update(pred, clean)

    metrics = acc.compute()
    metrics["loss"] = total_loss / max(n, 1)

    # =========================
    # 加入参数量
    # =========================
    metrics.update(param_report)

    # =========================
    # 加入推理时间
    # =========================
    metrics["inference_backend"] = "cuda_event" if use_cuda_event else "perf_counter"
    metrics["benchmark_warmup_batches"] = benchmark_warmup_batches
    metrics["benchmark_batches"] = benchmark_batch_count
    metrics["benchmark_samples"] = benchmark_sample_count

    if benchmark_batch_count > 0 and benchmark_sample_count > 0:
        metrics["inference_time_ms_total"] = benchmark_time_ms_total
        metrics["inference_time_ms_per_batch"] = benchmark_time_ms_total / benchmark_batch_count
        metrics["inference_time_ms_per_sample"] = benchmark_time_ms_total / benchmark_sample_count
        metrics["throughput_samples_per_second"] = benchmark_sample_count / (benchmark_time_ms_total / 1000.0)
    else:
        metrics["inference_time_ms_total"] = 0.0
        metrics["inference_time_ms_per_batch"] = 0.0
        metrics["inference_time_ms_per_sample"] = 0.0
        metrics["throughput_samples_per_second"] = 0.0

    return metrics["loss"], metrics


def run_training(config: Dict) -> None:
    set_seed(int(config.get("seed", 2026)))
    num_threads = int(config.get("train", {}).get("num_threads", 4))
    if num_threads > 0:
        torch.set_num_threads(num_threads)
    device = resolve_device(config.get("train", {}).get("device", "auto"))
    save_dir = Path(config.get("train", {}).get("save_dir", "./runs/denoisemamba_EMG"))
    save_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, save_dir / "config_resolved.yaml")

    batch_size = int(config.get("train", {}).get("batch_size", 64))
    num_workers = int(config.get("train", {}).get("num_workers", 0))
    train_set, val_set, test_set = get_SSED_MultiChannel_dataset(config["data"]) 
    train_loader = DataLoader(train_set,
                              batch_size,
                              shuffle=True, drop_last=False, num_workers=num_workers )
    val_loader = DataLoader(val_set,
                            batch_size,
                            drop_last=False,num_workers=num_workers )
    test_loader = DataLoader(test_set,
                             batch_size=64, drop_last=False,num_workers=num_workers )
    # train_loader, val_loader, test_loader = get_ssed_dataloaders(config["data"], batch_size=batch_size, num_workers=num_workers)

    model = build_model(config).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"device={device}, train={len(train_loader.dataset)}, val={len(val_loader.dataset)}, test={len(test_loader.dataset)}")
    print(f"trainable parameters: {n_params/1e6:.3f} M")

    criterion = nn.MSELoss()
    optimizer = AdamW(model.parameters(), lr=float(config["train"].get("lr", 1e-3)),
                      weight_decay=float(config["train"].get("weight_decay", 0.01)))
    scheduler_cfg = config.get("scheduler", {})
    scheduler = ReduceLROnPlateau(optimizer, mode=scheduler_cfg.get("mode", "min"),
                                  factor=float(scheduler_cfg.get("factor", 0.5)),
                                  patience=int(scheduler_cfg.get("patience", 3)))
    amp = bool(config.get("train", {}).get("amp", True))
    scaler = torch.cuda.amp.GradScaler(enabled=amp and device.type == "cuda")
    grad_clip = config.get("train", {}).get("grad_clip", 1.0)
    log_interval = int(config.get("train", {}).get("log_interval", 20))

    best_val = float("inf")
    history = []
    epochs = int(config.get("train", {}).get("epochs", 50))
    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")
        train_loss, train_metrics = train_one_epoch(model, train_loader, optimizer, criterion, device,
                                                    scaler=scaler, amp=amp, grad_clip=grad_clip,
                                                    log_interval=log_interval)
        val_loss, val_metrics = evaluate(model, val_loader, criterion, device, amp=amp)
        scheduler.step(val_loss)
        lr = optimizer.param_groups[0]["lr"]
        row = {"epoch": epoch, "lr": lr, "train_loss": train_loss, **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
    
        history.append(row)
        print(json.dumps(row, indent=2))
    

        save_checkpoint(save_dir / "last.pt", model, optimizer, scheduler, epoch, best_val, config)
        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(save_dir / "best.pt", model, optimizer, scheduler, epoch, best_val, config)
            print(f"saved best checkpoint: val_loss={best_val:.6f}")
        with open(save_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    # Final test with the best in-memory state if last epoch is best; otherwise user can call evaluate.py.
    print("Training finished. Best checkpoint saved to", save_dir / "best.pt")


def main() -> None:
    parser = common_arg_parser("Train DenoiseMamba on SSED multi-channel EEG")
    args = parser.parse_args()
    config = apply_overrides(load_config(args.config), args)
    run_training(config)


if __name__ == "__main__":
    main()
