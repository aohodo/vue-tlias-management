import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    import yaml
except ImportError as exc:
    raise ImportError("Please install pyyaml: pip install pyyaml") from exc

from band2cleanformer.datasets import build_datasets
from band2cleanformer.metrics import evaluate_arrays
from band2cleanformer.models import ChannelSharedBand2CleanFormer, count_parameters


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        if path.endswith(".json"):
            return json.load(f)
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def unwrap_model(model: nn.Module) -> nn.Module:
    return getattr(model, "_orig_mod", model)


def parameter_report(model: nn.Module) -> Dict[str, float]:
    base = unwrap_model(model)
    total_params = sum(p.numel() for p in base.parameters())
    trainable_params = sum(p.numel() for p in base.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params
    buffer_params = sum(b.numel() for b in base.buffers())
    param_size_mb = sum(p.numel() * p.element_size() for p in base.parameters()) / (1024 ** 2)
    buffer_size_mb = sum(b.numel() * b.element_size() for b in base.buffers()) / (1024 ** 2)
    return {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "non_trainable_params": int(non_trainable_params),
        "buffer_elements": int(buffer_params),
        "param_size_mb": float(param_size_mb),
        "buffer_size_mb": float(buffer_size_mb),
        "model_state_size_mb": float(param_size_mb + buffer_size_mb),
    }


def make_model(config: Dict[str, Any]) -> ChannelSharedBand2CleanFormer:
    model_cfg = config.get("model", {})
    sample_rate = float(config.get("dataset", {}).get("target_fs", model_cfg.get("sample_rate", 256)))
    bands = model_cfg.get("bands", None)
    if bands is not None:
        parsed_bands = []
        for item in bands:
            lo = float(item[0])
            hi = None if item[1] is None else float(item[1])
            parsed_bands.append((lo, hi))
        bands = parsed_bands

    kwargs = dict(
        sample_rate=sample_rate,
        d_model=int(model_cfg.get("d_model", 64)),
        nhead=int(model_cfg.get("nhead", 4)),
        num_layers=int(model_cfg.get("num_layers", 3)),
        dim_feedforward=int(model_cfg.get("dim_feedforward", 256)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        max_len=int(model_cfg.get("max_len", 4096)),
        conv_blocks=int(model_cfg.get("conv_blocks", 2)),
        temporal_downsample=int(model_cfg.get("temporal_downsample", 1)),
    )
    if bands is not None:
        kwargs["bands"] = bands
    return ChannelSharedBand2CleanFormer(**kwargs)


def move_batch(batch, device):
    if len(batch) < 2:
        raise ValueError("Dataset must return at least (clean, noisy)")
    clean = batch[0].to(device, non_blocking=True).float()
    noisy = batch[1].to(device, non_blocking=True).float()
    return clean, noisy


def maybe_sample_training_channels(clean: torch.Tensor, noisy: torch.Tensor, train_cfg: Dict[str, Any]):
    """
    Speed option for channel-shared training.

    Full multi-channel training sends [B, 19, T] to the model, which internally becomes
    [B*19, T]. Since the model weights are shared across channels, channel sampling
    can train the same single-channel model without changing the dataset code.
    Evaluation/inference can still run on all channels.
    """
    mode = str(train_cfg.get("channel_mode", "all")).lower()
    if clean.dim() != 3 or noisy.dim() != 3 or mode in ("all", "none", "full"):
        return clean, noisy

    bsz, channels, _ = clean.shape
    if mode in ("random_per_sample", "one_per_sample"):
        idx = torch.randint(0, channels, (bsz,), device=clean.device)
        arange = torch.arange(bsz, device=clean.device)
        return clean[arange, idx, :], noisy[arange, idx, :]

    if mode in ("subset", "random_subset"):
        k = int(train_cfg.get("channels_per_batch", 1))
        k = max(1, min(k, channels))
        idx = torch.randperm(channels, device=clean.device)[:k]
        return clean[:, idx, :], noisy[:, idx, :]

    raise ValueError(f"Unknown train.channel_mode={mode}")


def forward_with_channel_chunks(model, noisy: torch.Tensor, chunk_size: int = 0) -> torch.Tensor:
    if chunk_size is None or int(chunk_size) <= 0 or noisy.dim() != 3:
        return model(noisy)
    bsz, channels, seq_len = noisy.shape
    flat = noisy.reshape(bsz * channels, seq_len)
    outs = []
    chunk_size = int(chunk_size)
    for start in range(0, flat.shape[0], chunk_size):
        outs.append(model(flat[start:start + chunk_size]))
    return torch.cat(outs, dim=0).reshape(bsz, channels, seq_len)


def make_scheduler(optimizer, train_cfg: Dict[str, Any], epochs: int):
    """Default is no scheduler, matching the paper-level setting of fixed lr=1e-3."""
    scheduler_name = str(train_cfg.get("scheduler", "none")).lower()
    if scheduler_name in ("none", "no", "off", "false", "constant", "fixed"):
        return None
    if scheduler_name in ("cosine", "cosineannealing", "cosine_annealing"):
        min_lr = float(train_cfg.get("min_lr", 1e-5))
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(epochs, 1), eta_min=min_lr
        )
    raise ValueError(f"Unknown train.scheduler={scheduler_name}")


def get_current_lr(optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])


def cuda_sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def evaluate(model, loader, device, use_amp=False, channel_chunk_size: int = 0, max_batches: int = 0):
    """
    Evaluate with the user-provided EEGDfs-style metrics.

    Metrics are computed after concatenating the whole evaluated split:
        RRMSE      -> rrmse_t
        RRMSE_s    -> rrmse_f
        CC
        SNR input/output/improvement

    This avoids averaging incompatible per-batch ratios and follows the
    uploaded metrics(2).py implementation.
    """
    model.eval()
    clean_all = []
    noisy_all = []
    pred_all = []

    for batch_idx, batch in enumerate(loader):
        if max_batches and batch_idx >= int(max_batches):
            break
        clean, noisy = move_batch(batch, device)
        with torch.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            pred = forward_with_channel_chunks(model, noisy, chunk_size=channel_chunk_size)

        clean_all.append(clean.detach().float().cpu().numpy())
        noisy_all.append(noisy.detach().float().cpu().numpy())
        pred_all.append(pred.detach().float().cpu().numpy())

    if len(clean_all) == 0:
        raise RuntimeError("Evaluation loader produced no batches.")

    clean_np = np.concatenate(clean_all, axis=0)
    noisy_np = np.concatenate(noisy_all, axis=0)
    pred_np = np.concatenate(pred_all, axis=0)

    return evaluate_arrays(clean_np, noisy_np, pred_np)


@torch.no_grad()
def benchmark_inference(
    model,
    loader,
    device,
    use_amp: bool = False,
    channel_chunk_size: int = 0,
    warmup_batches: int = 5,
    benchmark_batches: int = 30,
):
    """Measure forward-only inference time on the test loader.

    Data loading and metric computation are excluded. For multi-channel data [B, C, T],
    sample-level throughput counts windows [B], and channel-segment throughput counts [B*C].
    """
    model.eval()
    warmup_batches = max(0, int(warmup_batches))
    benchmark_batches = max(1, int(benchmark_batches))

    iterator = iter(loader)
    try:
        first_batch = next(iterator)
    except StopIteration as exc:
        raise RuntimeError("Benchmark loader produced no batches.") from exc

    _, first_noisy = move_batch(first_batch, device)
    input_shape = tuple(first_noisy.shape)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    for _ in range(warmup_batches):
        with torch.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            _ = forward_with_channel_chunks(model, first_noisy, chunk_size=channel_chunk_size)
    cuda_sync(device)

    total_forward_sec = 0.0
    total_samples = 0
    total_channel_segments = 0
    num_batches = 0

    # Time the first already-loaded batch and then subsequent loaded batches.
    timed_batches = [first_batch]
    for batch in iterator:
        timed_batches.append(batch)
        if len(timed_batches) >= benchmark_batches:
            break

    for batch in timed_batches[:benchmark_batches]:
        _, noisy = move_batch(batch, device)
        cuda_sync(device)
        t0 = time.perf_counter()
        with torch.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            _ = forward_with_channel_chunks(model, noisy, chunk_size=channel_chunk_size)
        cuda_sync(device)
        dt = time.perf_counter() - t0

        bsz = int(noisy.shape[0])
        channels = int(noisy.shape[1]) if noisy.dim() == 3 else 1
        total_forward_sec += dt
        total_samples += bsz
        total_channel_segments += bsz * channels
        num_batches += 1

    peak_memory_mb = None
    if device.type == "cuda":
        peak_memory_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))

    eps = 1e-12
    report = {
        "device": str(device),
        "amp": bool(use_amp and device.type == "cuda"),
        "input_shape_first_batch": list(input_shape),
        "warmup_batches": int(warmup_batches),
        "benchmark_batches": int(num_batches),
        "channel_chunk_size": int(channel_chunk_size or 0),
        "forward_time_total_sec": float(total_forward_sec),
        "forward_time_per_batch_ms": float(total_forward_sec * 1000.0 / max(num_batches, 1)),
        "forward_time_per_sample_ms": float(total_forward_sec * 1000.0 / max(total_samples, 1)),
        "throughput_samples_per_sec": float(total_samples / max(total_forward_sec, eps)),
        "forward_time_per_channel_segment_ms": float(total_forward_sec * 1000.0 / max(total_channel_segments, 1)),
        "throughput_channel_segments_per_sec": float(total_channel_segments / max(total_forward_sec, eps)),
        "peak_cuda_memory_mb": peak_memory_mb,
    }
    return report


def configure_runtime(train_cfg: Dict[str, Any]) -> None:
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = bool(train_cfg.get("allow_tf32", True))
        torch.backends.cudnn.allow_tf32 = bool(train_cfg.get("allow_tf32", True))
        try:
            torch.set_float32_matmul_precision(str(train_cfg.get("matmul_precision", "high")))
        except Exception:
            pass


def build_loaders(config: Dict[str, Any], train_cfg: Dict[str, Any], device: torch.device):
    train_set, val_set, test_set = build_datasets(config)
    print("Dataset sizes:", len(train_set), len(val_set), len(test_set))

    batch_size = int(train_cfg.get("batch_size", 128))
    num_workers = int(train_cfg.get("num_workers", 0))
    pin_memory = bool(train_cfg.get("pin_memory", device.type == "cuda"))
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=False,
                              num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, drop_last=False,
                            num_workers=num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, drop_last=False,
                             num_workers=num_workers, pin_memory=pin_memory)
    return train_loader, val_loader, test_loader


def train(config_path: str) -> None:
    config = load_config(config_path)
    train_cfg = config.get("train", {})
    configure_runtime(train_cfg)

    seed = int(config.get("seed", train_cfg.get("seed", 42)))
    set_seed(seed)

    out_dir = Path(train_cfg.get("out_dir", "runs/band2cleanformer"))
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config_used.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)

    device = torch.device(train_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    train_loader, val_loader, test_loader = build_loaders(config, train_cfg, device)

    model = make_model(config).to(device)
    model_report = parameter_report(model)
    print(model)
    print("Parameter report:", model_report)
    with open(out_dir / "model_report.json", "w", encoding="utf-8") as f:
        json.dump(model_report, f, indent=2)

    if bool(train_cfg.get("compile", False)) and hasattr(torch, "compile"):
        print("Compiling model with torch.compile ...")
        model = torch.compile(model)

    lr = float(train_cfg.get("lr", 1e-3))
    epochs = int(train_cfg.get("epochs", 200))
    weight_decay = float(train_cfg.get("weight_decay", 0.0))
    optimizer = torch.optim.Adam(unwrap_model(model).parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = make_scheduler(optimizer, train_cfg, epochs)
    criterion = nn.MSELoss()
    use_amp = bool(train_cfg.get("amp", False))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp and device.type == "cuda")
    grad_clip = float(train_cfg.get("grad_clip", 0.0))
    early_patience = int(train_cfg.get("early_patience", 0))
    eval_every = int(train_cfg.get("eval_every", 1))
    eval_channel_chunk_size = int(train_cfg.get("eval_channel_chunk_size", 0))
    max_train_batches = int(train_cfg.get("max_train_batches", 0))
    max_val_batches = int(train_cfg.get("max_val_batches", 0))

    best_val = float("inf")
    bad_epochs = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_samples = 0
        for batch_idx, batch in enumerate(train_loader):
            if max_train_batches and batch_idx >= max_train_batches:
                break
            clean, noisy = move_batch(batch, device)
            clean, noisy = maybe_sample_training_channels(clean, noisy, train_cfg)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
                pred = model(noisy)
                loss = criterion(pred, clean)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(unwrap_model(model).parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            train_loss_sum += float(loss.item()) * clean.shape[0]
            train_samples += clean.shape[0]

        if scheduler is not None:
            scheduler.step()
        train_loss = train_loss_sum / max(train_samples, 1)
        current_lr = get_current_lr(optimizer)
        do_eval = (eval_every <= 1) or (epoch % eval_every == 0) or (epoch == epochs)

        if do_eval:
            val_metrics = evaluate(
                model, val_loader, device, use_amp=use_amp,
                channel_chunk_size=eval_channel_chunk_size, max_batches=max_val_batches
            )
            record = {"epoch": epoch, "train_mse": train_loss, **{f"val_{k}": v for k, v in val_metrics.items()}, "lr": current_lr}
            history.append(record)
            print(
                f"Epoch {epoch:03d}/{epochs} | train_mse={train_loss:.6f} | "
                f"val_mse={val_metrics['mse']:.6f} | val_rrmse_t={val_metrics['rrmse_t']:.4f} | "
                f"val_rrmse_f={val_metrics['rrmse_f']:.4f} | val_cc={val_metrics['cc']:.4f} | "
                f"val_snr_imp={val_metrics.get('snr_imp', float('nan')):.4f} | lr={current_lr:.2e}"
            )

            if val_metrics["mse"] < best_val:
                best_val = val_metrics["mse"]
                bad_epochs = 0
                torch.save({
                    "model": unwrap_model(model).state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "best_val_mse": best_val,
                    "model_report": model_report,
                }, out_dir / "best.pt")
            else:
                bad_epochs += 1
        else:
            record = {"epoch": epoch, "train_mse": train_loss, "lr": current_lr}
            history.append(record)
            print(
                f"Epoch {epoch:03d}/{epochs} | train_mse={train_loss:.6f} | "
                f"val=skipped(eval_every={eval_every}) | lr={current_lr:.2e}"
            )

        torch.save({
            "model": unwrap_model(model).state_dict(),
            "config": config,
            "epoch": epoch,
            "best_val_mse": best_val,
            "model_report": model_report,
        }, out_dir / "last.pt")

        with open(out_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        if early_patience > 0 and bad_epochs >= early_patience:
            print(f"Early stopping at epoch {epoch}; best_val_mse={best_val:.6f}")
            break

    ckpt = torch.load(out_dir / "best.pt", map_location=device)
    unwrap_model(model).load_state_dict(ckpt["model"])
    test_metrics = evaluate(model, test_loader, device, use_amp=use_amp, channel_chunk_size=eval_channel_chunk_size)

    benchmark_enabled = bool(train_cfg.get("benchmark_inference", True))
    inference_report = {}
    if benchmark_enabled:
        benchmark_chunk = int(train_cfg.get("benchmark_channel_chunk_size", eval_channel_chunk_size))
        inference_report = benchmark_inference(
            model,
            test_loader,
            device,
            use_amp=use_amp,
            channel_chunk_size=benchmark_chunk,
            warmup_batches=int(train_cfg.get("benchmark_warmup_batches", 5)),
            benchmark_batches=int(train_cfg.get("benchmark_batches", 30)),
        )

    final_report = {
        **test_metrics,
        "total_params": model_report["total_params"],
        "trainable_params": model_report["trainable_params"],
        "model_state_size_mb": model_report["model_state_size_mb"],
        "inference": inference_report,
    }
    with open(out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)
    print("Best checkpoint:", out_dir / "best.pt")
    print("Model report:", model_report)
    print("Inference report:", inference_report)
    print("Test metrics:", final_report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    train(args.config)
