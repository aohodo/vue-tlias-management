"""
Utilities for adapting the official ART Transformer implementation to the SSED
multi-channel EEG denoising protocol.

This adapter keeps the official ART model body in model/tf_model.py unchanged.
The main adaptation is the dataset interface and the target-sequence handling
needed for supervised noisy-to-clean training on SSED.
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from model import tf_model
from dataset.SSED_EMGDataset import get_SSED_EMG_dataset
from metrics import CC, RRMSE, RRMSE_s, SNR, SNR_improvement
from channel_mapping import map_19_to_30, select_19_from_30


@dataclass
class RunConfig:
    channels: int = 19
    seq_len: int = 512
    target_sequence: str = "noise"  # official practical ART variant: ARTnoise
    num_layers: int = 2              # official GitHub inference uses N=2
    d_model: int = 128               # paper: tau=128
    d_ff: int = 2048
    heads: int = 8                   # paper: h=8
    dropout: float = 0.1


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_yaml(path: str | os.PathLike) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_art_model(cfg: RunConfig) -> nn.Module:
    """Build ART while preserving the official Transformer implementation."""
    model = tf_model.make_model(
        src_vocab=cfg.channels,
        tgt_vocab=cfg.channels,
        N=cfg.num_layers,
        d_model=cfg.d_model,
        d_ff=cfg.d_ff,
        h=cfg.heads,
        dropout=cfg.dropout,
    )
    return model


def count_parameters(model: nn.Module) -> Dict[str, int | float]:
    """Return total/trainable parameter counts for reporting.

    The value ``parameters_million`` is rounded for convenient table entry,
    while the raw integer counts are also preserved in the JSON output.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "parameters": int(total),
        "trainable_parameters": int(trainable),
        "parameters_million": round(total / 1_000_000.0, 6),
        "trainable_parameters_million": round(trainable / 1_000_000.0, 6),
    }


@torch.no_grad()
def benchmark_inference(model: nn.Module,
                        loader: DataLoader,
                        device: torch.device,
                        target_sequence: str = "noise",
                        append_mode: str = "zero",
                        warmup_batches: int = 5,
                        benchmark_batches: int = 30,
                        use_30mapped: bool = False) -> Dict[str, int | float | str]:
    """Measure forward inference time on the current test loader.

    Timing covers the denoising forward path ``art_forward`` only. It excludes
    metric computation, CPU numpy conversion, JSON saving, and disk I/O. For
    CUDA, ``torch.cuda.Event`` is used and synchronized to avoid asynchronous
    timing errors. The reported per-sample latency is computed by dividing total
    measured wall time by the number of EEG windows processed.
    """
    model.eval()
    warmup_batches = max(int(warmup_batches), 0)
    benchmark_batches = max(int(benchmark_batches), 1)

    # Cache a small list of batches so that timing can run even when the test
    # loader has fewer batches than warmup + benchmark_batches.
    cached_batches = []
    for clean, noisy in loader:
        cached_batches.append((clean, noisy))
        if len(cached_batches) >= max(1, warmup_batches + benchmark_batches):
            break
    if not cached_batches:
        raise RuntimeError("Cannot benchmark inference because the loader is empty.")

    def get_batch(i: int):
        clean, noisy = cached_batches[i % len(cached_batches)]
        return clean.to(device, non_blocking=True).float(), noisy.to(device, non_blocking=True).float()

    def run_forward(noisy: torch.Tensor) -> torch.Tensor:
        if use_30mapped:
            return art_forward_30mapped(model, noisy, clean_19=None,
                                        target_sequence=target_sequence,
                                        append_mode=append_mode)
        return art_forward(model, noisy, clean=None, target_sequence=target_sequence,
                           append_mode=append_mode)

    # Warmup. This is important for CUDA kernels and cuDNN autotuning.
    for i in range(warmup_batches):
        clean, noisy = get_batch(i)
        _ = run_forward(noisy)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    measured_samples = 0
    if device.type == "cuda":
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        for i in range(benchmark_batches):
            clean, noisy = get_batch(warmup_batches + i)
            _ = run_forward(noisy)
            measured_samples += int(noisy.shape[0])
        end_event.record()
        torch.cuda.synchronize(device)
        elapsed_ms = float(start_event.elapsed_time(end_event))
        backend = "cuda_event"
    else:
        t0 = time.perf_counter()
        for i in range(benchmark_batches):
            clean, noisy = get_batch(warmup_batches + i)
            _ = run_forward(noisy)
            measured_samples += int(noisy.shape[0])
        elapsed_ms = float((time.perf_counter() - t0) * 1000.0)
        backend = "perf_counter"

    ms_per_batch = elapsed_ms / benchmark_batches
    ms_per_sample = elapsed_ms / max(measured_samples, 1)
    throughput = 1000.0 / ms_per_sample if ms_per_sample > 0 else float("inf")
    return {
        "inference_backend": backend,
        "benchmark_warmup_batches": int(warmup_batches),
        "benchmark_batches": int(benchmark_batches),
        "benchmark_samples": int(measured_samples),
        "inference_time_ms_total": round(elapsed_ms, 6),
        "inference_time_ms_per_batch": round(ms_per_batch, 6),
        "inference_time_ms_per_sample": round(ms_per_sample, 6),
        "throughput_samples_per_second": round(throughput, 6),
    }


def make_all_true_masks(src: torch.Tensor, tgt_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Non-autoregressive masks used for ART denoising.

    The NeuroImage paper states that the decoder masking mechanism is disabled
    so that the model can reconstruct the full EEG sequence in one step. The
    official repository still contains the old NLP-style mask utility; this
    adapter uses all-true masks to implement the non-autoregressive ART setting.
    """
    bsz, _, src_len = src.shape
    device = src.device
    src_mask = torch.ones((bsz, 1, src_len), dtype=torch.bool, device=device)
    tgt_mask = torch.ones((bsz, tgt_len, tgt_len), dtype=torch.bool, device=device)
    return src_mask, tgt_mask


def select_target_sequence(noisy: torch.Tensor,
                           clean: Optional[torch.Tensor],
                           mode: str) -> torch.Tensor:
    """Select decoder target sequence.

    ARTnoise: noisy input is used as the decoder target sequence. This is the
    practical variant used by the official inference code and the strongest ART
    variant reported in the NeuroImage paper.
    ARTnull: a zero matrix is used.
    ARTclean: pseudo-clean data are used; this is data leakage and only for
    diagnostic experiments, not for fair testing.
    """
    mode = mode.lower()
    if mode in {"noise", "noisy", "artnoise"}:
        return noisy
    if mode in {"null", "zero", "artnull"}:
        return torch.zeros_like(noisy)
    if mode in {"clean", "artclean"}:
        if clean is None:
            raise ValueError("target_sequence='clean' requires clean EEG.")
        return clean
    raise ValueError(f"Unknown target_sequence: {mode}")


def art_forward(model: nn.Module,
                noisy: torch.Tensor,
                clean: Optional[torch.Tensor] = None,
                target_sequence: str = "noise",
                append_mode: str = "zero") -> torch.Tensor:
    """Forward pass for ART on [B, C, T] EEG.

    The official inference path feeds src=[B,C,T] and decoder input
    tgt=[B,C,T-1], then projects the output back to [B,C,T-1] and appends one
    point to restore the original length. We keep this behavior.
    """
    if noisy.ndim != 3:
        raise ValueError(f"Expected noisy EEG shape [B,C,T], got {tuple(noisy.shape)}")

    tgt_full = select_target_sequence(noisy, clean, target_sequence)
    decoder_in = tgt_full[:, :, 1:]
    src_mask, tgt_mask = make_all_true_masks(noisy, decoder_in.shape[-1])

    out = model.forward(noisy, decoder_in, src_mask, tgt_mask)
    pred = model.generator(out).permute(0, 2, 1).contiguous()  # [B, C, T-1]

    if append_mode == "zero":
        last = torch.zeros(pred.shape[0], pred.shape[1], 1, device=pred.device, dtype=pred.dtype)
    elif append_mode == "noisy":
        last = noisy[:, :, -1:]
    elif append_mode == "repeat":
        last = pred[:, :, -1:]
    else:
        raise ValueError(f"Unknown append_mode: {append_mode}")

    return torch.cat([pred, last], dim=-1)


def art_forward_30mapped(model: nn.Module,
                         noisy_19: torch.Tensor,
                         clean_19: Optional[torch.Tensor] = None,
                         target_sequence: str = "noise",
                         append_mode: str = "zero") -> torch.Tensor:
    """ART forward with 19-to-30 channel mapping.

    Input and output are SSED 19-channel tensors [B, 19, T]. Internally,
    clean/noisy inputs are mapped to the 30-channel ART template, ART runs on
    [B, 30, T], and the output is projected back to the original 19 SSED
    channels for loss/metrics.
    """
    noisy_30 = map_19_to_30(noisy_19)
    clean_30 = map_19_to_30(clean_19) if clean_19 is not None else None
    pred_30 = art_forward(
        model,
        noisy_30,
        clean=clean_30,
        target_sequence=target_sequence,
        append_mode=append_mode,
    )
    return select_19_from_30(pred_30)


def art_loss(pred: torch.Tensor, clean: torch.Tensor, ignore_last: bool = True) -> torch.Tensor:
    """MSE loss.

    The model naturally predicts T-1 samples and appends the last point only for
    shape recovery. By default the artificial final point is excluded from the
    training loss.
    """
    if ignore_last:
        return torch.mean((pred[:, :, :-1] - clean[:, :, :-1]) ** 2)
    return torch.mean((pred - clean) ** 2)


def build_loaders(config_path: str,
                  batch_size: int,
                  num_workers: int,
                  pin_memory: bool = True):
    cfg = load_yaml(config_path)
    train_set, val_set, test_set = get_SSED_EMG_dataset(cfg)
    
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin_memory,
                              drop_last=False)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin_memory,
                            drop_last=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin_memory,
                             drop_last=False)
    return cfg, train_loader, val_loader, test_loader


def evaluate(model: nn.Module,
             loader: DataLoader,
             device: torch.device,
             target_sequence: str = "noise",
             append_mode: str = "zero",
             max_batches: Optional[int] = None,
             save_arrays: bool = False,
             use_30mapped: bool = False):
    model.eval()
    total_loss = 0.0
    total_count = 0
    clean_list = []
    noisy_list = []
    pred_list = []

    with torch.no_grad():
        for batch_idx, (clean, noisy) in enumerate(loader):
            clean = clean.to(device, non_blocking=True).float()
            noisy = noisy.to(device, non_blocking=True).float()
            if use_30mapped:
                pred = art_forward_30mapped(model, noisy, clean_19=None,
                                            target_sequence=target_sequence,
                                            append_mode=append_mode)
            else:
                pred = art_forward(model, noisy, clean=None, target_sequence=target_sequence,
                                   append_mode=append_mode)
            loss = art_loss(pred, clean, ignore_last=True)
            total_loss += loss.item() * clean.shape[0]
            total_count += clean.shape[0]

            clean_list.append(clean.detach().cpu().numpy().astype(np.float32))
            noisy_list.append(noisy.detach().cpu().numpy().astype(np.float32))
            pred_list.append(pred.detach().cpu().numpy().astype(np.float32))

            if max_batches is not None and (batch_idx + 1) >= max_batches:
                break

    clean_np = np.concatenate(clean_list, axis=0)
    noisy_np = np.concatenate(noisy_list, axis=0)
    pred_np = np.concatenate(pred_list, axis=0)

    metrics = {
        "mse": float(np.mean((pred_np - clean_np) ** 2)),
        "rrmse_t": float(RRMSE(pred_np, clean_np)),
        "rrmse_f": float(RRMSE_s(pred_np, clean_np)),
        "cc": float(CC(clean_np, pred_np)),
        "snr": float(SNR(clean_np, pred_np)),
        "snr_improvement": float(SNR_improvement(noisy_np, pred_np, clean_np)),
        "loss": float(total_loss / max(total_count, 1)),
    }
    arrays = (clean_np, noisy_np, pred_np) if save_arrays else None
    return metrics, arrays


def save_json(obj: Dict, path: str | os.PathLike) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def save_predictions(clean_np: np.ndarray,
                     noisy_np: np.ndarray,
                     pred_np: np.ndarray,
                     output_dir: str | os.PathLike,
                     prefix: str = "ART_SSED") -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "test_predictions.npz",
                        clean=clean_np, noisy=noisy_np, denoised=pred_np)
    np.save(output_dir / "EEG_clean_SSED.npy", clean_np)
    np.save(output_dir / "EEG_noise_SSED.npy", noisy_np)
    np.save(output_dir / f"EEG_denoised_{prefix}.npy", pred_np)


def load_checkpoint(model: nn.Module, checkpoint_path: str | os.PathLike, device: torch.device) -> Dict:
    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt
    model.load_state_dict(state, strict=True)
    return ckpt if isinstance(ckpt, dict) else {"state_dict": state}
