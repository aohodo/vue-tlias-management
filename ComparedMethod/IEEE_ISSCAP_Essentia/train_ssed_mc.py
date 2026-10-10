import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from SSEDMutiChDataset import get_SSED_MultiChannel_dataset
from SSED_EMGDataset import get_SSED_EMG_dataset
from metrics import CC, RRMSE, RRMSE_s, SNR, SNR_improvement
from essentia_ssed import ContrastiveSemanticTFMulti, GaussianDiffusionE2ELoss, InfoNCELoss, UnetNKDMSem


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path: str):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def build_models(args, seq_len: int, num_channels: int, device: torch.device):
    unet = UnetNKDMSem(
        dim=args.base_dim,
        signal_length=seq_len,
        dim_mults=tuple(args.dim_mults),
        channels=num_channels,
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
    contrastive_model = ContrastiveSemanticTFMulti(
        signal_length=seq_len,
        input_channels=num_channels,
    ).to(device)
    info_loss = InfoNCELoss(temperature=args.temperature).to(device)
    return diffusion, contrastive_model, info_loss


def get_negative_batch(noisy: torch.Tensor):
    """Shuffle multi-channel windows along the batch dimension."""
    if noisy.shape[0] <= 1:
        return noisy
    perm = torch.randperm(noisy.shape[0], device=noisy.device)
    neg = noisy[perm]
    if torch.equal(perm, torch.arange(noisy.shape[0], device=noisy.device)):
        neg = torch.roll(neg, shifts=1, dims=0)
    return neg


def compute_train_loss(diffusion, contrastive_model, info_loss, clean, noisy, contrastive_weight: float, x0_weight: float):
    semantic_noisy = contrastive_model(noisy)
    semantic_clean = contrastive_model(clean)
    neg = get_negative_batch(noisy)
    semantic_neg = contrastive_model(neg)

    if x0_weight > 0:
        noise, pred_noise, pred_x0 = diffusion.contrastive_forward_pn(noisy, clean, semantic_noisy)
        x0_loss = F.mse_loss(pred_x0, clean)
    else:
        noise, pred_noise = diffusion.contrastive_forward(noisy, clean, semantic_noisy)
        x0_loss = torch.zeros((), device=clean.device)

    nkdm_loss = F.mse_loss(pred_noise, noise)
    contrastive_loss = info_loss(semantic_noisy, semantic_clean, semantic_neg)
    loss = nkdm_loss + contrastive_weight * contrastive_loss + x0_weight * x0_loss
    return loss, nkdm_loss.detach(), contrastive_loss.detach(), x0_loss.detach()

import time

def count_parameters(*models):
    total = 0
    trainable = 0

    for model in models:
        total += sum(p.numel() for p in model.parameters())
        trainable += sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "parameters": int(total),
        "trainable_parameters": int(trainable),
        "parameters_million": float(total / 1e6),
        "trainable_parameters_million": float(trainable / 1e6),
    }


def count_single_model_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def cuda_synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)

# @torch.no_grad()
# def evaluate_loader(diffusion, contrastive_model, loader, device, show_sampling_progress: bool = False):
#     diffusion.eval()
#     contrastive_model.eval()
#     clean_all, noisy_all, den_all = [], [], []

#     for clean, noisy in tqdm(loader, ncols=100, desc='eval'):
#         clean = clean.float().to(device, non_blocking=True)
#         noisy = noisy.float().to(device, non_blocking=True)
#         semantic = contrastive_model(noisy)
#         pred = diffusion.contrastive_sample(noisy, semantic, show_progress=show_sampling_progress)

#         clean_all.append(clean.detach().cpu().numpy())
#         noisy_all.append(noisy.detach().cpu().numpy())
#         den_all.append(pred.detach().cpu().numpy())

#     clean_np = np.concatenate(clean_all, axis=0).astype(np.float32)
#     noisy_np = np.concatenate(noisy_all, axis=0).astype(np.float32)
#     den_np = np.concatenate(den_all, axis=0).astype(np.float32)

#     metrics = {
#         'mse': float(np.mean((den_np - clean_np) ** 2)),
#         'rrmse_t': float(RRMSE(den_np, clean_np)),
#         'rrmse_f': float(RRMSE_s(den_np, clean_np)),
#         'cc': float(CC(clean_np, den_np)),
#         'snr': float(SNR(clean_np, den_np)),
#         'snr_improvement': float(SNR_improvement(noisy_np, den_np, clean_np)),
#     }
#     return metrics, clean_np, noisy_np, den_np
@torch.no_grad()
def evaluate_loader(
    diffusion,
    contrastive_model,
    loader,
    device,
    show_sampling_progress: bool = False,
    benchmark_warmup_batches: int = 1,
    benchmark_batches: int = 30,
):
    diffusion.eval()
    contrastive_model.eval()

    clean_all, noisy_all, den_all = [], [], []

    # =========================
    # 1. 参数量统计
    # =========================
    param_report = count_parameters(diffusion, contrastive_model)

    diffusion_total, diffusion_trainable = count_single_model_parameters(diffusion)
    contrastive_total, contrastive_trainable = count_single_model_parameters(contrastive_model)

    param_report.update({
        "diffusion_parameters": int(diffusion_total),
        "diffusion_trainable_parameters": int(diffusion_trainable),
        "diffusion_parameters_million": float(diffusion_total / 1e6),
        "diffusion_trainable_parameters_million": float(diffusion_trainable / 1e6),

        "contrastive_parameters": int(contrastive_total),
        "contrastive_trainable_parameters": int(contrastive_trainable),
        "contrastive_parameters_million": float(contrastive_total / 1e6),
        "contrastive_trainable_parameters_million": float(contrastive_trainable / 1e6),
    })

    # =========================
    # 2. 推理时间统计变量
    # =========================
    use_cuda_event = device.type == "cuda"

    benchmark_time_ms_total = 0.0
    benchmark_batch_count = 0
    benchmark_sample_count = 0
    benchmark_channel_segment_count = 0

    input_shape_first_batch = None

    for batch_idx, (clean, noisy) in enumerate(tqdm(loader, ncols=100, desc='eval')):
        clean = clean.float().to(device, non_blocking=True)
        noisy = noisy.float().to(device, non_blocking=True)

        if input_shape_first_batch is None:
            input_shape_first_batch = list(noisy.shape)

        bs = noisy.shape[0]
        num_channels = noisy.shape[1] if noisy.ndim >= 3 else 1

        timing_this_batch = (
            batch_idx >= benchmark_warmup_batches
            and benchmark_batch_count < benchmark_batches
        )

        # =========================
        # 3. 只计 semantic + full sampling
        # 不计 numpy、指标、保存文件
        # =========================
        if timing_this_batch and use_cuda_event:
            starter = torch.cuda.Event(enable_timing=True)
            ender = torch.cuda.Event(enable_timing=True)

            starter.record()

            semantic = contrastive_model(noisy)
            pred = diffusion.contrastive_sample(
                noisy,
                semantic,
                show_progress=False
            )

            ender.record()
            torch.cuda.synchronize(device)

            elapsed_ms = starter.elapsed_time(ender)

            benchmark_time_ms_total += elapsed_ms
            benchmark_batch_count += 1
            benchmark_sample_count += bs
            benchmark_channel_segment_count += bs * num_channels

        elif timing_this_batch:
            start = time.perf_counter()

            semantic = contrastive_model(noisy)
            pred = diffusion.contrastive_sample(
                noisy,
                semantic,
                show_progress=False
            )

            end = time.perf_counter()
            elapsed_ms = (end - start) * 1000.0

            benchmark_time_ms_total += elapsed_ms
            benchmark_batch_count += 1
            benchmark_sample_count += bs
            benchmark_channel_segment_count += bs * num_channels

        else:
            semantic = contrastive_model(noisy)
            pred = diffusion.contrastive_sample(
                noisy,
                semantic,
                show_progress=show_sampling_progress
            )

        clean_all.append(clean.detach().cpu().numpy())
        noisy_all.append(noisy.detach().cpu().numpy())
        den_all.append(pred.detach().cpu().numpy())

    clean_np = np.concatenate(clean_all, axis=0).astype(np.float32)
    noisy_np = np.concatenate(noisy_all, axis=0).astype(np.float32)
    den_np = np.concatenate(den_all, axis=0).astype(np.float32)

    metrics = {
        'mse': float(np.mean((den_np - clean_np) ** 2)),
        'rrmse_t': float(RRMSE(den_np, clean_np)),
        'rrmse_f': float(RRMSE_s(den_np, clean_np)),
        'cc': float(CC(clean_np, den_np)),
        'snr': float(SNR(clean_np, den_np)),
        'snr_improvement': float(SNR_improvement(noisy_np, den_np, clean_np)),
    }

    # =========================
    # 4. 写入参数量
    # =========================
    metrics.update(param_report)

    # =========================
    # 5. 写入推理时间
    # =========================
    metrics["inference_backend"] = "cuda_event" if use_cuda_event else "perf_counter"
    metrics["input_shape_first_batch"] = input_shape_first_batch
    metrics["benchmark_warmup_batches"] = int(benchmark_warmup_batches)
    metrics["benchmark_batches"] = int(benchmark_batch_count)
    metrics["benchmark_samples"] = int(benchmark_sample_count)
    metrics["benchmark_channel_segments"] = int(benchmark_channel_segment_count)

    if benchmark_batch_count > 0 and benchmark_sample_count > 0:
        metrics["inference_time_ms_total"] = float(benchmark_time_ms_total)
        metrics["inference_time_ms_per_batch"] = float(benchmark_time_ms_total / benchmark_batch_count)
        metrics["inference_time_ms_per_sample"] = float(benchmark_time_ms_total / benchmark_sample_count)
        metrics["inference_time_ms_per_window"] = float(benchmark_time_ms_total / benchmark_sample_count)
        metrics["throughput_windows_per_second"] = float(benchmark_sample_count / (benchmark_time_ms_total / 1000.0))

        if benchmark_channel_segment_count > 0:
            metrics["inference_time_ms_per_channel_segment"] = float(
                benchmark_time_ms_total / benchmark_channel_segment_count
            )
            metrics["throughput_channel_segments_per_second"] = float(
                benchmark_channel_segment_count / (benchmark_time_ms_total / 1000.0)
            )
        else:
            metrics["inference_time_ms_per_channel_segment"] = 0.0
            metrics["throughput_channel_segments_per_second"] = 0.0
    else:
        metrics["inference_time_ms_total"] = 0.0
        metrics["inference_time_ms_per_batch"] = 0.0
        metrics["inference_time_ms_per_sample"] = 0.0
        metrics["inference_time_ms_per_window"] = 0.0
        metrics["throughput_windows_per_second"] = 0.0
        metrics["inference_time_ms_per_channel_segment"] = 0.0
        metrics["throughput_channel_segments_per_second"] = 0.0

        print(
            "[Warning] No benchmark batch was measured. "
            "Try reducing benchmark_warmup_batches or increasing validation/test batches."
        )

    return metrics, clean_np, noisy_np, den_np


def save_checkpoint(path: Path, diffusion, contrastive_model, optimizer, epoch: int, metrics: dict, args, config, num_channels: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'diffusion': diffusion.state_dict(),
        'contrastive': contrastive_model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'epoch': epoch,
        'metrics': metrics,
        'args': vars(args),
        'config': config,
        'num_channels': num_channels,
    }, path)


def main():
    parser = argparse.ArgumentParser(description='Essentia-MC adaptation for SSED multi-channel EEG denoising.')
    parser.add_argument('--config', default='SSED_EMG.yaml', type=str)
    parser.add_argument('--device', default='cuda:1', type=str)
    parser.add_argument('--output_dir', default='runs/Essentia_MC_SSED_EMG', type=str)
    parser.add_argument('--epochs', default=50, type=int)
    parser.add_argument('--batch_size', default=2, type=int, help='Number of 19-channel windows per batch. Multi-channel version is heavier than single-channel adaptation.')
    parser.add_argument('--num_workers', default=0, type=int)
    parser.add_argument('--num_threads', default=4, type=int)
    parser.add_argument('--lr', default=1e-5, type=float)
    parser.add_argument('--weight_decay', default=0.0, type=float)
    parser.add_argument('--seed', default=None, type=int)

    parser.add_argument('--timesteps', default=1000, type=int)
    parser.add_argument('--sampling_timesteps', default=10, type=int)
    parser.add_argument('--beta_schedule', default='linear', choices=['linear', 'cosine', 'sigmoid'])
    parser.add_argument('--ddim_eta', default=0.5, type=float)
    parser.add_argument('--temperature', default=1.0, type=float)
    parser.add_argument('--contrastive_weight', default=0.1, type=float)
    parser.add_argument('--x0_weight', default=0.0, type=float)

    parser.add_argument('--base_dim', default=32, type=int)
    parser.add_argument('--dim_mults', default=[1, 2, 4, 8], nargs='+', type=int)
    parser.add_argument('--attn_heads', default=8, type=int)
    parser.add_argument('--attn_dim_head', default=64, type=int)
    parser.add_argument('--disable_ldm_attention', action='store_true', help='Disable Essentia latent-diffusion cross-attention path and use linear attention fallback. This is useful if GPU memory is insufficient.')

    parser.add_argument('--save_predictions', action='store_true')
    parser.add_argument('--resume', default='', type=str)
    args = parser.parse_args()

    if args.num_threads and args.num_threads > 0:
        torch.set_num_threads(args.num_threads)

    config = load_config(args.config)
    seed = int(args.seed if args.seed is not None else config.get('split_seed', 42))
    set_seed(seed)

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith('cuda') else 'cpu')
    out_dir = Path(args.output_dir)
    (out_dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
    (out_dir / 'predictions').mkdir(parents=True, exist_ok=True)

    # train_set, val_set, test_set = get_SSED_MultiChannel_dataset(config)
    train_set, val_set, test_set = get_SSED_EMG_dataset(config)
    
    num_channels = int(train_set.tensors[0].shape[1])
    seq_len = int(train_set.tensors[0].shape[-1])

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=device.type == 'cuda', drop_last=False)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == 'cuda')
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == 'cuda')

    diffusion, contrastive_model, info_loss = build_models(args, seq_len, num_channels, device)
    optimizer = torch.optim.Adam(
        list(diffusion.parameters()) + list(contrastive_model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.99),
    )

    start_epoch = 0
    best_val = float('inf')
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        diffusion.load_state_dict(ckpt['diffusion'])
        contrastive_model.load_state_dict(ckpt['contrastive'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = int(ckpt.get('epoch', 0)) + 1
        best_val = float(ckpt.get('metrics', {}).get('mse', best_val))
        print(f'Resumed from {args.resume}, start_epoch={start_epoch}')

    print('========== Training setup ==========')
    print('mode: Essentia-MC fixed multi-channel adaptation')
    print('device:', device)
    print('num_channels:', num_channels)
    print('seq_len:', seq_len)
    print('batch_size windows:', args.batch_size)
    print('timesteps/sampling:', args.timesteps, args.sampling_timesteps)
    print('ldm_attention:', not args.disable_ldm_attention)
    print('output_dir:', out_dir)

    log_path = out_dir / 'train_log.txt'
    for epoch in range(start_epoch, args.epochs):
        diffusion.train()
        contrastive_model.train()
        losses, nkdm_losses, cl_losses, x0_losses = [], [], [], []

        pbar = tqdm(train_loader, ncols=100, desc=f'epoch {epoch + 1}/{args.epochs}')
        for clean, noisy in pbar:
            clean = clean.float().to(device, non_blocking=True)
            noisy = noisy.float().to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            loss, nkdm_loss, cl_loss, x0_loss = compute_train_loss(
                diffusion, contrastive_model, info_loss,
                clean, noisy,
                args.contrastive_weight, args.x0_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(diffusion.parameters()) + list(contrastive_model.parameters()), max_norm=1.0)
            optimizer.step()

            losses.append(float(loss.detach().cpu()))
            nkdm_losses.append(float(nkdm_loss.cpu()))
            cl_losses.append(float(cl_loss.cpu()))
            x0_losses.append(float(x0_loss.cpu()))
            pbar.set_postfix(loss=np.mean(losses), nkdm=np.mean(nkdm_losses), cl=np.mean(cl_losses))

        val_metrics, _, _, _ = evaluate_loader(diffusion, contrastive_model, val_loader, device)
        row = {
            'epoch': epoch + 1,
            'train_loss': float(np.mean(losses)),
            'train_nkdm_loss': float(np.mean(nkdm_losses)),
            'train_contrastive_loss': float(np.mean(cl_losses)),
            'train_x0_loss': float(np.mean(x0_losses)),
            **{f'val_{k}': v for k, v in val_metrics.items()},
        }
        print('========== Epoch summary ==========' )
        print(json.dumps(row, indent=2))
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(row) + '\n')

        save_checkpoint(out_dir / 'checkpoints' / 'last_model.pt', diffusion, contrastive_model, optimizer, epoch, val_metrics, args, config, num_channels)
        if val_metrics['mse'] < best_val:
            best_val = val_metrics['mse']
            save_checkpoint(out_dir / 'checkpoints' / 'best_model.pt', diffusion, contrastive_model, optimizer, epoch, val_metrics, args, config, num_channels)
            print('Saved best checkpoint.')

    best_path = out_dir / 'checkpoints' / 'best_model.pt'
    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device)
        diffusion.load_state_dict(ckpt['diffusion'])
        contrastive_model.load_state_dict(ckpt['contrastive'])

    test_metrics, clean_np, noisy_np, den_np = evaluate_loader(diffusion, contrastive_model, test_loader, device)
    print('========== Test metrics ==========')
    print(test_metrics)
    with open(out_dir / 'test_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(test_metrics, f, indent=2)

    if args.save_predictions:
        np.savez(out_dir / 'predictions' / 'test_predictions.npz', clean=clean_np, noisy=noisy_np, denoised=den_np)
        np.save(out_dir / 'predictions' / 'EEG_clean_SSE_EMG.npy', clean_np)
        np.save(out_dir / 'predictions' / 'EEG_noise_SSED_EMG.npy', noisy_np)
        np.save(out_dir / 'predictions' / 'EEG_denoised_Essentia_MC_SSED_EMG.npy', den_np)
        print('Saved predictions to', out_dir / 'predictions')


if __name__ == '__main__':
    main()
