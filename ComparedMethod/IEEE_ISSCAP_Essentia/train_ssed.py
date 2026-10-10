import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

# from SSEDMutiChDataset import get_SSED_MultiChannel_dataset
from SSED_EMGDataset import get_SSED_EMG_dataset
from metrics import CC, RRMSE, RRMSE_s, SNR, SNR_improvement
from essentia_ssed import ContrastiveSemanticTFNew, GaussianDiffusionE2ELoss, InfoNCELoss, UnetNKDMSem


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path: str):
    with open(path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    return cfg


def flatten_channels(clean: torch.Tensor, noisy: torch.Tensor, max_channel_batch: int = 0):
    """[B,C,L] -> [B*C,L]. Optionally sub-sample channel windows during training."""
    if clean.ndim != 3 or noisy.ndim != 3:
        raise ValueError(f'Expected clean/noisy shape [B,C,L], got {clean.shape}, {noisy.shape}')
    clean_1c = clean.reshape(-1, clean.shape[-1])
    noisy_1c = noisy.reshape(-1, noisy.shape[-1])
    if max_channel_batch and clean_1c.shape[0] > max_channel_batch:
        idx = torch.randperm(clean_1c.shape[0], device=clean_1c.device)[:max_channel_batch]
        clean_1c = clean_1c[idx]
        noisy_1c = noisy_1c[idx]
    return clean_1c, noisy_1c


def build_models(args, seq_len: int, device: torch.device):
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


def get_negative_batch(noisy_1c: torch.Tensor):
    if noisy_1c.shape[0] <= 1:
        return noisy_1c
    perm = torch.randperm(noisy_1c.shape[0], device=noisy_1c.device)
    neg = noisy_1c[perm]
    # avoid the trivial all-identical order when possible
    if torch.equal(perm, torch.arange(noisy_1c.shape[0], device=noisy_1c.device)):
        neg = torch.roll(neg, shifts=1, dims=0)
    return neg


def compute_train_loss(diffusion, contrastive_model, info_loss, clean_1c, noisy_1c, contrastive_weight: float, x0_weight: float):
    semantic_noisy = contrastive_model(noisy_1c)
    semantic_clean = contrastive_model(clean_1c)
    neg_1c = get_negative_batch(noisy_1c)
    semantic_neg = contrastive_model(neg_1c)

    if x0_weight > 0:
        noise, pred_noise, pred_x0 = diffusion.contrastive_forward_pn(noisy_1c, clean_1c, semantic_noisy)
        x0_loss = F.mse_loss(pred_x0, clean_1c)
    else:
        noise, pred_noise = diffusion.contrastive_forward(noisy_1c, clean_1c, semantic_noisy)
        x0_loss = torch.zeros((), device=clean_1c.device)

    nkdm_loss = F.mse_loss(pred_noise, noise)
    contrastive_loss = info_loss(semantic_noisy, semantic_clean, semantic_neg)
    loss = nkdm_loss + contrastive_weight * contrastive_loss + x0_weight * x0_loss
    return loss, nkdm_loss.detach(), contrastive_loss.detach(), x0_loss.detach()


@torch.no_grad()
def evaluate_loader(diffusion, contrastive_model, loader, device, eval_channel_chunk: int = 128, show_sampling_progress: bool = False):
    diffusion.eval()
    contrastive_model.eval()
    clean_all, noisy_all, den_all = [], [], []
    mse_losses = []

    for clean, noisy in tqdm(loader, ncols=100, desc='eval'):
        clean = clean.float().to(device)
        noisy = noisy.float().to(device)
        b, c, l = clean.shape
        clean_flat, noisy_flat = flatten_channels(clean, noisy)

        pred_chunks = []
        for start in range(0, noisy_flat.shape[0], eval_channel_chunk):
            noisy_chunk = noisy_flat[start:start + eval_channel_chunk]
            semantic = contrastive_model(noisy_chunk)
            pred = diffusion.contrastive_sample(noisy_chunk, semantic, show_progress=show_sampling_progress)
            pred_chunks.append(pred)
        pred_flat = torch.cat(pred_chunks, dim=0)
        pred = pred_flat.reshape(b, c, l)

        mse_losses.append(F.mse_loss(pred, clean).item())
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
    return metrics, clean_np, noisy_np, den_np


def save_checkpoint(path: Path, diffusion, contrastive_model, optimizer, epoch: int, metrics: dict, args, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'diffusion': diffusion.state_dict(),
        'contrastive': contrastive_model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'epoch': epoch,
        'metrics': metrics,
        'args': vars(args),
        'config': config,
    }, path)


def main():
    parser = argparse.ArgumentParser(description='Essentia adaptation for SSED multi-channel EEG denoising.')
    parser.add_argument('--config', default='SSED_EMG.yaml', type=str)
    parser.add_argument('--device', default='cuda:0', type=str)
    parser.add_argument('--output_dir', default='runs/Essentia_SSED', type=str)
    parser.add_argument('--epochs', default=50, type=int)
    parser.add_argument('--batch_size', default=4, type=int, help='Number of multi-channel windows per batch. Effective single-channel batch is batch_size * channels.')
    parser.add_argument('--num_workers', default=0, type=int)
    parser.add_argument('--num_threads', default=4, type=int, help='Limit PyTorch CPU threads. Useful on shared servers and avoids CPU-side thread oversubscription.')
    parser.add_argument('--lr', default=1e-5, type=float)
    parser.add_argument('--weight_decay', default=0.0, type=float)
    parser.add_argument('--seed', default=None, type=int)

    parser.add_argument('--timesteps', default=1000, type=int)
    parser.add_argument('--sampling_timesteps', default=10, type=int)
    parser.add_argument('--beta_schedule', default='linear', choices=['linear', 'cosine', 'sigmoid'])
    parser.add_argument('--ddim_eta', default=0.5, type=float)
    parser.add_argument('--temperature', default=1.0, type=float)
    parser.add_argument('--contrastive_weight', default=0.1, type=float)
    parser.add_argument('--x0_weight', default=0.0, type=float, help='Optional direct x0 reconstruction loss weight. Default 0 matches released Essentia training more closely.')

    parser.add_argument('--base_dim', default=32, type=int)
    parser.add_argument('--dim_mults', default=[1, 2, 4, 8], nargs='+', type=int)
    parser.add_argument('--attn_heads', default=8, type=int)
    parser.add_argument('--attn_dim_head', default=64, type=int)
    parser.add_argument('--disable_ldm_attention', action='store_true', help='Disable Essentia latent-diffusion cross-attention path and use linear attention fallback.')

    parser.add_argument('--max_channel_batch', default=64, type=int, help='Subsample flattened channel windows per training batch. 0 means use all B*C channels.')
    parser.add_argument('--eval_channel_chunk', default=128, type=int)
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

    train_set, val_set, test_set = get_SSED_EMG_dataset(config)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=device.type == 'cuda', drop_last=False)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == 'cuda')
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == 'cuda')

    seq_len = int(config.get('seq_len', 512))
    diffusion, contrastive_model, info_loss = build_models(args, seq_len, device)
    optimizer = torch.optim.Adam(list(diffusion.parameters()) + list(contrastive_model.parameters()), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.99))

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
    print('device:', device)
    print('seq_len:', seq_len)
    print('batch_size windows:', args.batch_size)
    print('max_channel_batch:', args.max_channel_batch)
    print('timesteps/sampling:', args.timesteps, args.sampling_timesteps)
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
            clean_1c, noisy_1c = flatten_channels(clean, noisy, args.max_channel_batch)

            optimizer.zero_grad(set_to_none=True)
            loss, nkdm_loss, cl_loss, x0_loss = compute_train_loss(
                diffusion, contrastive_model, info_loss,
                clean_1c, noisy_1c,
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

        val_metrics, _, _, _ = evaluate_loader(diffusion, contrastive_model, val_loader, device, args.eval_channel_chunk)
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

        save_checkpoint(out_dir / 'checkpoints' / 'last_model.pt', diffusion, contrastive_model, optimizer, epoch, val_metrics, args, config)
        if val_metrics['mse'] < best_val:
            best_val = val_metrics['mse']
            save_checkpoint(out_dir / 'checkpoints' / 'best_model.pt', diffusion, contrastive_model, optimizer, epoch, val_metrics, args, config)
            print('Saved best checkpoint.')

    # Load best and test.
    best_path = out_dir / 'checkpoints' / 'best_model.pt'
    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device)
        diffusion.load_state_dict(ckpt['diffusion'])
        contrastive_model.load_state_dict(ckpt['contrastive'])

    test_metrics, clean_np, noisy_np, den_np = evaluate_loader(diffusion, contrastive_model, test_loader, device, args.eval_channel_chunk)
    print('========== Test metrics ==========')
    print(test_metrics)
    with open(out_dir / 'test_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(test_metrics, f, indent=2)

    if args.save_predictions:
        np.savez(out_dir / 'predictions' / 'test_predictions.npz', clean=clean_np, noisy=noisy_np, denoised=den_np)
        np.save(out_dir / 'predictions' / 'EEG_clean_SSED.npy', clean_np)
        np.save(out_dir / 'predictions' / 'EEG_noise_SSED.npy', noisy_np)
        np.save(out_dir / 'predictions' / 'EEG_denoised_Essentia_SSED.npy', den_np)
        print('Saved predictions to', out_dir / 'predictions')


if __name__ == '__main__':
    main()
