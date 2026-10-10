import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from SSEDMutiChDataset import get_SSED_MultiChannel_dataset
from train_ssed import build_models, evaluate_loader, set_seed


def load_config(path: str):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def make_train_args(ckpt_args: dict, cli_args: argparse.Namespace):
    """Rebuild the model with the training-time architecture arguments saved in the checkpoint."""
    merged = dict(ckpt_args or {})
    defaults = {
        'base_dim': 32,
        'dim_mults': [1, 2, 4, 8],
        'disable_ldm_attention': False,
        'attn_heads': 8,
        'attn_dim_head': 64,
        'timesteps': 1000,
        'sampling_timesteps': 10,
        'beta_schedule': 'linear',
        'ddim_eta': 0.5,
        'temperature': 1.0,
    }
    for key, value in defaults.items():
        merged.setdefault(key, value)
    merged['device'] = cli_args.device
    return argparse.Namespace(**merged)


def main():
    parser = argparse.ArgumentParser(description='Test Essentia single-channel adaptation on SSED.')
    parser.add_argument('--config', default='SSED_M.yaml', type=str)
    parser.add_argument('--checkpoint', default='runs/Essentia_SSED/checkpoints/best_model.pt', type=str)
    parser.add_argument('--device', default='cuda:0', type=str)
    parser.add_argument('--output_dir', default='runs/Essentia_SSED/test_only', type=str)
    parser.add_argument('--batch_size', default=4, type=int)
    parser.add_argument('--eval_channel_chunk', default=128, type=int)
    parser.add_argument('--num_workers', default=0, type=int)
    parser.add_argument('--num_threads', default=4, type=int)
    parser.add_argument('--seed', default=None, type=int)
    parser.add_argument('--save_predictions', action='store_true')
    parser.add_argument('--show_sampling_progress', action='store_true')
    args = parser.parse_args()

    if args.num_threads and args.num_threads > 0:
        torch.set_num_threads(args.num_threads)

    config = load_config(args.config)
    seed = int(args.seed if args.seed is not None else config.get('split_seed', 42))
    set_seed(seed)

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith('cuda') else 'cpu')
    ckpt = torch.load(args.checkpoint, map_location=device)
    train_args = make_train_args(ckpt.get('args', {}), args)

    _, _, test_set = get_SSED_MultiChannel_dataset(config)
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == 'cuda',
    )

    seq_len = int(test_set.tensors[0].shape[-1])
    diffusion, contrastive_model, _ = build_models(train_args, seq_len, device)
    diffusion.load_state_dict(ckpt['diffusion'])
    contrastive_model.load_state_dict(ckpt['contrastive'])

    metrics, clean_np, noisy_np, den_np = evaluate_loader(
        diffusion,
        contrastive_model,
        test_loader,
        device,
        eval_channel_chunk=args.eval_channel_chunk,
        show_sampling_progress=args.show_sampling_progress,
    )

    out_dir = Path(args.output_dir)
    (out_dir / 'predictions').mkdir(parents=True, exist_ok=True)
    with open(out_dir / 'test_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    print('========== Test metrics ==========' )
    print(metrics)

    if args.save_predictions:
        np.savez(out_dir / 'predictions' / 'test_predictions.npz', clean=clean_np, noisy=noisy_np, denoised=den_np)
        np.save(out_dir / 'predictions' / 'EEG_clean_SSED.npy', clean_np)
        np.save(out_dir / 'predictions' / 'EEG_noise_SSED.npy', noisy_np)
        np.save(out_dir / 'predictions' / 'EEG_denoised_Essentia_SSED.npy', den_np)
        print('Saved predictions to', out_dir / 'predictions')


if __name__ == '__main__':
    main()
