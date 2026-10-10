from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .models.denoisemamba import build_model
from .utils.checkpoint import load_checkpoint
from .utils.config import load_config
from .train import resolve_device


@torch.no_grad()
def denoise_array(noisy: np.ndarray, config_path: str, ckpt_path: str, device: str = "auto") -> np.ndarray:
    config = load_config(config_path)
    device_t = resolve_device(device)
    model = build_model(config).to(device_t)
    ckpt = load_checkpoint(ckpt_path, map_location=device_t)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    x = torch.from_numpy(noisy).float()
    if x.ndim == 2:
        x = x.unsqueeze(0)
    if x.ndim != 3:
        raise ValueError(f"Expected noisy array [C,L] or [B,C,L], got {noisy.shape}")
    pred = model(x.to(device_t)).cpu().numpy()
    return pred[0] if noisy.ndim == 2 else pred


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser("Denoise a .npy array with a trained checkpoint")
    parser.add_argument("--config", type=str, default="configs/ssed_mch.yaml")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--input", type=str, required=True, help=".npy file shaped [19,512] or [B,19,512]")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    noisy = np.load(args.input)
    pred = denoise_array(noisy, args.config, args.ckpt, args.device)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, pred)
    print("saved", args.output, pred.shape)


if __name__ == "__main__":
    main()
