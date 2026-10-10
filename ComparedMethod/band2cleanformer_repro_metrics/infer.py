import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from train import load_config, make_model, move_batch
from band2cleanformer.datasets import build_datasets
from band2cleanformer.metrics import evaluate_arrays


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    train_cfg = config.get("train", {})
    device = torch.device(args.device or train_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    train_set, val_set, test_set = build_datasets(config)
    dataset = {"train": train_set, "val": val_set, "test": test_set}[args.split]
    batch_size = args.batch_size or int(train_cfg.get("batch_size", 128))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    ckpt = torch.load(args.ckpt, map_location=device)
    model = make_model(ckpt.get("config", config)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    use_amp = bool(train_cfg.get("amp", False))
    clean_all, noisy_all, pred_all = [], [], []
    for batch in loader:
        clean, noisy = move_batch(batch, device)
        with torch.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            pred = model(noisy)
        clean_all.append(clean.detach().float().cpu().numpy())
        noisy_all.append(noisy.detach().float().cpu().numpy())
        pred_all.append(pred.detach().float().cpu().numpy())

    clean_np = np.concatenate(clean_all, axis=0)
    noisy_np = np.concatenate(noisy_all, axis=0)
    pred_np = np.concatenate(pred_all, axis=0)
    metrics = evaluate_arrays(clean_np, noisy_np, pred_np)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        clean=clean_np,
        noisy=noisy_np,
        denoised=pred_np,
        **metrics,
    )

    metrics_path = out.with_suffix(".metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Saved:", out)
    print("Saved metrics:", metrics_path)
    print("Metrics:", metrics)


if __name__ == "__main__":
    main()
