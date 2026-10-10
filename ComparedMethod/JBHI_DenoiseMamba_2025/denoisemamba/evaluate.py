from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

# python evaluate.py \
#   --config configs/ssed_mch.yaml \
#   --ckpt runs/denoisemamba_ssed/best.pt \
#   --split test \
#   --device cuda \
#   --save_predictions

from .data import get_SSED_MultiChannel_dataset
from torch.utils.data import DataLoader
from .models.denoisemamba import build_model
from .utils.checkpoint import load_checkpoint
from .utils.config import apply_overrides, common_arg_parser, load_config
from .utils.metrics import MetricAccumulator
from .train import resolve_device


@torch.no_grad()
def run_evaluation(config: dict, ckpt_path: str, split: str = "test", save_predictions: bool = True) -> dict:
    num_threads = int(config.get("train", {}).get("num_threads", 4))
    if num_threads > 0:
        torch.set_num_threads(num_threads)
    device = resolve_device(config.get("train", {}).get("device", "auto"))
    batch_size = int(config.get("train", {}).get("batch_size", 128))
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
    
    loader = {"train": train_loader, "val": val_loader, "test": test_loader}[split]

    model = build_model(config).to(device)
    ckpt = load_checkpoint(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    criterion = nn.MSELoss()
    acc = MetricAccumulator()
    total_loss = 0.0
    n = 0
    preds, cleans, noisies = [], [], []
    for clean, noisy in tqdm(loader, desc=f"evaluate-{split}"):
        clean = clean.to(device, non_blocking=True)
        noisy = noisy.to(device, non_blocking=True)
        pred = model(noisy)
        loss = criterion(pred, clean)
        bs = clean.shape[0]
        total_loss += float(loss.cpu()) * bs
        n += bs
        acc.update(pred, clean)
        if save_predictions:
            preds.append(pred.detach().cpu())
            cleans.append(clean.detach().cpu())
            noisies.append(noisy.detach().cpu())
    metrics = acc.compute()
    metrics["loss"] = total_loss / max(n, 1)
    metrics["split"] = split
    metrics["checkpoint_epoch"] = int(ckpt.get("epoch", -1))

    save_dir = Path(config.get("train", {}).get("save_dir", "./runs/denoisemamba_ssed"))
    save_dir.mkdir(parents=True, exist_ok=True)
    out_json = save_dir / f"{split}_metrics.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    if save_predictions:
        import numpy as np
        np.savez_compressed(
            save_dir / f"{split}_predictions.npz",
            pred=torch.cat(preds).numpy(),
            clean=torch.cat(cleans).numpy(),
            noisy=torch.cat(noisies).numpy(),
        )
    print(json.dumps(metrics, indent=2))
    print("saved:", out_json)
    return metrics


def main() -> None:
    parser = common_arg_parser("Evaluate DenoiseMamba checkpoint")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--save_predictions", action="store_true")
    args = parser.parse_args()
    config = apply_overrides(load_config(args.config), args)
    run_evaluation(config, ckpt_path=args.ckpt, split=args.split, save_predictions=args.save_predictions)


if __name__ == "__main__":
    main()
