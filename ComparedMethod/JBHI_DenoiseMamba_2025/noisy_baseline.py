from __future__ import annotations

import json

from denoisemamba.data import get_ssed_dataloaders
from denoisemamba.utils.config import apply_overrides, common_arg_parser, load_config
from .denoisemamba.utils.metrics import MetricAccumulator, compute_all_metrics


def run_noisy_baseline(config: dict, split: str = "test") -> dict:
    batch_size = int(config.get("train", {}).get("batch_size", 128))
    num_workers = int(config.get("train", {}).get("num_workers", 0))
    train_loader, val_loader, test_loader = get_ssed_dataloaders(
        config["data"], batch_size=batch_size, num_workers=num_workers
    )
    loader = {"train": train_loader, "val": val_loader, "test": test_loader}[split]
    acc = MetricAccumulator()
    for clean, noisy in loader:
        acc.update(noisy, clean)
    metrics = acc.compute()
    metrics["split"] = split
    metrics["baseline"] = "noisy_as_prediction"
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    parser = common_arg_parser("Evaluate noisy baseline with the same channel-wise metrics")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    args = parser.parse_args()
    config = apply_overrides(load_config(args.config), args)
    run_noisy_baseline(config, split=args.split)


if __name__ == "__main__":
    main()
