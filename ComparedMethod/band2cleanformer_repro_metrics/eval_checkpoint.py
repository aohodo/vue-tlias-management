import argparse
import json
from pathlib import Path

import torch
import yaml

from train import (
    load_config,
    configure_runtime,
    make_model,
    parameter_report,
    build_loaders,
    evaluate,
    benchmark_inference,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--benchmark-batches", type=int, default=None)
    parser.add_argument("--warmup-batches", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    train_cfg = config.get("train", {})
    configure_runtime(train_cfg)

    device = torch.device(train_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    _, _, test_loader = build_loaders(config, train_cfg, device)

    model = make_model(config).to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state)
    model_report = parameter_report(model)
    print("Parameter report:", model_report)

    use_amp = bool(train_cfg.get("amp", False))
    eval_channel_chunk_size = int(train_cfg.get("eval_channel_chunk_size", 0))
    metrics = evaluate(
        model,
        test_loader,
        device,
        use_amp=use_amp,
        channel_chunk_size=eval_channel_chunk_size,
    )

    benchmark_batches = args.benchmark_batches
    if benchmark_batches is None:
        benchmark_batches = int(train_cfg.get("benchmark_batches", 30))
    warmup_batches = args.warmup_batches
    if warmup_batches is None:
        warmup_batches = int(train_cfg.get("benchmark_warmup_batches", 5))

    benchmark_chunk = int(train_cfg.get("benchmark_channel_chunk_size", eval_channel_chunk_size))
    inference_report = benchmark_inference(
        model,
        test_loader,
        device,
        use_amp=use_amp,
        channel_chunk_size=benchmark_chunk,
        warmup_batches=warmup_batches,
        benchmark_batches=benchmark_batches,
    )

    report = {
        **metrics,
        "total_params": model_report["total_params"],
        "trainable_params": model_report["trainable_params"],
        "model_state_size_mb": model_report["model_state_size_mb"],
        "inference": inference_report,
        "ckpt": str(args.ckpt),
    }

    out_path = args.out
    if out_path is None:
        out_path = str(Path(args.ckpt).resolve().parent / "eval_metrics_with_time.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Saved:", out_path)
    print("Metrics:", report)


if __name__ == "__main__":
    main()
