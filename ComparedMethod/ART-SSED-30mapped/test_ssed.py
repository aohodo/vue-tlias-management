from __future__ import annotations

import argparse
from pathlib import Path

import torch

from art_ssed_utils import (
    RunConfig,
    benchmark_inference,
    build_art_model,
    build_loaders,
    count_parameters,
    evaluate,
    load_checkpoint,
    save_json,
    save_predictions,
    set_seed,
)


def parse_args():
    p = argparse.ArgumentParser(description="Test ART on the SSED multi-channel EEG denoising protocol.")
    p.add_argument("--config", type=str, default="SSED_M.yaml")
    p.add_argument("--checkpoint", type=str, default="runs/ART_SSED/checkpoints/best_model.pt")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--output_dir", type=str, default="runs/ART_SSED")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--target_sequence", type=str, default="noise", choices=["noise", "null", "clean"])
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--d_ff", type=int, default=2048)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--append_mode", type=str, default="zero", choices=["zero", "noisy", "repeat"])
    p.add_argument("--save_predictions", action="store_true")
    p.add_argument("--benchmark_warmup", type=int, default=5)
    p.add_argument("--benchmark_batches", type=int, default=30)
    p.add_argument("--use_30mapped", action="store_true",
                   help="Map SSED 19 channels to the ART 30-channel template internally; metrics remain on the original 19 channels.")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")
    data_cfg, _, _, test_loader = build_loaders(args.config, args.batch_size, args.num_workers)
    raw_channels = int(data_cfg.get("channels", 19))
    model_channels = 30 if args.use_30mapped else raw_channels
    run_cfg = RunConfig(
        channels=model_channels,
        seq_len=int(data_cfg.get("seq_len", 512)),
        target_sequence=args.target_sequence,
        num_layers=args.num_layers,
        d_model=args.d_model,
        d_ff=args.d_ff,
        heads=args.heads,
        dropout=args.dropout,
    )
    model = build_art_model(run_cfg).to(device)
    param_info = count_parameters(model)
    load_checkpoint(model, args.checkpoint, device)

    metrics, arrays = evaluate(model, test_loader, device,
                               target_sequence=args.target_sequence,
                               append_mode=args.append_mode,
                               save_arrays=True,
                               use_30mapped=args.use_30mapped)
    profile_metrics = benchmark_inference(model, test_loader, device,
                                          target_sequence=args.target_sequence,
                                          append_mode=args.append_mode,
                                          warmup_batches=args.benchmark_warmup,
                                          benchmark_batches=args.benchmark_batches,
                                          use_30mapped=args.use_30mapped)
    metrics.update(param_info)
    metrics.update(profile_metrics)
    print("========== Test metrics ==========")
    print(metrics)
    out_dir = Path(args.output_dir)
    save_json(metrics, out_dir / "test_metrics.json")
    if args.save_predictions and arrays is not None:
        save_predictions(*arrays, output_dir=out_dir / "predictions", prefix="ART30Mapped_SSED" if args.use_30mapped else "ART_SSED")


if __name__ == "__main__":
    main()
