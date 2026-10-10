from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from art_ssed_utils import (
    RunConfig,
    art_forward,
    art_forward_30mapped,
    art_loss,
    benchmark_inference,
    build_art_model,
    build_loaders,
    count_parameters,
    evaluate,
    save_json,
    save_predictions,
    set_seed,
)


def parse_args():
    p = argparse.ArgumentParser(description="Train ART on the SSED multi-channel EEG denoising protocol.")
    p.add_argument("--config", type=str, default="SSED_M.yaml")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--output_dir", type=str, default="runs/ART_SSED")
    p.add_argument("--epochs", type=int, default=60, help="ART paper default: 60 epochs")
    p.add_argument("--batch_size", type=int, default=32, help="ART paper default: batch size 32")
    p.add_argument("--lr", type=float, default=1e-2, help="ART paper default initial lr: 0.01")
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--target_sequence", type=str, default="noise", choices=["noise", "null", "clean"],
                   help="Default noise corresponds to ARTnoise, the practical variant.")
    p.add_argument("--num_layers", type=int, default=2, help="Official GitHub ART inference uses N=2.")
    p.add_argument("--d_model", type=int, default=128, help="Paper default tau=128.")
    p.add_argument("--d_ff", type=int, default=2048)
    p.add_argument("--heads", type=int, default=8, help="Paper default h=8.")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--append_mode", type=str, default="zero", choices=["zero", "noisy", "repeat"],
                   help="Official inference appends a zero point after predicting T-1 samples.")
    p.add_argument("--ignore_last_loss", action="store_true", default=True,
                   help="Ignore the artificial last point in the loss; enabled by default.")
    p.add_argument("--no_ignore_last_loss", action="store_false", dest="ignore_last_loss")
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--save_predictions", action="store_true")
    p.add_argument("--eval_every", type=int, default=1)
    p.add_argument("--benchmark_warmup", type=int, default=5)
    p.add_argument("--benchmark_batches", type=int, default=30)
    p.add_argument("--use_30mapped", action="store_true",
                   help="Map SSED 19 channels to the ART 30-channel template internally; metrics remain on the original 19 channels.")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")
    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    data_cfg, train_loader, val_loader, test_loader = build_loaders(
        args.config, batch_size=args.batch_size, num_workers=args.num_workers
    )
    raw_channels = int(data_cfg.get("channels", 19))
    model_channels = 30 if args.use_30mapped else raw_channels
    seq_len = int(data_cfg.get("seq_len", 512))

    run_cfg = RunConfig(
        channels=model_channels,
        seq_len=seq_len,
        target_sequence=args.target_sequence,
        num_layers=args.num_layers,
        d_model=args.d_model,
        d_ff=args.d_ff,
        heads=args.heads,
        dropout=args.dropout,
    )
    model = build_art_model(run_cfg).to(device)
    param_info = count_parameters(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print("========== ART-SSED Training ==========")
    print("device:", device)
    print("raw_channels:", raw_channels, "model_channels:", model_channels, "seq_len:", seq_len)
    print("epochs:", args.epochs, "batch_size:", args.batch_size, "lr:", args.lr)
    print("target_sequence:", args.target_sequence, "num_layers:", args.num_layers, "use_30mapped:", args.use_30mapped)
    print("output_dir:", out_dir)
    print("parameters:", param_info["parameters"], f"({param_info['parameters_million']:.3f}M)")

    best_val = float("inf")
    best_epoch = -1

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        for clean, noisy in train_loader:
            clean = clean.to(device, non_blocking=True).float()
            noisy = noisy.to(device, non_blocking=True).float()
            optimizer.zero_grad(set_to_none=True)
            if args.use_30mapped:
                pred = art_forward_30mapped(
                    model, noisy, clean_19=clean,
                    target_sequence=args.target_sequence,
                    append_mode=args.append_mode,
                )
            else:
                pred = art_forward(model, noisy, clean=clean, target_sequence=args.target_sequence,
                                   append_mode=args.append_mode)
            loss = art_loss(pred, clean, ignore_last=args.ignore_last_loss)
            loss.backward()
            if args.grad_clip and args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            train_loss_sum += loss.item() * clean.shape[0]
            train_count += clean.shape[0]

        train_loss = train_loss_sum / max(train_count, 1)

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            val_metrics, _ = evaluate(model, val_loader, device,
                                      target_sequence=args.target_sequence,
                                      append_mode=args.append_mode,
                                      save_arrays=False,
                                      use_30mapped=args.use_30mapped)
            val_loss = val_metrics["loss"]
            print(f"Epoch {epoch:04d}/{args.epochs} | train_loss={train_loss:.6f} | "
                  f"val_loss={val_loss:.6f} | val_cc={val_metrics['cc']:.6f} | val_rrmse_f={val_metrics['rrmse_f']:.6f}"
                  f"val_rrmse_t={val_metrics['rrmse_t']:.6f} | val_snr={val_metrics['snr']:.3f}")

            if val_loss < best_val:
                best_val = val_loss
                best_epoch = epoch
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_loss": best_val,
                    "args": vars(args),
                    "data_cfg": data_cfg,
                }, ckpt_dir / "best_model.pt")
        else:
            print(f"Epoch {epoch:04d}/{args.epochs} | train_loss={train_loss:.6f}")

    torch.save({
        "epoch": args.epochs,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
        "args": vars(args),
        "data_cfg": data_cfg,
    }, ckpt_dir / "last_model.pt")

    print("========== Testing best checkpoint ==========")
    ckpt = torch.load(ckpt_dir / "best_model.pt", map_location=device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    test_metrics, arrays = evaluate(model, test_loader, device,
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
    test_metrics.update(param_info)
    test_metrics.update(profile_metrics)
    test_metrics["best_epoch"] = int(best_epoch)
    test_metrics["best_val_loss"] = float(best_val)
    print("========== Test metrics ==========")
    print(test_metrics)
    save_json(test_metrics, out_dir / "test_metrics.json")
    if args.save_predictions and arrays is not None:
        save_predictions(*arrays, output_dir=out_dir / "predictions", prefix="ART30Mapped_SSED" if args.use_30mapped else "ART_SSED")


if __name__ == "__main__":
    main()
