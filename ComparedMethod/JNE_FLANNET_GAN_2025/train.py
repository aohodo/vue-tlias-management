
import argparse, os, json, time
import torch
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

# from flanet.data import get_SSED_EMG_dataset
from flanet.data import get_SSED_MultiChannel_dataset
from flanet.models.flanet import FLANetGenerator, PatchDiscriminator
from flanet.models.losses import discriminator_lsgan_loss, generator_total_loss
from flanet.utils.metrics import summarize_metrics
from flanet.utils.misc import load_config, set_seed, ensure_dir


EPS = 1e-8


def snr_metric(pred: torch.Tensor, clean: torch.Tensor) -> float:
    """
    pred, clean: [N, C, T] or similar.
    Return mean SNR over samples.
    """
    pred = pred.float()
    clean = clean.float()

    p = pred.reshape(pred.shape[0], -1)
    c = clean.reshape(clean.shape[0], -1)

    signal_power = torch.sum(c ** 2, dim=1)
    noise_power = torch.sum((p - c) ** 2, dim=1) + EPS

    snr = 10.0 * torch.log10(signal_power / noise_power + EPS)
    return float(snr.mean().item())


def count_parameters(model: torch.nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable = total - trainable

    buffer_elements = sum(b.numel() for b in model.buffers())

    param_size_mb = sum(
        p.numel() * p.element_size() for p in model.parameters()
    ) / 1024 ** 2

    buffer_size_mb = sum(
        b.numel() * b.element_size() for b in model.buffers()
    ) / 1024 ** 2

    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "non_trainable_params": int(non_trainable),
        "buffer_elements": int(buffer_elements),
        "parameters_million": float(total / 1e6),
        "trainable_parameters_million": float(trainable / 1e6),
        "param_size_mb": float(param_size_mb),
        "buffer_size_mb": float(buffer_size_mb),
        "model_state_size_mb": float(param_size_mb + buffer_size_mb),
    }


def build_model_report(G: torch.nn.Module, D: torch.nn.Module):
    g_report = count_parameters(G)
    d_report = count_parameters(D)

    return {
        "generator": g_report,
        "discriminator": d_report,
        "training_total_params": int(g_report["total_params"] + d_report["total_params"]),
        "training_total_params_million": float(
            g_report["parameters_million"] + d_report["parameters_million"]
        ),
        "inference_params": int(g_report["total_params"]),
        "inference_params_million": float(g_report["parameters_million"]),
    }


@torch.no_grad()
def benchmark_generator(
    G,
    loader,
    device,
    warmup_batches: int = 0,
    benchmark_batches: int = 0,
):
    """
    Only benchmark G(noisy), because GAN inference only uses Generator.
    """
    G.eval()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    total_time_sec = 0.0
    measured_batches = 0
    measured_samples = 0
    measured_channel_segments = 0
    input_shape_first_batch = None

    for batch_idx, (clean, noisy) in enumerate(loader):
        noisy = noisy.to(device, non_blocking=True)

        if input_shape_first_batch is None:
            input_shape_first_batch = list(noisy.shape)

        bs = noisy.shape[0]
        ch = noisy.shape[1] if noisy.ndim >= 3 else 1

        if batch_idx < warmup_batches:
            _ = G(noisy)
            continue

        if measured_batches >= benchmark_batches:
            break

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        start = time.perf_counter()
        _ = G(noisy)

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        end = time.perf_counter()

        elapsed = end - start
        total_time_sec += elapsed
        measured_batches += 1
        measured_samples += bs
        measured_channel_segments += bs * ch

    if measured_batches > 0 and measured_samples > 0:
        per_batch_ms = total_time_sec * 1000.0 / measured_batches
        per_sample_ms = total_time_sec * 1000.0 / measured_samples
        per_channel_segment_ms = total_time_sec * 1000.0 / measured_channel_segments
        throughput_samples = measured_samples / total_time_sec
        throughput_channel_segments = measured_channel_segments / total_time_sec
    else:
        per_batch_ms = 0.0
        per_sample_ms = 0.0
        per_channel_segment_ms = 0.0
        throughput_samples = 0.0
        throughput_channel_segments = 0.0

    peak_memory_mb = 0.0
    if device.type == "cuda":
        peak_memory_mb = torch.cuda.max_memory_allocated(device) / 1024 ** 2

    return {
        "device": str(device),
        "input_shape_first_batch": input_shape_first_batch,
        "warmup_batches": int(warmup_batches),
        "benchmark_batches": int(measured_batches),
        "benchmark_samples": int(measured_samples),
        "benchmark_channel_segments": int(measured_channel_segments),
        "inference_backend": "cuda_synchronize_perf_counter" if device.type == "cuda" else "perf_counter",
        "forward_time_total_sec": float(total_time_sec),
        "forward_time_total_ms": float(total_time_sec * 1000.0),
        "forward_time_per_batch_ms": float(per_batch_ms),
        "forward_time_per_sample_ms": float(per_sample_ms),
        "forward_time_per_window_ms": float(per_sample_ms),
        "forward_time_per_channel_segment_ms": float(per_channel_segment_ms),
        "throughput_windows_per_sec": float(throughput_samples),
        "throughput_channel_segments_per_sec": float(throughput_channel_segments),
        "peak_cuda_memory_mb": float(peak_memory_mb),
    }


def evaluate(G, loader, device):
    G.eval()
    preds, cleans = [], []

    with torch.no_grad():
        for clean, noisy in loader:
            clean = clean.to(device, non_blocking=True)
            noisy = noisy.to(device, non_blocking=True)

            pred = G(noisy)

            preds.append(pred.detach().cpu())
            cleans.append(clean.detach().cpu())

    pred = torch.cat(preds, 0)
    clean = torch.cat(cleans, 0)

    metrics = summarize_metrics(pred, clean)

    # 强制补一个 SNR，避免 summarize_metrics 里没有
    metrics["snr"] = snr_metric(pred, clean)

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/ssed_eog.yaml")
    parser.add_argument("--benchmark-warmup-batches", type=int, default=0)
    parser.add_argument("--benchmark-batches", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))

    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

    if device.type == "cuda":
        torch.cuda.set_device(device)

    train_set, val_set, test_set = get_SSED_MultiChannel_dataset(cfg["data"])

    batch_size = int(cfg["train"].get("batch_size", 128))
    num_workers = int(cfg["train"].get("num_workers", 4))

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    mcfg = cfg["model"]

    G = FLANetGenerator(
        in_ch=mcfg.get("in_ch", 19),
        seq_len=mcfg.get("seq_len", 512),
        base_channels=mcfg.get("base_channels", 64),
        fs=mcfg.get("fs", 256),
        ssafe_blocks=mcfg.get("ssafe_blocks", 3),
        heads=mcfg.get("heads", 4),
        dropout=mcfg.get("dropout", 0.1),
    ).to(device)

    D = PatchDiscriminator(
        in_ch=mcfg.get("in_ch", 19),
        base=mcfg.get("disc_base", 64),
    ).to(device)

    model_report = build_model_report(G, D)

    print("========== Model report ==========")
    print(json.dumps(model_report, indent=2, ensure_ascii=False))
    print(f"Generator Params for inference: {model_report['inference_params_million']:.4f} M")
    print(f"Discriminator Params for training only: {model_report['discriminator']['parameters_million']:.4f} M")
    print(f"Training total Params: {model_report['training_total_params_million']:.4f} M")

    lr = float(cfg["train"].get("lr", 5e-5))
    min_lr = float(cfg["train"].get("min_lr", 5e-6))
    epochs = int(cfg["train"].get("epochs", 100))

    opt_g = Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_d = Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))

    sch_g = CosineAnnealingLR(opt_g, T_max=epochs, eta_min=min_lr)
    sch_d = CosineAnnealingLR(opt_d, T_max=epochs, eta_min=min_lr)

    out_dir = ensure_dir(cfg["train"].get("out_dir", "runs/flanet_ssed"))

    alpha = float(cfg["train"].get("alpha", 0.05))
    beta = float(cfg["train"].get("beta", 0.3))

    best_cc = -1.0

    for epoch in range(1, epochs + 1):
        G.train()
        D.train()

        log = {
            "d_loss": 0.0,
            "g_loss": 0.0,
            "mse": 0.0,
            "adv": 0.0,
            "sdd": 0.0,
        }

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")

        for clean, noisy in pbar:
            clean = clean.to(device, non_blocking=True)
            noisy = noisy.to(device, non_blocking=True)

            # =========================
            # Train D
            # =========================
            with torch.no_grad():
                fake = G(noisy)

            real_score = D(clean)
            fake_score = D(fake.detach())

            d_loss = discriminator_lsgan_loss(real_score, fake_score)

            opt_d.zero_grad(set_to_none=True)
            d_loss.backward()
            opt_d.step()

            # =========================
            # Train G
            # =========================
            fake = G(noisy)

            fake_score, fake_feat = D(fake, return_features=True)
            _, clean_feat = D(clean, return_features=True)

            g_loss, parts = generator_total_loss(
                fake,
                clean,
                fake_score,
                clean_feat.detach(),
                fake_feat,
                alpha=alpha,
                beta=beta,
            )

            opt_g.zero_grad(set_to_none=True)
            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), 5.0)
            opt_g.step()

            bs = clean.size(0)

            log["d_loss"] += float(d_loss.detach().cpu()) * bs
            log["g_loss"] += float(g_loss.detach().cpu()) * bs

            for k in ["mse", "adv", "sdd"]:
                log[k] += parts[k] * bs

            pbar.set_postfix({
                k: f"{v / max(len(train_loader.dataset), 1):.4f}"
                for k, v in log.items()
            })

        sch_g.step()
        sch_d.step()

        log = {k: v / len(train_loader.dataset) for k, v in log.items()}

        val_metrics = evaluate(G, val_loader, device)

        row = {
            "epoch": epoch,
            "lr": sch_g.get_last_lr()[0],
            **log,
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }

        print(json.dumps(row, ensure_ascii=False, indent=2))

        with open(os.path.join(out_dir, "log.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

        if val_metrics["cc"] > best_cc:
            best_cc = val_metrics["cc"]
            torch.save(
                {
                    "G": G.state_dict(),
                    "D": D.state_dict(),
                    "cfg": cfg,
                    "epoch": epoch,
                    "val": val_metrics,
                    "model_report": model_report,
                },
                os.path.join(out_dir, "best.pt"),
            )

    ckpt = torch.load(os.path.join(out_dir, "best.pt"), map_location=device)
    G.load_state_dict(ckpt["G"])

    print("Best validation:")
    print(json.dumps(ckpt["val"], indent=2, ensure_ascii=False))

    test_metrics = evaluate(G, test_loader, device)

    inference_report = benchmark_generator(
        G,
        test_loader,
        device,
        warmup_batches=args.benchmark_warmup_batches,
        benchmark_batches=args.benchmark_batches,
    )

    final_report = {
        **test_metrics,
        "generator_params": model_report["generator"]["total_params"],
        "generator_trainable_params": model_report["generator"]["trainable_params"],
        "generator_params_million": model_report["generator"]["parameters_million"],
        "generator_trainable_params_million": model_report["generator"]["trainable_parameters_million"],
        "generator_model_state_size_mb": model_report["generator"]["model_state_size_mb"],

        "discriminator_params": model_report["discriminator"]["total_params"],
        "discriminator_params_million": model_report["discriminator"]["parameters_million"],

        "training_total_params": model_report["training_total_params"],
        "training_total_params_million": model_report["training_total_params_million"],

        "inference": inference_report,
    }

    print("Test:")
    print(json.dumps(final_report, indent=2, ensure_ascii=False))

    with open(os.path.join(out_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2, ensure_ascii=False)

    print("========== Efficiency summary ==========")
    print(f"Generator Params: {model_report['generator']['parameters_million']:.4f} M")
    print(f"Discriminator Params: {model_report['discriminator']['parameters_million']:.4f} M")
    print(f"Training Total Params: {model_report['training_total_params_million']:.4f} M")
    print(f"Generator Model Size: {model_report['generator']['model_state_size_mb']:.4f} MB")
    print(f"Time per window: {inference_report['forward_time_per_window_ms']:.4f} ms")
    print(f"Time per channel-segment: {inference_report['forward_time_per_channel_segment_ms']:.4f} ms")
    print(f"Throughput windows/s: {inference_report['throughput_windows_per_sec']:.4f}")


if __name__ == "__main__":
    main()