import numpy as np
import torch
from tqdm.auto import tqdm
from diffuison.cold_diffusion_ct import ColdDiffusion
from utils.evaluate_utils.metrics import *
from torch.utils.data import DataLoader, TensorDataset
import time


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total / 1e6, trainable / 1e6


def cuda_synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def warmup_inference(model, test_loader, device, config, warmup_batches=5):
    model.eval()

    for i, (_, eeg_noise) in enumerate(test_loader):
        if i >= warmup_batches:
            break

        eeg_noise = eeg_noise.to(device)

        _ = model.direct_denoising(eeg_noise, config["T"])

        _ = model.sample(
            eeg_noise,
            config["T"],
            batch_size=eeg_noise.shape[0]
        )

    cuda_synchronize(device)


def make_snr_block_loader(test_loader, snr_index, num_test_snr):
    """
    从 test_loader.dataset 中切出某一个 SNR block。

    支持两种格式：
    1) [num_snr, N, 1, 512]
    2) [num_snr * N, 1, 512]
    """
    clean_all, noise_all = test_loader.dataset.tensors

    if clean_all.dim() == 4:
        # [num_snr, N, 1, 512]
        clean_block = clean_all[snr_index]
        noise_block = noise_all[snr_index]

    elif clean_all.dim() == 3:
        # [num_snr * N, 1, 512]
        total = clean_all.shape[0]

        if total % num_test_snr != 0:
            raise ValueError(
                f"test tensor length {total} cannot be divided by num_test_snr={num_test_snr}. "
                f"Please check test_snr_grid or test_snr_mode."
            )

        n_per_snr = total // num_test_snr
        start = snr_index * n_per_snr
        end = (snr_index + 1) * n_per_snr

        clean_block = clean_all[start:end]
        noise_block = noise_all[start:end]

    else:
        raise ValueError(f"Unexpected test tensor shape: {clean_all.shape}")

    block_loader = DataLoader(
        TensorDataset(clean_block, noise_block),
        batch_size=test_loader.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=getattr(test_loader, "num_workers", 0),
        pin_memory=getattr(test_loader, "pin_memory", False)
    )

    return block_loader, clean_block.shape


@torch.no_grad()
def evaluate_one_snr_block(config, model, test_loader, device):
    """
    对一个 SNR block 做 Direct 和 Sampling 测试。
    返回指标和推理时间。
    """
    Original, Direct, Sampling, Noised = [], [], [], []

    direct_total_time_ms = 0.0
    sampling_total_time_ms = 0.0
    total_windows = 0
    total_batches = 0

    model.eval()

    for eeg_clean, eeg_noise in tqdm(test_loader, total=len(test_loader)):
        eeg_clean = eeg_clean.to(device)
        eeg_noise = eeg_noise.to(device)

        batch_size = eeg_noise.shape[0]
        total_windows += batch_size
        total_batches += 1

        # Direct inference
        cuda_synchronize(device)
        start = time.perf_counter()

        restored_direct = model.direct_denoising(eeg_noise, config["T"])

        cuda_synchronize(device)
        end = time.perf_counter()

        direct_total_time_ms += (end - start) * 1000.0

        # Sampling inference
        cuda_synchronize(device)
        start = time.perf_counter()

        _, restored_sample = model.sample(
            eeg_noise,
            config["T"],
            batch_size=batch_size
        )

        cuda_synchronize(device)
        end = time.perf_counter()

        sampling_total_time_ms += (end - start) * 1000.0

        Original.append(eeg_clean.cpu().numpy())
        Noised.append(eeg_noise.cpu().numpy())
        Direct.append(restored_direct.cpu().numpy())
        Sampling.append(restored_sample.cpu().numpy())

    Original = np.concatenate(Original, axis=0)
    Noised = np.concatenate(Noised, axis=0)
    Direct = np.concatenate(Direct, axis=0)
    Sampling = np.concatenate(Sampling, axis=0)

    direct_result = {
        "CC": CC(Direct, Original),
        "RRMSE": RRMSE(Direct, Original),
        "RRMSE_s": RRMSE_s(Direct, Original),
        "SNR": SNR(Direct, Original),
    }

    sampling_result = {
        "CC": CC(Sampling, Original),
        "RRMSE": RRMSE(Sampling, Original),
        "RRMSE_s": RRMSE_s(Sampling, Original),
        "SNR": SNR(Sampling, Original),
    }

    noised_result = {
        "CC": CC(Noised, Original),
        "RRMSE": RRMSE(Noised, Original),
        "RRMSE_s": RRMSE_s(Noised, Original),
        "SNR": SNR(Noised, Original),
    }

    efficiency = {
        "direct_total_time_ms": direct_total_time_ms,
        "sampling_total_time_ms": sampling_total_time_ms,
        "direct_ms_per_batch": direct_total_time_ms / max(total_batches, 1),
        "sampling_ms_per_batch": sampling_total_time_ms / max(total_batches, 1),
        "direct_ms_per_window": direct_total_time_ms / max(total_windows, 1),
        "sampling_ms_per_window": sampling_total_time_ms / max(total_windows, 1),
        "total_windows": total_windows,
        "total_batches": total_batches,
    }

    return {
        "direct": direct_result,
        "sampling": sampling_result,
        "noised": noised_result,
        "efficiency": efficiency,
        "Original": Original,
        "Noised": Noised,
        "Direct": Direct,
        "Sampling": Sampling,
    }

@torch.no_grad
def test_model(config: dict, model: ColdDiffusion, test_loader):
    """
    逐个 SNR 测试 ColdDiffusion。
    要求 test_snr_mode='grid'，并且 test_set 按 SNR block 连续排列。
    """

    device = torch.device(f"cuda:{config['gpu']}" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    model.eval()

    # ===============================
    # 1. Count parameters
    # ===============================
    total_params_m, trainable_params_m = count_parameters(model)

    print("=" * 50)
    print(f"Total Params:     {total_params_m:.4f} M")
    print(f"Trainable Params: {trainable_params_m:.4f} M")
    print("=" * 50)

    # ===============================
    # 2. Get test SNR grid
    # ===============================
    test_snr_grid = config.get(
        "test_snr_grid",
        [-7.0, -5.0, -2.0, 0.0, 2.0, 6.0, 12.0]
    )

    test_snr_grid = [float(x) for x in test_snr_grid]
    num_test_snr = len(test_snr_grid)

    clean_all, noise_all = test_loader.dataset.tensors

    print("Original test tensor shape:")
    print("clean_all:", clean_all.shape)
    print("noise_all:", noise_all.shape)
    print("test_snr_grid:", test_snr_grid)

    # ===============================
    # 3. Warmup
    # ===============================
    # 用第一个 SNR block 热身即可，不把热身时间计入正式指标。
    warmup_loader, _ = make_snr_block_loader(
        test_loader=test_loader,
        snr_index=0,
        num_test_snr=num_test_snr
    )

    warmup_inference(
        model=model,
        test_loader=warmup_loader,
        device=device,
        config=config,
        warmup_batches=5
    )

    # ===============================
    # 4. Evaluate every SNR block
    # ===============================
    all_results = []

    for snr_index, snr_db in enumerate(test_snr_grid):
        print("\n" + "=" * 80)
        print(f"Testing SNR block {snr_index}/{num_test_snr - 1}: {snr_db:.1f} dB")

        snr_loader, block_shape = make_snr_block_loader(
            test_loader=test_loader,
            snr_index=snr_index,
            num_test_snr=num_test_snr
        )

        print("Selected block shape:", block_shape)

        result = evaluate_one_snr_block(
            config=config,
            model=model,
            test_loader=snr_loader,
            device=device
        )

        direct = result["direct"]
        sampling = result["sampling"]
        noised = result["noised"]
        eff = result["efficiency"]

        print("\nNoised:")
        print("CC:", noised["CC"])
        print("RRMSE:", noised["RRMSE"])
        print("RRMSE_s:", noised["RRMSE_s"])
        print("SNR:", noised["SNR"])

        print("\nDirect:")
        print("CC:", direct["CC"])
        print("RRMSE:", direct["RRMSE"])
        print("RRMSE_s:", direct["RRMSE_s"])
        print("SNR:", direct["SNR"])

        print("\nSampling:")
        print("CC:", sampling["CC"])
        print("RRMSE:", sampling["RRMSE"])
        print("RRMSE_s:", sampling["RRMSE_s"])
        print("SNR:", sampling["SNR"])

        print("\nEfficiency:")
        print(f"Direct NFE: 1")
        print(f"Direct time / window:   {eff['direct_ms_per_window']:.4f} ms")
        print(f"Sampling NFE: {config['T']}")
        print(f"Sampling time / window: {eff['sampling_ms_per_window']:.4f} ms")

        # 保存每个 SNR 的结果，避免覆盖
        snr_tag = str(snr_db).replace("-", "m").replace(".", "p")

        np.save(f"EEG_clean_EEGDenoiseNet_EMG_snr_{snr_tag}.npy", result["Original"])
        np.save(f"EEG_noise_EEGDenoiseNet_EMG_snr_{snr_tag}.npy", result["Noised"])
        np.save(f"EEG_denoised_direct_EEGDenoiseNet_EMG_snr_{snr_tag}.npy", result["Direct"])
        np.save(f"EEG_denoised_sample_EEGDenoiseNet_EMG_snr_{snr_tag}.npy", result["Sampling"])

        all_results.append({
            "snr_db": snr_db,

            "noised_CC": noised["CC"],
            "noised_RRMSE": noised["RRMSE"],
            "noised_RRMSE_s": noised["RRMSE_s"],
            "noised_SNR": noised["SNR"],

            "direct_CC": direct["CC"],
            "direct_RRMSE": direct["RRMSE"],
            "direct_RRMSE_s": direct["RRMSE_s"],
            "direct_SNR": direct["SNR"],

            "sampling_CC": sampling["CC"],
            "sampling_RRMSE": sampling["RRMSE"],
            "sampling_RRMSE_s": sampling["RRMSE_s"],
            "sampling_SNR": sampling["SNR"],

            "direct_ms_per_window": eff["direct_ms_per_window"],
            "sampling_ms_per_window": eff["sampling_ms_per_window"],
        })

    # ===============================
    # 5. Print summary table
    # ===============================
    print("\n" + "=" * 160)
    print("Summary by SNR")
    print("=" * 160)

    header = (
        f"{'SNR(dB)':>8} | "
        f"{'Noisy CC':>9} {'Noisy RRMSE_t':>15} {'Noisy RRMSE_f':>15} {'Noisy SNR':>10} | "
        f"{'Direct CC':>9} {'Direct RRMSE_t':>16} {'Direct RRMSE_f':>16} {'Direct SNR':>11} | "
        f"{'Sampling CC':>11} {'Sampling RRMSE_t':>18} {'Sampling RRMSE_f':>18} {'Sampling SNR':>13}"
    )

    print(header)
    print("-" * len(header))

    for r in all_results:
        print(
            f"{r['snr_db']:8.1f} | "
            f"{r['noised_CC']:9.4f} "
            f"{r['noised_RRMSE']:15.4f} "
            f"{r['noised_RRMSE_s']:15.4f} "
            f"{r['noised_SNR']:10.4f} | "
            f"{r['direct_CC']:9.4f} "
            f"{r['direct_RRMSE']:16.4f} "
            f"{r['direct_RRMSE_s']:16.4f} "
            f"{r['direct_SNR']:11.4f} | "
            f"{r['sampling_CC']:11.4f} "
            f"{r['sampling_RRMSE']:18.4f} "
            f"{r['sampling_RRMSE_s']:18.4f} "
            f"{r['sampling_SNR']:13.4f}"
        )

    print("=" * 160)

