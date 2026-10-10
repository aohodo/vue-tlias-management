import numpy as np 
import torch
from tqdm.auto import tqdm
import torch.nn.functional as F
from torch.optim import Adam
import torch.optim.lr_scheduler as lr_scheduler
from diffuison.cold_diffusion_ct   import ColdDiffusion
from utils.evaluate_utils.metrics import *


# Qui non inizializzi T e le sue variabili correlate
T = None
betas = None
alphas = None
alphas_cumprod = None
alphas_cumprod_prev = None
sqrt_recip_alphas = None
sqrt_alphas_cumprod = None
sqrt_one_minus_alphas_cumprod = None
posterior_variance = None

def linear_beta_schedule(timesteps, start=0.0001, end=0.02):
    return torch.linspace(start, end, timesteps)

def initialize_parameters(timesteps):
    global T, betas, alphas, alphas_cumprod, alphas_cumprod_prev, sqrt_recip_alphas, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod, posterior_variance
    
    T = timesteps
    betas = linear_beta_schedule(timesteps=T)
    alphas = 1. - betas
    alphas_cumprod = torch.cumprod(alphas, axis=0)
    alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
    sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - alphas_cumprod)
    posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)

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
    
    

# def test_model(config: dict, model:ColdDiffusion, test_loader):
#     """
#     Run inference on test set using ColdDiffusion model.
    
#     Args:
#         config (dict): 包含 'gpu', 'T', 'path_model' 等字段的配置字典。
#         model (ColdDiffusion): 训练好的扩散模型。
#         test_loader (DataLoader): 测试数据加载器。
#     """
#     # === 选择设备 ===
#     device = torch.device(f"cuda:{config['gpu']}" if torch.cuda.is_available() else "cpu")
    
#     # === 初始化扩散过程参数 ===
#     # initialize_parameters(config['T'])
#     # model=ColdDiffusion(base_model,config)
#     # === 加载模型权重 ===
#     # model.load_state_dict(torch.load(config['path_model'], map_location=device))
#     model = model.to(device)

#     model.eval()
#     # ...
#     Original, restored_direct, restored_sampling, Noised = [], [], [], []

#     T = config["T"]
#     Original, Direct, Sampling, Noised = [], [], [], []

#     with torch.no_grad():
#         model.eval()

#         for eeg_clean, eeg_noise in tqdm(test_loader, total=len(test_loader)):
#             eeg_clean = eeg_clean.to(device)
#             eeg_noise = eeg_noise.to(device)

#             restored_direct = model.direct_denoising(eeg_noise, config["T"])
#             # _, restored_sample = model.sample(
#             #     eeg_noise,
#             #     config["T"],
#             #     # 1,
#             #     batch_size=eeg_noise.shape[0]
#             # )
#             _, restored_sample = model.sample(
#                 eeg_noise,
#                 config["T"],
#                 # 1,
#                 batch_size=eeg_noise.shape[0]
#             )


#             # print(torch.mean(torch.abs(restored_sample - restored_sample_eq3)).item())

#             Original.append(eeg_clean.cpu().numpy())
#             Noised.append(eeg_noise.cpu().numpy())
#             Direct.append(restored_direct.cpu().numpy())
#             Sampling.append(restored_sample.cpu().numpy())

#     Original = np.concatenate(Original, axis=0)
#     Noised = np.concatenate(Noised, axis=0)
#     Direct = np.concatenate(Direct, axis=0)
#     Sampling = np.concatenate(Sampling, axis=0)

#     np.save("EEG_clean_SSED_EMG.npy", Original)
#     np.save("EEG_noise_SSED_EMG.npy", Noised)
#     np.save("EEG_denoised_direct_SSED_EMG.npy", Direct)
#     np.save("EEG_denoised_sample_SSED_EMG.npy", Sampling)

#     print("Direct:")
#     print("CC:", CC(Direct, Original))
#     print("RRMSE:", RRMSE(Direct, Original))
#     print("RRMSE_s:", RRMSE_s(Direct, Original))
#     print("SNR", SNR(Direct, Original))


#     print("Sampling:")
#     print("CC:", CC(Sampling, Original))
#     print("RRMSE:", RRMSE(Sampling, Original))
#     print("RRMSE_s:", RRMSE_s(Sampling, Original))
#     print("SNR", SNR(Sampling, Original))
            
# # ori=np.load("EEG_clean.py.npy")
# # data=np.load("EEG_denoised.npy")

def test_model(config: dict, model: ColdDiffusion, test_loader):
    """
    Run inference on test set using ColdDiffusion model.
    Also reports model parameters and inference time.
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
    # 2. Warmup
    # ===============================
    warmup_inference(
        model=model,
        test_loader=test_loader,
        device=device,
        config=config,
        warmup_batches=5
    )

    Original, Direct, Sampling, Noised = [], [], [], []

    direct_total_time_ms = 0.0
    sampling_total_time_ms = 0.0
    total_windows = 0
    total_batches = 0

    with torch.no_grad():
        model.eval()

        for eeg_clean, eeg_noise in tqdm(test_loader, total=len(test_loader)):
            eeg_clean = eeg_clean.to(device)
            eeg_noise = eeg_noise.to(device)

            batch_size = eeg_noise.shape[0]
            total_windows += batch_size
            total_batches += 1

            # ===============================
            # 3. Direct inference timing
            # ===============================
            cuda_synchronize(device)
            start = time.perf_counter()

            restored_direct = model.direct_denoising(eeg_noise, config["T"])

            cuda_synchronize(device)
            end = time.perf_counter()

            direct_total_time_ms += (end - start) * 1000.0

            # ===============================
            # 4. Full sampling inference timing
            # ===============================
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

            # ===============================
            # 5. Save outputs for metrics
            # ===============================
            Original.append(eeg_clean.cpu().numpy())
            Noised.append(eeg_noise.cpu().numpy())
            Direct.append(restored_direct.cpu().numpy())
            Sampling.append(restored_sample.cpu().numpy())

    Original = np.concatenate(Original, axis=0)
    Noised = np.concatenate(Noised, axis=0)
    Direct = np.concatenate(Direct, axis=0)
    Sampling = np.concatenate(Sampling, axis=0)

    np.save("EEG_clean_SSED_EOG.npy", Original)
    np.save("EEG_noise_SSED_EOG.npy", Noised)
    np.save("EEG_denoised_direct_SSED_EOG.npy", Direct)
    np.save("EEG_denoised_sample_SSED_EOG.npy", Sampling)

    # ===============================
    # 6. Metrics
    # ===============================
    print("Direct:")
    print("CC:", CC(Direct, Original))
    print("RRMSE:", RRMSE(Direct, Original))
    print("RRMSE_s:", RRMSE_s(Direct, Original))
    print("SNR:", SNR(Direct, Original))

    print("Sampling:")
    print("CC:", CC(Sampling, Original))
    print("RRMSE:", RRMSE(Sampling, Original))
    print("RRMSE_s:", RRMSE_s(Sampling, Original))
    print("SNR:", SNR(Sampling, Original))

    # ===============================
    # 7. Inference time report
    # ===============================
    direct_ms_per_batch = direct_total_time_ms / total_batches
    sampling_ms_per_batch = sampling_total_time_ms / total_batches

    direct_ms_per_window = direct_total_time_ms / total_windows
    sampling_ms_per_window = sampling_total_time_ms / total_windows

    print("=" * 50)
    print("Efficiency:")
    print(f"Params: {trainable_params_m:.4f} M")

    print(f"Direct NFE: 1")
    print(f"Direct total time:      {direct_total_time_ms:.4f} ms")
    print(f"Direct time / batch:    {direct_ms_per_batch:.4f} ms")
    print(f"Direct time / window:   {direct_ms_per_window:.4f} ms")

    print(f"Sampling NFE: {config['T']}")
    print(f"Sampling total time:    {sampling_total_time_ms:.4f} ms")
    print(f"Sampling time / batch:  {sampling_ms_per_batch:.4f} ms")
    print(f"Sampling time / window: {sampling_ms_per_window:.4f} ms")
    print("=" * 50)