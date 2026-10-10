# baseline_eval.py
# Drop-in evaluation for noisy baseline and fixed spectral attenuation baselines.
# Expected loader batch format: (clean, noisy), both [B, C, T].

import numpy as np
import torch


DEFAULT_CHANNEL_NAMES = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "T3", "C3", "Cz", "C4", "T4",
    "T5", "P3", "Pz", "P4", "T6", "O1", "O2"
]


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _safe_corrcoef(x, y):
    x = x.reshape(-1)
    y = y.reshape(-1)
    sx = np.std(x)
    sy = np.std(y)
    if sx < 1e-12 or sy < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _rrmse_time(clean, pred):
    return float(
        np.sqrt(np.mean((clean - pred) ** 2)) /
        (np.sqrt(np.mean(clean ** 2)) + 1e-12)
    )


def _rrmse_spectral(clean, pred):
    clean_spec = np.abs(np.fft.rfft(clean, axis=-1))
    pred_spec = np.abs(np.fft.rfft(pred, axis=-1))
    return float(
        np.sqrt(np.mean((clean_spec - pred_spec) ** 2)) /
        (np.sqrt(np.mean(clean_spec ** 2)) + 1e-12)
    )


def calc_metrics(clean, pred):
    """
    clean/pred: [B, C, T] or [C, T]
    Return per-sample averaged CC / RRMSE / RRMSE_s.
    """
    clean = _to_numpy(clean).astype(np.float64)
    pred = _to_numpy(pred).astype(np.float64)

    if clean.ndim == 2:
        clean = clean[None]
        pred = pred[None]

    cc_list, rrmse_list, rrmse_s_list = [], [], []

    for i in range(clean.shape[0]):
        c = clean[i]
        p = pred[i]
        cc_list.append(_safe_corrcoef(c, p))
        rrmse_list.append(_rrmse_time(c, p))
        rrmse_s_list.append(_rrmse_spectral(c, p))

    return {
        "CC": float(np.mean(cc_list)),
        "RRMSE": float(np.mean(rrmse_list)),
        "RRMSE_s": float(np.mean(rrmse_s_list)),
    }


def estimate_snr_db(clean, noisy):
    """
    Estimate actual SNR from paired data.
    clean/noisy: [B, C, T]
    """
    clean = _to_numpy(clean).astype(np.float64)
    noisy = _to_numpy(noisy).astype(np.float64)
    artifact = noisy - clean

    clean_rms = np.sqrt(np.mean(clean ** 2, axis=(1, 2))) + 1e-12
    art_rms = np.sqrt(np.mean(artifact ** 2, axis=(1, 2))) + 1e-12
    return 20.0 * np.log10(clean_rms / art_rms)


def fft_attenuate_baseline(noisy, fs=256, band=(8.0, 40.0), gain=0.5, channel_idx=None):
    """
    Fixed non-trainable spectral attenuation baseline.
    noisy: torch.Tensor [B, C, T]
    band: frequency range to attenuate.
    gain: 0.5 means keep 50% amplitude in this band.
    channel_idx: None for all channels, or list[int] for selected channels.
    """
    if not isinstance(noisy, torch.Tensor):
        noisy = torch.as_tensor(noisy).float()

    x = noisy.float()
    B, C, T = x.shape

    spec = torch.fft.rfft(x, dim=-1)
    freqs = torch.fft.rfftfreq(T, d=1.0 / fs).to(x.device)
    mask = (freqs >= band[0]) & (freqs <= band[1])

    spec2 = spec.clone()

    if channel_idx is None:
        spec2[:, :, mask] = spec2[:, :, mask] * gain
    else:
        for ch in channel_idx:
            spec2[:, ch, mask] = spec2[:, ch, mask] * gain

    out = torch.fft.irfft(spec2, n=T, dim=-1)
    return out


def lowpass_baseline(noisy, fs=256, cutoff=35.0):
    """
    Very simple rFFT low-pass baseline.
    This is intentionally crude; it tests whether the task can be solved by fixed filtering.
    """
    if not isinstance(noisy, torch.Tensor):
        noisy = torch.as_tensor(noisy).float()

    x = noisy.float()
    B, C, T = x.shape

    spec = torch.fft.rfft(x, dim=-1)
    freqs = torch.fft.rfftfreq(T, d=1.0 / fs).to(x.device)
    mask = freqs > cutoff
    spec[:, :, mask] = 0
    out = torch.fft.irfft(spec, n=T, dim=-1)
    return out


def evaluate_baselines(
    loader,
    fs=256,
    device="cpu",
    channel_names=None,
    active_idx=None,
    snr_bins=None,
):
    """
    Evaluate:
      1. Noisy identity baseline
      2. Fixed attenuation 8-40 Hz, all channels
      3. Fixed attenuation 20-40 Hz, active channels
      4. Low-pass 35 Hz

    Returns a nested dict and prints results.
    """
    if channel_names is None:
        channel_names = DEFAULT_CHANNEL_NAMES

    if active_idx is None:
        # Right-face Mimetic template focus: Fp2, F4, F8, C4, T4, T6
        active_names = ["Fp2", "F4", "F8", "C4", "T4", "T6"]
        active_idx = [channel_names.index(ch) for ch in active_names if ch in channel_names]

    if snr_bins is None:
        snr_bins = [(-8, -5), (-5, -2), (-2, 3), (3, 8), (8, 15)]

    preds = {
        "Noisy": lambda clean, noisy: noisy,
        "FFT_Attenuate_8_40_All_gain0.50": lambda clean, noisy: fft_attenuate_baseline(
            noisy, fs=fs, band=(8.0, 40.0), gain=0.50, channel_idx=None
        ),
        "FFT_Attenuate_20_40_Active_gain0.35": lambda clean, noisy: fft_attenuate_baseline(
            noisy, fs=fs, band=(20.0, 40.0), gain=0.35, channel_idx=active_idx
        ),
        "Lowpass_35Hz": lambda clean, noisy: lowpass_baseline(noisy, fs=fs, cutoff=35.0),
    }

    storage = {
        name: {
            "global_clean": [],
            "global_pred": [],
            "active_clean": [],
            "active_pred": [],
            "snr": [],
        }
        for name in preds
    }

    with torch.no_grad():
        for clean, noisy in loader:
            clean = clean.to(device).float()
            noisy = noisy.to(device).float()

            snr = estimate_snr_db(clean, noisy)

            for name, fn in preds.items():
                pred = fn(clean, noisy)

                storage[name]["global_clean"].append(_to_numpy(clean))
                storage[name]["global_pred"].append(_to_numpy(pred))

                storage[name]["active_clean"].append(_to_numpy(clean[:, active_idx, :]))
                storage[name]["active_pred"].append(_to_numpy(pred[:, active_idx, :]))

                storage[name]["snr"].append(snr)

    results = {}

    print("\n========== Baseline evaluation ==========")
    print("Active channel idx:", active_idx)
    print("Active channel names:", [channel_names[i] for i in active_idx])

    for name, item in storage.items():
        g_clean = np.concatenate(item["global_clean"], axis=0)
        g_pred = np.concatenate(item["global_pred"], axis=0)
        a_clean = np.concatenate(item["active_clean"], axis=0)
        a_pred = np.concatenate(item["active_pred"], axis=0)
        snr = np.concatenate(item["snr"], axis=0)

        global_metrics = calc_metrics(g_clean, g_pred)
        active_metrics = calc_metrics(a_clean, a_pred)

        results[name] = {
            "global": global_metrics,
            "active": active_metrics,
            "snr_bins": {},
        }

        print(f"\n{name}")
        print("  Global:", global_metrics)
        print("  Active:", active_metrics)

        for lo, hi in snr_bins:
            mask = (snr >= lo) & (snr < hi)
            if np.sum(mask) == 0:
                continue

            bin_metrics = calc_metrics(g_clean[mask], g_pred[mask])
            results[name]["snr_bins"][f"{lo}_{hi}"] = {
                "n": int(np.sum(mask)),
                **bin_metrics,
            }

            print(
                f"  SNR [{lo:>4}, {hi:>4}) dB, n={int(np.sum(mask)):>4}: "
                f"CC={bin_metrics['CC']:.4f}, "
                f"RRMSE={bin_metrics['RRMSE']:.4f}, "
                f"RRMSE_s={bin_metrics['RRMSE_s']:.4f}"
            )

    return results
