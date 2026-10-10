#!/usr/bin/env python3
from pathlib import Path
import argparse
import json
import sys
import re

import mne
import numpy as np
import torch
import yaml
from scipy.signal import butter, filtfilt, resample

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from models_new.denoising_model_eegdnet import DualBranchDenoisingModel

CHANNELS = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz",
]
FS_IN = 200
FS_MODEL = 256
SEQ_LEN = 512
STRIDE = 256
EPS = 1e-8


class InferenceColdDiffusion(torch.nn.Module):
    """
    Inference-only wrapper matching the endpoint-preserving Cold Diffusion
    used by UniversalMultiV1.

    Important:
      x_t = alpha_t * x_0 + (1 - alpha_t) * x_T
      alpha_0 = 1, alpha_T = 0

    This intentionally does NOT import the current legacy diffuison/COLD.py,
    whose scheduler accepts only 'linear'/'cosine' and is not compatible with
    the UniversalMultiV1 'cosine_alpha' experiment.
    """

    def __init__(self, base_model, config):
        super().__init__()
        self.config = dict(config)
        self.device = torch.device(self.config["device"])
        self.model = base_model.to(self.device)

        T = int(self.config["T"])
        s = float(self.config.get("cosine_s", self.config.get("s", 0.008)))

        steps = torch.arange(0, T + 1, dtype=torch.float32, device=self.device)
        f_t = torch.cos(((steps / T + s) / (1.0 + s)) * torch.pi * 0.5) ** 2
        f_0 = torch.cos(
            torch.tensor(
                (s / (1.0 + s)) * torch.pi * 0.5,
                dtype=torch.float32,
                device=self.device,
            )
        ) ** 2

        self.alphas = torch.clamp(f_t / f_0, 0.0, 1.0)
        self.alphas[0] = 1.0
        self.alphas[-1] = 0.0
        self.one_minus_alphas = 1.0 - self.alphas

    def _make_t_tensor(self, t, batch_size):
        T = int(self.config["T"])
        if t is None:
            t = T
        if isinstance(t, torch.Tensor):
            if t.ndim == 0:
                t = t.repeat(batch_size)
            return torch.clamp(t.long().to(self.device), 0, T)
        return torch.full(
            (batch_size,),
            max(0, min(int(t), T)),
            dtype=torch.long,
            device=self.device,
        )

    def _coef(self, vals, t, x):
        t = torch.clamp(t.long().to(self.device), 0, int(self.config["T"]))
        out = vals.gather(0, t)
        return out.reshape(t.shape[0], *((1,) * (x.ndim - 1)))

    def forward_diffusion_sample(self, x_start, x_end, t):
        alpha_t = self._coef(self.alphas, t, x_start)
        one_minus_t = self._coef(self.one_minus_alphas, t, x_start)
        return alpha_t * x_start + one_minus_t * x_end

    @torch.no_grad()
    def direct_denoising(self, eeg_noise, t=None):
        self.model.eval()
        x = eeg_noise.to(self.device)
        t_tensor = self._make_t_tensor(t, x.shape[0])
        return self.model(x, x, t_tensor)

    @torch.no_grad()
    def sample(self, x_init, t=None, batch_size=None):
        self.model.eval()
        x = x_init.to(self.device)
        x_T = x_init.to(self.device)

        if batch_size is None:
            batch_size = x.shape[0]

        T_cfg = int(self.config["T"])
        T = T_cfg if t is None else min(int(t), T_cfg)

        sampling_steps = int(self.config.get("sampling_steps", T))
        sampling_steps = max(1, min(sampling_steps, T))
        rho = float(self.config.get("sampling_rho", 1.0))

        schedule = torch.linspace(T, 0, sampling_steps + 1, device=self.device)
        schedule = torch.round(schedule).long()
        schedule = torch.unique_consecutive(schedule)
        if schedule[-1].item() != 0:
            schedule = torch.cat(
                [schedule, torch.zeros(1, dtype=torch.long, device=self.device)]
            )

        x0_hat = x
        for i in range(len(schedule) - 1):
            cur_t = int(schedule[i].item())
            prev_t = int(schedule[i + 1].item())

            if cur_t <= prev_t:
                continue

            step = torch.full(
                (batch_size,), cur_t, dtype=torch.long, device=self.device
            )
            step_prev = torch.full(
                (batch_size,), prev_t, dtype=torch.long, device=self.device
            )

            x0_hat = self.model(x, x, step)

            d_cur = self.forward_diffusion_sample(
                x_start=x0_hat,
                x_end=x_T,
                t=step,
            )

            if prev_t > 0:
                d_prev = self.forward_diffusion_sample(
                    x_start=x0_hat,
                    x_end=x_T,
                    t=step_prev,
                )
            else:
                d_prev = x0_hat

            x = x + rho * (d_prev - d_cur)

        return x0_hat, x


def preprocess(x: np.ndarray) -> np.ndarray:
    n = int(x.shape[1] * FS_MODEL / FS_IN)
    y = np.zeros((x.shape[0], n), dtype=np.float32)
    for c in range(x.shape[0]):
        y[c] = resample(x[c], n).astype(np.float32)

    b, a = butter(5, [0.5 / FS_MODEL * 2, 40.0 / FS_MODEL * 2], btype="bandpass")
    for c in range(y.shape[0]):
        y[c] = filtfilt(b, a, y[c]).astype(np.float32)
    return y


def make_windows(x: np.ndarray):
    starts = np.arange(0, x.shape[1] - SEQ_LEN + 1, STRIDE, dtype=np.int64)
    windows = np.stack([x[:, s:s + SEQ_LEN] for s in starts]).astype(np.float32)

    means = windows.mean(axis=(1, 2), keepdims=True).astype(np.float32)
    stds = windows.std(axis=(1, 2), keepdims=True).astype(np.float32)
    stds[~np.isfinite(stds) | (stds < EPS)] = 1.0
    normalized = ((windows - means) / stds).astype(np.float32)
    return starts, windows, normalized, means, stds


def overlap_add(windows: np.ndarray, starts: np.ndarray, total_len: int) -> np.ndarray:
    out = np.zeros((windows.shape[1], total_len), dtype=np.float64)
    count = np.zeros(total_len, dtype=np.float64)
    for w, s in zip(windows, starts):
        out[:, s:s + SEQ_LEN] += w
        count[s:s + SEQ_LEN] += 1.0
    valid = count > 0
    out[:, valid] /= count[valid]
    return out.astype(np.float32)


def run_batches(diffusion, windows, batch_size, mode):
    direct_out = []
    sample_out = []
    for start in range(0, len(windows), batch_size):
        xb = torch.from_numpy(windows[start:start + batch_size]).float().to(diffusion.device)
        if mode in {"direct", "both"}:
            direct_out.append(diffusion.direct_denoising(xb).detach().cpu().numpy())
        if mode in {"sample", "both"}:
            _, sampled = diffusion.sample(xb, batch_size=xb.shape[0])
            sample_out.append(sampled.detach().cpu().numpy())

    direct = np.concatenate(direct_out, axis=0).astype(np.float32) if direct_out else None
    sampled = np.concatenate(sample_out, axis=0).astype(np.float32) if sample_out else None
    return direct, sampled


def stats(name, x):
    if x is None:
        return None
    abs_x = np.abs(x)
    result = {
        "shape": list(x.shape),
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "abs_p99": float(np.percentile(abs_x, 99)),
        "abs_p999": float(np.percentile(abs_x, 99.9)),
        "max_abs": float(np.max(abs_x)),
        "nan": int(np.isnan(x).sum()),
        "inf": int(np.isinf(x).sum()),
    }
    print(f"{name}: {result}")
    return result


def main():
    exp = ROOT / "experiments" / "kaya2018_zero_shot"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default=str(ROOT / "output/universal_pretrain_v1/multi/epoch_80_T12_trial_number0_cosine_alpha_f10_UniversalMultiV1_.pt"),
    )
    parser.add_argument("--config", default=str(ROOT / "experiments/universal_pretrain_v1/universal_multi_v1.yaml"))
    parser.add_argument("--bdf", default=str(exp / "raw/sub-1_ses-0_task-imagery_run-0_eeg.bdf"))
    parser.add_argument("--start-sec", type=float, default=180.0)
    parser.add_argument("--end-sec", type=float, default=300.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--mode", choices=["direct", "sample", "both"], default="both")
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print("device     :", device)
    print("checkpoint :", args.checkpoint)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    tc = dict(cfg["training"])
    tc["device"] = device
    tc["s"] = float(tc.get("cosine_s", 0.008))

    raw = mne.io.read_raw_bdf(args.bdf, preload=False, verbose="ERROR")
    if raw.ch_names != CHANNELS:
        raise RuntimeError(f"Channel order mismatch:\nexpected={CHANNELS}\nactual={raw.ch_names}")
    if float(raw.info["sfreq"]) != FS_IN:
        raise RuntimeError(f"Expected {FS_IN} Hz, got {raw.info['sfreq']}")

    start_native = int(round(args.start_sec * FS_IN))
    stop_native = None if args.end_sec < 0 else int(round(args.end_sec * FS_IN))
    x = raw.get_data(start=start_native, stop=stop_native).astype(np.float32)
    print("raw slice  :", x.shape)

    x = preprocess(x)
    print("processed  :", x.shape)

    starts, physical_windows, input_norm, means, stds = make_windows(x)
    print("windows    :", input_norm.shape, "stride=", STRIDE)
    stats("input_norm", input_norm)

    model = DualBranchDenoisingModel(
        int(cfg["dataset"]["channels"]),
        int(cfg["model"].get("features", 64)),
    )
    diffusion = InferenceColdDiffusion(model, tc).to(device)

    state = torch.load(args.checkpoint, map_location=device)
    diffusion.load_state_dict(state, strict=True)
    diffusion.eval()
    print("checkpoint : strict load PASS")

    direct_norm, sample_norm = run_batches(diffusion, input_norm, args.batch_size, args.mode)
    summary = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_role": "provisional_epoch80_smoke_test",
        "start_sec": args.start_sec,
        "end_sec": args.end_sec,
        "fs_input": FS_IN,
        "fs_model": FS_MODEL,
        "seq_len": SEQ_LEN,
        "stride": STRIDE,
        "normalization": "whole-window noisy_std_centered over [19,512]",
        "reference": "unchanged from Kaya BDF",
        "input": stats("input_norm_final", input_norm),
        "direct": stats("direct_norm", direct_norm),
        "sample": stats("sample_norm", sample_norm),
    }

    arrays = {
        "starts": starts,
        "processed_input_v": x,
        "physical_windows_v": physical_windows,
        "input_norm": input_norm,
        "window_mean_v": means[:, 0, 0],
        "window_std_v": stds[:, 0, 0],
    }

    # Training targets are clean-centered and scaled by noisy std. Therefore the
    # physically scaled output below restores scale only; it does NOT invent a
    # clean DC/mean that is not identifiable from real noisy input.
    if direct_norm is not None:
        direct_centered_v = direct_norm * stds
        arrays["direct_norm"] = direct_norm
        arrays["direct_centered_v"] = direct_centered_v
        arrays["direct_ola_centered_v"] = overlap_add(direct_centered_v, starts, x.shape[1])
    if sample_norm is not None:
        sample_centered_v = sample_norm * stds
        arrays["sample_norm"] = sample_norm
        arrays["sample_centered_v"] = sample_centered_v
        arrays["sample_ola_centered_v"] = overlap_add(sample_centered_v, starts, x.shape[1])

    tag_end = "full" if args.end_sec < 0 else f"{int(args.end_sec)}"
    subject_match = re.search(r"sub-(\d+)", str(args.bdf))

    if subject_match:
        subject_id = subject_match.group(1)
    else:
        subject_id = "unknown"

    stem = f"sub{subject_id}_run0_epoch80_{int(args.start_sec)}_{tag_end}"
    out_dir = exp / "outputs" / "zero_shot_epoch80"
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{stem}.npz"
    json_path = out_dir / f"{stem}_summary.json"
    np.savez_compressed(npz_path, **arrays)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("saved npz  :", npz_path)
    print("saved json :", json_path)


if __name__ == "__main__":
    main()
