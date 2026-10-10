from collections import namedtuple
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from .func import beta_setting, default, extract

ModelPrediction = namedtuple('ModelPrediction', ['pred_noise', 'pred_x_start'])


def identity(t):
    return t


class GaussianDiffusionE2ELoss(nn.Module):
    """Dynamic-length version of Essentia's GaussianDiffusion_E2ELoss."""

    def __init__(
        self,
        model: nn.Module,
        *,
        signal_length: int = 512,
        timesteps: int = 1000,
        sampling_timesteps: int = 10,
        loss_type: str = 'l2',
        objective: str = 'pred_noise',
        beta_schedule: str = 'linear',
        ddim_sampling_eta: float = 0.5,
        auto_normalize: bool = False,
    ):
        super().__init__()
        if objective != 'pred_noise':
            raise ValueError('This adaptation implements pred_noise only, matching the released training script.')
        self.model = model
        self.signal_length = int(signal_length)
        self.channels = int(getattr(model, 'out_dim', 1))
        self.self_condition = False
        self.objective = objective
        self.loss_type = loss_type
        self.num_timesteps = int(timesteps)
        self.sampling_timesteps = int(sampling_timesteps)
        self.is_ddim_sampling = self.sampling_timesteps < self.num_timesteps
        self.ddim_sampling_eta = float(ddim_sampling_eta)

        beta_schedule_fn = beta_setting(beta_schedule)
        betas = beta_schedule_fn(self.num_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register_buffer('betas', betas.float())
        self.register_buffer('alphas_cumprod', alphas_cumprod.float())
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev.float())
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod).float())
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - alphas_cumprod).float())
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1.0 / alphas_cumprod).float())
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1.0 / alphas_cumprod - 1).float())

    def predict_start_from_noise(self, x_t, t, noise):
        return extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - \
            extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise

    def model_predictions(self, x, t, guided=None, semantic=None, x_self_cond=None, clip_x_start=True):
        model_output = self.model(x, t, guided=guided, semantic=semantic, x_self_cond=x_self_cond)
        pred_noise = model_output
        x_start = self.predict_start_from_noise(x, t, pred_noise)
        maybe_clip = partial(torch.clamp, min=-1.0, max=1.0) if clip_x_start else identity
        x_start = maybe_clip(x_start)
        return ModelPrediction(pred_noise, x_start)

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        return extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start + \
            extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise

    def forward(self, eeg_noise, eeg_pure, *args, **kwargs):
        b, device = eeg_pure.shape[0], eeg_pure.device
        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()
        noise = torch.randn_like(eeg_pure)
        noise_eeg = self.q_sample(x_start=eeg_pure, t=t, noise=noise)
        pre_noise = self.model(noise_eeg, time=t, guided=eeg_noise, x_self_cond=None)
        pre_x0 = self.predict_start_from_noise(x_t=noise_eeg, t=t, noise=pre_noise)
        pre_x0 = torch.clamp(pre_x0, min=-1.0, max=1.0)
        return noise, pre_noise, pre_x0

    def contrastive_forward(self, eeg_noise, eeg_pure, contrastive, *args, **kwargs):
        b, device = eeg_pure.shape[0], eeg_pure.device
        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()
        noise = torch.randn_like(eeg_pure)
        noise_eeg = self.q_sample(x_start=eeg_pure, t=t, noise=noise)
        pre_noise = self.model(noise_eeg, time=t, guided=eeg_noise, semantic=contrastive, x_self_cond=None)
        return noise, pre_noise

    def contrastive_forward_pn(self, eeg_noise, eeg_pure, contrastive, *args, **kwargs):
        b, device = eeg_pure.shape[0], eeg_pure.device
        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()
        noise = torch.randn_like(eeg_pure)
        noise_eeg = self.q_sample(x_start=eeg_pure, t=t, noise=noise)
        pre_noise = self.model(noise_eeg, time=t, guided=eeg_noise, semantic=contrastive, x_self_cond=None)
        pre_x0 = self.predict_start_from_noise(x_t=noise_eeg, t=t, noise=pre_noise)
        pre_x0 = torch.clamp(pre_x0, min=-1.0, max=1.0)
        return noise, pre_noise, pre_x0

    @torch.no_grad()
    def contrastive_sample(self, raw_eeg, semantic, return_all_timesteps=False, show_progress=False):
        if self.is_ddim_sampling:
            return self.contrastive_ddim_sample(raw_eeg=raw_eeg, semantic=semantic, return_all_timesteps=return_all_timesteps, show_progress=show_progress)
        return self.p_sample_loop(raw_eeg=raw_eeg, semantic=semantic, return_all_timesteps=return_all_timesteps, show_progress=show_progress)

    @torch.no_grad()
    def contrastive_ddim_sample(self, raw_eeg, semantic, return_all_timesteps=False, show_progress=False):
        batch, device = raw_eeg.shape[0], raw_eeg.device
        total_timesteps, sampling_timesteps, eta = self.num_timesteps, self.sampling_timesteps, self.ddim_sampling_eta
        times = torch.linspace(-1, total_timesteps - 1, steps=sampling_timesteps + 1, device=device)
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))

        eeg = torch.randn_like(raw_eeg)
        denoise_way = [eeg]
        x_start = None
        iterator = tqdm(time_pairs, leave=False) if show_progress else time_pairs
        for time, time_next in iterator:
            time_cond = torch.full((batch,), time, device=device, dtype=torch.long)
            pred_noise, x_start = self.model_predictions(x=eeg, t=time_cond, guided=raw_eeg, semantic=semantic, clip_x_start=True)
            if time_next < 0:
                eeg = x_start
                denoise_way.append(eeg)
                continue
            alpha = self.alphas_cumprod[time]
            alpha_next = self.alphas_cumprod[time_next]
            sigma = eta * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt()
            c = (1 - alpha_next - sigma ** 2).sqrt()
            noise = 0
            eeg = x_start * alpha_next.sqrt() + c * pred_noise + sigma * noise
            denoise_way.append(eeg)
        return eeg if not return_all_timesteps else torch.stack(denoise_way, dim=1)

    @torch.no_grad()
    def p_sample_loop(self, raw_eeg, semantic, return_all_timesteps=False, show_progress=False):
        # Fallback to DDIM-style sampler for practicality.
        return self.contrastive_ddim_sample(raw_eeg, semantic, return_all_timesteps, show_progress)
