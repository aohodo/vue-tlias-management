import torch
import torch.nn as nn
import torch.nn.functional as F

"""
Cold Diffusion for EEG denoising.

This file follows the CDiffSD formulation:

    x_t = sqrt(alpha_t) * x_0 + sqrt(1 - alpha_t) * x_T

where:
    x_0: clean EEG
    x_T: contaminated EEG endpoint
    x_t: degraded intermediate signal

The reconstruction network R_theta receives (x_t, t) and predicts x_0.
The sampling step follows the equivalent cold diffusion update:

    x_{t-1} = x_t - D(xhat_0, t) + D(xhat_0, t-1)

which is equivalent to CDiffSD Eq.(3):

    x_{t-1} = sqrt(alpha_{t-1}) * xhat_0
              + sqrt(1-alpha_{t-1}) / sqrt(1-alpha_t)
                * (x_t - sqrt(alpha_t) * xhat_0)
"""


class ColdDiffusion(nn.Module):
    """
    Cold Diffusion module for EEG denoising.

    base_model interface is kept compatible with your current code:
        base_model(x_t, x_t, t) -> predicted clean EEG x_0

    The second input is intentionally passed as x_t again, matching your current
    model design where the first argument is not used by the backbone.
    """

    def __init__(self, base_model, config):
        super().__init__()
        self.config = config
        self.device = config["device"]
        self.model = base_model.to(self.device)

        # keep your existing debug behavior, but make it safe for models without params
        try:
            print(next(self.model.parameters()).device)
        except StopIteration:
            pass

        (
            self.sqrt_alphas_cumprod,
            self.sqrt_one_minus_alphas_cumprod,
        ) = self.compute_beta_schedule()

    # ---------------------------------------------------------------------
    # Schedule
    # ---------------------------------------------------------------------
    def compute_beta_schedule(self):
        """
        Compute sqrt(alpha_bar_t) and sqrt(1-alpha_bar_t).

        This keeps your original schedule style so existing configs remain
        compatible. The forward process still follows CDiffSD Eq.(2):
            x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1-alpha_bar_t) * x_T
        """

        def linear_beta_schedule(timesteps):
            scale = 1000 / timesteps
            beta_start = scale * 0.0001
            beta_end = scale * 0.02
            return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)

        def cosine_beta_schedule(timesteps, s):
            steps = torch.arange(timesteps, dtype=torch.float32)
            beta_t = torch.cos(((steps / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
            beta_start, beta_end = 0.0001, 0.02
            return beta_t * (beta_end - beta_start) + beta_start

        scheduler_type = self.config.get("scheduler_type", "linear")

        if scheduler_type == "linear":
            betas = linear_beta_schedule(self.config["T"])
        elif scheduler_type == "cosine":
            s = self.config.get("S", self.config.get("s", 0.008))
            betas = cosine_beta_schedule(self.config["T"], s)
        else:
            raise ValueError("Unsupported scheduler type. Choose 'linear' or 'cosine'.")

        # Avoid pathological beta values when T is small.
        betas = torch.clamp(betas, min=1e-8, max=0.999)

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0).to(self.device)

        sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

        return sqrt_alphas_cumprod.to(self.device), sqrt_one_minus_alphas_cumprod.to(self.device)

    def _clip_t(self, t):
        """
        Clip timestep tensor to valid 0-based range [0, T-1].
        Existing code sometimes passes t=config['T'] into sample(); this makes
        the class robust without forcing changes in trainner.py/test.py.
        """
        return torch.clamp(t, min=0, max=self.config["T"] - 1)

    def get_index_from_list(self, vals, t, x_shape):
        """
        Gather timestep coefficients and reshape for broadcasting.

        vals:    shape [T]
        t:       shape [B]
        x_shape: target tensor shape, usually [B, C, L]
        return:  shape [B, 1, 1]
        """
        t = self._clip_t(t.long()).to(self.device)
        batch_size = t.shape[0]
        out = vals.gather(-1, t).to(self.device)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

    # ---------------------------------------------------------------------
    # Forward degradation D(x0, t)
    # ---------------------------------------------------------------------
    def forward_diffusion_sample(
        self,
        x_start,
        x_end,
        t,
        sqrt_alphas_cumprod=None,
        sqrt_one_minus_alphas_cumprod=None,
    ):
        """
        CDiffSD forward degradation:

            x_t = sqrt(alpha_t) * x_start + sqrt(1 - alpha_t) * x_end

        x_start: clean EEG, x_0
        x_end:   contaminated EEG endpoint, x_T
        t:       timestep tensor [B]
        """
        if sqrt_alphas_cumprod is None:
            sqrt_alphas_cumprod = self.sqrt_alphas_cumprod
        if sqrt_one_minus_alphas_cumprod is None:
            sqrt_one_minus_alphas_cumprod = self.sqrt_one_minus_alphas_cumprod

        t = self._clip_t(t.long()).to(self.device)

        a_t = self.get_index_from_list(sqrt_alphas_cumprod, t, x_start.shape)
        b_t = self.get_index_from_list(sqrt_one_minus_alphas_cumprod, t, x_start.shape)

        return a_t * x_start + b_t * x_end

    # ---------------------------------------------------------------------
    # Inversion of x_T from x_t and predicted x_0
    # ---------------------------------------------------------------------
    def estimate_xT_from_xt(self, x0_hat, xt, t):
        """
        Estimate the contaminated endpoint x_T from current x_t and predicted x_0.

        From CDiffSD Eq.(2):
            x_t = sqrt(alpha_t) * x_0 + sqrt(1-alpha_t) * x_T

        Therefore:
            x_T_hat = (x_t - sqrt(alpha_t) * x0_hat) / sqrt(1-alpha_t)

        Important:
            This returns x_T_hat, not residual noise. Do NOT add x0_hat again.
        """
        t = self._clip_t(t.long()).to(self.device)

        a_t = self.get_index_from_list(self.sqrt_alphas_cumprod, t, x0_hat.shape)
        b_t = self.get_index_from_list(self.sqrt_one_minus_alphas_cumprod, t, x0_hat.shape)
        b_t = torch.clamp(b_t, min=1e-8)

        return (xt - a_t * x0_hat) / b_t

    def get_x2_bar_from_xt(self, x1_bar, xt, t):
        """
        Compatibility wrapper for the old name.

        In the CDiffSD notation, this should be x_T_hat, not residual noise.
        """
        return self.estimate_xT_from_xt(x1_bar, xt, t)

    # ---------------------------------------------------------------------
    # Training loss: Cold Diffusion enhanced training
    # ---------------------------------------------------------------------
    def _reconstruction_loss(self, pred, target):
        loss_type = self.config.get("loss_type", "l1")
        if loss_type == "l1":
            return F.l1_loss(pred, target)
        if loss_type == "l2":
            return F.mse_loss(pred, target)
        if loss_type == "huber":
            return F.smooth_l1_loss(pred, target)
        raise NotImplementedError(f"Unsupported loss type: {loss_type}")

    def _sample_t_prime_leq_t(self, t):
        """
        CDiffSD enhanced training uses:
            t' ~ Uniform({1, ..., t})

        t is per-sample. We clamp t >= 1 before calling this function.
        """
        t = torch.clamp(t.long(), min=1, max=self.config["T"] - 1)
        rand = torch.rand_like(t.float())
        t_prime = torch.floor(rand * t.float()).long() + 1
        return torch.clamp(t_prime, min=1, max=self.config["T"] - 1)

    def p_losses(self, eeg_clean, eeg_noise, t):
        """
        Cold Diffusion enhanced training.

        Algorithm:
            1) x_t = D(x_0, t)
            2) x0_hat = R_theta(x_t, t)
            3) estimate xT_hat from x_t and x0_hat
            4) sample t' <= t
            5) x_t'_hat = D(x0_hat, t') along the estimated same degradation path
            6) x0_hat_hat = R_theta(x_t'_hat, t')
            7) loss = L(x0_hat, x0) + penalization * L(x0_hat_hat, x0)
        """
        x_start = eeg_clean.to(self.device)  # clean EEG, x_0
        x_end = eeg_noise.to(self.device)    # contaminated EEG endpoint, x_T

        # t=0 produces nearly clean signal and makes x_T inversion unstable.
        # Existing trainner samples from [0, T), so handle it here safely.
        t = torch.clamp(t.long().to(self.device), min=1, max=self.config["T"] - 1)

        # x_t = D(x_0, t)
        x_t = self.forward_diffusion_sample(
            x_start=x_start,
            x_end=x_end,
            t=t,
            sqrt_alphas_cumprod=self.sqrt_alphas_cumprod,
            sqrt_one_minus_alphas_cumprod=self.sqrt_one_minus_alphas_cumprod,
        ).float()

        # R_theta(x_t, t) -> x0_hat
        x0_hat = self.model(x_t, x_t, t)

        # Estimate x_T_hat. This is endpoint contaminated signal, not residual noise.
        xT_hat = self.estimate_xT_from_xt(x0_hat, x_t, t)

        # t' ~ Uniform({1, ..., t})
        t_prime = self._sample_t_prime_leq_t(t)

        # Re-degradation: x_t'_hat = D(x0_hat, t')
        x_t_prime_hat = self.forward_diffusion_sample(
            x_start=x0_hat,
            x_end=xT_hat,
            t=t_prime,
            sqrt_alphas_cumprod=self.sqrt_alphas_cumprod,
            sqrt_one_minus_alphas_cumprod=self.sqrt_one_minus_alphas_cumprod,
        ).float()
        
                # Re-degradation: x_t'_hat = D(x0_hat, t')
        # x_t_prime_hat = self.forward_diffusion_sample(
        #     x_start=x0_hat,
        #     x_end=x_end,
        #     t=t_prime,
        #     sqrt_alphas_cumprod=self.sqrt_alphas_cumprod,
        #     sqrt_one_minus_alphas_cumprod=self.sqrt_one_minus_alphas_cumprod,
        # ).float()
        

        # Second reconstruction
        x0_hat_hat = self.model(x_t_prime_hat, x_t_prime_hat, t_prime)

        loss1 = self._reconstruction_loss(x0_hat, x_start)
        loss2 = self._reconstruction_loss(x0_hat_hat, x_start)

        penalization = self.config.get("penalization", 1.0)
        return loss1 + penalization * loss2

    def forward(self, eeg_clean, eeg_noise, t):
        return self.p_losses(eeg_clean, eeg_noise, t)

    # ---------------------------------------------------------------------
    # Inference
    # ---------------------------------------------------------------------
    @torch.no_grad()
    def direct_denoising(self, eeg_noise, t):
        """
        Direct reconstruction: R_theta(x_t, t) -> x_0.

        eeg_noise is usually the final contaminated EEG x_T, so if caller gives
        t=T or t=T-1, it is clipped to T-1.
        """
        self.model.eval()
        eeg_noise = eeg_noise.to(self.device)
        t = torch.full(
            (eeg_noise.shape[0],),
            t,
            dtype=torch.long,
            device=self.device
        )
        t = self._clip_t(t.to(self.device))
        return self.model(eeg_noise, eeg_noise, t)

    @torch.no_grad()
    def sample(self, x_init, t=None, batch_size=None):
        """
        CDiffSD sampling reconstruction.

        x_init:
            contaminated EEG endpoint, approximately x_T, shape [B, C, L]

        t:
            Existing code often passes config['T']; this method accepts that and
            internally starts from T-1 under 0-based indexing.

        Returns:
            x0_hat: latest model prediction of clean EEG
            x:      final sampling reconstruction
        """
        self.model.eval()

        x = x_init.to(self.device)

        if batch_size is None:
            batch_size = x.shape[0]

        if t is None:
            t = self.config["T"] - 1
        else:
            # If caller passes T, start from T-1. If caller passes T-1, keep it.
            t = min(int(t), self.config["T"] - 1)

        x0_hat = x

        while t > 0:
            step = torch.full((batch_size,), t, dtype=torch.long, device=self.device)

            # xhat_0 = R_theta(x_t, t)
            x0_hat = self.model(x, x, step)

            # xT_hat = (x_t - sqrt(alpha_t) * xhat_0) / sqrt(1-alpha_t)
            xT_hat = self.estimate_xT_from_xt(x0_hat, x, step)

            # D(xhat_0, t)
            xt_hat = self.forward_diffusion_sample(
                x_start=x0_hat,
                x_end=xT_hat,
                t=step,
                sqrt_alphas_cumprod=self.sqrt_alphas_cumprod,
                sqrt_one_minus_alphas_cumprod=self.sqrt_one_minus_alphas_cumprod,
            )

            # D(xhat_0, t-1)
            step_prev = torch.full((batch_size,), t - 1, dtype=torch.long, device=self.device)

            if t - 1 > 0:
                xt_prev_hat = self.forward_diffusion_sample(
                    x_start=x0_hat,
                    x_end=xT_hat,
                    t=step_prev,
                    sqrt_alphas_cumprod=self.sqrt_alphas_cumprod,
                    sqrt_one_minus_alphas_cumprod=self.sqrt_one_minus_alphas_cumprod,
                )
            else:
                # At step 0, reconstruction should reduce to clean prediction.
                xt_prev_hat = x0_hat

            # Improved cold diffusion sampling:
            # x_{t-1} = x_t - D(xhat_0, t) + D(xhat_0, t-1)
            x = x - xt_hat + xt_prev_hat
            t -= 1

        return x0_hat, x

    @torch.no_grad()
    def sample_eq3(self, x_init, t=None, batch_size=None):
        """
        Equivalent sampling implementation written directly as CDiffSD Eq.(3).
        Useful for debugging. It should be numerically close to sample().
        """
        self.model.eval()

        x = x_init.to(self.device)

        if batch_size is None:
            batch_size = x.shape[0]

        if t is None:
            t = self.config["T"] - 1
        else:
            t = min(int(t), self.config["T"] - 1)

        x0_hat = x

        while t > 0:
            step = torch.full((batch_size,), t, dtype=torch.long, device=self.device)

            x0_hat = self.model(x, x, step)

            sqrt_alpha_t = self.get_index_from_list(self.sqrt_alphas_cumprod, step, x.shape)
            sqrt_one_minus_alpha_t = self.get_index_from_list(
                self.sqrt_one_minus_alphas_cumprod, step, x.shape
            )
            sqrt_one_minus_alpha_t = torch.clamp(sqrt_one_minus_alpha_t, min=1e-8)

            step_prev = torch.full((batch_size,), t - 1, dtype=torch.long, device=self.device)

            if t - 1 > 0:
                sqrt_alpha_prev = self.get_index_from_list(
                    self.sqrt_alphas_cumprod, step_prev, x.shape
                )
                sqrt_one_minus_alpha_prev = self.get_index_from_list(
                    self.sqrt_one_minus_alphas_cumprod, step_prev, x.shape
                )

                x = (
                    sqrt_alpha_prev * x0_hat
                    + (sqrt_one_minus_alpha_prev / sqrt_one_minus_alpha_t)
                    * (x - sqrt_alpha_t * x0_hat)
                )
            else:
                x = x0_hat

            t -= 1

        return x0_hat, x
