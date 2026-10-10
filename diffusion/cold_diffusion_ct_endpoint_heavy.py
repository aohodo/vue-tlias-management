import torch
import torch.nn as nn
import torch.nn.functional as F

"""
Endpoint-preserving / mean-preserving Cold Diffusion for EEG denoising.

This implementation is designed for paired EEG artifact removal:
    x_0: clean EEG
    x_T: contaminated EEG endpoint

It uses a MarCoDiff/CoreDiff-style deterministic degradation:
    x_t = alpha_t * x_0 + (1 - alpha_t) * x_T

where alpha_t is a cosine schedule satisfying:
    alpha_0 = 1, alpha_T = 0

Compared with the speech CD formulation using
    x_t = sqrt(alpha_t) x_0 + sqrt(1-alpha_t) x_T
this version avoids endpoint inversion and avoids division by small
sqrt(1-alpha_t). It is more stable for amplitude/frequency-sensitive
EEG denoising and supports direct reconstruction or short-step sampling.

The class keeps the original project API:
    ColdDiffusion(base_model, config)
    forward(eeg_clean, eeg_noise, t) -> loss
    sample(x_init, t=None, batch_size=None) -> (x0_hat, x_sample)
    direct_denoising(eeg_noise, t) -> x0_hat

Expected model interface:
    base_model(x_t, x_t, t) -> predicted clean EEG x_0
"""


class ColdDiffusion(nn.Module):
    def __init__(self, base_model, config):
        super().__init__()
        self.config = config
        self.device = config["device"]
        self.model = base_model.to(self.device)

        try:
            print(next(self.model.parameters()).device)
        except StopIteration:
            pass

        # alpha schedule length is T+1, indexed by 0, ..., T.
        self.alphas, self.one_minus_alphas = self.compute_alpha_schedule()

        # Compatibility aliases for old code names.
        # In this endpoint-preserving version these are NOT sqrt(alpha_bar)
        # and sqrt(1-alpha_bar). They are alpha_t and 1-alpha_t.
        self.sqrt_alphas_cumprod = self.alphas
        self.sqrt_one_minus_alphas_cumprod = self.one_minus_alphas

    # ------------------------------------------------------------------
    # Schedule: cosine alpha, alpha_0=1, alpha_T=0
    # ------------------------------------------------------------------
    def compute_alpha_schedule(self):
        """
        Cosine alpha schedule used directly as degradation weight:
            alpha_t = f(t) / f(0)
            f(t) = cos(((t/T + s) / (1+s)) * pi/2)^2
            s = 0.008

        Returns:
            alpha_t and 1-alpha_t, both with shape [T+1].
        """
        T = int(self.config["T"])
        s = float(self.config.get("s", 0.008))

        steps = torch.arange(0, T + 1, dtype=torch.float32, device=self.device)
        f_t = torch.cos(((steps / T + s) / (1.0 + s)) * torch.pi * 0.5) ** 2
        f_0 = torch.cos(torch.tensor((s / (1.0 + s)) * torch.pi * 0.5,
                                     dtype=torch.float32,
                                     device=self.device)) ** 2

        alpha_t = f_t / f_0
        alpha_t = torch.clamp(alpha_t, min=0.0, max=1.0)

        # Force exact boundary values for numerical stability.
        alpha_t[0] = 1.0
        alpha_t[-1] = 0.0

        return alpha_t.to(self.device), (1.0 - alpha_t).to(self.device)

    # Kept for compatibility with old calls.
    def compute_beta_schedule(self):
        return self.compute_alpha_schedule()

    def _clip_t(self, t):
        """Valid timestep range is [0, T]."""
        return torch.clamp(t.long().to(self.device), min=0, max=int(self.config["T"]))

    def get_index_from_list(self, vals, t, x_shape):
        """
        Gather timestep coefficients and reshape for broadcasting.

        vals: shape [T+1]
        t:    shape [B]
        x:    target shape [B, C, L]
        """
        t = self._clip_t(t)
        batch_size = t.shape[0]
        out = vals.gather(-1, t).to(self.device)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

    # ------------------------------------------------------------------
    # Degradation operator D(x0, xT, t)
    # ------------------------------------------------------------------
    def forward_diffusion_sample(
        self,
        x_start,
        x_end,
        t,
        sqrt_alphas_cumprod=None,
        sqrt_one_minus_alphas_cumprod=None,
    ):
        """
        Endpoint-preserving degradation:
            x_t = alpha_t * x_start + (1 - alpha_t) * x_end

        Args:
            x_start: clean EEG x_0
            x_end: contaminated EEG endpoint x_T
            t: timestep tensor [B]

        The sqrt_* arguments are accepted only for compatibility.
        """
        # If external callers pass old schedule arrays, interpret them as
        # alpha and 1-alpha in this new version.
        alpha_vals = self.alphas if sqrt_alphas_cumprod is None else sqrt_alphas_cumprod
        one_minus_vals = self.one_minus_alphas if sqrt_one_minus_alphas_cumprod is None else sqrt_one_minus_alphas_cumprod

        t = self._clip_t(t)
        alpha_t = self.get_index_from_list(alpha_vals, t, x_start.shape)
        one_minus_alpha_t = self.get_index_from_list(one_minus_vals, t, x_start.shape)

        return alpha_t * x_start + one_minus_alpha_t * x_end

    # ------------------------------------------------------------------
    # Losses and training
    # ------------------------------------------------------------------
    def _reconstruction_loss(self, pred, target):
        loss_type = self.config.get("loss_type", "l1")
        if loss_type == "l1":
            return F.l1_loss(pred, target)
        if loss_type == "l2":
            return F.mse_loss(pred, target)
        if loss_type == "huber":
            return F.smooth_l1_loss(pred, target)
        raise NotImplementedError(f"Unsupported loss type: {loss_type}")

    def _sample_train_t(self, batch_size):
        """Sample t ~ Uniform({1, ..., T})."""
        T = int(self.config["T"])
        if self.config.get("high_t_sampling", True):
            low = max(1, int(0.50 * T))
            return torch.randint(low, T + 1, (batch_size,), device=self.device).long()
        return torch.randint(1, T + 1, (batch_size,), device=self.device).long()

    def _prepare_train_t(self, t, batch_size):
        """
        By default, resample t inside the diffusion object so training exactly
        follows t ~ Uniform({1, ..., T}), even if the old trainer samples [0,T).

        Set config['resample_t_in_loss']=False to use externally supplied t.
        """
        if self.config.get("resample_t_in_loss", True):
            return self._sample_train_t(batch_size)
        return torch.clamp(t.long().to(self.device), min=1, max=int(self.config["T"]))

    def _sample_t_prime_leq_t(self, t):
        """Sample t' ~ Uniform({1, ..., t}) per sample."""
        t = torch.clamp(t.long().to(self.device), min=1, max=int(self.config["T"]))
        rand = torch.rand_like(t.float())
        t_prime = torch.floor(rand * t.float()).long() + 1
        return torch.clamp(t_prime, min=1, max=int(self.config["T"]))

    def p_losses(self, eeg_clean, eeg_noise, t):
        """
        Two-stage unfolded endpoint-preserving cold diffusion training.

        Stage 1:
            x_t = D(x_0, x_T, t)
            x0_hat_1 = R_theta(x_t, t)

        Stage 2:
            t' <= t
            x_t_prime = D(x0_hat_1, x_T, t')
            x0_hat_2 = R_theta(x_t_prime, t')

        Loss:
            lambda1 * L(x0_hat_1, x0) + lambda2 * L(x0_hat_2, x0)

        Recommended defaults from MarCoDiff-style two-stage supervision:
            lambda1 = 0.4, lambda2 = 0.6
        """
        x_start = eeg_clean.to(self.device)  # x_0
        x_end = eeg_noise.to(self.device)    # x_T, contaminated EEG
        batch_size = x_start.shape[0]

        t = self._prepare_train_t(t, batch_size)

        x_t = self.forward_diffusion_sample(x_start=x_start, x_end=x_end, t=t).float()
        x0_hat_1 = self.model(x_t, x_t, t)

        t_prime = self._sample_t_prime_leq_t(t)
        # Detach stage-1 prediction by default to avoid unstable off-manifold
        # gradients in single-channel EMG denoising.
        x0_for_stage2 = x0_hat_1.detach() if self.config.get("detach_stage2_x0", True) else x0_hat_1

        x_t_prime = self.forward_diffusion_sample(
            x_start=x0_for_stage2,
            x_end=x_end,
            t=t_prime,
        ).float()
        x0_hat_2 = self.model(x_t_prime, x_t_prime, t_prime)

        loss1 = self._reconstruction_loss(x0_hat_1, x_start)
        loss2 = self._reconstruction_loss(x0_hat_2, x_start)

        lambda1 = float(self.config.get("loss_stage1_weight", 0.15))
        lambda2 = float(self.config.get("loss_stage2_weight", 0.15))
        lambdaE = float(self.config.get("loss_endpoint_weight", 0.70))

        loss = lambda1 * loss1 + lambda2 * loss2

        # endpoint direct supervision: R_theta(x_T, T) -> x_0
        if lambdaE > 0:
            t_end = torch.full(
                (batch_size,),
                int(self.config["T"]),
                dtype=torch.long,
                device=self.device
            )
            x0_hat_end = self.model(x_end, x_end, t_end)
            loss_endpoint = self._reconstruction_loss(x0_hat_end, x_start)
            loss = loss + lambdaE * loss_endpoint

        return loss
    
    def forward(self, eeg_clean, eeg_noise, t):
        return self.p_losses(eeg_clean, eeg_noise, t)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def _make_t_tensor(self, t, batch_size):
        if t is None:
            t = int(self.config["T"])
        if isinstance(t, torch.Tensor):
            if t.ndim == 0:
                t = t.repeat(batch_size)
            return self._clip_t(t)
        return self._clip_t(torch.full((batch_size,), int(t), dtype=torch.long, device=self.device))

    @torch.no_grad()
    def direct_denoising(self, eeg_noise, t=None):
        """
        Direct reconstruction:
            R_theta(x_T, T) -> x_0
        """
        self.model.eval()
        x = eeg_noise.to(self.device)
        t_tensor = self._make_t_tensor(t, x.shape[0])
        return self.model(x, x, t_tensor)

    @torch.no_grad()
    def sample(self, x_init, t=None, batch_size=None):
        """
        Fixed-endpoint endpoint-preserving cold sampling.

        x_init is the contaminated EEG endpoint x_T. During sampling, x_T is
        fixed, avoiding dynamic endpoint inversion and reducing error
        accumulation.

        Update:
            x_{s'} = x_s - D(x0_hat, x_T, s) + D(x0_hat, x_T, s')

        where s' is the previous timestep in the chosen schedule. If damping
        rho < 1, use:
            x <- x + rho * (D_prev - D_cur)

        Config:
            sampling_steps: default T. Use 5 or 10 for short-step refinement.
            sampling_rho:   default 1.0. Try 0.3/0.5/0.7 if sampling drifts.
        """
        self.model.eval()
        x = x_init.to(self.device)
        x_T = x_init.to(self.device)

        if batch_size is None:
            batch_size = x.shape[0]

        T = int(self.config["T"] if t is None else min(int(t), int(self.config["T"])))
        sampling_steps = int(self.config.get("sampling_steps", T))
        sampling_steps = max(1, min(sampling_steps, T))
        rho = float(self.config.get("sampling_rho", 1.0))

        # Create decreasing integer schedule from T to 0.
        # unique_consecutive avoids duplicate steps when sampling_steps < T.
        schedule = torch.linspace(T, 0, sampling_steps + 1, device=self.device)
        schedule = torch.round(schedule).long()
        schedule = torch.unique_consecutive(schedule)
        if schedule[-1].item() != 0:
            schedule = torch.cat([schedule, torch.zeros(1, dtype=torch.long, device=self.device)])

        x0_hat = x
        for i in range(len(schedule) - 1):
            cur_t = int(schedule[i].item())
            prev_t = int(schedule[i + 1].item())
            if cur_t <= prev_t:
                continue

            step = torch.full((batch_size,), cur_t, dtype=torch.long, device=self.device)
            step_prev = torch.full((batch_size,), prev_t, dtype=torch.long, device=self.device)

            x0_hat = self.model(x, x, step)

            D_cur = self.forward_diffusion_sample(x_start=x0_hat, x_end=x_T, t=step)
            if prev_t > 0:
                D_prev = self.forward_diffusion_sample(x_start=x0_hat, x_end=x_T, t=step_prev)
            else:
                D_prev = x0_hat

            x = x + rho * (D_prev - D_cur)

        return x0_hat, x

    @torch.no_grad()
    def sample_direct(self, x_init, t=None, batch_size=None):
        """
        Compatibility helper: returns the same tuple format as sample(), but
        uses direct reconstruction as the final output.
        """
        x0_hat = self.direct_denoising(x_init, t=t)
        return x0_hat, x0_hat

    @torch.no_grad()
    def debug_alpha_schedule(self):
        """Return alpha schedule for printing/plotting."""
        return self.alphas.detach().cpu(), self.one_minus_alphas.detach().cpu()
