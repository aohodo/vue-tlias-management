import torch
import torch.nn as nn
import torch.nn.functional as F
'''
    结合Cold Diffusion的EEG的降噪生成任务
'''


class ColdDiffusion(nn.Module):
    """
    Cold Diffusion Module for EEG denoising.

    核心思想：通过时间步 t 逐步将干净信号 x_start 演化为噪声信号 x_end，
    并学习模型反推 t->0 的路径，还原干净信号。
    """
    def __init__(self, base_model, config):
        """
        初始化 Cold Diffusion 模块
        Args:
            device: 运行设备（cpu 或 cuda）
            base_model: 评分网络，用于拟合 x_start
            config: 字典格式配置项，包含 T、调度器类型、loss_type 等
        """
        super().__init__()
        self.config = config
        self.device = config['device']
        self.model = base_model.to(self.device)
        print(next(self.model.parameters()).device) 
        self.sqrt_alphas_cumprod, self.sqrt_one_minus_alphas_cumprod = self.compute_beta_schedule()

    def compute_beta_schedule(self):
        """
        计算 beta 调度（线性或余弦），并生成 sqrt(ᾱ_t) 与 sqrt(1 - ᾱ_t)
        Returns:
            sqrt_alphas_cumprod: shape [T]
            sqrt_one_minus_alphas_cumprod: shape [T]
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

        if self.config['scheduler_type'] == 'linear':
            betas = linear_beta_schedule(self.config['T'])
        elif self.config['scheduler_type'] == 'cosine':
            betas = cosine_beta_schedule(self.config['T'], self.config['S'])
        else:
            raise ValueError("Unsupported scheduler type. Choose 'linear' or 'cosine'.")

        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0).to(self.device)
        sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - alphas_cumprod)
        return sqrt_alphas_cumprod.to(self.device), sqrt_one_minus_alphas_cumprod.to(self.device)

    def get_index_from_list(self, vals, t, x_shape):
        """
        从向量列表中获取第 t 步的值，并 reshape 成输入维度。
        Args:
            vals: shape [T]
            t: shape [B], 时间步索引
            x_shape: 目标输出形状
        Returns:
            shape [B, 1, ..., 1] 用于广播
        """
        batch_size = t.shape[0]
        out = vals.gather(-1, t).to(self.device)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

    def forward_diffusion_sample(self, x_start, x_end, t, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod):
        """
        模拟 t 步时的中间状态 xt = ᾱ_t x_start + (1 - ᾱ_t) x_end
        Args:
            x_start: 干净 EEG
            x_end: 噪声 EEG
            t: 当前时间步 [B]
        Returns:
            xt: 当前插值结果
        """
        return (
            self.get_index_from_list(sqrt_alphas_cumprod, t, x_start.shape) * x_start +
            self.get_index_from_list(sqrt_one_minus_alphas_cumprod, t, x_start.shape) * x_end
        )

    def p_losses(self, eeg_clean, eeg_noise, t):
        """
        主训练损失函数，支持两阶段 sample（再预测一次）+ 权重惩罚。
        Args:
            eeg_clean: 干净 EEG 信号
            eeg_noise: 带噪 EEG 信号
            t: 时间步张量
        Returns:
            final_loss: 加权后的损失
        """
        
        x_start = eeg_clean.to(self.device) #x_0
        x_end = eeg_noise.to(self.device) #x_T
        # 第一次插值生成 xt（forward sample）
        x_noisy = self.forward_diffusion_sample(
            x_start, x_end, t, self.sqrt_alphas_cumprod, self.sqrt_one_minus_alphas_cumprod
        ).float()  #x_t
    
        predicted_eeg = self.model(x_noisy,x_noisy,t) #hat{x_0}
        # predicted_eeg = self.model(x_noisy,x_end,t)

        # 从预测结果反推出 x2_bar 轨迹后再采样一遍（cold mechanism）
        x = x_noisy #x_t
        new_x_start = predicted_eeg #hat{x_0}
        predicted_noise = (
            (x - self.get_index_from_list(self.sqrt_alphas_cumprod, t, x.shape) * predicted_eeg)
            / self.get_index_from_list(self.sqrt_one_minus_alphas_cumprod, t, x.shape)
        )
        new_x_end = predicted_noise + predicted_eeg

        new_t = torch.randint(0, self.config['T'], (x.shape[0],), device=self.device).long()
        new_x_noisy = self.forward_diffusion_sample(
            new_x_start, new_x_end, new_t,
            self.sqrt_alphas_cumprod, self.sqrt_one_minus_alphas_cumprod
        )
        new_predicted_eeg = self.model(new_x_noisy,new_x_noisy,new_t)
        # new_predicted_eeg = self.model(new_x_noisy,new_x_end,new_t) #修改之后
  

        # 根据 config 选择损失函数
        if self.config['loss_type'] == 'l1':
            loss = F.l1_loss(x_start, predicted_eeg)
            loss2 = F.l1_loss(x_start, new_predicted_eeg)
        elif self.config['loss_type'] == 'l2':
            loss = F.mse_loss(x_start, predicted_eeg)
            loss2 = F.mse_loss(x_start, new_predicted_eeg)
        elif self.config['loss_type'] == 'huber':
            loss = F.smooth_l1_loss(x_start, predicted_eeg)
            loss2 = F.smooth_l1_loss(x_start, new_predicted_eeg)
        else:
            raise NotImplementedError("Unsupported loss type")

        final_loss = loss + self.config['penalization'] * loss2
        return final_loss

    def forward(self, eeg_clean, eeg_noise, t):
        """
        模型正向调用入口，等价于 self.p_losses
        """
        return self.p_losses(eeg_clean, eeg_noise, t)

    def get_x2_bar_from_xt(self, x1_bar, xt, t):
        """
        根据 xt 与 x1_bar（预测）推测 x2_bar，
        用于 cold diffusion 推进逻辑。
        """
        return (
            (xt - self.get_index_from_list(self.sqrt_alphas_cumprod, t, x1_bar.shape) * x1_bar
             - self.get_index_from_list(self.sqrt_one_minus_alphas_cumprod, t, x1_bar.shape) * x1_bar)
            / self.get_index_from_list(self.sqrt_one_minus_alphas_cumprod, t, x1_bar.shape)
        )

    @torch.no_grad()
    def direct_denoising(self, eeg_noise, t):
        """
        推理时直接降噪接口，适用于一次性预测。
        Args:
            eeg_noise: 输入噪声信号 xt
            t: 当前时间步
        Returns:
            预测的 x0（干净 EEG）
        """
        self.model.eval()
        eeg_noise = eeg_noise.to(self.device)
        t = t.to(self.device)
        return self.model(eeg_noise, eeg_noise,t)
    
    @torch.no_grad()
    def sample(self, x_init, t, batch_size):
        """
        使用 Cold Diffusion 推理采样还原信号（多步重构）。
        Args:
            x_init (Tensor): 初始噪声输入 xt（建议为 EEG 含噪信号）
            t (int): 扩散终点时间步（默认取 config['T'] - 1）
            batch_size (int): 批大小（可自动从输入张量推测）
        Returns:
            xt_bar: 最后一步的模型预测（中间态）
            x_final: 采样后的最终输出（近似干净 EEG）
        """
        self.model.eval()
        x = x_init.to(self.device)
        # x_end = x.clone().detach().to(self.device)
        if batch_size is None:
            batch_size = x.shape[0]
        if t is None:
            t = self.config['T'] - 1

        while t > 0:
            step = torch.full((batch_size,), t - 1, dtype=torch.long, device=self.device)
            # 当前时间步的预测 x0
            x1_bar = self.model(x,x,step) #这改了 原来 x x step
            # 从 x1_bar + xt 推出 x2_bar（cold diffusion路径反推）
            x2_bar = self.get_x2_bar_from_xt(x1_bar, x, step)
            # 插值得到 xt_bar
            xt_bar = self.forward_diffusion_sample(
                x_start=x1_bar, x_end=x2_bar, t=step,
                sqrt_alphas_cumprod=self.sqrt_alphas_cumprod,
                sqrt_one_minus_alphas_cumprod=self.sqrt_one_minus_alphas_cumprod
            )
            # 再往前一帧，用于残差反馈
            if t - 1 != 0:
                step2 = torch.full((batch_size,), t - 2, dtype=torch.long, device=self.device)
                xt_sub1_bar = self.forward_diffusion_sample(
                    x_start=x1_bar, x_end=x2_bar, t=step2,
                    sqrt_alphas_cumprod=self.sqrt_alphas_cumprod,
                    sqrt_one_minus_alphas_cumprod=self.sqrt_one_minus_alphas_cumprod
                )
            else:
                xt_sub1_bar = x1_bar

            # Cold Diffusion 更新：残差反馈机制
            x = x - xt_bar + xt_sub1_bar
            t -= 1
        return xt_bar, x
