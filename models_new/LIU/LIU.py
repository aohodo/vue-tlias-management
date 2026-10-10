import torch
import torch.nn as nn
from mamba_ssm import Mamba


class Conv1d(nn.Conv1d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_normal_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


class ConvSSDLiteLIU(nn.Module):
    """
    ConvSSD-lite reconstruction head.

    主路径保持原来的线性 LIU；
    ConvSSD 分支只作为残差细节补偿：
        local conv branch 负责局部波形细节；
        Mamba/SSD branch 负责全局时间上下文；
        gate 做局部-全局融合；
        最后一层零初始化，初始时不破坏原模型。
    """
    def __init__(self, feats=64, out_channels=19):
        super().__init__()

        # 原始 LIU 主路径，保持稳定
        self.base = nn.Sequential(
            Conv1d(feats, feats, kernel_size=3, padding=1),
            Conv1d(feats, out_channels, kernel_size=3, padding=1),
        )

        # 局部卷积分支：借鉴 ConvSSD 的 local branch
        self.local_branch = nn.Sequential(
            nn.Conv1d(
                feats,
                feats,
                kernel_size=5,
                padding=2,
                groups=feats,
                bias=False,
            ),
            nn.Conv1d(feats, feats, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(
                feats,
                feats,
                kernel_size=3,
                padding=1,
                groups=feats,
                bias=False,
            ),
            nn.Conv1d(feats, feats, kernel_size=1),
        )

        # 全局状态空间分支：借鉴 ConvSSD 的 global / SSD branch
        self.ssm_branch = Mamba(
            d_model=feats,
            d_state=16,
            d_conv=4,
        )
        self.ssm_norm = nn.LayerNorm(feats)

        # 局部-全局融合门
        self.fuse_gate = nn.Sequential(
            nn.Conv1d(feats * 2, feats, kernel_size=1),
            nn.Sigmoid(),
        )

        # 残差补偿输出
        self.refine = nn.Sequential(
            nn.Conv1d(feats, feats, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(feats, out_channels, kernel_size=3, padding=1),
        )

        # 关键：零初始化，保证初始等价于原始 LIU
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

        # 通道级补偿强度
        self.refine_scale = nn.Parameter(torch.ones(1, out_channels, 1) * 0.1)

    def forward(self, x):
        # x: [B, C, T]
        base_out = self.base(x)

        local_feat = self.local_branch(x)

        ssm_feat = self.ssm_branch(x.permute(0, 2, 1))   # [B, T, C]
        ssm_feat = self.ssm_norm(ssm_feat)
        ssm_feat = ssm_feat.permute(0, 2, 1)             # [B, C, T]

        gate = self.fuse_gate(torch.cat([local_feat, ssm_feat], dim=1))
        feat = gate * local_feat + (1.0 - gate) * ssm_feat

        delta = self.refine(feat)

        return base_out + self.refine_scale * delta