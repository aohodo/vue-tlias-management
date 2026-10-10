import numpy as np
import torch
import torch.nn as nn
from math import log as ln
from mamba_ssm import Mamba
from einops.layers.torch import Rearrange
import torch.nn.functional as F 
from .condition_y import AdaptiveFrequencyAdjustmentModule

d_model = 512  # Embedding Size
d_ff = 512  # FeedForward dimension
d_k = d_v = 64  # dimension of K(=Q), V
n_heads = 1  # number of heads in Multi-Head Attention


class Conv1d(nn.Conv1d):
    def __init__(self, *args, **kwargs):
        
        super().__init__(*args, **kwargs)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_normal_(self.weight)
        nn.init.zeros_(self.bias)


class PositionalEncoding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, noise_level):
        noise_level = noise_level.view(-1)
        count = self.dim // 2
        step = torch.arange(count, dtype=noise_level.dtype,
                            device=noise_level.device) / count
        encoding = noise_level.unsqueeze(
            1) * torch.exp(-ln(1e4) * step.unsqueeze(0))
        encoding = torch.cat(
            [torch.sin(encoding), torch.cos(encoding)], dim=-1)
        return encoding.unsqueeze(-1)






class PoswiseFeedForwardNet(nn.Module):
    def __init__(self):
        super(PoswiseFeedForwardNet, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=False),
            nn.ReLU(),
            nn.Linear(d_ff, d_model, bias=False)
        )
        self.ln = nn.LayerNorm(d_model)

    def forward(self, inputs):
        """
                inputs: [batch_size, seq_len, d_model]
        """
        residual = inputs
        output = self.fc(inputs)
        output = self.ln((output + residual))  # [batch_size, seq_len, d_model]
        return output
    
class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        res = x
        x = self.fn(x, **kwargs)
        x += res
        return x
    
class Swish(nn.Module):
    def __init__(self):
        super(Swish, self).__init__()
    
    def forward(self, inputs):
        return inputs * inputs.sigmoid()
    
class FeedForwardBlock(nn.Sequential):
    def __init__(self, emb_size, expansion, drop_p):
        super().__init__(
            nn.Linear(emb_size, expansion * emb_size),
            Swish(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )

class MambaEncoderBlock(nn.Sequential): ##这里用的是残差Mamba加速
    def __init__(self,
                 emb_size,
                 num_heads=8,
                 drop_p=0.1,
                 forward_expansion=1,
                 forward_drop_p=0.1):
        super().__init__(  
            nn.Sequential(
                Rearrange('n (h) (w) -> n (w) (h)'),
            ),
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                Mamba(d_model=emb_size),
                nn.Dropout(drop_p)
            )),
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                FeedForwardBlock(
                    emb_size, expansion=forward_expansion, drop_p=forward_drop_p),
                nn.Dropout(drop_p),
            )),
            nn.Sequential(
                Rearrange('n (w) (h) -> n (h) (w)'),
            ),
        )


class EncoderLayer(nn.Module):
    def __init__(self,emb_size=64):
        super(EncoderLayer, self).__init__()
        self.enc_self_attn = MambaEncoderBlock(emb_size)
        self.pos_ffn = PoswiseFeedForwardNet()
        
    def forward(self, enc_inputs):
        """
                enc_inputs: [batch_size, src_len, d_model]
                enc_self_attn_mask: [batch_size, src_len, src_len]
        """
        # enc_outputs: [batch_size, src_len, d_model], attn: [batch_size, n_heads, src_len, src_len]
        enc_outputs = self.enc_self_attn(enc_inputs)  # enc_inputs to same Q,K,V
        enc_outputs = self.pos_ffn(enc_outputs)  # enc_outputs: [batch_size, src_len, d_model]
        # enc_outputs_conv=self.top(enc_inputs)
        return enc_outputs

class PositionalEncoding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, noise_level):
        noise_level = noise_level.view(-1)
        count = self.dim // 2
        step = torch.arange(count, dtype=noise_level.dtype,
                            device=noise_level.device) / count
        encoding = noise_level.unsqueeze(
            1) * torch.exp(-ln(1e4) * step.unsqueeze(0))
        encoding = torch.cat(
            [torch.sin(encoding), torch.cos(encoding)], dim=-1)
        return encoding.unsqueeze(-1)



    
class FiLM(nn.Module):
    def __init__(self, input_dim, condition_dim):
        super(FiLM, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(condition_dim, input_dim * 2),
            nn.GELU(),
            nn.Linear(input_dim * 2, input_dim * 2)
        )

    def forward(self, x, t): #alpha  ->t  ##加入非线性成分后效果改善很明显
        film = self.mlp(t)  # [B, 2C]
        gamma, beta = film.chunk(2, dim=-1)
        y = gamma * x + beta
        return y
    

class DualBranchDenoisingModel(nn.Module):
    def __init__(self, feats=64):
        '''
            针对x_t 和 条件的不同处理层
        '''
        super(DualBranchDenoisingModel, self).__init__()
        self.x_t_emb = nn.Sequential(
            nn.Conv1d(1, 32, 3, 1, 1), nn.BatchNorm1d(32), nn.LeakyReLU(0.2), 
            nn.Conv1d(32, feats, 3, 1, 1), nn.BatchNorm1d(feats), nn.LeakyReLU(0.2))
        self.tf = AdaptiveFrequencyAdjustmentModule(channels=64)
        # self.x_t_emb = AdaptiveFrequencyAdjustmentModule(channels=64)
        self.stream_x_t = EncoderLayer()
        # self.init_conv_cond=nn.Sequential(Conv1d(1, feats, 3, padding=1),
        #                   Conv1d(feats, feats, 3, padding=1),
                        #   )
        self.stream_y = EncoderLayer()
        self.embed = PositionalEncoding(feats)

        self.bridge1 = FiLM(d_model, 1)
        self.bridge2 = FiLM(d_model, 1)
        self.conv_out = nn.Sequential(Conv1d(feats, feats, 3, padding=1),
                                      Conv1d(feats, 1, 3, padding=1),
                                      )
    def forward(self, x, cond, noise_scale):
        noise_embed = self.embed(noise_scale) #用t还是alpha差别不大
        cond = self.tf(cond)
        cs = self.bridge1(cond, noise_embed)

        x = self.x_t_emb(x) + cs ##这里用的是直接合并，noise_scale只是作为t
        cond = self.stream_y(cond)
        cs = self.bridge2(cond, noise_embed)

        x = self.stream_x_t(cs) + cs #除了加法还有什么更好的融合方法？
        out = self.conv_out(x)
        return out




if __name__ == '__main__':
    net = DualBranchDenoisingModel(80)
    x = torch.randn(10, 1, 512)
    y = torch.randn(10, 1)
    z = net(x, x, y)

    print(z.shape)

