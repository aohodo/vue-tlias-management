import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt
from ..ModelUtils.masking import TriangularCausalMask, ProbMask
from ..ModelUtils.data_embbding import DataEmbedding
from mamba_ssm import Mamba
from causal_conv1d import causal_conv1d_fn
###用EEGWave类似的编码器试试？
##改成in_channel 和 Out_channel的形式

class Mamba_Layer(nn.Module): ##Mamba 输入格式[b,s,c]
    '''
        处理Mamba的Layer层
    '''
    def __init__(self, mamba, channel):
        super(Mamba_Layer, self).__init__()
        self.mamba = mamba
        self.norm = nn.LayerNorm(channel) ##适合序列的模型

    def forward(self, x):
        x = x + self.mamba(x)
        x = self.norm(x)
        return x

class EEG_AM_Layer(nn.Module):
    '''
        先Attention，再Norm
    '''
    def __init__(self, self_attention, mamba, channel, dropout):
        super(EEG_AM_Layer, self).__init__()
        self.self_attention = self_attention
        self.mamba = mamba
        self.norm1 = nn.LayerNorm(channel)
        self.norm2 = nn.LayerNorm(channel)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, x_mask=None):
        x = x + self.dropout(self.self_attention(
            x, x, x,
            attn_mask=x_mask
        )[0])
        x = self.norm1(x)

        x = x + self.mamba(x)
        x = self.norm2(x)
        return x


class EEG_MA_Layer(nn.Module):
    def __init__(self, mamba, self_attention, channel, dropout):
        super(EEG_MA_Layer, self).__init__()
        self.mamba = mamba
        self.self_attention = self_attention
        self.norm1 = nn.LayerNorm(channel)
        self.norm2 = nn.LayerNorm(channel)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, x_mask=None):
        x = x + self.mamba(x)
        x = self.norm1(x)

        x = x + self.dropout(self.self_attention(
            x, x, x, ##这里OK
            attn_mask=x_mask
        )[0])
        x = self.norm2(x)
        return x

class FullAttention(nn.Module):
    def __init__(self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1, output_attention=False):
        super(FullAttention, self).__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, attn_mask):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1. / sqrt(E)

        scores = torch.einsum("blhe,bshe->bhls", queries, keys)

        if self.mask_flag:
            if attn_mask is None:
                attn_mask = TriangularCausalMask(B, L, device=queries.device)
            
            scores.masked_fill_(attn_mask.mask, -np.inf)

        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)

        if self.output_attention:
            return (V.contiguous(), A)
        else:
            return (V.contiguous(), None)


class AttentionLayer(nn.Module):
    '''
        AttentionLayer,捕捉序列的长时间依赖关系
        这个基础上完成EEG信号的编码
        Mask加入然后在公共数据集上预训练和微调也不错
    '''
    def __init__(self, attention, channel, n_heads, d_keys=None,
        d_values=None):
        super(AttentionLayer, self).__init__()

        d_keys = d_keys or (channel // n_heads)
        d_values = d_values or (channel // n_heads)

        self.inner_attention = attention
        self.query_projection = nn.Linear(channel, d_keys * n_heads)
        self.key_projection = nn.Linear(channel, d_keys * n_heads)
        self.value_projection = nn.Linear(channel, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, channel)
        self.n_heads = n_heads

    def forward(self, queries, keys, values, attn_mask):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)

        out, attn = self.inner_attention(
            queries,
            keys,
            values,
            attn_mask
        )
        out = out.view(B, L, -1)

        return self.out_projection(out), attn
    

class EEGMambaFormerBlock(nn.Module):
    """
        EEGMambaFormer
        一个Mamba和Transformer结合的块
    
    """
    def __init__(self, input_channel,output_channel):
        super(EEGMambaFormerBlock,self).__init__()
        ##Embbeding
        self.data_embedding = DataEmbedding(input_channel, output_channel)
        self.AM_Layer=EEG_AM_Layer(
                AttentionLayer(FullAttention(True, 1, attention_dropout=0.1, output_attention=False), output_channel, n_heads=8),
                Mamba(output_channel, d_state=16, d_conv=4),
                output_channel,
                0.1
        )
        self.mamba_preprocess = Mamba_Layer(Mamba(output_channel, d_state=16, d_conv=4), output_channel)
        self.out_proj=nn.Linear(output_channel, output_channel, bias=True)

    def forward(self, x_dec, dec_self_mask=None):
        x_dec=x_dec.permute(0,2,1)
        x = self.data_embedding(x_dec)     
        x = self.mamba_preprocess(x)
        x = self.AM_Layer(x)
        out = self.out_proj(x)
        # out.permute(0,2,1)  
        return out
    

class BidirectionalMambaBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layer_norm = nn.LayerNorm(channels)
        self.linear_x = nn.Linear(channels, channels)
        self.linear_z = nn.Linear(channels, channels)
        self.ssm_f = EEGMambaFormerBlock(channels,channels)  # Define according to the specific SSM design
        self.linear = nn.Linear(channels, channels)
        self.silu = nn.SiLU()
        # self.conv=nn.Conv1d(channels,channels,kernel_size=3,padding=1,padding_mode='causal')
        
    def forward(self, x:torch.Tensor):
        x=x.permute(0,2,1)
        x_norm = self.layer_norm(x)
        x = self.linear_x(x_norm) ##[b,N+1,K]
        z = self.linear_z(x_norm) ##[b,N+1,K] K卷积后的通道
        # Forward pass
        print(x.shape)
        yf = self.ssm_f(x) ##不变
        # Backward pass
        # xb = torch.flip(x, dims=[1])  # Reverse the sequence [197给他flip，没有影响]
        # yb = self.ssm_b(xb)
        # yb = torch.flip(yb, dims=[1])  # Reverse the output sequence
        # Gating and output
        y = self.linear(self.silu(yf  + z))
        
        return (y + x).permute(0,2,1)  # Residual connection

if __name__ == "__main__":
    model=BidirectionalMambaBlock(channels=8).cuda()
    x=torch.randn([32,8,256]).cuda()
    print(model(x).shape)