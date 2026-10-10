import numpy as np
import torch
import torch.nn as nn
from math import log as ln
import torch.nn.functional as F 
from .GIU.GIU import GIU
from .mamba_blocks.mamba_encoder import EncoderLayer
from .time_blocks.time_embedding import PositionalEncoding
from .time_blocks.tca_module import TCA
from .LIU.LIU import ConvSSDLiteLIU

d_model = 512  # Embedding Size ## 记得改
d_ff = 512  # FeedForward dimension ## 记得改
d_k = d_v = 64  # dimension of K(=Q), V
n_heads = 1  # number of heads in Multi-Head Attention


class Conv1d(nn.Conv1d):
    def __init__(self, *args, **kwargs):
        
        super().__init__(*args, **kwargs)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_normal_(self.weight)
        nn.init.zeros_(self.bias)

    

class DualBranchDenoisingModel(nn.Module):
    def __init__(self, input_channel=1,feats=64):
        '''
            针对x_t 和 条件的不同处理层
        '''
        super(DualBranchDenoisingModel, self).__init__()
        self.GIU = GIU(input_channel=input_channel,hidden_channels=feats)
        # self.x_t_emb = AdaptiveFrequencyAdjustmentModule(channels=64)
        self.stream_x_t = EncoderLayer()
        # self.stream_y = EncoderLayer()
        self.t_embed = PositionalEncoding(feats)
        self.bridge2 = TCA(d_model, 1)
        self.LIU = nn.Sequential(Conv1d(feats, feats, 3, padding=1),
                                      Conv1d(feats, input_channel, 3, padding=1), #默认通道是单通道的
                                      )
        # self.LIU = ConvSSDLiteLIU(feats,input_channel)
    
    def forward(self, _, x, t):
        t_embed = self.t_embed(t) #用t还是alpha差别不大
        # x = self.bridge2(x, t_embed)
        x = self.GIU(x)
        # x = self.stream_y(x)
        x = self.bridge2(x, t_embed)
        x = self.stream_x_t(x) #再去掉一个残差（里面很多残差了）
        #除了加法还有什么更好的融合方法？
        out = self.LIU(x)
        return out



if __name__ == '__main__':
    net = DualBranchDenoisingModel(64).cuda()
    x = torch.randn(10, 1, 512).cuda()
    y = torch.randn(10, 1).cuda()
    z = net(x, x, y)

    print(z.shape)

