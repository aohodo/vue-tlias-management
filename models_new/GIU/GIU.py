

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
log = logging.getLogger(__name__)
from .SAEP import AperiodicComponent
from .WCFP import WaveConv1d
from ..time_blocks.time_embedding import PositionalEncoding

class Conv1d(nn.Conv1d):
    def __init__(self, *args, **kwargs):
        
        super().__init__(*args, **kwargs)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_normal_(self.weight)
        nn.init.zeros_(self.bias)

class GIU(nn.Module):
    def __init__(self, input_channel,hidden_channels):

        # 计算卷积核大小
        super().__init__()
        self.conv_spatial = nn.Conv1d(input_channel,hidden_channels, kernel_size=1, bias=True)
        self.conv_freq_in = nn.Conv1d(input_channel, hidden_channels, kernel_size=1, bias=True)
        self.freq=AperiodicComponent(in_channel=hidden_channels,sample_rate=256,original_length=512)
        self.time=WaveConv1d(channels=hidden_channels,n_heads=8)
        self.alpha = nn.Parameter(torch.ones(1, hidden_channels, 1))
        self.beta = nn.Parameter(torch.ones(1, hidden_channels, 1))
        
        
    def forward(self,x):
        # x_time=self.time(x)
        # x_time=self.time_2(x_time)
        
        x_time=self.conv_spatial(x)
        x_time=self.time(x_time)
        # x_time,_=self.att(x_time)
        x_freq=self.conv_freq_in(x)
        x_freq=self.freq(x_freq)
        # return x_time
        return x_time*self.alpha+x_freq*self.beta
    
# if __name__ == '__main__':
#     x=torch.randn([32,64,512])
#     model=AdaptiveFrequencyAdjustmentModule(channels=64)
#     print(model(x).shape)
