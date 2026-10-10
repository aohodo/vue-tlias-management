import torch
import torch.nn as nn 
import torch.nn.functional as F 
from model.retnet.WaveletBlcok import GatedDWTAConv1d
from model.retnet.Owari import Owari,LightweightOwari
from model.retnet.ODConv1d import ODAttention,ODConv1d

class TemporalConvolutionalNet(nn.Module):
    def __init__(self, in_channels,out_channels,fs):
        super(TemporalConvolutionalNet, self).__init__()

        # 参数设置
        self.fs = fs  # 输入信号的采样率
        self.theta = 0.1  # 系数 θ
        self.r = 0.5  # 初始比例 r

        # 计算卷积核大小
        self.F1 = int(self.theta * self.r * self.fs)*2+1
        self.F2 = int(self.theta * self.r * self.fs)+1
        self.F3 = int(self.theta * self.r * self.fs//2)+1
        
        # 打印卷积核大小（可选）
        print(f"Kernel sizes: F1={self.F1}, F2={self.F2}, F3={self.F3}")

        # 定义三个并行卷积分支
        self.conv1 = self._conv_block(in_channels, out_channels=out_channels, kernel_size=self.F1) ##记得设置OUT_CHANELS
        self.conv2 = self._conv_block(in_channels, out_channels=out_channels, kernel_size=self.F2)
        self.conv3 = self._conv_block(in_channels, out_channels=out_channels, kernel_size=self.F3)
        
        # 合并后的全连接层
        
    def _conv_block(self, in_channels, out_channels, kernel_size):
        # 设置 padding 为 'same'，步幅为 1
        padding = (kernel_size - 1) // 2 ##适当修改了下变成奇数
        return nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, stride=1, padding=padding),
            nn.BatchNorm1d(out_channels),
            nn.GELU() #
        )

    def forward(self, x):
        # 三个并行分支
        out1 = self.conv1(x)
        out2 = self.conv2(x)
        out3 = self.conv3(x)
        # 拼接三个分支的输出
        out = torch.cat((out1, out2, out3), dim=1)  # 在通道维度上拼接
        # 展平并通过全连接层
        return out

class PhysioInspiredMultiScaleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.delta = self._conv_branch(in_channels, out_channels, kernel_size=17, dilation=8)
        self.theta = self._conv_branch(in_channels, out_channels, kernel_size=15, dilation=4)
        self.alphabeta = self._conv_branch(in_channels, out_channels, kernel_size=11, dilation=2)
        self.gamma = self._conv_branch(in_channels, out_channels, kernel_size=5, dilation=1)

        self.fuse = nn.Sequential(
            nn.Conv1d(out_channels * 4, out_channels*3, kernel_size=1),
            nn.BatchNorm1d(out_channels*3),
            nn.GELU()
        )

    def _conv_branch(self, in_ch, out_ch, kernel_size, dilation):
        padding = ((kernel_size - 1) // 2) * dilation
        return nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation),
            nn.BatchNorm1d(out_ch),
            nn.GELU()
        )

    def forward(self, x):
        out1 = self.delta(x)
        out2 = self.theta(x)
        out3 = self.alphabeta(x)
        out4 = self.gamma(x)
        out = torch.cat([out1, out2, out3, out4], dim=1)
        return self.fuse(out)



class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction=16):
        """
        :param in_channels: 输入通道数
        :param reduction: 降维系数，用来控制中间层的通道数
        """
        super(SEBlock, self).__init__()

        # Squeeze: 全局平均池化
        self.avg_pool = nn.AdaptiveAvgPool1d(1)  # 输出一个1x1的空间尺寸

        # Excitation: 两个全连接层
        self.fc1 = nn.Linear(in_channels, in_channels // reduction)  # 第一个全连接层，降维
        self.fc2 = nn.Linear(in_channels // reduction, in_channels)  # 第二个全连接层，恢复原始维度

        # 激活函数
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Squeeze操作
        b, c, _, = x.size()  # 获取批量大小、通道数和空间尺寸
        y = self.avg_pool(x)  # 全局平均池化，结果是 [b, c, 1, 1]
        y = y.view(b, c)  # 将结果展平为 [b, c]

        # Excitation操作
        y = F.relu(self.fc1(y))  # 第一个全连接层，使用ReLU激活
        y = self.fc2(y)  # 第二个全连接层
        y = self.sigmoid(y)  # 使用Sigmoid激活，输出通道的权重系数

        # 扩展权重并与输入特征图进行逐通道相乘
        y = y.view(b, c, 1)  # 恢复尺寸 [b, c, 1, 1]
        return x * y  # 逐通道相乘

class DepthwiseConv1D(nn.Module):
    def __init__(self, in_channels, kernel_size, stride=1, padding=0):
        """
        :param in_channels: 输入通道数
        :param kernel_size: 卷积核大小
        :param stride: 步幅
        :param padding: 填充
        """
        super(DepthwiseConv1D, self).__init__()

        # 深度卷积：每个输入通道用一个独立的卷积核进行卷积
        self.depthwise_conv = nn.Conv1d(
            in_channels, in_channels, kernel_size=kernel_size, stride=stride, padding=padding, groups=in_channels
        )

    def forward(self, x):
        """
        :param x: 输入特征图，形状为 [batch_size, in_channels, length]
        :return: 输出特征图，形状为 [batch_size, in_channels, length]
        """
        return self.depthwise_conv(x)

class AdaptiveFeatureFusion(nn.Module):
    '''
        input: B*3C*S
        output: B*C*S
    '''
    def __init__(self, in_channels):
        super(AdaptiveFeatureFusion,self).__init__()
        self.dwconv1d=DepthwiseConv1D(in_channels=in_channels,kernel_size=3,stride=1,padding=1)
        self.gelu=nn.GELU()
        self.se=SEBlock(in_channels=in_channels)
        self.conv1=nn.Conv1d(in_channels=in_channels,out_channels=in_channels,kernel_size=1, stride=1)
        self.down=nn.Conv1d(in_channels=in_channels,out_channels=in_channels//3,kernel_size=3, stride=2,padding=1) ##这里给他降采样了！
        
    def forward(self,x):
        out=self.dwconv1d(x)
        out=self.gelu(x)
        out=self.se(x)
        out=self.conv1(x)
        out=out+x
        out=self.down(out)
        return out 
    
##复现完毕

class TemporalArtifactDectectingModule(nn.Module):
    def __init__(self,in_channels,out_channels,fs):
        super(TemporalArtifactDectectingModule,self).__init__()
        self.tcn=TemporalConvolutionalNet(in_channels=in_channels,out_channels=out_channels,fs=fs)
        self.aff=AdaptiveFeatureFusion(in_channels=out_channels*3)
        
    def forward(self,x):
        out=self.tcn(x)
        out=self.aff(out)
        return out

import torch 
import torch.nn as nn
import torch.nn.functional as F 

class SpatialAttentionMoudle(nn.Module):
    '''
        空间多头注意力
        顺利实现
    '''
    def __init__(self, n_heads,n_channels):
        super().__init__()
        self.n_heads=n_heads
        if 3*n_channels % self.n_heads !=0:
            raise ValueError("你的多头注意力的头数不对")
        self.dim=3*n_channels//n_heads
        self.ln=nn.LayerNorm(normalized_shape=n_channels*3)
        self.linear=nn.Linear(n_channels,3*n_channels)
        self.Q_weight=nn.Linear(3*n_channels,3*n_channels)
        self.K_weight=nn.Linear(3*n_channels,3*n_channels)
        self.V_weight=nn.Linear(3*n_channels,3*n_channels)
        self.softamx=nn.Softmax(dim=-1)
        
    def forward(self,x:torch.Tensor):
        '''
            空间多头注意力，第一步改变输出注意力
            1.优先对x多头
        '''
        x=x.permute(0,2,1)
        B,S,C=x.shape
        x=self.linear(x)
        out=self.ln(x)
        out_Q=self.Q_weight(out).view([B,self.n_heads,self.dim,S])
        out_K=self.K_weight(out).view([B,self.n_heads,S,self.dim])
        out_V=self.V_weight(out).view([B,self.n_heads,self.dim,S])
        att_score = (out_Q @ out_K) / (self.dim ** 0.5)
        out_M = self.softamx(att_score)
        out=(out_M@out_V).view([B,S,3*C])
        return (x+out).permute(0,2,1)
    
   

class SpectralAttentionMoudle(nn.Module):
    '''
        空间多头注意力
        顺利实现
    '''
    def __init__(self, n_heads,time_step):
        super().__init__()
        self.n_heads=n_heads
        if 3*time_step % self.n_heads !=0:
            raise ValueError("你的多头注意力的头数不对")
        self.dim=3*time_step//n_heads
        self.ln=nn.LayerNorm(normalized_shape=time_step*3)
        self.linear=nn.Linear(time_step,3*time_step)
        self.Q_weight=nn.Linear(3*time_step,3*time_step)
        self.K_weight=nn.Linear(3*time_step,3*time_step)
        self.V_weight=nn.Linear(3*time_step,3*time_step)
        self.softamx=nn.Softmax(dim=-1)
        
    def forward(self,x:torch.Tensor):
        '''
            空间多头注意力，第一步改变输出注意力
            1.优先对x多头
        '''
        B,C,S=x.shape
        x=self.linear(x)
        out=self.ln(x)
        out_Q=self.Q_weight(out).view([B,self.n_heads,self.dim,C])
        out_K=self.K_weight(out).view([B,self.n_heads,C,self.dim])
        out_V=self.V_weight(out).view([B,self.n_heads,self.dim,C])
        att_score = (out_Q @ out_K) / (self.dim ** 0.5)
        out_M = self.softamx(att_score)
        out=(out_M@out_V)
        out=(out_M@out_V).view([B,C,3*S])
        return (x+out)
    

class MappingConv(nn.Module):
    def __init__(self, in_channels,out_channels,kernel_size,stride,padding):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        # 批归一化
        self.bn = nn.BatchNorm1d(out_channels)
        # LeakyReLU激活函数
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.2)  # 可调整负斜率

    def forward(self, x):
        # 前向传播：卷积 -> 批归一化 -> LeakyReLU激活
        x = self.conv(x)
        x = self.bn(x)
        x = self.leaky_relu(x)
        return x
    
class GatedFeatureBlock(nn.Module):
    '''
    '''
    def __init__(self,channels):
        super().__init__()
        self.mapping_spat=MappingConv(in_channels=3*channels,out_channels=channels,kernel_size=3,stride=1,padding=1)
        self.mapping_spec=MappingConv(in_channels=channels,out_channels=channels,kernel_size=3,stride=3,padding=1)
        self.pw=nn.Conv1d(in_channels=channels,out_channels=channels,kernel_size=1,stride=1)
        self.bn=nn.BatchNorm1d(num_features=channels)
        
    def forward(self,x_spat,x_spec):
        '''
            x_spat: b,3c,s
            x_spec: b,c,3s
        '''
        
        x_spat=F.tanh(self.mapping_spat(x_spat))
        x_spec=F.sigmoid(self.mapping_spec(x_spec))
        out=x_spec*x_spat
        out=self.pw(out)
        return out
    
###OK 上述已完成。
class SpatialSpectralAttentiveFeatrueExtractionModule(nn.Module):
    def __init__(self, n_heads,channels,time_steps):
        super().__init__()
        self.spat=SpatialAttentionMoudle(n_heads,channels)
        self.spec=SpectralAttentionMoudle(n_heads,time_steps)
        self.gfb=GatedFeatureBlock(channels)
        
    def forward(self,x):
        '''
            对两个分支的处理
        '''
        spat=self.spat(x)
        spec=self.spec(x)
        return self.gfb(spat,spec)
    
    

class CircularDilatedConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_layers):
        super(CircularDilatedConv1d, self).__init__()
        
        self.num_layers = num_layers
        self.kernel_size = kernel_size
        
        # 定义多个CDConv层
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            dilation = 2**i  # 膨胀因子
            conv = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation, padding=dilation-1)
            self.convs.append(conv)
    
    def circular_padding(self, x, length):
        """
        循环填充方法
        x: 输入张量 (B, C, L)
        length: 序列的原始长度
        """
        return torch.cat((x[:, :, -length:], x, x[:, :, :length]), dim=-1)
    
    def forward(self, x):
        # 对输入序列进行循环填充
        B, C, L = x.shape
        padded_x = self.circular_padding(x, self.kernel_size//2)
        # 依次应用多个CDConv层
        for i in range(self.num_layers):
            x = self.convs[i](padded_x)
        return x

class DenoisedEEGConstructionModule(nn.Module):
    def __init__(self, channels,time_step):
        super(DenoisedEEGConstructionModule, self).__init__()
        self.conv1 = CircularDilatedConv1d(in_channels=channels, out_channels=channels, kernel_size=3, num_layers=3)
        # self.conv1=GatedDWTAConv1d(channels=channels,num_heads=8,expansion_factor=2.66)
        self.bn1 = nn.BatchNorm1d(num_features=channels)
        self.act1 = nn.LeakyReLU(0.2)
        
        self.conv2 = CircularDilatedConv1d(in_channels=channels, out_channels=channels, kernel_size=3, num_layers=3)
        # self.conv2=GatedDWTAConv1d(channels=channels,num_heads=8,expansion_factor=2.66)
        self.bn2 = nn.BatchNorm1d(num_features=channels)
        self.act2 = nn.LeakyReLU(0.2)
        self.fc=nn.Linear(in_features=time_step//2,out_features=time_step)
        
    def forward(self, x):
        # 从上到下执行
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act1(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.act2(x)
        x = self.fc(x)
        return x


class Generator(nn.Module):
    '''
        完整的生成器
    '''
    def __init__(self,in_channels,out_channels,time_steps,fs,n_heads):
        super().__init__()
        self.tadm=TemporalArtifactDectectingModule(in_channels=in_channels,out_channels=out_channels,fs=fs)
        ###多尺度时间卷积
        self.owari=LightweightOwari(in_channels=out_channels)
        ##时空注意力的重要性
        ###Mamba完再种注意力下。
        ### 
        self.ssafem=SpatialSpectralAttentiveFeatrueExtractionModule(n_heads=n_heads,channels=out_channels,time_steps=time_steps//2)
        self.decm=DenoisedEEGConstructionModule(channels=out_channels,time_step=time_steps)
        # self.conv=nn.Conv1d(out_channels,o,3,1,1)
    
    def forward(self,x):
        # x=x.unsqueeze(1)
        # print(x.shape)
        x=self.tadm(x)
        # print(x.shape)
        # x=self.owari(x)
        # print("in",x.shape)
        x=self.ssafem(x) ##用ODC1D？ ##这个很重要
        # print("out",x.shape)
        x=self.decm(x)
        # x=self.conv(x)
        return x

# Generator测试完毕  
if __name__ == "__main__":
    batch_size = 32
    seq_length = 512
    kernel_size = 3
    num_layers = 3
    
    # 生成随机输入 (batch_size, in_channels, seq_length)
    x = torch.randn(batch_size, seq_length).cuda()
    
    # 创建模型并进行前向推理
    model=Generator(out_channels=64,time_steps=512,fs=256,n_heads=8)
    output = model(x)
    
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
