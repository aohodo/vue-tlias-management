
import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba
from pytorch_wavelets import DWT1DForward, DWT1DInverse
from .retention import MultiScaleRetention   
from performer_pytorch import Performer
###改进点：先前的做法适合图像处理，但对于EEG信号而言，小波变化出来的尺度
###更多是信号的轮廓（J=1）时明显，而高频则偏向于噪声，所以，对低频成分做卷积注意力和Mamba编码
###而对高频成分做简单的卷积平滑，更好的抑制机动和电噪声


class DC3_1d(nn.Module):
    """
    参考文章：深度可分离卷积
    使用EEG信号的通道独立假设
    """
    def __init__(self, in_channels, out_channels, stride=1, padding=1):
        super(DC3_1d, self).__init__()
        # 深度卷积（Depthwise Convolution）
        self.depthwise = nn.Conv1d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=3,
            stride=stride,
            padding=padding,
            groups=in_channels,  # 使得每个输入通道都与自己的卷积核进行卷积
        )
        # 逐点卷积（Pointwise Convolution）
        self.pointwise = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )

    def forward(self, x):
        # 应用深度卷积
        x = self.depthwise(x)
        # 应用逐点卷积
        x = self.pointwise(x)
        return x


class Mamba_Layer(nn.Module):  ##Mamba 输入格式[b,s,c]
    """
    处理Mamba的Layer层
    """

    def __init__(self, channel):
        super(Mamba_Layer, self).__init__()
        self.mamba = Mamba()
        self.norm = nn.LayerNorm(channel)  ##适合序列的模型

    def forward(self, x):
        x = x + self.mamba(x)
        x = self.norm(x)
        return x

class RetNet(nn.Module):
    def __init__(self, layers, hidden_dim, ffn_size, heads, double_v_dim=False, drop_out=.0):
        super(RetNet, self).__init__()
        self.layers = layers
        self.hidden_dim = hidden_dim
        self.ffn_size = ffn_size
        self.heads = heads
        self.v_dim = hidden_dim * 2 if double_v_dim else hidden_dim
        # print("hidden_dim",hidden_dim)
        self.retentions = nn.ModuleList([
            MultiScaleRetention(hidden_dim, heads, double_v_dim)
            for _ in range(layers)
        ])
        self.ffns = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, ffn_size),
                nn.GELU(),
                nn.Dropout(p=drop_out),  # 添加dropout
                nn.Linear(ffn_size, hidden_dim)
            )
            for _ in range(layers)
        ])
        self.layer_norms_1 = nn.ModuleList([
            nn.LayerNorm(hidden_dim)
            for _ in range(layers)
        ])
        self.layer_norms_2 = nn.ModuleList([
            nn.LayerNorm(hidden_dim)
            for _ in range(layers)
        ])

    def forward(self, X):
        """
        X: (batch_size, sequence_length, hidden_size)
        """
        for i in range(self.layers):
            Y = self.retentions[i](self.layer_norms_1[i](X)) + X

            X = self.ffns[i](self.layer_norms_2[i](Y)) + Y

        return X

    def forward_recurrent(self, x_n, s_n_1s, n):
        """
        X: (batch_size, sequence_length, hidden_size)
        s_n_1s: list of lists of tensors of shape (batch_size, hidden_size // heads, hidden_size // heads)

        """
        s_ns = []
        for i in range(self.layers):
            # list index out of range
            o_n, s_n = self.retentions[i].forward_recurrent(self.layer_norms_1[i](x_n), s_n_1s[i], n)
            y_n = o_n + x_n
            s_ns.append(s_n)
            x_n = self.ffns[i](self.layer_norms_2[i](y_n)) + y_n

        return x_n, s_ns

    def forward_chunkwise(self, x_i, r_i_1s, i):
        """
        X: (batch_size, sequence_length, hidden_size)
        r_i_1s: list of lists of tensors of shape (batch_size, hidden_size // heads, hidden_size // heads)

        """
        r_is = []
        for j in range(self.layers):
            o_i, r_i = self.retentions[j].forward_chunkwise(self.layer_norms_1[j](x_i), r_i_1s[j], i)
            y_i = o_i + x_i
            r_is.append(r_i)
            x_i = self.ffns[j](self.layer_norms_2[j](y_i)) + y_i

        return x_i, r_is
    
class ConvLF1d(nn.Module):
    def __init__(self, channels, n_heads):
        """
            这个模型是用来卷注意力的
            低频成分卷出来更接近EEG信号应该有的形状
        """
        super(ConvLF1d,self).__init__()
        self.num_heads = n_heads
        self.query_init = nn.Conv1d(channels, channels * 2, kernel_size=1, bias=False)
        self.query_mamba = Mamba(channels * 2, d_state=16, d_conv=4)  ##Mamba 编码
        
        # self.query_mamba= Performer(dim=channels*2, depth=1, heads=4, dim_head=32) ##这里，严重满了
        ##Mamba 真的OUT了吗
        self.norm = nn.LayerNorm(channels * 2)  ##适合序列的模型
        self.kv_init = nn.Conv1d(
            channels, channels * 2, kernel_size=1, bias=False
        )  ##卷出注意力
        self.kv_conv = DC3_1d(channels * 2, channels * 2)  ##二次卷积
        self.temperature = nn.Parameter(torch.ones(1, self.num_heads, 1, 1))
        self.project_out = nn.Conv1d(2*channels, channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor):
        """
        卷积+Mamba+注意力
        超级学术裁缝
        """
        b, _, s = x.shape

        q = self.query_init(x).permute(0, 2, 1)
        q = q + self.query_mamba(q)
        q = self.norm(q)
        q = q.permute(0, 2, 1)
        k, v = self.kv_conv(self.kv_init(x)).chunk(2, dim=1)

        q = q.reshape(b, self.num_heads, -1, s)  ##q不动 (b,nh,c,s)
        k = k.reshape(b, self.num_heads, -1, s)  ##k:(b,nh,s,c)
        v = v.reshape(b, self.num_heads, -1, s)  ##(b,nh,c,c) (b,nh,c,s) _>(b,h,c,s)
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)

        attn = torch.softmax(
            torch.matmul(q, k.transpose(-2, -1).contiguous()) * self.temperature, dim=-1
        )
        out = self.project_out(torch.matmul(attn, v).reshape(b, -1, s))
        return out

class ConvHF1d(nn.Module):
    ''' 
        高频成分的卷积
        小波变换出来这部分几乎都是噪声
    '''
    def __init__(self, channels):
        
        super(ConvHF1d,self).__init__()
        self.conv_init = nn.Conv1d(channels, channels * 2, kernel_size=1, bias=False)
        self.dilated_conv = nn.Conv1d(
            channels*2, 
            channels*2, 
            kernel_size=3, 
            dilation=2,  # 设置膨胀因子
            padding=2  # 为了保持输出大小，padding设置为dilation
        )
        # self.norm=nn.LayerNorm(channels * 2)
        self.ac=nn.GELU()
        self.project_out = nn.Conv1d(2*channels, channels, kernel_size=1, bias=False)
    
    def forward(self, x):
        '''
            参考MambaLayer的设置，低频尽可能平滑
        '''
        x=self.conv_init(x)
        y=self.dilated_conv(x)
        y=self.ac(y)+y
        return self.project_out(y)
        
        
class WaveConv1d(nn.Module):  ##不同频域上的卷积
    '''
        要让这个维度不发生变化
        但是通道
    '''
    def __init__(self,channels,n_heads): ##建议64
        super(WaveConv1d, self).__init__()
        '''
            self.wave = "sym9"  # 或根据需要尝试 "sym5" 或 "db4"
            self.mode = "symmetric" #这个是适合EEG的拆分模式
        '''
        self.dwt1d = DWT1DForward(wave="db4", J=1, mode="symmetric")
        self.idwt1d = DWT1DInverse(wave="db4", mode="symmetric")
        self.init_conv=DC3_1d(in_channels=channels,out_channels=channels)
        
        '''
            启动卷积
        '''
        self.bn1=nn.BatchNorm1d(channels)
        self.relu=nn.ReLU()

        '''
            2级小波卷积
            参考：Blind Image Inpainting via Omni-dimensional Gated Attention and Wavelet Queries
        '''
        self.conv_LL=ConvLF1d(channels=channels,n_heads=n_heads)  #out_chanels%n_heads=8
        self.conv_Lh=ConvHF1d(channels=channels)
        ###低频处理

    def forward(self, x):
        '''
            小波卷积模块已经实现
        '''
        x=self.init_conv(x)
        x=self.bn1(x)
        x=self.relu(x)
        
        x_ll, x_coeff = self.dwt1d(x)  # x_ft 非周期，x_coeff 周期
        x_ll = self.conv_LL(x_ll)
        x_coeff[-1] = self.conv_Lh(x_coeff[-1])
        out=self.idwt1d((x_ll, x_coeff))
        return out
        
class MDTAConv1d(nn.Module):
    '''
        这里用了多头动态注意力机制
    '''
    def __init__(self, channels, num_heads):
        super(MDTAConv1d, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(1, num_heads, 1, 1))

        self.qkv = nn.Conv1d(channels, channels * 2, kernel_size=1, bias=False)
        self.query = WaveConv1d(channels,num_heads)
        self.qkv_conv = nn.Conv1d(channels * 2, channels * 2, kernel_size=3, padding=1, groups=channels * 2, bias=False)
        self.project_out = nn.Conv1d(channels, channels, kernel_size=1, bias=False)

    def forward(self, x:torch.Tensor):
        b, c, s = x.shape
        k, v = self.qkv_conv(self.qkv(x)).chunk(2, dim=1) ##这里kv共享参数后分成两块
        q = self.query(x) ##维度不变
        # print(b,s,self.num_heads)
        # print(q.shape)
        q = q.reshape(b, self.num_heads, -1, s) ##q不动 (b,nh,c,s)
        k = k.reshape(b, self.num_heads, -1, s) ##k:(b,nh,s,c)
        v = v.reshape(b, self.num_heads, -1, s) ##(b,nh,c,c) (b,nh,c,s) _>(b,h,c,s)
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1).contiguous()) * self.temperature, dim=-1)
        out = self.project_out(torch.matmul(attn, v).reshape(b, -1, s))
        return out

class GDFNConv1d(nn.Module):
    '''
        门控注意力多尺度降噪编码
    '''
    def __init__(self, channels, expansion_factor):
        super(GDFNConv1d, self).__init__()

        hidden_channels = int(channels * expansion_factor)
        self.project_in = nn.Conv1d(channels, hidden_channels * 2, kernel_size=1, bias=False)
        self.conv = nn.Conv1d(hidden_channels * 2, hidden_channels * 2, kernel_size=3, padding=1,
                              groups=hidden_channels * 2, bias=False)
        self.project_out = nn.Conv1d(hidden_channels, channels, kernel_size=1, bias=False)

    def forward(self, x):
        x1, x2 = self.conv(self.project_in(x)).chunk(2, dim=1)
        x = self.project_out(F.gelu(x1) * x2)
        return x
    

class GatedDWTAConv1d(nn.Module):
    '''
        这里用的残差连接
    '''
    def __init__(self, channels, num_heads, expansion_factor):
        super(GatedDWTAConv1d, self).__init__()

        self.norm1 = nn.LayerNorm(channels)
        self.attn = MDTAConv1d(channels, num_heads) ##多头动态注意力机制
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = GDFNConv1d(channels, expansion_factor) ##门控注意力机制

    def forward(self, x:torch.Tensor):
        x = x + self.attn(self.norm1(x.transpose(-2, -1).contiguous()).transpose(-2, -1).contiguous())
        x = x + self.ffn(self.norm1(x.transpose(-2, -1).contiguous()).transpose(-2, -1).contiguous())
        return x





if __name__ == '__main__':
    x=torch.randn([32,64,256]).cuda()
    dwt1d = DWT1DForward(wave="db4", J=1, mode="symmetric")
    out=dwt1d(x)
    print(out.shape)