import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.autograd

"""
    这里我们也用上全方位注意力
    而，现有的工作通过内核空间的一维（关于卷积核数）赋予卷积核动态属性，
    但其他三个维度（关于空间大小、输入通道数和输出通道数） 每个卷积核）都被忽略了。
    受此启发,作者提出了全维动态卷积(ODConv)。
    
    讲故事：适配EEG的方法，实现以为全维度动态卷积
"""


class ODA1d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        groups=1,
        reduction=0.0625,
        kernel_num=4,
        min_channel=16,
    ):
        super(ODA1d, self).__init__()

        ### 初始化参数
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.attention_channel = max(
            int(in_channels * reduction), min_channel
        )  ##注意力通道
        self.kernel_size = kernel_size  ##核大小
        self.kernel_num = kernel_num  ##核
        self.temperature = 1.0
        self.groups = groups

        ### 启动卷积
        self.avgpool = nn.AdaptiveAvgPool1d(1)  ##[b,c,1] #通道注意力权重
        self.fc = nn.Conv1d(
            self.in_channels, self.attention_channel, kernel_size=1, bias=False
        )
        self.bn = nn.BatchNorm1d(self.attention_channel)
        self.relu = nn.ReLU(inplace=True)

        ###各种注意力模块
        ###通道注意力
        self.channel_fc = nn.Conv1d(
            self.attention_channel, self.in_channels, kernel_size=1, bias=True
        )
        self.func_channel = self.get_channel_attention

        ###滤波器注意力 针对输出的注意力(输出通道的注意力权重)
        if (
            self.in_channels == groups and self.in_channels == self.out_channels
        ):  # depth-wise convolution
            self.func_filter = nn.Identity()  ##什么都不做
        else:
            self.filter_fc = nn.Conv1d(
                self.attention_channel, self.out_channels, kernel_size=1, bias=True
            )
            self.func_filter = self.get_fitter_attention

        ### 空间注意力，卷积卷信号的时候周围像素点的重要性
        if kernel_size == 1:  # point-wise convolution
            self.func_spatial = nn.Identity()
        else:
            self.spatial_fc = nn.Conv1d(
                self.attention_channel, kernel_size, 1, bias=True
            )
            self.func_spatial = self.get_spatial_attention

        ## 不同卷积核之间的注意力，针对卷积运算本身
        if kernel_num == 1:
            self.func_kernel = nn.Identity()
        else:
            self.kernel_fc = nn.Conv1d(self.attention_channel, kernel_num, 1, bias=True)
            self.func_kernel = self.get_kernel_attention

        self._initialize_weights()

    def get_channel_attention(self, x):
        """
        通道注意力，处理输入数据的重要性
        """
        x = self.channel_fc(x).view(x.size(0), -1, 1) / self.temperature
        channel_attention = torch.sigmoid(x)
        return channel_attention

    def get_fitter_attention(self, x):
        """
        滤波器注意力，处理输出数据的重要性
        """
        x = self.filter_fc(x).view(x.size(0), -1, 1) / self.temperature
        filter_attention = torch.sigmoid(x)
        return filter_attention

    def get_spatial_attention(self, x):
        ##(b,3,1) ##对于一个卷积感受野而言，每个时间点先后关系的注意力
        spatial_attention = self.spatial_fc(x).view(
            x.size(0), 1, 1, 1,self.kernel_size ##感受野的注意力（虽然我不知道有没有什么实际用处）
        )  ### (b,核数量，出，入，大小)
        spatial_attention = torch.sigmoid(spatial_attention / self.temperature)
        return spatial_attention

    def get_kernel_attention(self, x):
        kernel_attention = self.kernel_fc(x).view(
            x.size(0), -1, 1, 1,1 ##5维
        ) 
        ### (b,核数量，出，入，大小) ##对每个核做注意力
        kernel_attention = F.softmax(kernel_attention / self.temperature, dim=1)
        return kernel_attention

    def _initialize_weights(self):
        """
        权重初始化
        """
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            if isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def update_temperature(self, temperature):
        self.temperature = temperature

    # @staticmethod
    # def skip(_):
    #     return 1.0
    def forward(self, x):
        x = self.avgpool(x)
        x = self.fc(x)
        x = self.bn(x)
        x = self.relu(x)
        ##[32,16,1] ##获得注意力通道
        return (
            self.func_channel(x),
            self.func_filter(x),
            self.func_spatial(x),
            self.func_kernel(x),
        )


class ODConv1d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_chanels,
        kernel_size,
        stride=1,
        padding=1,
        dilation=1,
        groups=1,
        reduction=0.0625,
        kernel_num=4,
    ):
        super(ODConv1d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_chanels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.kernel_num = kernel_num
        self.attention = ODA1d(
            self.in_channels,
            self.out_channels,
            kernel_size,
            groups=groups,
            reduction=reduction,
            kernel_num=kernel_num,
        )
        self.weight = nn.Parameter(
            torch.randn(
                kernel_num, self.out_channels, self.in_channels // groups, kernel_size
            ), ##这里是4维
            requires_grad=True,
        )
        self._initialize_weights()

        if self.kernel_size == 1 and self.kernel_num == 1:
            self._forward_impl = self._forward_impl_pw1x
        else:
            self._forward_impl = self._forward_impl_common

    def _initialize_weights(self):
        for i in range(self.kernel_num):
            nn.init.kaiming_normal_(self.weight[i], mode="fan_out", nonlinearity="relu")

    def update_temperature(self, temperature):
        self.attention.update_temperature(temperature)

    def _forward_impl_common(self, x:torch.Tensor):
        # Multiplying channel attention (or filter attention) to weights and feature maps are equivalent,
        # while we observe that when using the latter method the models will run faster with less gpu memory cost.
        channel_attention, filter_attention, spatial_attention, kernel_attention = self.attention(x)
        batch_size, _, seqlen = x.size()
        x = x * channel_attention
        x = x.reshape(1, -1, seqlen) ##(b,c)?
        aggregate_weight = spatial_attention * kernel_attention * self.weight.unsqueeze(dim=0)
        aggregate_weight = torch.sum(aggregate_weight, dim=1)
        aggregate_weight = aggregate_weight.reshape([-1, self.in_channels // self.groups, self.kernel_size])
        output = F.conv1d(
            x,
            weight=aggregate_weight,
            bias=None,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups * batch_size,
        )
        output = output.view(batch_size, self.out_channels, output.size(-1))
        output = output * filter_attention
        
        return output

    def _forward_impl_pw1x(self, x):
        channel_attention, filter_attention, _, _ = self.attention(x)
        x = x * channel_attention
        output = F.conv1d(
            x,
            weight=self.weight.squeeze(dim=0),
            bias=None,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )
        output = output * filter_attention
        return output

    def forward(self, x):
        return self._forward_impl(x)


class ODAttention(nn.Module):
    def __init__(self, channels):
        super(ODAttention, self).__init__()
        self.od_conv = ODConv1d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.gelu=nn.GELU()

    def forward(self, x):
        od_out = self.od_conv(x)
        out = self.conv(x)
        attention = self.gelu(od_out)
        return out*attention
    
if __name__ == "__main__":
    x = torch.randn([32, 48, 256])
    model = ODAttention(48)
    print(model(x).shape) #[32,48,256]
