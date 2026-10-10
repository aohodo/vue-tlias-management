import torch
import torch.nn as nn
from .ODConv1d import ODAttention
from .WaveletBlcok import GatedDWTAConv1d
from .EEGMambaBlock import BidirectionalMambaBlock
from .retention import MultiScaleRetention


from performer_pytorch import Performer

class PerformerRetNet(nn.Module):
    def __init__(self, hidden_dim, heads, depth,dim_head):
        super(PerformerRetNet, self).__init__()
        self.performer = Performer(dim=hidden_dim, heads=heads, depth=depth,dim_head=dim_head)

    def forward(self, x):
        return self.performer(x)
    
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
    
class DownSample(nn.Module):
    def __init__(self, channels):
        super(DownSample, self).__init__()
        self.body = nn.Conv1d(
            channels, channels * 2, kernel_size=3, stride=2, padding=1, bias=False
        )

    def forward(self, x):
        return self.body(x)


class UpSample(nn.Module):
    def __init__(self, channels):
        super(UpSample, self).__init__()
        self.body = nn.ConvTranspose1d(
            channels,
            channels // 2,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
        )

    def forward(self, x):
        return self.body(x)


class Owari(nn.Module):
    """
    Our Models
    """

    def __init__(self, in_channels):
        super(Owari, self).__init__()
        self.channels = [16, 32, 64, 128]  ##通道变化,后期要通道翻倍，先留着
        self.heads = [1, 2, 4, 8]
        # self.heads = [1, 1, 1, 1]
        self.expansion_factor = 2.66
   
        ###  初始卷积
        self.embed_conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=self.channels[0],
            kernel_size=3,
            padding=1,
            bias=False,
        )

        #### 下级编码卷积
        self.encoder1 = GatedDWTAConv1d(
            channels=self.channels[0],
            num_heads=self.heads[0],
            expansion_factor=self.expansion_factor,
        )
        self.downsample1 = DownSample(channels=self.channels[0])  ##
        self.encoder2 = GatedDWTAConv1d(
            channels=self.channels[1],
            num_heads=self.heads[1],
            expansion_factor=self.expansion_factor,
        )  ##32
        self.downsample2 = DownSample(channels=self.channels[1])  ## 64
        self.encoder3 = GatedDWTAConv1d(
            channels=self.channels[2],
            num_heads=self.heads[2],
            expansion_factor=self.expansion_factor,
        )  ##32
        self.downsample3 = DownSample(channels=self.channels[2])  ## 64
        self.encoder4 = GatedDWTAConv1d(
            channels=self.channels[3],
            num_heads=self.heads[3],
            expansion_factor=self.expansion_factor,
        )  ##32
        # self.encoder4=RetNet(1,64,512,8)
        # self.encoder4 = PerformerRetNet(hidden_dim=128, heads=4, depth=6)

        #### 中间层
        # self.bimamba = BidirectionalMambaBlock(
        #     channels=self.channels[3]
        # )  ##Mamba中间层要变形
        self.skip1 = ODAttention(channels=self.channels[2])
        self.skip2 = ODAttention(channels=self.channels[1])
        self.skip3 = ODAttention(channels=self.channels[0])
    
        ### 解码层
        self.upsample1 = UpSample(channels=self.channels[3])  ## 32 32+32=64
        self.reduction1 = nn.Conv1d(
            in_channels=self.channels[3],
            out_channels=self.channels[2],
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.decoder1 = GatedDWTAConv1d(
            channels=self.channels[2],
            num_heads=self.heads[2],
            expansion_factor=self.expansion_factor,
        )
        self.upsample2 = UpSample(channels=self.channels[2])  ## 32 32+32=64
        self.reduction2 = nn.Conv1d(
            in_channels=self.channels[2],
            out_channels=self.channels[1],
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.decoder2 = GatedDWTAConv1d(
            channels=self.channels[1],
            num_heads=self.heads[1],
            expansion_factor=self.expansion_factor,
        )
        self.upsample3 = UpSample(channels=self.channels[1])  ## 32 32+32=64
        self.decoder3 = GatedDWTAConv1d(
            channels=self.channels[1],
            num_heads=self.heads[0],
            expansion_factor=self.expansion_factor,
        )

        self.refinement = nn.Sequential(
            *[
                GatedDWTAConv1d(
                    channels=self.channels[1],
                    num_heads=self.heads[0],
                    expansion_factor=self.expansion_factor,
                )
                for _ in range(4)
            ]
        )  ##增强细节
        self.out_conv=nn.Conv1d(in_channels=self.channels[1],out_channels=in_channels,kernel_size=3,stride=1,padding=1)

    def forward(self, x):
        """
        expect x_shape=[b,c,s]
        """
        x = self.embed_conv(x)  # [b,16,s]

        # 编码器部分
        out_enc1 = self.encoder1(x) + x  # 残差连接
        out_down1 = self.downsample1(out_enc1)
        
        out_enc2 = self.encoder2(out_down1) + out_down1  # 残差连接
        out_down2 = self.downsample2(out_enc2)
        out_enc3 = self.encoder3(out_down2) + out_down2  # 残差连接
        out_down3 = self.downsample3(out_enc3)
        out_enc4 = self.encoder4(out_down3) + out_down3  # 残差连接

        # 解码器部分
        out_up1 = self.upsample1(out_enc4)
        out_skip1 = self.skip1(out_enc3)
        out_dec1 = self.decoder1(
            self.reduction1(torch.concat([out_up1, out_skip1], dim=1))
        ) + out_up1  # 残差连接

        out_up2 = self.upsample2(out_dec1)
        out_skip2 = self.skip2(out_enc2)
        out_dec2 = self.decoder2(
            self.reduction2(torch.concat([out_up2, out_skip2], dim=1))
        ) + out_up2  # 残差连接

        out_up3 = self.upsample3(out_dec2)
        out_skip3 = self.skip3(out_enc1)
        out_dec3 = self.decoder3(
            torch.concat([out_up3, out_skip3], dim=1)
        )  # 残差连接

        # 细节增强和输出
        fr = self.refinement(out_dec3)
        out = self.out_conv(fr)

        return out

class LightweightOwari(nn.Module):
    """
    Lightweight version of the Owari model with only 2 encoder-decoder layers.
    """
    def __init__(self, in_channels):
        super(LightweightOwari, self).__init__()
        self.channels = [16, 32]  # Reduced channel list to 2 layers
        self.heads = [1, 2]  # Corresponding heads for attention mechanisms
        self.expansion_factor = 2.66  # Keep the same expansion factor

        ### 初始卷积
        self.embed_conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=self.channels[0],
            kernel_size=3,
            padding=1,
            bias=False,
        )

        ### 编码器部分
        self.encoder1 = GatedDWTAConv1d(
            channels=self.channels[0],
            num_heads=self.heads[0],
            expansion_factor=self.expansion_factor,
        )
        self.downsample1 = DownSample(channels=self.channels[0])  # Downsample after encoder1

        self.encoder2 = GatedDWTAConv1d(
            channels=self.channels[1],
            num_heads=self.heads[1],
            expansion_factor=self.expansion_factor,
        )  # Second encoder layer

        ### 解码器部分
        self.upsample1 = UpSample(channels=self.channels[1])  # Upsample after encoder2
        self.reduction1 = nn.Conv1d(
            in_channels=self.channels[1],  # Concatenation of upsampled and skip connection
            out_channels=self.channels[0],
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.decoder1 = GatedDWTAConv1d(
            channels=self.channels[0],
            num_heads=self.heads[0],
            expansion_factor=self.expansion_factor,
        )  # Decoder layer

        ### 细节增强和输出
        self.refinement = nn.Sequential(
            GatedDWTAConv1d(
                channels=self.channels[0],
                num_heads=self.heads[0],
                expansion_factor=self.expansion_factor,
            )
        )  # Single refinement layer
        self.out_conv = nn.Conv1d(
            in_channels=self.channels[0],
            out_channels=in_channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )

    def forward(self, x):
        """
        Forward pass of the lightweight model.
        Expect x_shape=[b, c, s]
        """
        x = self.embed_conv(x)  # [b, 16, s]

        ### 编码器部分
        out_enc1 = self.encoder1(x) + x  # Residual connection
        out_down1 = self.downsample1(out_enc1)

        out_enc2 = self.encoder2(out_down1) + out_down1  # Residual connection

        ### 解码器部分
        out_up1 = self.upsample1(out_enc2)
        out_dec1 = self.decoder1(
            self.reduction1(torch.concat([out_up1, out_enc1], dim=1))
        ) + out_up1  # Residual connection

        ### 细节增强和输出
        fr = self.refinement(out_dec1)
        out = self.out_conv(fr)

        return out