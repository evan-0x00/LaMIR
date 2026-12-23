import math

from cv2 import log
import torch
import torch.nn as nn
import torch.nn.functional as F

class AdaIN(nn.Module):
    """
    Adaptive Instance Normalization Layer.
    Styles a spatial feature map using a 1D identity vector.
    """
    def __init__(self, in_channels, id_dim):
        super().__init__()
        # InstanceNorm without learnable affine parameters (we generate them instead)
        self.norm = nn.InstanceNorm2d(in_channels, affine=False)
        # Linear layer to predict scale (gamma) and shift (beta) from f_id
        self.fc = nn.Linear(id_dim, in_channels * 2)
        
        # Initialize linear layer so that initial transform is near-identity
        self.fc.bias.data[:in_channels] = 1.0  # gamma defaults to 1
        self.fc.bias.data[in_channels:] = 0.0  # beta defaults to 0

    def forward(self, x, f_id):
        # Generate scale and shift from the 1D identity vector
        h = self.fc(f_id)
        
        # Reshape to [Batch, Channels, 1, 1] for spatial broadcasting
        h = h.view(h.size(0), h.size(1), 1, 1)
        gamma, beta = torch.chunk(h, chunks=2, dim=1)
        
        # Apply normalization and style injection
        return gamma * self.norm(x) + beta

class AdaINResBlock(nn.Module):
    """
    A Residual Block equipped with AdaIN for identity injection.
    """
    def __init__(self, channels, id_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, padding_mode='reflect')
        self.adain1 = AdaIN(channels, id_dim)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, padding_mode='reflect')
        self.adain2 = AdaIN(channels, id_dim)

    def forward(self, x, f_id):
        residual = x
        
        out = self.conv1(x)
        out = self.adain1(out, f_id)
        out = self.act(out)
        
        out = self.conv2(out)
        out = self.adain2(out, f_id)
        
        return self.act(out + residual)

class DownsampleBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, padding_mode='reflect'),
            nn.InstanceNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True)
        )
    def forward(self, x):
        return self.block(x)

class UpsampleAdaINBlock(nn.Module):
    def __init__(self, in_channels, out_channels, id_dim):
        super().__init__()
        # Reduce channels after concatenating skip connection
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, padding_mode='reflect')
        # Inject identity into the fused features
        self.adain_res = AdaINResBlock(out_channels, id_dim)

    def forward(self, x, skip, f_id):
        # Bilinear upsampling to avoid checkerboard artifacts
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        # Concatenate spatial skip connection from the encoder
        x = torch.cat([x, skip], dim=1)
        
        x = self.conv(x)
        x = self.adain_res(x, f_id)
        return x

class CBAMBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        # --- 通道注意力 (Channel Attention) ---
        # reduction 最小不能让隐层通道数小于1
        mid_channels = max(1, channels // reduction) 
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, mid_channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, channels, 1, bias=False)
        )
        self.sigmoid_channel = nn.Sigmoid()
        
        # --- 空间注意力 (Spatial Attention) ---
        self.conv_spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid_spatial = nn.Sigmoid()

    def forward(self, x):
        # 通道注意力前向传播
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        channel_weight = self.sigmoid_channel(avg_out + max_out)
        out = x * channel_weight
        
        # 空间注意力前向传播
        avg_pool_sp = torch.mean(out, dim=1, keepdim=True)
        max_pool_sp, _ = torch.max(out, dim=1, keepdim=True)
        sp_in = torch.cat([avg_pool_sp, max_pool_sp], dim=1)
        spatial_weight = self.sigmoid_spatial(self.conv_spatial(sp_in))
        
        return out * spatial_weight

class DenoisingIdentityFusionUNet(nn.Module):
    """
    IDEAL Framework U-Net: Operates as a spatial denoising engine.
    Predicts the deepfake artifacts (epsilon) and subtracts them from the input.
    *Enhanced with CBAM Attention at every encoder and decoder stage.*
    """
    def __init__(self, feature_channels=256, base_filters=64, id_dim=512):
        super().__init__()
        
        # --- Encoder ---
        self.enc1 = nn.Sequential(
            nn.Conv2d(feature_channels, base_filters, kernel_size=3, padding=1, padding_mode='reflect'),
            nn.LeakyReLU(0.2, inplace=True)
        ) 
        self.attn1 = CBAMBlock(base_filters) # 加入注意力

        self.enc2 = DownsampleBlock(base_filters, base_filters * 2) 
        self.attn2 = CBAMBlock(base_filters * 2)

        self.enc3 = DownsampleBlock(base_filters * 2, base_filters * 4) 
        self.attn3 = CBAMBlock(base_filters * 4)

        self.enc4 = DownsampleBlock(base_filters * 4, base_filters * 8) 
        self.attn4 = CBAMBlock(base_filters * 8)
        
        # --- Bottleneck ---
        self.bottleneck = AdaINResBlock(base_filters * 8, id_dim)
        # 瓶颈层也可以加一个注意力，巩固全局语义
        self.attn_bot = CBAMBlock(base_filters * 8)
        
        # --- Decoder ---
        self.dec4 = UpsampleAdaINBlock(base_filters * 8 + base_filters * 4, base_filters * 4,  id_dim)
        self.attn_dec4 = CBAMBlock(base_filters * 4)

        self.dec3 = UpsampleAdaINBlock(base_filters * 4 + base_filters * 2, base_filters * 2, id_dim)
        self.attn_dec3 = CBAMBlock(base_filters * 2)

        self.dec2 = UpsampleAdaINBlock(base_filters * 2 + base_filters, base_filters, id_dim)
        self.attn_dec2 = CBAMBlock(base_filters)
        
        # --- Artifact Predictor ---
        self.epsilon_conv = nn.Conv2d(base_filters, feature_channels, kernel_size=3, padding=1, padding_mode='reflect')

        # --- Variational Predictors ---
        self.mu_conv = nn.Conv2d(base_filters, feature_channels, kernel_size=3, padding=1, padding_mode='reflect') 
        self.logvar_conv = nn.Conv2d(base_filters, feature_channels, kernel_size=3, padding=1, padding_mode='reflect')
        nn.init.constant_(self.logvar_conv.bias, -3.0)
        
    def forward(self, f_id_fake, f_attr):
        # 1. Encoding
        e1 = self.attn1(self.enc1(f_id_fake))
        e2 = self.attn2(self.enc2(e1))
        e3 = self.attn3(self.enc3(e2))
        e4 = self.attn4(self.enc4(e3))
        
        # 2. Bottleneck Fusion
        b = self.bottleneck(e4, f_attr)
        b = self.attn_bot(b)
        
        # 3. Decoding (Fused with skip connections)
        d4 = self.attn_dec4(self.dec4(b, e3, f_attr))
        d3 = self.attn_dec3(self.dec3(d4, e2, f_attr))
        d2 = self.attn_dec2(self.dec2(d3, e1, f_attr))
        
        # 4. mu & logvar predict
        # f_real_predict = self.epsilon_conv(d2)
        mu = self.mu_conv(d2)
        logvar = self.logvar_conv(d2)

        # 5. Reparameterization trick : z = mu + sigma * epsilon
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
        else:
            z = mu  # 推理阶段直接使用均值

        # return f_real_predict, e4
        return z, mu, logvar, e4
    
class DynamicMap2Style(nn.Module):
    """
    自适应分辨率的极致性能版 Map2Style。
    根据 output_size 动态计算 n_styles，并自动分配到多尺度分支中。
    """
    def __init__(self, n_styles, in_channels=1024):
        super().__init__()
        
        # 1. 潜空间层数
        self.n_styles = n_styles
        
        # 2. 动态分配每种尺度的层数 (经典分配策略)
        # Coarse 负责前 5 层 (0~4)
        self.coarse_styles = min(5, self.n_styles) 
        # Medium 负责接下来的 4 层 (5~8)
        self.medium_styles = min(4, max(0, self.n_styles - self.coarse_styles))
        # Fine 负责剩余的所有层 (例如 1024x1024 时为 9 层，256x256 时为 5 层)
        self.fine_styles = max(0, self.n_styles - self.coarse_styles - self.medium_styles)

        # ==========================================
        # Coarse Branch (全局结构)
        # ==========================================
        self.coarse_conv = nn.Sequential(
            nn.Conv2d(in_channels, 1024, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(1024, 512, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool2d(2) # [Batch, 512, 2, 2]
        )
        self.coarse_linear = nn.Linear(512 * 2 * 2, 512 * self.coarse_styles)
        
        # ==========================================
        # Medium Branch (五官细节)
        # ==========================================
        self.medium_conv = nn.Sequential(
            nn.Conv2d(in_channels, 512, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool2d(4) # [Batch, 512, 4, 4]
        )
        self.medium_linear = nn.Linear(512 * 4 * 4, 512 * self.medium_styles)
        
        # ==========================================
        # Fine Branch (动态高频微观纹理)
        # ==========================================
        self.fine_conv = nn.Sequential(
            nn.Conv2d(in_channels, 512, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool2d(8) # [Batch, 512, 8, 8]
        )
        self.fine_linear = nn.Linear(512 * 8 * 8, 512 * self.fine_styles)

    def forward(self, f_real_predict):
        batch_size = f_real_predict.size(0)
        
        # 1. 提取并展平特征
        coarse_feat = self.coarse_conv(f_real_predict).view(batch_size, -1)
        medium_feat = self.medium_conv(f_real_predict).view(batch_size, -1)
        fine_feat = self.fine_conv(f_real_predict).view(batch_size, -1)
        
        # 2. 线性投影为动态数量的 W 向量
        delta_w_coarse = self.coarse_linear(coarse_feat).view(batch_size, self.coarse_styles, 512)
        delta_w_medium = self.medium_linear(medium_feat).view(batch_size, self.medium_styles, 512)
        delta_w_fine = self.fine_linear(fine_feat).view(batch_size, self.fine_styles, 512)
        
        # 3. 拼接所有向量，输出维度为 [Batch, n_styles, 512]
        delta_w = torch.cat([delta_w_coarse, delta_w_medium, delta_w_fine], dim=1)
        
        return delta_w

if __name__ == "__main__":
    # Simple test to verify the architecture
    model = DenoisingIdentityFusionUNet(feature_channels=512, base_filters=64, id_dim=512)
    dummy_spatial = torch.randn(1, 512, 16, 16)  # Simulating pSp's intermediate spatial features
    dummy_id = torch.randn(1, 512)               # Simulating the identity embedding from InsightFace
    f_real_predict, bottleneck_features = model(dummy_spatial, dummy_id)
    print("f_real_predict shape:", f_real_predict.shape)
    print("bottleneck_features shape:", bottleneck_features.shape)