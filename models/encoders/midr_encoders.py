import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear, Conv2d, BatchNorm1d, BatchNorm2d, PReLU, Dropout, Sequential, Module
from models.encoders.helpers import get_blocks, Flatten, bottleneck_IR, bottleneck_IR_SE, l2_norm

# Assuming you have the standard IR-SE50 model definition from the InsightFace/pSp repository
from models.encoders.helpers import get_blocks, bottleneck_IR, bottleneck_IR_SE
from models.hfp import HFP


class SEModule(nn.Module):
    """Squeeze-and-Excitation 模块"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        weight = self.fc(x)
        return x * weight

class IRSEBlock(nn.Module):
    """
    IRSE 倒残差块 (Inverted Residual with SE)
    - 扩展通道 (expand_ratio 倍)
    - Depthwise 卷积 (可选 stride)
    - 投影压缩回原通道数
    - SE 注意力
    """
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=4, use_se=True):
        super().__init__()
        hidden_dim = in_channels * expand_ratio
        self.use_shortcut = (stride == 1 and in_channels == out_channels)
        self.use_se = use_se

        layers = []
        # 1x1 扩张
        if expand_ratio != 1:
            layers.append(nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU6(inplace=True))

        # Depthwise 卷积
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True)
        ])

        # SE 模块
        if use_se:
            layers.append(SEModule(hidden_dim))

        # 1x1 投影
        layers.append(nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))

        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv(x)
        if self.use_shortcut:
            out += x
        return out

class IRSEFeatureExtractor(nn.Module):
    """从 [B,4,32,32] 提取 512 维特征向量"""
    def __init__(self, embedding_size=512, dropout=0.4):
        super().__init__()
        # Stem: 简单卷积，将 4 通道映射到 32 通道
        self.stem = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True)
        )

        # 四个 IRSE 块，逐步下采样和升维
        self.stage1 = IRSEBlock(32, 64, stride=2, expand_ratio=4)   # 32 -> 16
        self.stage2 = IRSEBlock(64, 128, stride=2, expand_ratio=4)  # 16 -> 8
        self.stage3 = IRSEBlock(128, 256, stride=1, expand_ratio=4) # 保持 8x8
        self.stage4 = IRSEBlock(256, 512, stride=2, expand_ratio=4) # 8 -> 4

        # 全局池化 + 输出头
        self.global_pool = nn.AdaptiveAvgPool2d(1)   # [B,512,1,1]
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(512, embedding_size)

        # 可选：输出前加 BN 和 ReLU（通常不需要）
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # x: [B, 4, 32, 32]
        x = self.stem(x)            # [B, 32, 32, 32]
        x = self.stage1(x)          # [B, 64, 16, 16]
        x = self.stage2(x)          # [B, 128, 8, 8]
        x = self.stage3(x)          # [B, 256, 8, 8]
        x = self.stage4(x)          # [B, 512, 4, 4]
        x = self.global_pool(x)     # [B, 512, 1, 1]
        x = torch.flatten(x, 1)     # [B, 512]
        x = self.dropout(x)
        x = self.fc(x)              # [B, 512]
        return x

class FrequenceEncoder(nn.Module):
    """
    Extracts high-level 3D spatial attribute features (f_attr) using an InsightFace backbone.
    """
    def __init__(self):
        super().__init__()
        
        # 1. Define the standard IR-SE50 architecture layers
        self.input_layer = nn.Sequential(nn.Conv2d(3, 64, (3, 3), 1, 1, bias=False), 
                                      nn.BatchNorm2d(64), 
                                      nn.PReLU(64))

        blocks = get_blocks(num_layers=50)

        self.stage1 = nn.Sequential(*[
            bottleneck_IR_SE(t.in_channel, t.depth, t.stride)
            for t in blocks[0]
        ])

        self.stage2 = nn.Sequential(*[
            bottleneck_IR_SE(t.in_channel, t.depth, t.stride)
            for t in blocks[1]
        ])

        self.stage3 = nn.Sequential(*[
            bottleneck_IR_SE(t.in_channel, t.depth, t.stride)
            for t in blocks[2]
        ])

        self.stage4 = nn.Sequential(*[
            bottleneck_IR_SE(t.in_channel, t.depth, t.stride)
            for t in blocks[3]
        ])

        self.hfp1 = HFP(in_channels=64, ratio=(0.25, 0.25), isdct=True)
        self.hfp2 = HFP(in_channels=128, ratio=(0.15, 0.15), isdct=True)    
                
        # 2. Load the official InsightFace pre-trained weights
        # self.load_state_dict(torch.load(model_path), strict=False)
        
    def forward(self, img):
        # Forward pass through the stem
        x0 = self.input_layer(img)
        
        x1 = self.stage1(x0)
        # hfp1 = self.hfp1(x1)   # ← 插入点1（高分辨率）

        x2 = self.stage2(x1)
        # hfp2 = self.hfp2(x2)   # ← 插入点2（高分辨率）

        x3 = self.stage3(x2)  # 不加DCT（避免过拟合+计算爆炸）
        x4 = self.stage4(x3)

        return {
            256: x0,
            128: x1,
            64: x2,
            32: x3,
            16: x4,
        }
        # ,{'hfp1': hfp1,
        #     'hfp2': hfp2,}
        # hfp1: [B, 256, 32, 32] hfp2: [B, 512, 16, 16] 

class _ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.PReLU(out_channels),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.PReLU(out_channels)
        )

    def forward(self, x):
        return self.block(x)

class _UpBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.PReLU(out_channels)
        )
        self.conv = _ConvBlock(out_channels + skip_channels, out_channels)

    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)
    
class FiLM(nn.Module):
    def __init__(self, cond_dim, feat_dim):
        super().__init__()
        self.gamma = nn.Linear(cond_dim, feat_dim)
        self.beta = nn.Linear(cond_dim, feat_dim)

    def forward(self, x, cond):
        # x: [B,C,H,W]
        # cond: [B,512]

        gamma = self.gamma(cond).unsqueeze(-1).unsqueeze(-1)
        beta = self.beta(cond).unsqueeze(-1).unsqueeze(-1)

        return x * (1 + gamma) + beta

class FrequenceUNetDecoder(nn.Module):
    """
    Decoder for FrequenceEncoder with partial skip links (x32/x64/x128 kept, x256 removed).
    """
    def __init__(self, out_channels=3, cond_dim=512):
        super().__init__()

        self.bottleneck = _ConvBlock(512, 512)
        self.up32 = _UpBlock(512, 256, 256)
        self.up64 = _UpBlock(256, 128, 128)
        self.up128 = _UpBlock(128, 64, 64)
        self.up256 = _UpBlock(64, 0, 32)
        self.out_conv = nn.Conv2d(32, out_channels, kernel_size=1)

        self.film16 = FiLM(cond_dim, 512)
        self.film32 = FiLM(cond_dim, 256)
        self.film64 = FiLM(cond_dim, 128)
        self.film128 = FiLM(cond_dim, 64)
        self.film256 = FiLM(cond_dim, 32)

    def forward(self, feats, cond_vec):
        x16 = feats[16]
        x32 = feats[32]
        x64 = feats[64]
        x128 = feats[128]

        # bottleneck
        x = self.bottleneck(x16)
        x = self.film16(x, cond_vec)

        x = self.up32(x, x32)
        x = self.film32(x, cond_vec)

        x = self.up64(x, x64)
        x = self.film64(x, cond_vec)

        x = self.up128(x, x128)
        x = self.film128(x, cond_vec)

        x = self.up256(x)
        x = self.film256(x, cond_vec)

        return self.out_conv(x)
class FrequenceUNet(nn.Module):
    """
    UNet wrapper using FrequenceEncoder and FrequenceUNetDecoder.
    """
    def __init__(self, out_channels=3):
        super().__init__()
        self.encoder = FrequenceEncoder()
        self.decoder = FrequenceUNetDecoder(out_channels=out_channels)

    def forward(self, img):
        feats = self.encoder(img)
        return self.decoder(feats)
    
# Import the standard IR-SE50 backbone from your pSp framework's encoder module
# Typically found in: models.encoders.model_irse import Backbone
from models.encoders.model_irse import Backbone

class Encoder_IRSE50(nn.Module):
    """
    Extracts the 3D spatial attribute canvas (f_attr) using the pSp IR-SE50 backbone.
    Intercepts the features before global pooling to maintain spatial dimensions.
    """
    def __init__(
        self,
        drop_ratio=0.4,
        affine=True,
        freeze_all=False,
        freeze_high_level=True,
        freeze_high_level_layers=4,
    ):
        super().__init__()
        
        self.input_layer = nn.Sequential(nn.Conv2d(3, 64, (3, 3), 1, 1, bias=False), 
                                      nn.BatchNorm2d(64), 
                                      nn.PReLU(64))
        blocks = get_blocks(num_layers=50)
        modules = []
        for block in blocks:
            for t in block:
                modules.append(bottleneck_IR_SE(t.in_channel, t.depth, t.stride))
        self.body = nn.Sequential(*modules)

        self.output_layer = Sequential(BatchNorm2d(512),
                                Dropout(drop_ratio),
                                Flatten(),
                                Linear(512 * 7 * 7, 512),
                                BatchNorm1d(512, affine=affine))
        
        self.TransformerPredictor = ChannelMaskedTransformer(channels=512, num_layers=4, nhead=8)

        self.freeze_layers(
            freeze_all=freeze_all,
            freeze_high_level=freeze_high_level,
            freeze_high_level_layers=freeze_high_level_layers,
        )

    def freeze_layers(self, freeze_all=False, freeze_high_level=True, freeze_high_level_layers=4):
        if freeze_all:
            for param in self.parameters():
                param.requires_grad = False
            return

        if freeze_high_level:
            freeze_high_level_layers = max(0, int(freeze_high_level_layers))
            for block_idx, block in enumerate(self.body.children()):
                if block_idx >= freeze_high_level_layers:
                    break
                for param in block.parameters():
                    param.requires_grad = False
        
    def extract_feats(self, x):
        # x = x[:, :, 35:223, 32:220].contiguous()  # Crop interesting region
        x = F.interpolate(x, size=(112, 112), mode='bilinear', align_corners=False)
        x = self.input_layer(x)
        x_feats = self.body(x)

        return x_feats
    
    def forward(self, x, F, featmap_y=None):
        f_hat = self.extract_feats(x)  # Extract spatial features before global pooling (保持空间维度)

        f_pre ,_ , mask = self.TransformerPredictor(f_hat, F[0], F[1], mask_ratio=0.5)  # 使用Transformer进行预测
        if self.training and featmap_y is not None:
            rec_loss = self.TransformerPredictor.reconstruction_loss(f_pre, featmap_y, mask)  # 计算重建损失（仅mask区域）
        else:
            rec_loss = None
        # print("f_pre shape:", f_pre.shape)  # 调试输出，检查形状是否正确

        Identity_emb_hat = self.output_layer(f_pre)  # 512-dim identity embedding (f_id_emb) 
        

        return Identity_emb_hat, rec_loss
    
class CrossAttentionBlock(nn.Module):
    def __init__(self, dim, nhead):
        super().__init__()

        self.self_attn = nn.MultiheadAttention(dim, nhead, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(dim, nhead, batch_first=True)

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim)
        )

    def forward(self, x, hfp):
        # self-attention
        x2, _ = self.self_attn(x, x, x)
        x = self.norm1(x + x2)

        # cross-attention（HFP引导🔥）
        x2, _ = self.cross_attn(x, hfp, hfp)
        x = self.norm2(x + x2)

        # FFN
        x2 = self.ffn(x)
        x = self.norm3(x + x2)

        return x
    
class ChannelMaskedTransformer(nn.Module):
    def __init__(self, channels=512, num_layers=4, nhead=8, group_size=8):
        super().__init__()

        self.channels = channels
        self.group_size = group_size

        # mask token
        self.mask_token = nn.Parameter(torch.zeros(1, channels, 1, 1))

        # HFP对齐（hfp1:64 -> 512, hfp2:128 -> 512）
        self.hfp1_proj = nn.Conv2d(64, channels, kernel_size=1)
        self.hfp2_proj = nn.Conv2d(128, channels, kernel_size=1)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            CrossAttentionBlock(channels, nhead)
            for _ in range(num_layers)
        ])

        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

        self.pos_embed = nn.Parameter(torch.randn(1, 49, channels))

    def fuse_hfp(self, hfp_64, hfp_128):
        hfp_64 = self.hfp1_proj(hfp_64)
        hfp_128 = self.hfp2_proj(hfp_128)
        hfp_64 = F.interpolate(hfp_64, size=hfp_128.shape[-2:], mode='bilinear', align_corners=False)

        hfp = hfp_64 + hfp_128
        return hfp

    def hfp_guided_channel_mask(self, x, hfp, mask_ratio):
        B, C, H, W = x.shape

        # 对齐尺寸
        hfp = F.interpolate(hfp, size=(H, W), mode='bilinear')

        # 相关性评分（identity相关🔥）
        score = (x * hfp).mean(dim=[2, 3])  # [B,C]

        _, idx = torch.sort(score, dim=1)

        num_mask = int(C * mask_ratio)

        mask = torch.ones(B, C, device=x.device)

        for b in range(B):
            mask[b, idx[b, :num_mask]] = 0

        return mask  # [B,C]

    def block_mask(self, mask, C):
        """
        mask: [B,C]
        """

        B = mask.shape[0]
        group_size = self.group_size
        num_groups = C // group_size

        mask_block = torch.ones_like(mask)

        for b in range(B):
            for g in range(num_groups):
                start = g * group_size
                end = start + group_size

                # 如果这一组里有被mask的，就整个mask🔥
                if (mask[b, start:end] == 0).any():
                    mask_block[b, start:end] = 0

        return mask_block
    
    def generate_mask(self, x, hfp, mask_ratio):
        B, C, H, W = x.shape

        # 1️⃣ HFP-guided mask
        mask = self.hfp_guided_channel_mask(x, hfp, mask_ratio)  # [B,C]

        # 2️⃣ block结构约束🔥
        mask = self.block_mask(mask, C)

        return mask.view(B, C, 1, 1)
    
    def forward(self, x, hfp_64, hfp_128, mask_ratio=0.5):
        """
        x: [B,512,H/16,W/16]
        """

        B, C, H, W = x.shape

        # 1️⃣ HFP融合
        hfp = self.fuse_hfp(hfp_64, hfp_128)

        # 2️⃣ mask（核心🔥）
        mask = self.generate_mask(x, hfp, mask_ratio)

        # 3️⃣ 应用mask
        x_masked = x * mask + self.mask_token * (1 - mask)

        # 4️⃣ flatten token
        x_flat = x_masked.flatten(2).permute(0, 2, 1)
        hfp_flat = hfp.flatten(2).permute(0, 2, 1)

        N = x_flat.shape[1]

        # 5️⃣ 位置编码
        # if self.pos_embed is None or self.pos_embed.shape[1] != N:
        #     self.pos_embed = nn.Parameter(torch.randn(1, N, C).to(x.device))

        x_flat = x_flat + self.pos_embed

        # 6️⃣ Transformer
        for blk in self.blocks:
            x_flat = blk(x_flat, hfp_flat)

        # 7️⃣ reshape
        x_trans = x_flat.permute(0, 2, 1).view(B, C, H, W)

        # 8️⃣ prediction
        pred = self.proj(x_trans)

        # 9️⃣ 只恢复mask区域🔥
        out = x * mask + pred * (1 - mask)

        return out, pred, mask
    
    def reconstruction_loss(self, pred, target, mask):
        return ((pred - target) ** 2 * (1 - mask)).mean()


    
class SpatialCLUB(nn.Module):
    """
    适用于 2D 特征图的 CLUB (Contrastive Log-ratio Upper Bound) 互信息估计器。
    强制在每个空间位置上最小化特征之间的互信息。
    """
    def __init__(self, x_channels=512, y_channels=512, hidden_size=256):
        super(SpatialCLUB, self).__init__()
        
        # 变分分布 q(Y|X) 的均值预测网络 (使用 1x1 卷积处理空间特征)
        self.p_mu = nn.Sequential(
            nn.Conv2d(x_channels, hidden_size, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(hidden_size, y_channels, kernel_size=1)
        )
        # 变分分布 q(Y|X) 的对数方差预测网络
        self.p_logvar = nn.Sequential(
            nn.Conv2d(x_channels, hidden_size, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(hidden_size, y_channels, kernel_size=1),
            nn.Tanh() # 限制方差范围，增加训练稳定性
        )

    def get_mu_logvar(self, x):
        mu = self.p_mu(x)
        logvar = self.p_logvar(x)
        return mu, logvar

    def normalize_features(self, x, y):
        # 【关键修复】提取一个统一的归一化函数
        # 确保训练估计器和计算 MI 损失时，数据的尺度是完全一致的
        x = F.normalize(x, p=2, dim=1)
        y = F.normalize(y, p=2, dim=1)
        return x, y

    def loglikeli(self, x, y):
        mu, logvar = self.get_mu_logvar(x)
        log_likelihood = -(mu - y)**2 / (2 * logvar.exp()) - 0.5 * logvar
        return log_likelihood.sum(dim=1).mean()

    def learning_loss(self, x, y):
        # 【关键修复】在更新 CLUB 自己之前，也要进行归一化！
        x, y = self.normalize_features(x, y)
        return -self.loglikeli(x, y)

    def forward(self, x, y):
        # 归一化特征
        x, y = self.normalize_features(x, y)
        
        mu, logvar = self.get_mu_logvar(x)
        
        sample_loglikeli = -(mu - y)**2 / (2 * logvar.exp()) - 0.5 * logvar
        
        B, C, H, W = y.shape
        y_flat = y.view(B, C, -1).transpose(1, 2).reshape(-1, C)
        idx = torch.randperm(y_flat.shape[0], device=y.device)
        y_shuffled_flat = y_flat[idx]
        y_shuffled = y_shuffled_flat.view(B, H*W, C).transpose(1, 2).view(B, C, H, W)
        
        random_loglikeli = -(mu - y_shuffled)**2 / (2 * logvar.exp()) - 0.5 * logvar
        
        mi_bound = (sample_loglikeli - random_loglikeli).sum(dim=1).mean()
        
        # 暂时注释掉 clamp，看看修正归一化后它还会不会掉到负数
        # 如果训练健康，这个值应该是一个比较小的正数 (例如 0.1 到 5.0 之间)
        # mi_bound = torch.clamp(mi_bound, min=0.0) 
        
        return mi_bound
 
if __name__ == "__main__":
    encoder = FrequenceEncoder()
    x = torch.randn(2, 3, 256, 256)  

    feats = encoder(x)
    print("输出特征维度：", {k: v.shape for k, v in feats.items()})
