"""
This file defines the core research contribution
"""
import cv2
import matplotlib
import numpy as np

matplotlib.use('Agg')
import math

import torch
from torch import cosine_embedding_loss, nn
import torch.nn.functional as F
from torch.cuda.amp import autocast
from models.encoders import psp_encoders
from models.stylegan2.model import Generator
from configs.paths_config import model_paths
from options.train_options import TrainOptions
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics import MeanMetric
from models.encoders.midr_encoders import Encoder_IRSE50, FrequenceEncoder, FrequenceUNetDecoder, IRSEFeatureExtractor
from models.dtransfer import DenoisingIdentityFusionUNet, DynamicMap2Style
from models.mask_predictor import TransformerMaskPredictor
from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL


def get_keys(d, name):
    if 'state_dict' in d:
        d = d['state_dict']
    d_filt = {k[len(name) + 1:]: v for k, v in d.items() if k[:len(name)] == name}
    return d_filt

class UpsampleBlock(nn.Module):
    def __init__(self, channels):
        super(UpsampleBlock, self).__init__()
        # 保持通道数不变：输入和输出通道都是 channels
        # kernel_size=3, padding=1 保证卷积后尺寸不缩水
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.LeakyReLU(0.2, inplace=False)

    def forward(self, x):
        # 1. 纯数学放大：使用双线性插值将长宽放大 2 倍
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        
        # 2. 特征融合：通过卷积层让网络学习如何平滑放大后的特征
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        
        return x

class FiLM(nn.Module):
    def __init__(self):
        super(FiLM, self).__init__()
        self.gamma = nn.ModuleDict()
        self.beta = nn.ModuleDict()
        self.align = nn.ModuleDict()

        self.inject_resulution = [8, 16, 32]
        self.in_channel_map = {
            8: 512,
            16: 512,
            32: 256
        }

        for res in self.inject_resulution:
            self.align[str(res)] = nn.Sequential(
                nn.Conv2d(self.in_channel_map[res], 512, kernel_size=3, padding=1),
                nn.LeakyReLU(0.2)
            )

            self.gamma[str(res)] = nn.Sequential(
                nn.Conv2d(512, 512, kernel_size=3, padding=1),
                nn.LeakyReLU(0.2),
                nn.Conv2d(512, 512, kernel_size=1)
            )
            self.beta[str(res)] = nn.Sequential(
                nn.Conv2d(512, 512, kernel_size=3, padding=1),
                nn.LeakyReLU(0.2),
                nn.Conv2d(512, 512, kernel_size=1)
            )
                
    def forward(self, x, cond, res):
        cond = self.align[str(res)](cond)

        gamma = self.gamma[str(res)](cond)
        beta = self.beta[str(res)](cond)

        return x * (1 + 0.1 * gamma) + 0.1 * beta

class DoubleConv(nn.Module):
    """(卷积 -> BN -> ReLU) 重复两次"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class FeatureRecoveryUNet(nn.Module):
    def __init__(self, in_channels=4, out_channels=4, init_features=32):
        super().__init__()

        # 编码器 (下采样)
        self.enc1 = DoubleConv(in_channels, init_features)          # 32x32
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)          # 16x16

        self.enc2 = DoubleConv(init_features, init_features * 2)    # 16x16
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)          # 8x8

        self.enc3 = DoubleConv(init_features * 2, init_features * 4) # 8x8
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)          # 4x4

        # 瓶颈层
        self.bottleneck = DoubleConv(init_features * 4, init_features * 8)  # 4x4

        # 解码器 (上采样 + 跳跃连接)
        self.up1 = nn.ConvTranspose2d(init_features * 8, init_features * 4, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(init_features * 8, init_features * 4)  # 输入为拼接后的通道数

        self.up2 = nn.ConvTranspose2d(init_features * 4, init_features * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(init_features * 4, init_features * 2)

        self.up3 = nn.ConvTranspose2d(init_features * 2, init_features, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(init_features * 2, init_features)

        # 输出层
        self.out_conv = nn.Conv2d(init_features, out_channels, kernel_size=1)

    def forward(self, x):
        # 编码器
        enc1 = self.enc1(x)           # [B, 32, 32, 32]
        enc2 = self.enc2(self.pool1(enc1))  # [B, 64, 16, 16]
        enc3 = self.enc3(self.pool2(enc2))  # [B, 128, 8, 8]
        bottle = self.bottleneck(self.pool3(enc3))  # [B, 256, 4, 4]

        # 解码器 + 跳跃连接
        dec1 = self.up1(bottle)               # [B, 128, 8, 8]
        dec1 = torch.cat([dec1, enc3], dim=1) # [B, 256, 8, 8]
        dec1 = self.dec1(dec1)                # [B, 128, 8, 8]

        dec2 = self.up2(dec1)                 # [B, 64, 16, 16]
        dec2 = torch.cat([dec2, enc2], dim=1) # [B, 128, 16, 16]
        dec2 = self.dec2(dec2)                # [B, 64, 16, 16]

        dec3 = self.up3(dec2)                 # [B, 32, 32, 32]
        dec3 = torch.cat([dec3, enc1], dim=1) # [B, 64, 32, 32]
        dec3 = self.dec3(dec3)                # [B, 32, 32, 32]

        out = self.out_conv(dec3)             # [B, 4, 32, 32]
        return out
    
class VAEEncoder(nn.Module):

    def __init__(self):
        super().__init__()

        vae = AutoencoderKL.from_pretrained(
            "stabilityai/sd-vae-ft-mse"
        )

        self.encoder = vae.encoder
        self.quant_conv = vae.quant_conv

    def forward(self, x):

        h = self.encoder(x)

        moments = self.quant_conv(h)

        mean, logvar = torch.chunk(
            moments,
            2,
            dim=1
        )

        return mean

class midr(nn.Module):

    def __init__(self, opts, feature_channels=512, id_dim=512):
        super(midr, self).__init__()
        self.set_opts(opts)
        # compute number of style inputs based on the output resolution
        self.opts.n_styles = int(math.log(self.opts.output_size, 2)) * 2 - 2
        # Define architecture
        # self.encoder = self.set_encoder()
        self.latent_avg = None
        self.decoder = FrequenceUNetDecoder()
        # if not self.opts.train_decoder:
        #     self.decoder.eval() # 切换到评估模式
        #     for param in self.decoder.parameters():
        #         param.requires_grad = False
        # self.face_pool = torch.nn.AdaptiveAvgPool2d((256, 256))
        # Load weights if needed
        self.mask_predictor = TransformerMaskPredictor()
        self.mask_predictor.load_state_dict(torch.load("mask_predictor_pretrained_best.pth", map_location='cpu'))
        for param in self.mask_predictor.parameters():
            param.requires_grad = False
        
        # self.id_encoder = Encoder_IRSE50()
        self.attr_encoder = FrequenceEncoder()

        self.softmax = nn.Softmax(dim=1)
        self.FeatureRecoveryUNet = FeatureRecoveryUNet()
        self.id_extractor = IRSEFeatureExtractor()

        self.load_weights()

    def load_weights(self):
        if self.opts.checkpoint_path is not None:
            print('Loading midr from checkpoint: {}'.format(self.opts.checkpoint_path))
            ckpt = torch.load(self.opts.checkpoint_path, map_location='cpu')

            if 'state_dict' in ckpt:
                # 先尝试非严格加载，这样能容许新增的模块（如 TransformerPredictor）
                try:
                    result = self.load_state_dict(ckpt['state_dict'], strict=False)
                    # 如果有缺失或多余的键，打印警告但不中断
                    if result.missing_keys:
                        print(f"[WARN] Missing keys in checkpoint: {len(result.missing_keys)} keys")
                        for key in result.missing_keys[:5]:
                            print(f"  - {key}")
                        if len(result.missing_keys) > 5:
                            print(f"  ... and {len(result.missing_keys) - 5} more")
                    if result.unexpected_keys:
                        print(f"[WARN] Unexpected keys in checkpoint: {len(result.unexpected_keys)} keys")
                        for key in result.unexpected_keys[:5]:
                            print(f"  - {key}")
                        if len(result.unexpected_keys) > 5:
                            print(f"  ... and {len(result.unexpected_keys) - 5} more")
                except Exception as e:
                    print(f"[ERROR] Failed to load checkpoint: {e}")
                    raise
                return
            
            # 1. 加载所有子模块的权重 (使用 strict=False 可以在网络微调时更灵活，容许新模块权重缺失)
            self.id_encoder.load_state_dict(get_keys(ckpt, 'id_encoder'), strict=False)
            self.attr_encoder.load_state_dict(get_keys(ckpt, 'attr_encoder'), strict=False)
            self.decoder.load_state_dict(get_keys(ckpt, 'decoder'), strict=False)
        else:
            print('Loading base encoders weights from irse50!')
            encoder_ckpt = torch.load(model_paths['ir_se50'], map_location='cpu')
            
            # 如果输入不是标准的 RGB 图像，去掉第一层的权重
            if self.opts.label_nc != 0:
                encoder_ckpt = {k: v for k, v in encoder_ckpt.items() if "input_layer" not in k}
            
            # 2. 从预训练的 IRSE50 初始化你的编码器
            # 注意：如果 id_encoder 也是基于 IRSE 架构的，这里可以这样加载。
            # self.id_encoder.load_state_dict(encoder_ckpt, strict=False)
            # 因为你的 attr_encoder 是 AttributeEncoder_IRSE50，也应该用 irse50 预训练权重初始化特征提取部分
            self.attr_encoder.load_state_dict(encoder_ckpt, strict=False)


    def set_opts(self, opts):
        self.opts = opts

    def forward(self, fake_img, featmap_fake, featmap_y=None, featvec_y=None, resize=True):
            """
            Forward pass executing the domain transfer and decoupling.
            """
            # print("输入图像维度：", fake_img.shape)  # 调试输出，检查输入图像的形状是否正确
            # print("目标图像维度：", real_img.shape if real_img is not None else "None")  # 调试输出，检查目标图像的形状是否正确

            # Shape: [Batch, 512]
            f_attr = self.attr_encoder(fake_img)
            # Shape: [Batch, 512, 16, 16] 
            # hfp_features = [f_attr[1]["hfp1"], f_attr[1]["hfp2"]]

            mask = 1 - self.softmax(self.mask_predictor(featmap_fake)[0] * 1e4)
            f_rec = self.FeatureRecoveryUNet(featmap_fake * mask)
            f_id_fake = self.id_extractor(f_rec)


            # f_id_fake, rec_loss = self.id_encoder(fake_img, hfp_features, featmap_y)
            rec_loss = F.mse_loss(f_rec, featmap_y) if featmap_y is not None else torch.tensor(0.0, device=f_rec.device)
            
            images = self.decoder(f_attr, f_id_fake)

            if featvec_y is not None:
                feat_loss = 1 - F.cosine_similarity(
                    F.normalize(f_id_fake, p=2, dim=1),
                    F.normalize(featvec_y, p=2, dim=1),
                    dim=1
                ).mean()

                return {
                    "images": images, 
                    "f_attr": f_attr, 
                    "feat_loss": feat_loss, 
                    "rec_loss": rec_loss,
                    "f_id_fake": f_id_fake,
                    "f_id_real": featvec_y,
                }
            else:
                return {
                    "images": images, 
                    # "f_real_predict": f_real_predict, 
                    "f_attr": f_attr, 
                    "f_id_fake": f_id_fake, 
                    "f_id_real": featvec_y,
                }
# 可通行性测试
if __name__ == '__main__':
    opts = TrainOptions().parse()

    opts.encoder_type = 'GradualStyleEncoder'
    opts.output_size = 256
    opts.start_from_latent_avg = False
    opts.learn_in_w = False
    opts.label_nc = 0
    opts.checkpoint_path = None
    opts.stylegan_weights = 'dummy'
    opts.device = 'cpu'


    # Override load_weights to skip
    def dummy_load_weights(self):
        print("Skipping real weight loading.")


    midr.load_weights = dummy_load_weights

    # Instantiate
    model = midr(opts).cuda()

    # Manually set latent_avg
    n_styles = int(math.log(opts.output_size, 2)) * 2 - 2  # 14
    model.latent_avg = torch.randn(n_styles, 512).cuda()

    # Create dummy inputs
    x = torch.randn(2, 3, 112, 112).cuda()
    y = torch.randn(2, 3, 112, 112).cuda()

    # Forward pass
    with torch.no_grad():
        output = model(x, y)

    images = output["images"]
    feat_loss = output["feat_loss"]
    f_attr = output["f_attr"][0][32]


    print("✅ Forward success!")
    print("images shape:", images.shape)  # [1, 3, 256, 256]
    print("f_attr shape:", f_attr.shape)  # [1, 512, 16, 16]
    print("feat_loss:", feat_loss.item())