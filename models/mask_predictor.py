import argparse
from pathlib import Path

import accelerate
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import torch.nn.functional as F

from datasets.inference_dataset import RealFakePairDataset
from models.hfp import HFP

from datasets.my_datasets import MegaFSCelebAPairDataset, SelfSwap
from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
from accelerate import Accelerator



class MaskPredictionLoss(nn.Module):
    """
    掩码预测损失函数：直接监督模型生成的掩码与混合时真实掩码的差异
    """
    def __init__(self, use_bce=False, use_cosine=False):
        super(MaskPredictionLoss, self).__init__()
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()
        self.cosine = nn.CosineSimilarity(dim=1)
        self.use_bce = use_bce
        self.use_cosine = use_cosine

    def forward(self, pred_mask_logits, gt_mask):
        """
        pred_mask_logits: 模型预测的掩码 logits [B, 512, 7, 7]
        gt_mask:   混合特征时使用的真实掩码标签 [B, 512, 7, 7]
        """
        if self.use_bce:
            weight = torch.where(gt_mask == 1, torch.tensor(1.0, device=gt_mask.device), torch.tensor(2.0, device=gt_mask.device))
            # 如果掩码是二值的，可以加上 BCE 损失
            loss = F.binary_cross_entropy_with_logits(
                    pred_mask_logits,
                    gt_mask,
                    weight=weight
                )
        elif self.use_cosine:
            # loss_mse = self.mse(pred_mask_logits, gt_mask)
            # loss_cosine = 1 - self.cosine(pred_mask_logits.flatten(1), gt_mask.flatten(1)).mean()
            pred_flat = pred_mask_logits.reshape(pred_mask_logits.size(0), -1)
            target_flat = gt_mask.reshape(gt_mask.size(0), -1)
            # 归一化
            pred_norm = F.normalize(pred_flat, p=2, dim=1)
            target_norm = F.normalize(target_flat, p=2, dim=1)
            # 余弦相似度矩阵 [B, B] ？这里只需要同一样本的对应行，使用逐元素点积
            cos_sim = (pred_norm * target_norm).sum(dim=1)  # [B]
            loss_cosine = (1 - cos_sim).mean()
            loss_l1 = self.l1(pred_mask_logits, gt_mask)
            loss = loss_l1 + loss_cosine
        else:
            loss = self.mse(pred_mask_logits, gt_mask)

        return loss


def build_image_transform(image_size=256):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])

class MaskGenerator(nn.Module):
    """
        mask_mode: "hard" or "soft"
        forward: f_f, f_r -> gt_mask  
        gt_mask: [B,4,32,32] 
    """
    def __init__(self, gate=0.5, mask_mode="hard"):
        super(MaskGenerator, self).__init__()
        self.gate = gate
        self.mask_mode = mask_mode

    def forward(self, f_f, f_r):
        assert self.mask_mode in ["hard", "soft"], "mask_mode must be 'hard' or 'soft'"
        if self.mask_mode == "hard":
            res = f_r - f_f
            mask = (res > self.gate).float()
        elif self.mask_mode == "soft":
            mask = (f_r - f_f).abs() 
    
        return mask

class TransformerMaskPredictor(nn.Module):
    """
        return: mask_logits, mask[0,1]
    """
    def __init__(
        self,
        in_channels=4,
        embed_dim=256,
        depth=6,
        num_heads=8,
        mlp_ratio=4.0
    ):
        super().__init__()

        self.embed = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=1
        )

        self.pos_embed = nn.Parameter(
            torch.randn(1, 32 * 32, embed_dim) * 0.02
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=depth
        )

        self.mask_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, in_channels)
        )

    def forward(self, latent):
        """
        latent:
            [B,4,32,32]
        """

        B, C, H, W = latent.shape

        x = self.embed(latent)

        x = x.flatten(2).transpose(1, 2)
        # [B,1024,d]

        x = x + self.pos_embed

        x = self.transformer(x)

        mask_logits = self.mask_head(x)
        # [B,1024,4]

        mask_logits = (
            mask_logits
            .transpose(1, 2)
            .reshape(B, C, H, W)
        )

        mask = torch.sigmoid(mask_logits) # 规范到 [0,1] 之间

        return mask_logits, mask

def build_train_loader(real_root, fake_root, batch_size, num_workers, image_size):
    dataset = SelfSwap(
        real_root=real_root,
        fake_root=fake_root,
        transform=build_image_transform(image_size),
        mode="train",
        ratio=0.9
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=num_workers)

def build_test_loader(real_root, fake_root, batch_size, num_workers, image_size):
    dataset = SelfSwap(
        real_root=real_root,
        fake_root=fake_root,
        transform=build_image_transform(image_size),
        mode="test",
        ratio=0.1
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=True, num_workers=num_workers)


def train_mask_predictor(real_root, fake_root, epochs=20, batch_size=32, num_workers=4,
                         image_size=112, lr=1e-4, weight_decay=1e-5,
                         output_path="mask_predictor_pretrained.pth",
                         hfp_ckpt=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = build_train_loader(real_root, fake_root, batch_size, num_workers, image_size)
    test_loader = build_test_loader(real_root, fake_root, batch_size, num_workers, image_size)

    # id_loss = IDLoss().to(device)
    # for param in id_loss.parameters():
    #     param.requires_grad = False
    # id_loss.eval()

    vae = AutoencoderKL.from_pretrained(
        "stabilityai/sd-vae-ft-mse"
    )
    for param in vae.parameters():
        param.requires_grad = False
    vae.eval()

    # hfp = HFP(in_channels=4, ratio=(0.25, 0.25), isdct=True).to(device)

    # if hfp_ckpt:
    #     checkpoint = torch.load(hfp_ckpt, map_location=device)
    #     if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
    #         checkpoint = checkpoint["state_dict"]
        # hfp.load_state_dict(checkpoint, strict=False)

    mixer = MaskGenerator(mask_mode="soft").to(device)
    generator = TransformerMaskPredictor(in_channels=4).to(device)
    criterion = MaskPredictionLoss()

    optimizer = optim.AdamW(generator.parameters(), lr=lr, weight_decay=weight_decay)
    lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    accelerator = accelerate.Accelerator()
    generator, optimizer, train_loader, test_loader, lr_scheduler, vae = accelerator.prepare(
        generator, optimizer, train_loader, test_loader, lr_scheduler, vae
    )

    output_path = Path(output_path)
    best_path = output_path.with_name(f"{output_path.stem}_best{output_path.suffix}")
    last_path = output_path.with_name(f"{output_path.stem}_last{output_path.suffix}")
    best_acc = float("-inf")

    generator.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for step, (real_img, fake_img, _) in enumerate(train_loader):
            with torch.no_grad():
                f_r = vae.encode(real_img).latent_dist.mode()
                f_f = vae.encode(fake_img).latent_dist.mode()

            gt_mask = mixer(f_f=f_f, f_r=f_r)
            # h_fp = hfp(f_f)            
            
            mask_logits, mask = generator(f_f)
            loss = criterion(mask_logits, gt_mask)
            accelerator.backward(loss)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()

            gt_mask_real = torch.zeros_like(gt_mask)
            mask_logits_real, _ = generator(f_r)
            loss_real = criterion(mask_logits_real, gt_mask_real)

            running_loss += (loss + loss_real).item()

            if (step + 1) % 100 == 0:
                print(
                    f"Epoch [{epoch + 1}/{epochs}], Step [{step + 1}/{len(train_loader)}], "
                    f"Mask Loss: {loss.item():.6f}, Real Loss: {loss_real.item():.6f}"
                )

        print(f"====== Epoch [{epoch + 1}] 结束，平均 Loss: {running_loss / len(train_loader):.6f} ======\n")
        test_loss = 0.0
        best_loss = float("inf")
        steps = 0
        for step, (real_img, fake_img, _) in enumerate(test_loader):
            real_img = real_img.to(device).float()
            fake_img = fake_img.to(device).float()

            with torch.no_grad():
                f_r = vae.encode(real_img).latent_dist.mode()
                f_f = vae.encode(fake_img).latent_dist.mode()
                # h_fp = hfp(f_f)
                gt_mask = mixer(f_f=f_f, f_r=f_r)

                mask_logits, mask = generator(f_f)
                test_loss += criterion(mask_logits, gt_mask).item()
            steps += 1
        current_loss = test_loss / max(steps, 1)
        print(f"test loss: {current_loss:.6f}")

        if accelerator.is_main_process:
            torch.save(accelerator.unwrap_model(generator).state_dict(), last_path)
            print(f"保存 last 到 {last_path}")
            if current_loss < best_loss:
                best_loss = current_loss
                torch.save(accelerator.unwrap_model(generator).state_dict(), best_path)
                print(f"保存 best 到 {best_path}")

    if accelerator.is_main_process:
        print(f"预测网络预训练完成，best: {best_path}, last: {last_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real_root", type=str, required=True, help="真实图像目录")
    parser.add_argument("--fake_root", type=str, required=True, help="伪造图像目录")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0)
    parser.add_argument("--output_path", type=str, default="mask_predictor_pretrained.pth")
    parser.add_argument("--hfp_ckpt", type=str, default=None, help="可选的 HFP 权重路径")
    args = parser.parse_args()

    train_mask_predictor(
        real_root=args.real_root,
        fake_root=args.fake_root,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        output_path=args.output_path,
        hfp_ckpt=args.hfp_ckpt,
    )

"""
PYTHONPATH=. python models/mask_predictor.py --real_root /home/xy/datasets/CelebA-HQ-img_aligned/ --fake_root /mnt/e/dataset/megafs_alinged --epochs 50 --batch_size 32 --image_size 112
"""