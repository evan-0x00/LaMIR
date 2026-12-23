import os
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image, ImageDraw, ImageFont
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.fid import FrechetInceptionDistance
from tqdm import tqdm
from torchvision.transforms.functional import to_pil_image

from models.midr import midr
from criteria.id_loss import IDLoss

from datasets.my_datasets import CDFFramePairImageDataset, CelebDFAlignedDataset, ConcatTripletDataset, MegaFSCelebAPairDataset, MegaFSCelebASubfolderPairDataset, VGGCBASimFramePairDataset
from datasets.inference_dataset import CDFVFramePairs

def get_transforms():
    """定义图像变换，需与训练时严格一致"""
    return transforms.Compose([
        transforms.Resize((256, 256)), 
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]) 
    ])

def denorm(images):
    return ((images + 1.0) / 2.0).clamp(0.0, 1.0)

def make_labeled_triplet(fake_img, real_img, output_img, labels=("fake", "real", "output")):
    fake_pil = to_pil_image(denorm(fake_img).cpu())
    real_pil = to_pil_image(denorm(real_img).cpu())
    output_pil = to_pil_image(denorm(output_img).cpu())

    w, h = fake_pil.size
    label_height = 24
    canvas = Image.new("RGB", (w * 3, h + label_height), color=(255, 255, 255))
    canvas.paste(fake_pil, (0, label_height))
    canvas.paste(real_pil, (w, label_height))
    canvas.paste(output_pil, (w * 2, label_height))

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for idx, text in enumerate(labels):
        x0 = idx * w
        try:
            bbox = draw.textbbox((0, 0), text, font=font)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]
        except AttributeError:
            text_w, text_h = draw.textsize(text, font=font)
        text_x = x0 + (w - text_w) // 2
        text_y = (label_height - text_h) // 2
        draw.text((text_x, text_y), text, fill=(0, 0, 0), font=font)

    return canvas

def main():
    parser = argparse.ArgumentParser(description="在整个数据集上测试生成模型。")
    # parser.add_argument("--data_dir", type=str, required=True, help="测试数据集的根目录。")
    parser.add_argument("--ckpt_path", type=str, required=True, help="训练好的模型权重路径。")
    parser.add_argument("--output_dir", type=str, default="dataset_test_outputs", help="保存生成结果的目录。")
    parser.add_argument("--batch_size", type=int, default=8, help="测试时的批次大小 (Batch Size)。")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader 的工作线程数。")
    parser.add_argument("--device", type=str, default="cuda", help="运行设备 (cuda/cpu)。")
    
    args = parser.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"正在 {device} 上加载模型...")
  
    # 2. 加载权重
    print(f"正在从 {args.ckpt_path} 加载权重")
    checkpoint = torch.load(args.ckpt_path, map_location=device)
    if 'opts' in checkpoint:
        train_opts = checkpoint['opts']
    elif 'args' in checkpoint:
        train_opts = checkpoint['args']
    else:
        # 如果没有保存，就只能手动添加参数了 (参考方法 2)
        print("警告: Checkpoint 中没有找到保存的配置，将使用当前的 args。")
        train_opts = args

    train_opts = argparse.Namespace(**train_opts)
    print(train_opts.output_size)

    net = midr(train_opts) 
    net.load_state_dict(checkpoint['state_dict'], strict=False) 


    net.to(device)
    net.eval()

    psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
    id_metric = IDLoss().to(device).eval()
    id_similarities = []
    top_10_records = []  # 用于存储 (id_similarity, triplet_image, filename)
    ranked_records = []

    # 3. 准备数据集和 DataLoader
    transform = get_transforms()
    # TODO: 如果你有自己的 Dataset 类，请替换 SimpleTestDataset
    test_dataset = CDFFramePairImageDataset(
        root_dir = "/mnt/e/dataset/cdf_aligned",
        transform=transform,
        
    )

    # # MegaFS
    # celeba_path = Path('/home/wsl/datasets/celebaHQ_1024/CelebA-HQ')
    # megafs_path = Path('/home/wsl/datasets')
    # celeba_root = celeba_path / 'CelebA-HQ-img'
    # megafs_root = megafs_path / 'megafs'
    # test_dataset = MegaFSCelebASubfolderPairDataset(
    #         celeba_root=celeba_root,
    #         megafs_root=megafs_root,
    #         subfolder='LCR',
    #         source_transform=transform,
    #         target_transform=transform,
    #         ratio=0.1
    #     )

    # # MegaFs-FF++
    # test_dataset = ConcatTripletDataset(
    #     data_dir="/home/wsl/datasets/megafs/MegaFS-FF++/swapped_faces/", 
    #     transform=transform,
    #     mode="test",
    #     ratio=0.9)
    
    # # VGGFace2-SimSwap
    # test_dataset = VGGCBASimFramePairDataset(
    #     fake_root="/home/wsl/datasets/VGG_CBA_Sim",
    #     real_root="/home/wsl/datasets/vggface2_clean_align_extend",
    #     real_split = "test",
    #     transform_real=transform,
    #     transform_fake=transform,
    #     ratio=0.1,
    #     return_meta=True
    # )

    #cdf
    # test_dataset = CDFFramePairImageDataset(
    #     root_dir="/home/wsl/datasets/cdf/",
    #     transform = transform,
    #     mode="test",
    #     return_label=True
    # )
    # frame_path = Path('/home/wsl/datasets')
    # frame_root = frame_path /'dfd'
    # test_dataset = CDFVFramePairs(
    #         frame_path=frame_root,
    #         source_transform=transform,
    #         target_transform=transform,
    #     )

    # test_dataset = torch.utils.data.random_split(test_dataset, [int(len(test_dataset)*0.01), len(test_dataset)-int(len(test_dataset)*0.01)])[0]  

    test_dataloader = DataLoader(
        test_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, # 测试时通常不需要打乱
        num_workers=args.num_workers,
        drop_last=True
    )

    # 4. 遍历数据集进行推理
    print(f"开始测试，共有 {len(test_dataset)} 个样本，分 {len(test_dataloader)} 个批次。")
    
    saved_count = 0
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_dataloader, desc="Testing", total=len(test_dataloader))):
            # 与你训练代码中解包的方式保持一致
            x, y, id_label, target_ids = batch
            x, y = x.to(device).float(), y.to(device).float()
            
            # 前向传播
            ret = net.forward(
                featmap_fake=x, 
            )
            
            images = ret["images"] # 形状应为 [B, C, H, W]

            y_hat_denorm = denorm(images)
            y_denorm = denorm(y)
            psnr.update(y_hat_denorm, y_denorm)
            ssim.update(y_hat_denorm, y_denorm)
            fid.update(y_denorm, real=True)
            fid.update(y_hat_denorm, real=False)

            _, _, id_logs = id_metric(images, y, x)
            if id_logs is not None:
                for idx, log in enumerate(id_logs):
                    id_sim = log.get('diff_target', 0.0)
                    id_similarities.append(id_sim)
                    global_idx = batch_idx * args.batch_size + idx
                    fake_path, real_path, target_id = test_dataset.samples[global_idx]
                    ranked_records.append((id_sim, fake_path, real_path, target_id))
                    # 保存 triplet 图像和相关信息，用于后续保存 top 10
                    triplet = make_labeled_triplet(x[idx], y[idx], images[idx])
                    top_10_records.append((id_sim, triplet, idx, target_ids[idx]))

            # 5. 逐张保存生成的图片
            for i in range(images.size(0)):
                # 获取当前图片对应的标识 (ID或文件名)
                current_id = target_ids[i] 
                # 如果 target_ids 是 tensor，将其转为字符串；如果是字符串（文件名），则直接使用
                if isinstance(current_id, torch.Tensor):
                    current_id = current_id.item()
                file_name = f"{current_id}.png" if isinstance(current_id, (str, int)) else f"output_{saved_count:05d}.png"
                
                output_path = os.path.join(args.output_dir, file_name)

                triplet = make_labeled_triplet(x[i], y[i], images[i])
                triplet.save(output_path)
                saved_count += 1
                
            # Progress is handled by tqdm

    id_similarity = float(np.mean(id_similarities)) if id_similarities else 0.0
    psnr_value = float(psnr.compute())
    ssim_value = float(ssim.compute())
    fid_value = float(fid.compute())

    if ranked_records:
        ranked_records.sort(key=lambda x: x[0], reverse=True)
        ranked_path = os.path.join(args.output_dir, "id_sim_ranked_files.txt")
        with open(ranked_path, "w", encoding="utf-8") as f:
            for rank, (id_sim, fake_path, real_path, target_id) in enumerate(ranked_records, start=1):
                line = f"{rank:04d}\tid_sim={id_sim:.6f}\tfake={fake_path}\treal={real_path}\ttarget_id={target_id}"
                print(line)
                f.write(line + "\n")
        print(f"已保存按 id_sim 降序排列的测试文件列表至: {ranked_path}")

    # 保存 id_similarity 最高的 10 张图片
    if top_10_records:
        top_10_records.sort(key=lambda x: x[0], reverse=True)
        top_10_dir = os.path.join(args.output_dir, "top_10_id_similarity")
        os.makedirs(top_10_dir, exist_ok=True)
        
        for rank, (id_sim, triplet, idx, target_id) in enumerate(top_10_records[:10]):
            if isinstance(target_id, torch.Tensor):
                target_id = target_id.item()
            file_name = f"top{rank+1:02d}_id_sim_{id_sim:.6f}_{target_id}.png"
            output_path = os.path.join(top_10_dir, file_name)
            triplet.save(output_path)
        print(f"已保存 id_similarity 最高的 10 张图片至: {top_10_dir}")

    print(f"测试完成！共保存了 {saved_count} 张图像至 {args.output_dir}。")
    print(f"平均身份相似度: {id_similarity:.4f}")
    print(f"PSNR: {psnr_value:.4f}")
    print(f"SSIM: {ssim_value:.4f}")
    print(f"FID: {fid_value:.4f}")

    metrics_path = os.path.join(args.output_dir, "metrics.txt")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write(f"id_similarity: {id_similarity:.6f}\n")
        f.write(f"psnr: {psnr_value:.6f}\n")
        f.write(f"ssim: {ssim_value:.6f}\n")
        f.write(f"fid: {fid_value:.6f}\n")
    print(f"指标已保存至: {metrics_path}")

if __name__ == "__main__":
    main()

"""
python -m scripts.test \
  --ckpt_path path/to/your/best_checkpoint.pth \
  --output_dir ./dataset_results \
  --batch_size 16 \
  --num_workers 4
"""

