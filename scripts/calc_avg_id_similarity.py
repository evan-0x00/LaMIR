"""
计算数据集中基于 MIDR 输出的 `f_id_fake` 与真实 `f_id_real` 的平均身份相似度。

用法示例：
python scripts/calc_avg_id_similarity.py \
    --checkpoint_path /path/to/midr.pth \
    --dataset_type ConcatTripletDataset \
    --data_dir /path/to/data \
    --batch_size 4 \
    --num_samples 1000 \
    --output_dir ./avg_id_sim

脚本会遍历数据集，调用 MIDR 的 forward 获取 `f_id_fake` 和 `f_id_real`，
对每个样本进行全局平均池化并归一化（L2），计算两者的余弦相似度，最终输出平均值与 std。
"""

import os
import sys
import json
import argparse
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

sys.path.append('.')

from models.midr import midr
from options.train_options import TrainOptions
from criteria.id_loss import IDLoss
# 复用已有的数据集构建器和工具函数
from scripts.calc_id_retrieval_with_midr import (
    build_dataset,
    get_transforms,
    _subsample_dataset,
    _unpack_batch,
    _normalize_meta_batch,
)


def compute_avg_id_similarity(model, dataloader, device, dataset_type, max_samples=None):
    sims = []
    model.eval()
    id_model = IDLoss().to(device).eval()

    with torch.no_grad():
        for batch in tqdm(dataloader, desc='计算身份相似度'):
            fake_images, target_images, meta = _unpack_batch(batch, dataset_type)
            if fake_images is None or target_images is None:
                continue

            fake_images = fake_images.to(device)
            target_images = target_images.to(device)
            featvec_y = id_model.extract_feats(target_images)
            # forward
            out = model(fake_images, featvec_y=featvec_y)

            f_id_fake = out.get('f_id_fake', None)
            f_id_real = out.get('f_id_real', None)

            if f_id_fake is None:
                # 无法计算相似度，跳过
                continue

            if f_id_real is None:
                f_id_real = featvec_y

            # f_id_* 可能为 [B, C, H, W]，对空间维度做全局平均池化
            if f_id_fake.ndim == 4:
                f_fake_vec = F.adaptive_avg_pool2d(f_id_fake, (1, 1)).view(f_id_fake.size(0), -1)
            else:
                f_fake_vec = f_id_fake.view(f_id_fake.size(0), -1)

            if f_id_real.ndim == 4:
                f_real_vec = F.adaptive_avg_pool2d(f_id_real, (1, 1)).view(f_id_real.size(0), -1)
            else:
                f_real_vec = f_id_real.view(f_id_real.size(0), -1)

            # 归一化并计算余弦相似度
            f_fake_norm = F.normalize(f_fake_vec, p=2, dim=1)
            f_real_norm = F.normalize(f_real_vec, p=2, dim=1)

            batch_sims = (f_fake_norm * f_real_norm).sum(dim=1).cpu().tolist()
            sims.extend(batch_sims)

            if max_samples is not None and len(sims) >= max_samples:
                sims = sims[:max_samples]
                break

    import numpy as np
    sims = np.array(sims, dtype=float)
    if sims.size == 0:
        return None

    return {
        'mean_similarity': float(sims.mean()),
        'std_similarity': float(sims.std()),
        'num_samples': int(sims.size),
    }


def main():
    parser = argparse.ArgumentParser(description='基于 MIDR 的 f_id_fake 计算平均身份相似度')
    parser.add_argument('--checkpoint_path', type=str, required=True)
    parser.add_argument('--dataset_type', type=str, default='ConcatTripletDataset')

    # 与 calc_id_retrieval_with_midr 保持一致的 dataset 参数
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--celeba_root', type=str, default=None)
    parser.add_argument('--megafs_root', type=str, default=None)
    parser.add_argument('--subfolder', type=str, default='LCR')
    parser.add_argument('--cdf_root', type=str, default=None)
    parser.add_argument('--cdfv_root', type=str, default=None)
    parser.add_argument('--vgg_fake_root', type=str, default=None)
    parser.add_argument('--vgg_real_root', type=str, default=None)
    parser.add_argument('--ffhq_root', type=str, default=None)

    parser.add_argument('--mode', type=str, default='train')
    parser.add_argument('--split_ratio', type=float, default=0.9)
    parser.add_argument('--ratio', type=float, default=0.1)
    parser.add_argument('--num_samples', type=int, default=None)

    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--output_dir', type=str, default='avg_id_similarity')

    args, unknown = parser.parse_known_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'[INFO] 使用设备: {device}')

    os.makedirs(args.output_dir, exist_ok=True)

    # 加载模型
    opts = TrainOptions().parse(args=[])
    opts.checkpoint_path = args.checkpoint_path
    opts.device = device
    opts.train_decoder = False

    model = midr(opts).to(device)
    model.eval()

    # 构建数据集
    transform = get_transforms()
    dataset = build_dataset(args, transform)
    dataset = _subsample_dataset(dataset, args.num_samples)

    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, drop_last=False)

    print('[INFO] 开始计算平均身份相似度...')
    stats = compute_avg_id_similarity(model, dataloader, device, args.dataset_type, max_samples=args.num_samples)

    if stats is None:
        print('[WARN] 未计算到任何相似度，可能数据集格式不含 real 图像或模型未返回 f_id_real。')
        return

    out_path = os.path.join(args.output_dir, 'avg_id_similarity.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print('[INFO] 结果已保存到:', out_path)
    print('平均相似度: {:.6f}, std: {:.6f}, 样本数: {}'.format(
        stats['mean_similarity'], stats['std_similarity'], stats['num_samples']))


if __name__ == '__main__':
    main()


# python scripts/calc_avg_id_similarity.py --checkpoint_path /path/to/midr.pth --dataset_type ConcatTripletDataset --data_dir /path/to/data --batch_size 4 --output_dir ./avg_id_sim