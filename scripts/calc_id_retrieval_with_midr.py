"""
使用 MIDR 模型和 MegaFSCelebASubfolderPairDataset 计算 ID Retrieval 指标

流程：
1. 加载 MegaFSCelebASubfolderPairDataset
2. 对 fake 图像使用 MIDR 生成新图像
3. 计算生成图像与 target 图像的 ID 特征相似度
4. 计算 Top-K, mAP, MRR 等指标

使用示例：
python scripts/calc_id_retrieval_with_midr.py \\
    --checkpoint_path /path/to/model.pth \\
    --celeba_root /path/to/CelebA-HQ \\
    --megafs_root /path/to/megafs \\
    --subfolder LCR \\
    --num_samples 1000 \\
    --batch_size 4 \\
    --output_dir ./results
"""
"""
使用 MIDR 模型和 MegaFSCelebASubfolderPairDataset 计算 ID Retrieval 指标

流程：
1. 加载 MegaFSCelebASubfolderPairDataset
2. 对 fake 图像使用 MIDR 生成新图像
3. 计算生成图像与 target 图像的 ID 特征相似度
4. 计算 Top-K, mAP, MRR 等指标

使用示例：
python scripts/calc_id_retrieval_with_midr.py \\
    --checkpoint_path /path/to/model.pth \\
    --celeba_root /path/to/CelebA-HQ \\
    --megafs_root /path/to/megafs \\
    --subfolder LCR \\
    --num_samples 1000 \\
    --batch_size 4 \\
    --output_dir ./results
"""

import os
import sys
import json
import argparse
import numpy as np
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
sys.path.append(".")
sys.path.append("..")

from criteria.id_loss import IDLoss
from models.midr import midr
from options.train_options import TrainOptions
from datasets.my_datasets import (
    CDFFramePairImageDataset,
    ConcatTripletDataset,
    FFHQE4SDataset,
    MegaFSCelebASubfolderPairDataset,
    VGGCBASimFramePairDataset,
)
from datasets.inference_dataset import CDFVFramePairs


def get_transforms():
    """定义图像变换"""
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])


def _to_python_value(value):
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return value.item()
        return [item.item() if isinstance(item, torch.Tensor) and item.ndim == 0 else item for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _unpack_batch(batch, dataset_type):
    """Extract batch components, with special handling for identity-aware datasets.
    
    Returns:
        (fake_images, target_images, identity_batch)
        For identity-aware datasets (CDF, VGGCBASimFramePairDataset): identity_batch = identity_id
        For one-to-one datasets: identity_batch = None or identifier
    """
    if isinstance(batch, dict):
        fake_images = batch['fake']
        target_images = batch['real']
        meta = batch.get('fake_name', batch.get('real_name', batch.get('label', None)))
        return fake_images, target_images, meta

    if not isinstance(batch, (list, tuple)) or len(batch) < 2:
        raise TypeError(f'Unsupported batch type: {type(batch)}')

    fake_images = batch[0]
    target_images = batch[1]
    
    # Extract identity/metadata based on dataset type
    identity_batch = None
    if dataset_type in {'CDFFramePairImageDataset', 'CDFVFramePairs'} and len(batch) >= 3:
        # CDF returns (fake, real, label, frame_name)
        # CDFVFramePairs returns (fake, real, id)
        # label/id (batch[2]) is identity, frame_name (batch[3]) is auxiliary when available
        identity_batch = batch[2]
    elif dataset_type == 'VGGCBASimFramePairDataset' and len(batch) >= 4:
        # VGGCBASimFramePairDataset returns (fake, real, id_folder, fake_name)
        # id_folder (batch[2]) is identity
        identity_batch = batch[2]
    elif dataset_type in {'ConcatTripletDataset', 'FFHQE4SDataset'} and len(batch) > 2:
        # One-to-one: use batch[2] as identifier (img_name or similar)
        identity_batch = batch[2]
    elif dataset_type == 'MegaFSCelebASubfolderPairDataset' and len(batch) > 2:
        # MegaFS returns (fake, real, target_id)
        identity_batch = batch[2]
    elif len(batch) > 2:
        # Fallback: use last element
        identity_batch = batch[-1]
    
    return fake_images, target_images, identity_batch


def _normalize_meta_batch(meta_batch, batch_size):
    if meta_batch is None:
        return [None] * batch_size

    if isinstance(meta_batch, torch.Tensor):
        if meta_batch.ndim == 0:
            return [meta_batch.item()]
        return [_to_python_value(item) for item in meta_batch]

    if isinstance(meta_batch, (list, tuple)):
        if len(meta_batch) == 0:
            return [None] * batch_size
        if len(meta_batch) == batch_size:
            return [_to_python_value(item) for item in meta_batch]
        # 如果是多个 meta 字段，优先拼成可读字符串
        normalized = []
        for i in range(batch_size):
            parts = []
            for item in meta_batch:
                if isinstance(item, (list, tuple)) and len(item) == batch_size:
                    parts.append(str(_to_python_value(item[i])))
                else:
                    parts.append(str(_to_python_value(item)))
            normalized.append('|'.join(parts))
        return normalized

    return [meta_batch] * batch_size


def _subsample_dataset(dataset, num_samples, seed=42):
    if num_samples is None or len(dataset) <= num_samples:
        return dataset

    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(dataset), size=num_samples, replace=False))
    print(f"[INFO] 采样 {num_samples} 个样本")
    return Subset(dataset, indices.tolist())


def build_dataset(args, transform):
    dataset_type = args.dataset_type

    if dataset_type == 'ConcatTripletDataset':
        if not args.data_dir:
            raise ValueError('--data_dir is required when dataset_type=ConcatTripletDataset')
        return ConcatTripletDataset(
            data_dir=args.data_dir,
            transform=transform,
            mode=args.mode,
            ratio=args.ratio,
        )

    if dataset_type == 'CDFFramePairImageDataset':
        return CDFFramePairImageDataset(
            root_dir=args.cdf_root,
            transform=transform,
            mode=args.mode,
            split_ratio=args.split_ratio,
            ratio=args.ratio,
            shuffle_split=True,
            return_label=True,
            return_name=True,
        )

    if dataset_type == 'CDFVFramePairs':
        if not args.cdfv_root:
            raise ValueError('--cdfv_root is required when dataset_type=CDFVFramePairs')
        return CDFVFramePairs(
            frame_path=args.cdfv_root,
            source_transform=transform,
            target_transform=transform,
        )

    if dataset_type == 'VGGCBASimFramePairDataset':
        return VGGCBASimFramePairDataset(
            fake_root=args.vgg_fake_root,
            real_root=args.vgg_real_root,
            real_split=args.vgg_real_split,
            transform_fake=transform,
            transform_real=transform,
            ratio=args.ratio,
            return_meta=True,
        )

    if dataset_type == 'FFHQE4SDataset':
        if not args.ffhq_root:
            raise ValueError('--ffhq_root is required when dataset_type=FFHQE4SDataset')
        return FFHQE4SDataset(
            root_dir=args.ffhq_root,
            transform=transform,
            train=(args.mode == 'train'),
            split_ratio=args.split_ratio,
        )

    if dataset_type == 'MegaFSCelebASubfolderPairDataset':
        return MegaFSCelebASubfolderPairDataset(
            celeba_root=args.celeba_root,
            megafs_root=args.megafs_root,
            subfolder=args.subfolder,
            source_transform=transform,
            target_transform=transform,
            ratio=args.ratio,
        )

    raise ValueError(f'Unsupported dataset_type: {dataset_type}')


def generate_and_extract_embeddings(model, id_model, dataloader, device, dataset_type, embedding_source):
    """
    使用 MIDR 模型生成图像，并提取所有的 ID 嵌入向量
    
    Args:
        model: MIDR 模型
        id_model: IDLoss 模型（用于提取 ID 特征）
        dataloader: MegaFSCelebASubfolderPairDataset 的 DataLoader
        device: 计算设备
    
    Returns:
        fake_embeddings: [n_samples, 512] 由参数控制的生成端嵌入
        target_embeddings: [n_samples, 512] 目标（CelebA-HQ）图像的嵌入向量
        target_ids: [n_samples] 目标图像的 ID（文件名）
    """
    fake_embeddings_list = []
    target_embeddings_list = []
    target_ids = []
    
    model.eval()
    id_model.eval()
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="生成并提取嵌入向量")):
            fake_images, target_images, meta_batch = _unpack_batch(batch, dataset_type)
            fake_images = fake_images.to(device)
            target_images = target_images.to(device)
            target_id_batch = _normalize_meta_batch(meta_batch, fake_images.shape[0])
            

            # 使用 MIDR 生成图像（从 fake 图像生成）
            output = model(fake_images, target_images)
            generated_images = output['images']

            if embedding_source == 'f_id_fake':
                generated_feats = output['f_id_fake']
            elif embedding_source == 'generated_image_idloss':
                generated_feats = id_model.extract_feats(generated_images)
            else:
                raise ValueError(f'Unsupported embedding_source: {embedding_source}')
            
            # 提取目标图像的特征
            target_feats = id_model.extract_feats(target_images)
            
            fake_embeddings_list.append(generated_feats.cpu())
            target_embeddings_list.append(target_feats.cpu())
            target_ids.extend([_to_python_value(item) for item in target_id_batch])
            
            # if (batch_idx + 1) % 10 == 0:
            #     print(f"[INFO] 已处理 {(batch_idx + 1) * len(fake_images)} 个样本")
                    

    
    # 合并所有嵌入向量
    fake_all = torch.cat(fake_embeddings_list, dim=0)
    target_all = torch.cat(target_embeddings_list, dim=0)
    
    print(f"[INFO] 成功提取 {len(fake_all)} 个嵌入向量")
    print(f"  生成端特征({embedding_source}): {fake_all.shape}")
    print(f"  目标图像特征: {target_all.shape}")
    
    return fake_all, target_all, target_ids


def compute_id_retrieval_metrics(generated_embeddings, target_embeddings, target_ids, dataset_type):
    """
    计算 ID retrieval 指标
    
    支持两种计算模式：
    1. 身份分组模式（CDF、VGGCBASimFramePairDataset）：多个查询可能对应同一身份的多张真实图
    2. 一一对应模式（ConcatTripletDataset、MegaFS）：每个查询对应唯一的真实图
    
    Args:
        generated_embeddings: [n_samples, 512] 生成图像的嵌入向量
        target_embeddings: [n_samples, 512] 目标图像的嵌入向量
        target_ids: [n_samples] 身份标签或查询标识
        dataset_type: 数据集类型
    """
    # 归一化
    gen_emb = F.normalize(generated_embeddings, p=2, dim=1)
    tgt_emb = F.normalize(target_embeddings, p=2, dim=1)
    
    # 计算相似度矩阵 (生成图像 vs 目标图像)
    similarity_matrix = torch.mm(gen_emb, tgt_emb.t())  # [n_samples, n_samples]
    
    n_samples = similarity_matrix.shape[0]
    is_identity_grouped = dataset_type in {'CDFFramePairImageDataset', 'CDFVFramePairs', 'VGGCBASimFramePairDataset'}
    
    top_k_list = [1, 5, 10]
    metrics = {
        'top_1_acc': [],
        'top_5_acc': [],
        'top_10_acc': [],
    }
    
    ap_scores = []
    mrr_scores = []
    detailed_results = []
    
    print(f"[INFO] 计算 ID retrieval 指标... (模式: {'身份分组' if is_identity_grouped else '一一对应'})")
    
    if is_identity_grouped:
        # 按身份分组
        identity_to_indices = {}
        for idx, identity in enumerate(target_ids):
            if identity not in identity_to_indices:
                identity_to_indices[identity] = []
            identity_to_indices[identity].append(idx)
        
        for query_idx in range(n_samples):
            # 获取该查询的相似度排序
            sims = similarity_matrix[query_idx].numpy()
            sorted_indices = np.argsort(-sims)
            
            query_identity = target_ids[query_idx]
            target_indices = set(identity_to_indices[query_identity])
            
            # 计算 Top-K 准确率（检索到同身份的任意一张真实图）
            for k in top_k_list:
                if len(target_indices & set(sorted_indices[:k])) > 0:
                    metrics[f'top_{k}_acc'].append(1.0)
                else:
                    metrics[f'top_{k}_acc'].append(0.0)
            
            # 计算 mAP 和 MRR：找最高排名的同身份图
            ap = 0.0
            mrr = 0.0

            num_correct = 0
            precision_sum = 0.0
            first_hit = False

            best_rank = float('inf')
            best_idx = -1

            for rank, idx in enumerate(sorted_indices, 1):

                if idx in target_indices:

                    # 记录最佳rank（用于日志）
                    if rank < best_rank:
                        best_rank = rank
                        best_idx = idx

                    # AP
                    num_correct += 1

                    precision_at_k = num_correct / rank

                    precision_sum += precision_at_k

                    # MRR（只记录第一个正确样本）
                    if not first_hit:
                        mrr = 1.0 / rank
                        first_hit = True

            # AP
            if len(target_indices) > 0:
                ap = precision_sum / len(target_indices)
            else:
                ap = 0.0
            
            ap_scores.append(ap)
            mrr_scores.append(mrr)
            
            # 记录最高排名的同身份图的相似度
            best_sim = 0.0
            if best_rank != float('inf'):
                best_idx = sorted_indices[int(best_rank) - 1]
                best_sim = float(sims[best_idx])
            
            result = {
                'query_idx': query_idx,
                'identity': _to_python_value(query_identity),
                'best_match_rank': int(best_rank) if best_rank != float('inf') else n_samples,
                'best_match_similarity': best_sim,
                'top_1_similarity': float(sims[sorted_indices[0]]),
                'top_k_acc': {k: float(metrics[f'top_{k}_acc'][-1]) for k in top_k_list},
                'ap': float(ap),
                'mrr': float(mrr),
            }
            detailed_results.append(result)
    else:
        # 一一对应模式
        for query_idx in range(n_samples):
            # 获取该查询的相似度排序
            # sims = similarity_matrix[query_idx].numpy()
            sims = similarity_matrix[query_idx].detach().cpu().numpy()
            # 自己不能参与排序
            sims[query_idx] = -1e9
            sorted_indices = np.argsort(-sims)
            
            # 目标：查询的生成图像应该与其自身的目标图像最相似
            # 一一对应，target_idx == query_idx
            target_idx = query_idx
            
            # 计算 Top-K 准确率
            for k in top_k_list:
                if target_idx in sorted_indices[:k]:
                    metrics[f'top_{k}_acc'].append(1.0)
                else:
                    metrics[f'top_{k}_acc'].append(0.0)
            
            # 计算 mAP 和 MRR
            ap = 0.0
            mrr = 0.0
            
            for rank, idx in enumerate(sorted_indices[:100], 1):
                if idx == target_idx:
                    ap = 1.0 / rank
                    mrr = 1.0 / rank
                    break
            
            ap_scores.append(ap)
            mrr_scores.append(mrr)
            
            result = {
                'query_idx': query_idx,
                'identifier': _to_python_value(target_ids[query_idx]),
                'target_rank': int(np.where(sorted_indices == target_idx)[0][0]) + 1 if target_idx in sorted_indices else n_samples,
                'target_similarity': float(sims[target_idx]),
                'top_1_similarity': float(sims[sorted_indices[0]]),
                'top_k_acc': {k: float(metrics[f'top_{k}_acc'][-1]) for k in top_k_list},
                'ap': float(ap),
                'mrr': float(mrr),
            }
            detailed_results.append(result)
    
    # 汇总指标
    summary_metrics = {
        'top_1_acc': float(np.mean(metrics['top_1_acc'])),
        'top_5_acc': float(np.mean(metrics['top_5_acc'])),
        'top_10_acc': float(np.mean(metrics['top_10_acc'])),
        'mAP': float(np.mean(ap_scores)),
        'mAP_std': float(np.std(ap_scores)),
        'MRR': float(np.mean(mrr_scores)),
        'MRR_std': float(np.std(mrr_scores)),
        'num_samples': n_samples,
    }
    
    return summary_metrics, detailed_results


def main():
    parser = argparse.ArgumentParser(description="使用 MIDR 模型和 MegaFS 数据集计算 ID Retrieval 指标")
    
    # 模型参数
    parser.add_argument('--checkpoint_path', type=str, required=True,
                       help='MIDR 模型权重路径')

    parser.add_argument('--dataset_type', type=str,
                       default='ConcatTripletDataset',
                       choices=[
                           'ConcatTripletDataset',
                           'CDFFramePairImageDataset',
                           'CDFVFramePairs',
                           'VGGCBASimFramePairDataset',
                           'FFHQE4SDataset',
                           'MegaFSCelebASubfolderPairDataset',
                       ],
                       help='选择要兼容的数据集类型')
    
    # 数据参数
    parser.add_argument('--celeba_root', type=str, default=None,
                       help='CelebA-HQ 图像根目录（兼容 MegaFS 类数据集）')
    parser.add_argument('--megafs_root', type=str, default=None,
                       help='MegaFS 根目录（兼容 MegaFS 类数据集）')
    parser.add_argument('--subfolder', type=str, default='LCR', choices=['FTM', 'IDInjection', 'LCR'],
                       help='MegaFS 子文件夹（FTM/IDInjection/LCR）')
    parser.add_argument('--data_dir', type=str, default='/mnt/e/dataset/megafs/MegaFS-FF++/swapped_faces',
                       help='ConcatTripletDataset 的目录')
    parser.add_argument('--cdf_root', type=str, default='/mnt/e/dataset/cdf',
                       help='CDFFramePairImageDataset 的根目录')
    parser.add_argument('--cdfv_root', type=str, default=None,
                       help='CDFVFramePairs 的根目录')
    parser.add_argument('--vgg_fake_root', type=str, default='/mnt/e/dataset/VGG_CBA_Sim_test',
                       help='VGGCBASimFramePairDataset 的 fake 根目录')
    parser.add_argument('--vgg_real_root', type=str, default='/mnt/e/dataset/VGGface2',
                       help='VGGCBASimFramePairDataset 的 real 根目录')
    parser.add_argument('--vgg_real_split', type=str, default='test', choices=['train', 'test'],
                       help='VGGface2 的 split')
    parser.add_argument('--ffhq_root', type=str, default=None,
                       help='FFHQE4SDataset 的根目录（包含 real/ 和 fake/）')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'test'],
                       help='数据集模式（train/test）')
    parser.add_argument('--split_ratio', type=float, default=0.9,
                       help='训练/测试划分比例（适用于支持的对儿数据集）')
    parser.add_argument('--num_samples', type=int, default=None,
                       help='采样样本数，如不指定则使用全部数据')
    parser.add_argument('--ratio', type=float, default=0.1,
                       help='数据集使用比例（默认 0.1 表示使用全部的 10%%）')
    
    # 计算参数
    parser.add_argument('--batch_size', type=int, default=4,
                       help='批大小（MIDR 生成通常较慢，默认使用小的 batch_size）')
    parser.add_argument('--num_workers', type=int, default=2,
                       help='DataLoader 工作线程数')
    parser.add_argument('--device', type=str, default='cuda',
                       help='计算设备 (cuda/cpu)')
    parser.add_argument('--embedding_source', type=str, default='f_id_fake',
                       choices=['f_id_fake', 'generated_image_idloss'],
                       help='生成端嵌入来源：f_id_fake 或生成图像的 IDLoss 特征')
    
    # 输出参数
    parser.add_argument('--output_dir', type=str, default='midr_retrieval_results',
                       help='输出结果目录')
    parser.add_argument('--save_detailed', action='store_true',
                       help='是否保存详细的检索结果')
    
    args, unknown_args = parser.parse_known_args()

    # 2. 【核心魔法】把剩下的模型参数重新挂载到系统的 sys.argv 上
    sys.argv = [sys.argv[0]] + unknown_args

    # args = parser.parse_args()
    
    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] 使用设备: {device}")
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载 MIDR 模型
    print("[INFO] 加载 MIDR 模型...")
    # 使用 TrainOptions 但用空参数列表避免解析 sys.argv
    opts = TrainOptions().parse(args=[])
    opts.checkpoint_path = args.checkpoint_path
    opts.device = device
    opts.train_decoder = False
    
    model = midr(opts).to(device)
    model.eval()
    
    # 加载 IDLoss 模型
    print("[INFO] 加载 IDLoss 模型...")
    id_model = IDLoss().to(device).eval()
    
    # 定义变换
    transform = get_transforms()
    
    # 加载数据集
    print(f"[INFO] 加载数据集: {args.dataset_type}...")
    dataset = build_dataset(args, transform)
    dataset = _subsample_dataset(dataset, args.num_samples)
    
    # 如果指定了样本数，进行采样
    # if args.num_samples is not None and len(dataset) > args.num_samples:
    #     indices = np.random.choice(len(dataset), args.num_samples, replace=False)
    #     dataset.pairs = [dataset.pairs[i] for i in sorted(indices)]
    #     print(f"[INFO] 采样 {args.num_samples} 个样本")
    
    # 创建 DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False
    )
    
    # 生成图像并提取嵌入向量
    print("[INFO] 开始生成图像并提取嵌入向量...")
    generated_embeddings, target_embeddings, target_ids = generate_and_extract_embeddings(
        model, id_model, dataloader, device, args.dataset_type, args.embedding_source
    )
    
    # 计算 ID retrieval 指标
    metrics, detailed_results = compute_id_retrieval_metrics(
        generated_embeddings, target_embeddings, target_ids, args.dataset_type
    )
    
    # 保存结果
    print("[INFO] 保存结果...")
    
    # 保存指标到 JSON
    metrics_path = os.path.join(args.output_dir, 'metrics.json')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"[INFO] 指标已保存到: {metrics_path}")
    
    # 保存统计信息到 TXT
    stats_path = os.path.join(args.output_dir, 'stats.txt')
    with open(stats_path, 'w', encoding='utf-8') as f:
        f.write("=== MIDR 生成图像的 ID Retrieval 指标统计 ===\n\n")
        f.write(f"模型: {args.checkpoint_path}\n")
        f.write(f"数据集类型: {args.dataset_type}\n")
        if args.dataset_type == 'MegaFSCelebASubfolderPairDataset':
            f.write(f"MegaFS 根目录: {args.megafs_root}\n")
            f.write(f"CelebA-HQ: {args.celeba_root}\n")
            f.write(f"子文件夹: {args.subfolder}\n")
        elif args.dataset_type == 'ConcatTripletDataset':
            f.write(f"数据目录: {args.data_dir}\n")
        elif args.dataset_type == 'CDFFramePairImageDataset':
            f.write(f"CDF 根目录: {args.cdf_root}\n")
        elif args.dataset_type == 'CDFVFramePairs':
            f.write(f"CDFV 根目录: {args.cdfv_root}\n")
        elif args.dataset_type == 'VGGCBASimFramePairDataset':
            f.write(f"fake_root: {args.vgg_fake_root}\n")
            f.write(f"real_root: {args.vgg_real_root}\n")
            f.write(f"real_split: {args.vgg_real_split}\n")
        elif args.dataset_type == 'FFHQE4SDataset':
            f.write(f"FFHQ 根目录: {args.ffhq_root}\n")
        f.write(f"样本数: {metrics['num_samples']}\n\n")
        
        f.write("=== 指标 ===\n")
        f.write(f"Top-1 准确率: {metrics['top_1_acc']:.4f}\n")
        f.write(f"Top-5 准确率: {metrics['top_5_acc']:.4f}\n")
        f.write(f"Top-10 准确率: {metrics['top_10_acc']:.4f}\n")
        f.write(f"mAP: {metrics['mAP']:.4f} ± {metrics['mAP_std']:.4f}\n")
        f.write(f"MRR: {metrics['MRR']:.4f} ± {metrics['MRR_std']:.4f}\n")
    print(f"[INFO] 统计信息已保存到: {stats_path}")
    
    # 保存详细结果
    if args.save_detailed:
        detailed_path = os.path.join(args.output_dir, 'detailed_results.json')
        with open(detailed_path, 'w', encoding='utf-8') as f:
            json.dump(detailed_results, f, indent=2, ensure_ascii=False)
        print(f"[INFO] 详细结果已保存到: {detailed_path}")
    
    # 打印指标摘要
    print("\n=== ID Retrieval 指标摘要 ===")
    print(f"样本数: {metrics['num_samples']}")
    print(f"Top-1: {metrics['top_1_acc']:.4f}")
    print(f"Top-5: {metrics['top_5_acc']:.4f}")
    print(f"Top-10: {metrics['top_10_acc']:.4f}")
    print(f"mAP: {metrics['mAP']:.4f} ± {metrics['mAP_std']:.4f}")
    print(f"MRR: {metrics['MRR']:.4f} ± {metrics['MRR_std']:.4f}")
    
    print("\n✅ 完成！")


if __name__ == '__main__':
    main()


"""
默认使用三拼图数据集：
python -m scripts.calc_id_retrieval_with_midr --checkpoint_path /path/to/midr.pth --dataset_type ConcatTripletDataset --data_dir /mnt/e/dataset/megafs/MegaFS-FF++/swapped_faces --ratio 0.1 --batch_size 4 --output_dir ./results

CDF 帧对数据集：
python -m scripts.calc_id_retrieval_with_midr --checkpoint_path /path/to/midr.pth --dataset_type CDFFramePairImageDataset --cdf_root /mnt/e/dataset/cdf --mode test --split_ratio 0.9 --ratio 1.0 --batch_size 4 --output_dir ./results_cdf

CDFV 帧对数据集：
python -m scripts.calc_id_retrieval_with_midr --checkpoint_path /path/to/midr.pth --dataset_type CDFVFramePairs --cdfv_root /path/to/cdfv --batch_size 4 --output_dir ./results_cdfv

VGG_CBA_Sim 测试集：
python -m scripts.calc_id_retrieval_with_midr --checkpoint_path /path/to/midr.pth --dataset_type VGGCBASimFramePairDataset --vgg_fake_root /mnt/e/dataset/VGG_CBA_Sim_test --vgg_real_root /mnt/e/dataset/VGGface2 --vgg_real_split test --ratio 1.0 --batch_size 4 --output_dir ./results_vgg

FFHQE4S 数据集：
python -m scripts.calc_id_retrieval_with_midr --checkpoint_path /path/to/midr.pth --dataset_type FFHQE4SDataset --ffhq_root /path/to/FFHQE4S --mode test --split_ratio 0.9 --batch_size 4 --output_dir ./results_ffhq

MegaFS 子文件夹数据集：
python -m scripts.calc_id_retrieval_with_midr --checkpoint_path /path/to/midr.pth --dataset_type MegaFSCelebASubfolderPairDataset --celeba_root /path/to/CelebA-HQ --megafs_root /path/to/megafs --subfolder LCR --ratio 0.1 --batch_size 4 --output_dir ./results_megafs
"""
