from __future__ import annotations
import json
import os
import glob
import random
import re
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import transforms
from PIL import Image
from torchvision.utils import make_grid
import torchvision.transforms.functional as F
import torch
from pathlib import Path
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm


ids = ['id0', 'id1', 'id10', 'id11', 'id12', 'id13', 'id16', 'id17', 'id19',
       'id2', 'id20', 'id21', 'id22', 'id23', 'id24', 'id25', 'id26', 'id27', 'id28', 'id29',
       'id3', 'id30', 'id31', 'id32', 'id33', 'id34', 'id35', 'id36', 'id37', 'id38', 'id39',
       'id4', 'id40', 'id41', 'id42', 'id43', 'id44', 'id45', 'id46', 'id47', 'id48', 'id49',
       'id5', 'id50', 'id51', 'id52', 'id53', 'id54', 'id55', 'id56', 'id57', 'id58','id59',
       'id6','id60','id61',
       'id7','id8','id9']

class RealFakePairDataset(Dataset):
    def __init__(self, real_root, fake_root, video_dict, mode='train',
                 frame_interval=5, transform_fake=None,transform_real=None):
        self.real_root = Path(real_root)
        self.fake_root = Path(fake_root)
        self.video_dict = video_dict[mode]
        self.frame_interval = frame_interval
        self.transform_fake = transform_fake
        self.transform_real = transform_real
        self.to_tensor = transforms.ToTensor()
        self.pairs = []

        self._collect_pairs()

    def _collect_pairs(self):
        for id_, fake_patterns in self.video_dict.items():
            id_index = ids.index(id_)  # 将字符串 id 映射为整数标签

            for pattern in fake_patterns:
                # 提取真实视频名（去掉前缀的 id*_）
                try:
                    scene = pattern.split('_')[-2]  # 如 0007
                except:
                    continue
                real_video_name = f"{id_}_{scene}_aligned"

                # 匹配真实视频路径
                real_video_path = self.real_root / real_video_name
                if not real_video_path.exists():
                    continue
                real_frames = sorted(os.listdir(real_video_path))

                # 匹配所有假视频（可能多个）
                matched_fake_dirs = glob.glob(str(self.fake_root / pattern))
                for fake_dir_str in matched_fake_dirs:
                    fake_dir = Path(fake_dir_str)
                    fake_frames = sorted(os.listdir(fake_dir))

                    # 匹配帧
                    for i in range(0, min(len(real_frames), len(fake_frames)), self.frame_interval):
                        real_frame = real_video_path / real_frames[i]
                        fake_frame = fake_dir / fake_frames[i]
                        self.pairs.append((real_frame, fake_frame, id_index))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        real_path, fake_path, label = self.pairs[idx]

        # 读取图像
        real_img = cv2.imread(str(real_path))
        real_img = cv2.cvtColor(real_img, cv2.COLOR_BGR2RGB)
        fake_img = cv2.imread(str(fake_path))
        fake_img = cv2.cvtColor(fake_img, cv2.COLOR_BGR2RGB)
        real_img = Image.fromarray(real_img)
        fake_img = Image.fromarray(fake_img)

        # if self.transform:
        real_img = self.transform_real(real_img)
        fake_img = self.transform_fake(fake_img)
        # else:
        #     real_img = self.to_tensor(real_img)
        #     fake_img = self.to_tensor(fake_img)

        return real_img, fake_img, torch.tensor(label, dtype=torch.long)

class Real_FakeDataset(Dataset):
    def __init__(self, real_root, fake_root,video_dict,
                 mode='train', transform_real=None, transform_fake=None):
        """
        real_root: 真实图像路径, 如 E:\\dataset\\celebaHQ_1024\\CelebAMask-HQ\\CelebA-HQ-img
        fake_root: 伪造图像路径, 如 E:\\dataset\\megafs\\IDInjection
        mode: 数据划分模式，可扩展 (train/test/val)
        """
        self.real_root = Path(real_root)
        self.fake_root = Path(fake_root)
        self.mode = mode
        self.video_dict = video_dict[mode]
        self.transform_real = transform_real
        self.transform_fake = transform_fake
        self.pairs = self._collect_pairs()

    def _collect_pairs(self):
        pairs = []
        fake_files = [  f for f in os.listdir(self.fake_root) if f.endswith(('.jpg', '.png'))]

        for fake_name in fake_files:
            try:
                # 解析出真实图像 id 和目标 id
                src_id, tgt_id = fake_name.split('.')[0].split('_')
                if src_id not in self.video_dict:
                    continue
                real_path = self.real_root / f"{src_id}.jpg"
                fake_path = self.fake_root / fake_name

                if not real_path.exists():
                    continue  # 真实图像不存在则跳过

                label = int(src_id)  # 源身份编号
                pairs.append((real_path, fake_path, label))

            except Exception as e:
                print(f"[WARN] 跳过无法解析的文件: {fake_name}, 错误: {e}")
                continue

        print(f"[INFO] {self.mode} 模式共加载 {len(pairs)} 对 (real, fake)")
        return pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        real_path, fake_path, label = self.pairs[idx]

        # 读取图像 (BGR → RGB)
        real_img = cv2.cvtColor(cv2.imread(str(real_path)), cv2.COLOR_BGR2RGB)
        fake_img = cv2.cvtColor(cv2.imread(str(fake_path)), cv2.COLOR_BGR2RGB)

        # 转为 PIL 格式以兼容 transform
        real_img = Image.fromarray(real_img)
        fake_img = Image.fromarray(fake_img)

        # 应用 transform
        if self.transform_real:
            real_img = self.transform_real(real_img)
        if self.transform_fake:
            fake_img = self.transform_fake(fake_img)

        return real_img, fake_img, torch.tensor(label, dtype=torch.long)

class MegaFSCelebAPairDataset(Dataset):
    def __init__(self, celeba_root, megafs_root, source_transform=None, target_transform=None, mode="train"):
        """
        Args:
            celeba_root (str): CelebA-HQ 图像路径
            megafs_root (str): MegaFS 根目录（含多个伪造子文件夹）
            source_transform/target_transform (callable): 图像变换
        """
        self.celeba_root =Path(celeba_root) 
        self.megafs_root = Path(megafs_root)
        self.source_transform = source_transform
        self.target_transform = target_transform

        self.real_dict = {}

        IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        # for img_path in self.celeba_root.iterdir():
        #     if img_path.suffix.lower() in IMG_EXTENSIONS:
        #         img_id = img_path.stem  # 获取文件名（不含扩展名）
        #         self.real_dict[img_id] = img_path

        # print(f"CelebA images: {len(self.real_dict)}")

        # 收集所有伪造图像路径（包含子文件夹）
        self.fake_images = []
        for subfolder in ['FTM', 'IDInjection', 'LCR']:
            subdir = self.megafs_root / subfolder
            if not subdir.exists():
                print(f"subdir {subdir} not exist")
                continue
            for img_path in subdir.iterdir():
                if img_path.suffix.lower() in IMG_EXTENSIONS:
                    self.fake_images.append(img_path)

        # print(f"MegaFS fake images: {len(self.fake_images)}")

        # 构建真伪图像对
        full_pairs = self._make_pairs()
        if mode == "train":
            self.pairs = full_pairs[:12500] + full_pairs[30000:42500] + full_pairs[60000:72500]
        else:
            self.pairs = full_pairs[29000:30000] + full_pairs[59000:60000] + full_pairs[89000:90000]
        # print(f"Valid pairs: {len(self.pairs)}")

    def _make_pairs(self):
        pairs = []
        for fake_path in tqdm(self.fake_images, desc="Building dataset"):
            fname = os.path.basename(fake_path)
            name_no_ext = os.path.splitext(fname)[0]
            if '_' not in name_no_ext:
                continue

            target_id, source_id = name_no_ext.split('_', 1)
            if int(target_id) >= 0 and int(target_id) < 30000:
                real_path = self.celeba_root / f"{target_id}.jpg"

                pairs.append([real_path, 
                              fake_path, 
                              int(target_id)
                ])
        return pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        real_path, fake_path, target_id = self.pairs[idx]

        real_img = Image.open(real_path).convert("RGB")
        fake_img = Image.open(fake_path).convert("RGB")

        if self.target_transform:
            real_img = self.target_transform(real_img)
        if self.source_transform:
            fake_img = self.source_transform(fake_img)


        return fake_img, real_img
        # return (real_path, fake_path), target_id
    #

class MegaFSCelebASubfolderPairDataset(Dataset):
    def __init__(self, celeba_root, megafs_root, subfolder, source_transform=None, target_transform=None, ratio=1.0):
        """
        Args:
            celeba_root (str): CelebA-HQ 图像路径
            megafs_root (str): MegaFS 根目录（含多个伪造子文件夹）
            subfolder (str): 仅使用的子文件夹，需为 'FTM'/'IDInjection'/'LCR'
            ratio (float): 使用数据的比例 (0, 1]
            source_transform/target_transform (callable): 图像变换
        """
        self.celeba_root =Path(celeba_root) 
        self.megafs_root = Path(megafs_root)
        self.source_transform = source_transform
        self.target_transform = target_transform
        self.subfolder = subfolder
        self.ratio = ratio

        self.real_dict = {}

        IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

        if self.subfolder not in {'FTM', 'IDInjection', 'LCR'}:
            raise ValueError("subfolder must be one of {'FTM', 'IDInjection', 'LCR'}")
        self.fake_images = []
        subdir = self.megafs_root / self.subfolder
        if not subdir.exists():
            raise FileNotFoundError(f"subdir {subdir} not exist")
        for img_path in subdir.iterdir():
            if img_path.suffix.lower() in IMG_EXTENSIONS:
                self.fake_images.append(img_path)

        if not (0.0 < self.ratio <= 1.0):
            raise ValueError("ratio must be in (0, 1]")
        self.pairs = self._make_pairs()
        if self.ratio < 1.0:
            keep_count = max(1, int(len(self.pairs) * self.ratio))
            self.pairs = self.pairs[:keep_count]

    def _make_pairs(self):
        pairs = []
        for fake_path in tqdm(self.fake_images, desc="Building dataset"):
            fname = os.path.basename(fake_path)
            name_no_ext = os.path.splitext(fname)[0]
            if '_' not in name_no_ext:
                continue

            target_id, source_id = name_no_ext.split('_', 1)
            if int(target_id) >= 0 and int(target_id) < 30000:
                real_path = self.celeba_root / f"{target_id}.jpg"

                pairs.append([real_path, 
                              fake_path, 
                              int(target_id)
                ])
        return pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        real_path, fake_path, target_id = self.pairs[idx]

        real_img = Image.open(real_path).convert("RGB")
        fake_img = Image.open(fake_path).convert("RGB")

        if self.target_transform:
            real_img = self.target_transform(real_img)
        if self.source_transform:
            fake_img = self.source_transform(fake_img)

        return fake_img, real_img, target_id

class ConcatTripletDataset(Dataset):
    """
    处理 3图水平拼接的数据集类。
    假设图像格式为 [source | target | fake] 横向拼接，
    总尺寸为 768x256 (即每张子图 256x256)。
    """
    def __init__(self, data_dir, transform=None, return_source=False, mode="train", ratio=0.1):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.return_source = return_source
        self.mode = mode
        self.ratio = ratio
        
        # 获取所有支持的图像文件并排序，保证顺序一致
        valid_extensions = ('.png', '.jpg', '.jpeg', '.webp')
        self.image_files = sorted([
            f for f in os.listdir(self.data_dir) 
            if f.lower().endswith(valid_extensions)
        ])

        if self.mode not in {"train", "test"}:
            raise ValueError("mode must be 'train' or 'test'")
        if not (0.0 <= self.ratio <= 1.0):
            raise ValueError("ratio must be in [0, 1]")

        split_idx = int(len(self.image_files) * (1.0 - self.ratio))
        if self.mode == "train":
            self.image_files = self.image_files[:split_idx]
        else:
            self.image_files = self.image_files[split_idx:]

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = self.data_dir / img_name
        
        # 读取完整图像 (768x256)
        img = Image.open(img_path).convert('RGB')
        
        # 动态获取宽高，增强代码的鲁棒性 (即使后续尺寸变成 1536x512 也能自适应)
        w, h = img.size
        patch_w = w // 3
        
        # 使用 PIL 的 crop(left, upper, right, lower) 进行裁剪
        source_img = img.crop((0, 0, patch_w, h))           # 左：0 ~ 256
        target_img = img.crop((patch_w, 0, patch_w * 2, h)) # 中：256 ~ 512
        fake_img = img.crop((patch_w * 2, 0, w, h))         # 右：512 ~ 768
        
        # 应用图像变换 (ToTensor, Normalize等)
        if self.transform:
            source_img = self.transform(source_img)
            target_img = self.transform(target_img)
            fake_img = self.transform(fake_img)
            
        if self.return_source:
            return source_img, target_img, fake_img, img_name

        # 默认保持与测试脚本兼容
        return fake_img, target_img, img_name

# =====================================================================
# 2. 导出逻辑主函数
# =====================================================================
def export_split_images(data_dir, output_root, mode="train", ratio=0.1):
    """
    读取大图数据集，并将拆分后的 source, target, fake 图片保存到独立文件夹中
    """
    output_root = Path(output_root) / mode
    source_dir = output_root / "source"
    target_dir = output_root / "target"
    fake_dir = output_root / "fake"

    # 创建输出目录
    for d in [source_dir, target_dir, fake_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # 核心设计点：保存图片时不需要做复杂的数据增强（如 Normalize, ToTensor 丢弃了 PIL 属性）
    # 所以为了方便直接保存，我们这里不用额外的 transform，保持它输出 PIL.Image 对象
    dataset = ConcatTripletDataset(
        data_dir=data_dir,
        transform=None,         # 不做张量变换，直接拿 PIL 对象保存
        return_source=True,     # 必须强制开启，否则拿不到 source 图
        mode=mode,
        ratio=ratio
    )

    print(f"=========================================")
    print(f"开始处理数据集模式: [{mode}]，检测到共 {len(dataset)} 张大图。")
    print(f"导出目标根目录: {output_root}")
    print(f"=========================================")

    # 开始遍历保存
    for i in tqdm(range(len(dataset)), desc=f"Exporting {mode}"):
        source_img, target_img, fake_img, img_name = dataset[i]
        
        # 确保文件名一致，保存到对应的独立子文件夹中
        source_img.save(source_dir / img_name)
        target_img.save(target_dir / img_name)
        fake_img.save(fake_dir / img_name)

    print(f"✨ [{mode}] 集合处理完毕！图片已成功分别保存在 source/, target/, fake/ 文件夹下。")
    
class FFHQE4SDataset(Dataset):
    def __init__(self, root_dir, transform=None, train=True, split_ratio=0.9, seed=42):
        """
        :param root_dir: 数据集根目录
        :param transform: 预处理操作
        :param train: True 为训练集，False 为测试集
        :param split_ratio: 训练集所占比例 (默认 0.9，即 90% 训练，10% 测试)
        :param seed: 随机种子，极其重要！确保 train 和 test 的划分是绝对隔离且可复现的
        """
        self.real_dir = os.path.join(root_dir, 'real')
        self.fake_dir = os.path.join(root_dir, 'fake')
        self.transform = transform
        self.train = train
        
        # 1. 获取所有 fake 图像的文件名
        all_fake_names = [f for f in os.listdir(self.fake_dir) if f.endswith(('.png', '.jpg'))]
        
        # 2. 强制排序：消除不同操作系统 os.listdir 读取顺序不一致的隐患
        all_fake_names.sort()
        
        # 3. 设置随机种子并打乱
        # 这一步保证了无论你实例化多少次 Dataset，打乱后的列表顺序永远是一样的
        random.seed(seed)
        random.shuffle(all_fake_names)
        
        # 4. 根据比例划分数据集
        split_idx = int(len(all_fake_names) * split_ratio)
        
        if self.train:
            self.fake_names = all_fake_names[:split_idx]
        else:
            self.fake_names = all_fake_names[split_idx:]
            
        # 5. 校验数据完整性
        self._validate_dataset()
        
        # 打印加载信息，方便终端确认
        mode = "Train" if self.train else "Test"
        print(f"[{mode} Dataset] 加载完成，共包含 {len(self.fake_names)} 个样本 (Seed: {seed}).")

    def _validate_dataset(self):
        missing_reals = 0
        for fake_name in self.fake_names:
            real_name = self._get_real_name(fake_name)
            if not os.path.exists(os.path.join(self.real_dir, real_name)):
                missing_reals += 1
                
        if missing_reals > 0:
            print(f"警告: 发现 {missing_reals} 个 fake 图像没有对应的 real 图像。")

    def _get_real_name(self, fake_name):
        return fake_name.split('_to_')[-1]

    def __len__(self):
        return len(self.fake_names)

    def __getitem__(self, idx):
        fake_name = self.fake_names[idx]
        real_name = self._get_real_name(fake_name)
        
        fake_path = os.path.join(self.fake_dir, fake_name)
        real_path = os.path.join(self.real_dir, real_name)
        
        fake_img = Image.open(fake_path).convert('RGB')
        real_img = Image.open(real_path).convert('RGB')
        
        if self.transform:
            fake_tensor = self.transform(fake_img)
            real_tensor = self.transform(real_img)
        else:
            fake_tensor = fake_img
            real_tensor = real_img
            
        return {
            'fake': fake_tensor,
            'real': real_tensor,
            'fake_name': fake_name,
            'real_name': real_name
        }

class CDFFramePairImageDataset(Dataset):
    """
    CDF 帧对数据集。

    目录结构：
      /mnt/e/dataset/cdf/id*/0000000_fake.jpg
      /mnt/e/dataset/cdf/id*/0000000_real.jpg

    默认返回: fake_img, real_img
    可选返回: fake_img, real_img, label, frame_name
    """

    IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

    def __init__(self,
                 root_dir='/mnt/e/dataset/cdf',
                 transform=None,
                 mode='train',
                 shuffle_split=False,
                 split_ratio=0.9,
                 ratio=1.0,
                 seed=42,
                 return_label=False,
                 return_name=False):
        self.root_dir = Path(root_dir)
        if not self.root_dir.exists() and str(self.root_dir).startswith('/mnf/'):
            alt_root = Path(str(self.root_dir).replace('/mnf/', '/mnt/', 1))
            if alt_root.exists():
                self.root_dir = alt_root

        if not self.root_dir.exists():
            raise FileNotFoundError(f'CDF root not found: {self.root_dir}')

        if mode not in {'train', 'test'}:
            raise ValueError("mode must be 'train' or 'test'")
        if not (0.0 < split_ratio < 1.0):
            raise ValueError('split_ratio must be in (0, 1)')
        if not (0.0 < ratio <= 1.0):
            raise ValueError('ratio must be in (0, 1]')

        self.transform = transform
        self.return_label = return_label
        self.return_name = return_name

        pairs = self._collect_pairs()
        if shuffle_split:
            rng = random.Random(seed)
            rng.shuffle(pairs)

        split_idx = int(len(pairs) * split_ratio)
        if mode == 'train':
            pairs = pairs[:split_idx]
        else:
            pairs = pairs[split_idx:]

        if ratio < 1.0 and len(pairs) > 0:
            keep_count = max(1, int(len(pairs) * ratio))
            pairs = pairs[:keep_count]

        self.pairs = pairs

    def _collect_pairs(self):
        pairs = []
        id_dirs = sorted([
            d for d in self.root_dir.iterdir()
            if d.is_dir() and d.name.startswith('id')
        ])

        for id_dir in id_dirs:
            id_name = id_dir.name
            fake_files = sorted([
                p for p in id_dir.iterdir()
                if p.is_file()
                and p.suffix.lower() in self.IMG_EXTENSIONS
                and '_fake' in p.stem
            ])

            for fake_path in fake_files:
                real_name = fake_path.name.replace('_fake', '_real')
                real_path = id_dir / real_name
                if real_path.exists():
                    pairs.append((fake_path, real_path, id_name, fake_path.name))

        return pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        fake_path, real_path, id_name, frame_name = self.pairs[idx]

        # 明确使用 PIL Image 读取
        fake_img = Image.open(fake_path).convert('RGB')
        real_img = Image.open(real_path).convert('RGB')

        if self.transform is not None:
            fake_img = self.transform(fake_img)
            real_img = self.transform(real_img)

        outputs = [fake_img, real_img]
        if self.return_label:
            outputs.append(int(id_name[2:]) if id_name.startswith('id') else -1)
        if self.return_name:
            outputs.append(frame_name)

        return tuple(outputs) if len(outputs) > 2 else (fake_img, real_img)
    
class VGGCBASimFramePairDataset(Dataset):
    """
    为 VGG_CBA_Sim_test 构建 fake-real 帧对。

    规则：
    - fake: /mnt/e/dataset/VGG_CBA_Sim_test/<id_folder>/<fake_name>
    - real: /mnt/e/dataset/VGGface2/<split>/<id_folder>/<suffix_after_to_>.<ext>
    - 其中 <suffix_after_to_> 为 fake 文件名中 `to_` 之后的全部字符串（去扩展名）

    默认返回: fake_img, real_img
    可选返回: fake_img, real_img, id_folder, src_img
    """
    IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

    def __init__(self,
                 fake_root='/home/xy/datasets/CBA_Sim',
                 tgt_root= '/home/xy/datasets/VGGface2',
                 src_root= '/home/xy/datasets/CelebA-HQ-img_aligned',
                 mode='train',
                 output_size=(112, 112),
                 transform=None,
                 ratio=1.0,
                 seed=42,
                 return_src=False
                 ):
        self.fake_root = Path(fake_root)
        self.tgt_root = Path(tgt_root)
        self.src_root = Path(src_root)
        self.mode = mode
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize(output_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
        else:
            self.transform = transform
        self.return_src = return_src

        if not self.fake_root.exists():
            raise FileNotFoundError(f'fake_root not found: {self.fake_root}')
        if not self.tgt_root.exists():
            raise FileNotFoundError(f'tgt_root not found: {self.tgt_root}')
        if not self.src_root.exists():
            raise FileNotFoundError(f'src_root not found: {self.src_root}')
        if not (0.0 < ratio <= 1.0):
            raise ValueError('ratio must be in (0, 1]')

        mapping_name = f'vgg_class_to_idx_{self.mode}.json'
        mapping_path = Path(__file__).resolve().parent / mapping_name
        if not mapping_path.exists():
            mapping_path = Path(mapping_name)
        with open(mapping_path, 'r') as f:
            self.class_to_idx = json.load(f)

        pairs = self._collect_pairs()

        if ratio < 1.0 and len(pairs) > 0:
            # rng = random.Random(seed)
            # rng.shuffle(pairs)           
            keep_count = max(1, int(len(pairs) * ratio))
            pairs = pairs[:keep_count]

        self.pairs = pairs

    def _parse_fake_name(self, fake_name):
        if '_to_' not in fake_name:
            return None

        src_name, tgt_name = fake_name.split('_to_', 1)
        tgt_stem = Path(tgt_name).stem
        if not src_name or not tgt_stem:
            return None

        return src_name, tgt_stem

    def _collect_pairs(self):
        pairs = []

        id_folders = sorted([
            d for d in (self.fake_root / self.mode).iterdir()
            if d.is_dir()
        ])

        for id_dir in id_folders:
            id_folder = id_dir.name
            for fake_imgs in sorted((self.fake_root / self.mode / id_folder).glob('*')):
                if not fake_imgs.is_file() or fake_imgs.suffix.lower() not in self.IMG_EXTENSIONS:
                    continue

                parsed_name = self._parse_fake_name(fake_imgs.name)
                if parsed_name is None:
                    continue

                src, tgt = parsed_name
                tgt_path = self.tgt_root / self.mode / id_folder / Path(tgt + '.jpg')
                fake_path = self.fake_root / self.mode / id_folder / fake_imgs
                src_path = self.src_root / (src + '.jpg')
                label = self.class_to_idx[id_folder]
                pairs.append((str(fake_path), str(tgt_path), label, str(src_path)))

        return pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        fake_path, real_path, label, src_path = self.pairs[idx]

        fake_img = Image.open(fake_path).convert('RGB')
        tgt_img = Image.open(real_path).convert('RGB')

        if self.transform is not None:
            fake_img = self.transform(fake_img)
            tgt_img = self.transform(tgt_img)
      
        if self.return_src:
            src_img = Image.open(src_path).convert('RGB')
            src_img = self.transform(src_img)  
        else:
            src_img = torch.zeros_like(tgt_img)

        return fake_img, tgt_img, src_img, label

from typing import Callable, List, Optional, Tuple

class CelebDFAlignedDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        transform: Optional[Callable] = None,
        extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png'),
    ) -> None:
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f'root not found: {self.root}')

        self.extensions = tuple(e.lower() for e in extensions)

        # Build class -> index mapping from folder names (sorted)
        id_dirs = sorted([p for p in self.root.iterdir() if p.is_dir()])
        self.class_to_idx = {d.name: i for i, d in enumerate(id_dirs)}

        # Default transform if none provided
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ])
        else:
            self.transform = transform

        # Collect pairs: for each *_fake.jpg, find corresponding *_real.jpg
        self.samples: List[Tuple[Path, Path, int]] = []

        for id_dir in id_dirs:
            label = self.class_to_idx[id_dir.name]
            for p in sorted(id_dir.iterdir()):
                name = p.name
                if not any(name.lower().endswith(ext) for ext in self.extensions):
                    continue
                if name.endswith('_fake.png') or name.endswith('_fake.jpg'):
                    real_name = name.rsplit('_fake', 1)[0] + '_real' + name.rsplit('_fake', 1)[1]
                    real_path = id_dir / real_name
                    if real_path.exists():
                        self.samples.append((p, real_path, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        fake_path, real_path, label = self.samples[index]
        id_name = fake_path.parent.name

        fake_img = Image.open(fake_path).convert('RGB')
        real_img = Image.open(real_path).convert('RGB')

        if self.transform is not None:
            fake_img = self.transform(fake_img)
            real_img = self.transform(real_img)

        # Return: fake_img, real_img, label_index, label_name
        return fake_img, real_img, torch.tensor(label, dtype=torch.long), id_name
    
class SelfSwap(Dataset):
    def __init__(self,
                 real_root,
                 fake_root,
                 transform=None,
                 mode='train',
                 ratio=1.0,
                 seed=42
                 ):
        super().__init__()
        if not (0.0 < ratio <= 1.0):
            raise ValueError('ratio must be in (0, 1]')
        
        self.ratio = ratio
        self.mode = mode
        
        self.transform = transforms.Compose(
            [transforms.Resize((112, 112)),
             transforms.ToTensor(),
             transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])]
        ) if transform is None else transform
        self.train_pairs, self.test_pairs = self._collect_pairs(real_root, fake_root)

    def _collect_pairs(self, real_root, fake_root):
        pairs = []
        real_root = Path(real_root)
        fake_root = Path(fake_root)

        for real_img in sorted(glob.glob(str(real_root / '*.*'))):
            if not real_img.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp',)):
                continue
            img_name = os.path.basename(real_img)
            real_path = real_root / real_img
            fake_path = fake_root / real_img
            if not fake_path.exists():
                print(f"Warning: No matching fake image for {real_img}")
                continue
            pairs.append((real_path, fake_path, img_name))
        pairs = pairs[:int(len(pairs) * self.ratio)]
        split_idx = int(len(pairs) * 0.9)
        train_pairs = pairs[:split_idx]
        test_pairs = pairs[split_idx:]
        return train_pairs, test_pairs

    def __len__(self):
        if self.mode == 'train':
            return len(self.train_pairs)
        else:
            return len(self.test_pairs)

    def __getitem__(self, idx):
        if self.mode == 'train':
            real_path, fake_path, img_name = self.train_pairs[idx]
        else:
            real_path, fake_path, img_name = self.test_pairs[idx]
        real_img = Image.open(real_path).convert('RGB')
        fake_img = Image.open(fake_path).convert('RGB')

        if self.transform:
            real_img = self.transform(real_img)
            fake_img = self.transform(fake_img)

        return real_img, fake_img, img_name

# def main():
#     import argparse

#     parser = argparse.ArgumentParser(description="Test and visualize ConcatTripletDataset outputs.")
#     parser.add_argument("--data_dir", type=str, required=False, help="Directory with concatenated triplet images.")
#     parser.add_argument("--index", type=int, default=0, help="Sample index to visualize.")
#     args = parser.parse_args()

#     transform = transforms.Compose([
#         transforms.Resize((256, 256)),
#         transforms.ToTensor(),
#         transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
#     ])

#     dataset = CDFFramePairImageDataset(
#         "/home/wsl/datasets/celebdf_aligned", 
#         return_label=True,
#         return_name=True, 
#         transform=transform)
#     if len(dataset) == 0:
#         raise ValueError("Dataset is empty. Check --data_dir path and image files.")

#     idx = max(0, min(args.index, len(dataset) - 1))
#     real_img, fake_img, fake_name, real_name = dataset[idx]       ``

#     # Denormalize for visualization
#     def _denorm(img):
#         return (img * 0.5 + 0.5).clamp(0.0, 1.0)

#     vis_target = _denorm(real_img)
#     vis_fake = _denorm(fake_img)
#     if isinstance(fake_name, str):
#         title = f"FFHQE4SDataset sample: {fake_name}"
#     else:
#         title = "FFHQE4SDataset sample"

#     grid = make_grid([vis_target, vis_fake], nrow=2)

#     plt.figure(figsize=(12, 4))
#     plt.imshow(grid.permute(1, 2, 0))
#     plt.title(title)
#     plt.axis("off")
#     plt.tight_layout()
#     plt.show()


if __name__ == "__main__":
    # main()
    # =====================================================================
    # 3. 参数配置 (请根据你自己的实际路径进行修改)
    # =====================================================================
    DATA_DIR = "/mnt/e/dataset/megafs/MegaFS-FF++/swapped_faces"   # 你原本存放 768x256 拼接大图的文件夹
    OUTPUT_ROOT = "/mnt/e/dataset/megafs/MegaFS-FF++/split_dataset"            # 你希望导出的分离后数据集根目录
    SPLIT_RATIO = 0                           # 划分比例，必须与你跑实验时的设置完全一致
    
    # 导出 train 集合
    export_split_images(data_dir=DATA_DIR, output_root=OUTPUT_ROOT, mode="train", ratio=SPLIT_RATIO)
    
    # 导出 test 集合
    export_split_images(data_dir=DATA_DIR, output_root=OUTPUT_ROOT, mode="test", ratio=SPLIT_RATIO)