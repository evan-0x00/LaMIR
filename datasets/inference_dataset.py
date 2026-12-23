import os

from torch.utils.data import Dataset
from PIL import Image
from utils import data_utils
import sys
from pathlib import Path
import torch
sys.path.append(".")
sys.path.append("..")


class InferenceDataset(Dataset):

	def __init__(self, root, opts, transform=None):
		self.paths = sorted(data_utils.make_dataset(root))
		self.transform = transform
		self.opts = opts

	def __len__(self):
		return len(self.paths)

	def __getitem__(self, index):
		from_path = self.paths[index]
		from_im = Image.open(from_path)
		from_im = from_im.convert('RGB') if self.opts.label_nc == 0 else from_im.convert('L')
		if self.transform:
			from_im = self.transform(from_im)
		return from_im

class RealFakePairDataset(Dataset):
    def __init__(self, real_root, fake_root, opts, transform=None):
        self.real_root = Path(real_root)
        self.fake_root = Path(fake_root)
        self.transform = transform
        self.opts = opts
        self.pairs = []
        
        self._collect_pairs()

    def _collect_pairs(self):
        # 获取所有伪造图片文件
        fake_files = [f for f in self.fake_root.iterdir() if f.is_file() and f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']]
        
        for fake_path in fake_files:
            fake_filename = fake_path.stem  # 文件名（不含扩展名），如 "id0_id1_0000_aligned"
            
            # 解析伪造文件名格式: "id0_id1_0000_aligned"
            parts = fake_filename.split('_')
            if len(parts) < 4:
                continue
            
            source_id = parts[0]  # id0
            scene = parts[2]      # 0000
            
            # 构建真实图片文件名: "id0_0000_aligned.bmp"
            real_filename = f"{source_id}_{scene}_aligned{fake_path.suffix}"
            real_path = self.real_root / real_filename
            
            if not real_path.exists():
                # 如果没有完全匹配的，尝试其他可能的扩展名
                for ext in ['.bmp', '.jpg', '.jpeg', '.png']:
                    real_filename = f"{source_id}_{scene}_aligned{ext}"
                    real_path = self.real_root / real_filename
                    if real_path.exists():
                        break
                else:
                    # 仍然没找到，跳过这个伪造图片
                    continue
            
            # 获取身份标签
            try:
                identity_str = source_id  # 'id0'
                identity_num = int(identity_str.replace('id', ''))
            except:
                identity_num = 0  # 默认值
            
            self.pairs.append((real_path, fake_path, identity_num))
        
        print(f"成功收集 {len(self.pairs)} 对真实-伪造图像对")
        if len(self.pairs) > 0:
            print(f"示例: {self.pairs[0][0].name} <-> {self.pairs[0][1].name}")
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        real_path, fake_path, label = self.pairs[idx]
        
        try:
            # 读取图像
            real_img = Image.open(str(real_path)).convert('RGB')
            fake_img = Image.open(str(fake_path)).convert('RGB')
            
            # 应用转换
            if self.transform:
                real_img = self.transform(real_img)
                fake_img = self.transform(fake_img)
            
            return real_img, fake_img, torch.tensor(label, dtype=torch.long)
        
        except Exception as e:
            print(f"读取图像失败: {real_path} 或 {fake_path}")
            print(f"错误: {str(e)}")
            # 返回空数据或跳过
            return self.__getitem__((idx + 1) % len(self))
        
class CDFVFramePairs(Dataset):
    def __init__(self, frame_path, source_transform=None, target_transform=None):
        super().__init__()
        self.path = frame_path
        self.pairs = self._build_pairs()
        self.source_transform = source_transform
        self.target_transform = target_transform

    def _build_pairs(self):
        pairs = []
        for id_ in os.listdir(self.path):
            id_path = os.path.join(self.path, id_)
            if not os.path.isdir(id_path) or id_.startswith('.'):
                continue
                
            frame_dict = {}
            for file_name in os.listdir(id_path):
                # 过滤掉非图像文件
                if not file_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    continue
                
                # 针对 0000000_real.jpg / 0000000_fake.jpg 的精准切分
                parts = file_name.split('_')
                if len(parts) != 2:
                    # 发现任何不符合规范的命名直接跳过，防止脏数据污染
                    continue 
                    
                prefix = parts[0]
                type_ = parts[1].split('.')[0].lower() # 提取 'real' 或 'fake'

                if prefix not in frame_dict:
                    frame_dict[prefix] = {}
                
                if type_ == 'real':
                    frame_dict[prefix]['real'] = file_name
                elif type_ == 'fake':
                    frame_dict[prefix]['fake'] = file_name

            # 遍历字典，只有当同一个 prefix 下同时包含 real 和 fake 时，才算作有效的一对
            valid_pairs_count = 0
            for prefix, files in frame_dict.items():
                if 'real' in files and 'fake' in files:
                    real_path = os.path.join(id_path, files['real'])
                    fake_path = os.path.join(id_path, files['fake'])
                    pairs.append((fake_path, real_path,id_)) # 强制顺序：(Fake/Source, Real/Target)
                    valid_pairs_count += 1
            
            # 可以在这里加一行监控，看看是不是有大量配对失败的孤立帧
            # if valid_pairs_count != len(frame_dict):
            #     print(f"Warning: Directory {id_} has un-paired frames.")

        assert len(pairs) > 0, "No valid pairs found! Dataset is empty or parsing failed."
        return pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        fake_path, real_path ,id= self.pairs[idx]
        real_img = Image.open(real_path)
        fake_img = Image.open(fake_path)
        if self.source_transform:
            real_img = self.source_transform(real_img)
        if self.target_transform:
            fake_img = self.target_transform(fake_img)
        return fake_img, real_img,id