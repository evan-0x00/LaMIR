import torch
from torch import nn
from configs.paths_config import model_paths
from models.encoders.model_irse import Backbone
import torch.nn.functional as F


class IDLoss(nn.Module):
    def __init__(self):
        super(IDLoss, self).__init__()
        print('Loading ResNet ArcFace')
        self.facenet = Backbone(input_size=112, num_layers=50, drop_ratio=0.6, mode='ir_se')
        self.facenet.load_state_dict(torch.load(model_paths['ir_se50']))
        self.face_pool = torch.nn.AdaptiveAvgPool2d((112, 112))
        self.facenet.eval()

    def extract_feature_map(self, x):
        """
        提取特征图 [B, C, H, W]（Backbone 输出层之前的特征）。
        
        Args:
            x: 输入图像 [B, 3, H, W]
            
        Returns:
            feature_map: 特征图 [B, 512, 7, 7] 或 [B, 512, 14, 14]
        """
        # x = x[:, :, 35:223, 32:220]  # Crop interesting region
        x = self.face_pool(x)
        x = self.facenet.input_layer(x)
        x = self.facenet.body(x)
        # x 现在是特征图 [B, 512, 7, 7]
        return x

    def feature_map_to_vector(self, feature_map):
        """
        将特征图转换为特征向量 [B, D]。
        
        Args:
            feature_map: 特征图 [B, 512, 7, 7] 或 [B, 512, 14, 14]
            
        Returns:
            feat_vector: 特征向量 [B, 512]
        """
        # 通过 output_layer（包括 BN、Flatten、Linear、BN）处理
        x = self.facenet.output_layer(feature_map)
        # 最后进行 L2 归一化
        x_feats = F.normalize(x, p=2, dim=1)
        return x_feats

    def extract_feats(self, x):
        """
        提取并返回特征向量 [B, D]（原有接口，保持向后兼容）。
        
        内部调用 extract_feature_map 和 feature_map_to_vector 两个步骤。
        """
        feature_map = self.extract_feature_map(x)
        x_feats = self.feature_map_to_vector(feature_map)
        # x_feats_normed = F.normalize(x_feats, p=2, dim=1)
        return x_feats

    def forward(self, y_hat, y, x):
        n_samples = x.shape[0]
        x_feats = self.extract_feats(x)
        y_feats = self.extract_feats(y)  # Otherwise use the feature from there
        y_hat_feats = self.extract_feats(y_hat)
        y_feats = y_feats.detach()
        loss = 0
        sim_improvement = 0
        id_logs = []
        count = 0
        for i in range(n_samples):
            diff_target = y_hat_feats[i].dot(y_feats[i])
            diff_input = y_hat_feats[i].dot(x_feats[i])
            diff_views = y_feats[i].dot(x_feats[i])
            id_logs.append({'diff_target': float(diff_target),
                            'diff_input': float(diff_input),
                            'diff_views': float(diff_views)})
            loss += 1 - diff_target
            id_diff = float(diff_target) - float(diff_views)
            sim_improvement += id_diff
            count += 1

        return loss / count, sim_improvement / count, id_logs
