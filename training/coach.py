import os
import math
import matplotlib
import matplotlib.pyplot as plt
from numpy import real

matplotlib.use('Agg')

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard.writer import SummaryWriter
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler

from utils import common, train_utils
from criteria import id_loss, w_norm, moco_loss
from configs import data_configs
from datasets.images_dataset import ImagesDataset
from criteria.lpips.lpips import LPIPS
from models.midr import midr
from training.ranger import Ranger
from utils.train_utils import KLAnnealingScheduler

from datasets.my_datasets import CDFFramePairImageDataset, MegaFSCelebAPairDataset, MegaFSCelebASubfolderPairDataset, VGGCBASimFramePairDataset
from pathlib import Path
from models.stylegan2.model import Discriminator
from typing import Optional
from models.midr import VAEEncoder


class Coach:
    def __init__(self, opts):
        self.opts = opts

        self.global_step = 0

        self.device = 'cuda:0'  # TODO: Allow multiple GPU? currently using CUDA_VISIBLE_DEVICES
        self.opts.device = self.device

        self.use_amp = torch.cuda.is_available() and self.device.startswith('cuda')
        self.use_amp=False
        print(f'Automatic Mixed Precision enabled: {self.use_amp}')

        if self.opts.use_wandb:
            from utils.wandb_utils import WBLogger
            self.wb_logger = WBLogger(self.opts)

        self.grad_accum_step = self.opts.grad_accum_step

        # Initialize network
        self.net = midr(self.opts).to(self.device)


        # Initialize loss
        if self.opts.id_lambda > 0 and self.opts.moco_lambda > 0:
            raise ValueError('Both ID and MoCo loss have lambdas > 0! Please select only one to have non-zero lambda!')

        self.vae = VAEEncoder().to(self.device).eval()

        self.mse_loss = nn.MSELoss().to(self.device).eval()
        if self.opts.lpips_lambda > 0:
            self.lpips_loss = LPIPS(net_type='alex').to(self.device).eval()
        if self.opts.id_lambda > 0:
            self.id_loss = id_loss.IDLoss().to(self.device).eval()
        if self.opts.w_norm_lambda > 0:
            self.w_norm_loss = w_norm.WNormLoss(start_from_latent_avg=self.opts.start_from_latent_avg)
        if self.opts.moco_lambda > 0:
            self.moco_loss = moco_loss.MocoLoss().to(self.device).eval()

        # Initialize optimizer (ignore frozen parameters)
        trainable_params = filter(lambda p: p.requires_grad, self.net.parameters())
        self.optimizer = self.configure_optimizers(trainable_params)
        self.scaler = GradScaler(enabled=self.use_amp)


        # Initialize dataset
        # self.train_dataset, self.test_dataset = self.configure_datasets()
        self.train_dataset, self.test_dataset = self.custom_datasets()
        self.train_dataloader = DataLoader(self.train_dataset,
                                           batch_size=2 if self.opts.debug else self.opts.batch_size,
                                           shuffle=True,
                                           num_workers=0 if self.opts.debug else int(self.opts.workers),
                                           drop_last=True,
                                           pin_memory=not self.opts.debug)
        self.test_dataloader = DataLoader(self.test_dataset,
                                          batch_size=2 if self.opts.debug else self.opts.batch_size,
                                          shuffle=False,
                                          num_workers=0 if self.opts.debug else int(self.opts.test_workers),
                                          drop_last=True,
                                          pin_memory=not self.opts.debug)

        # Initialize logger
        log_dir = os.path.join(opts.exp_dir, 'logs')
        os.makedirs(log_dir, exist_ok=True)
        self.logger = SummaryWriter(log_dir=log_dir)

        # Initialize checkpoint dir
        self.checkpoint_dir = os.path.join(opts.exp_dir, 'checkpoints')
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.best_val_loss = None
        if self.opts.save_interval is None:
            self.opts.save_interval = self.opts.max_steps

        self._try_resume_training()
    
    def load_checkpoint(self, checkpoint_path):
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        #  恢复 global_step（关键！）
        self.global_step = checkpoint.get('global_step', 0)
        print(f"Resuming from step {self.global_step}")
        # 恢复模型权重
        self.net.load_state_dict(checkpoint['state_dict'])
        #  恢复优化器状态（保持动量/学习率调度连续性）
        if "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        elif "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer'])
        # 恢复 latent_avg（如果存在）
        if self.opts.start_from_latent_avg and 'latent_avg' in checkpoint:
            self.net.latent_avg = checkpoint['latent_avg']
        #  恢复 AMP scaler 状态（避免初始 loss scale 不稳定）
        if hasattr(self, 'scaler') and self.scaler and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        elif hasattr(self, 'scaler') and self.scaler and 'scaler' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler'])


    def train(self):
        self.net.train()
        self.optimizer.zero_grad()
        max_steps = 2 if self.opts.debug else self.opts.max_steps
        while self.global_step < max_steps:
            for batch_idx, batch in enumerate(self.train_dataloader):
                x, y, *ids = batch
                x, y = x.to(self.device).float(), y.to(self.device).float()
                featmap_y = self.vae(y)
                featmap_x = self.vae(x)
                featvec_y = self.id_loss.extract_feats(y)

                with autocast(enabled=self.use_amp):   
                    ret = self.net.forward(fake_img=x, featmap_fake=featmap_x, featmap_y=featmap_y, featvec_y=featvec_y)

                    images = ret["images"]
                    feat_loss = ret["feat_loss"]
                    # f_attr = ret["f_attr"]
                    # f_id_fake = ret["f_id_fake"]
                    rec_loss = ret["rec_loss"]

                    loss, loss_dict, id_logs = self.calc_loss(x, y, images)
                    total_loss = (1.0 * loss + 1.5*feat_loss + rec_loss) / self.grad_accum_step

                self.scaler.scale(total_loss).backward()

                if (batch_idx + 1) % self.grad_accum_step == 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()


                # Debug Mode:Stop Here
                if self.opts.debug:
                    print(f"[Debug] step {self.global_step} loss: {total_loss.item():.4f}")
                    self.global_step += 1
                    if self.global_step >= max_steps:
                        print('Debug run Finished!')
                        return
                    continue

                # Logging related
                if self.global_step % self.opts.image_interval == 0 or (self.global_step < 1000 and self.global_step % 25 == 0):
                    self.parse_and_log_images(id_logs, x, y, images, title='images/train/faces')
                if self.global_step % self.opts.board_interval == 0:
                    loss_dict['feat_loss'] = float(feat_loss)
                    loss_dict['rec_loss'] = float(rec_loss)
                    self.print_metrics(loss_dict, prefix='train')
                    self.log_metrics(loss_dict, prefix='train')
                    self.logger.add_scalar('Loss/rec_Loss_Weighted', rec_loss, self.global_step) # 加权的重建损失，方便观察它的变化趋势
                       

                # Log images of first batch to wandb
                if self.opts.use_wandb and batch_idx == 0:
                    self.wb_logger.log_images_to_wandb(x, y, images, id_logs, prefix="train", step=self.global_step, opts=self.opts)

                # Validation related
                val_loss_dict = None
                if self.global_step % self.opts.val_interval == 0 or self.global_step == max_steps:
                    val_loss_dict = self.validate()
                    if val_loss_dict and (self.best_val_loss is None or val_loss_dict['loss'] < self.best_val_loss):
                        self.best_val_loss = val_loss_dict['loss']
                        self.checkpoint_me(val_loss_dict, is_best=True)

                if self.global_step % self.opts.save_interval == 0 or self.global_step == max_steps:
                    if val_loss_dict is not None:
                        self.checkpoint_me(val_loss_dict, is_best=False)
                    else:
                        self.checkpoint_me(loss_dict, is_best=False)

                if self.global_step == max_steps:
                    print('OMG, finished training!')
                    break

                self.global_step += 1

    def validate(self):
        self.net.eval()
        agg_loss_dict = []
        for batch_idx, batch in enumerate(self.test_dataloader):
            with torch.no_grad():
                x, y, *ids = batch
                x, y = x.to(self.device).float(), y.to(self.device).float()
                featmap_fake = self.vae(x)
                
                ret = self.net.forward(fake_img=x, featmap_fake=featmap_fake)

                images = ret["images"]
                # mse_loss = ret["mse_loss"]
                # mi_loss = ret["mi_loss"]
                # f_fake_spatial = ret["f_fake_spatial"]
                # f_id_emb = ret["f_id_emb"]
                # result_latent = ret["result_latent"]

                loss, cur_loss_dict, id_logs = self.calc_loss(x, y, images)
            agg_loss_dict.append(cur_loss_dict)

            # Logging related (only log first batch to avoid saving too many test images)
            if batch_idx % 10 == 0:
                self.parse_and_log_images(id_logs, x, y, images,
                                          title='images/test/faces',
                                          subscript='{:04d}'.format(batch_idx))

            # Log images of first batch to wandb
            if self.opts.use_wandb and batch_idx == 0:
                self.wb_logger.log_images_to_wandb(x, y, images, id_logs, prefix="test", step=self.global_step, opts=self.opts)

            # For first step just do sanity test on small amount of data
            if self.global_step == 0 and batch_idx >= 4:
                self.net.train()
                return None  # Do not log, inaccurate in first batch

        loss_dict = train_utils.aggregate_loss_dict(agg_loss_dict)
        self.log_metrics(loss_dict, prefix='test')
        self.print_metrics(loss_dict, prefix='test')

        self.net.train()
        return loss_dict

    def checkpoint_me(self, loss_dict, is_best):
        save_name = 'best_model.pt' if is_best else f'iteration_{self.global_step}.pt'
        save_dict = self.__get_save_dict()
        checkpoint_path = os.path.join(self.checkpoint_dir, save_name)
        torch.save(save_dict, checkpoint_path)
        torch.save(save_dict, os.path.join(self.checkpoint_dir, 'iteration_latest.pt'))
        with open(os.path.join(self.checkpoint_dir, 'timestamp.txt'), 'a') as f:
            if is_best:
                f.write(f'**Best**: Step - {self.global_step}, Loss - {self.best_val_loss} \n{loss_dict}\n')
                if self.opts.use_wandb:
                    self.wb_logger.log_best_model()
            else:
                f.write(f'Step - {self.global_step}, \n{loss_dict}\n')

    def configure_optimizers(self, params):
        if self.opts.optim_name == 'adam':
            optimizer = torch.optim.Adam(
                params, 
                lr=self.opts.learning_rate
            )
        else:
            optimizer = Ranger(
                params, 
                lr=self.opts.learning_rate
            )
        return optimizer


    def configure_datasets(self):
        if self.opts.dataset_type not in data_configs.DATASETS.keys():
            Exception(f'{self.opts.dataset_type} is not a valid dataset_type')
        print(f'Loading dataset for {self.opts.dataset_type}')
        dataset_args = data_configs.DATASETS[self.opts.dataset_type]
        transforms_dict = dataset_args['transforms'](self.opts).get_transforms()
        train_dataset = ImagesDataset(source_root=dataset_args['train_source_root'],
                                      target_root=dataset_args['train_target_root'],
                                      source_transform=transforms_dict['transform_source'],
                                      target_transform=transforms_dict['transform_gt_train'],
                                      opts=self.opts)
        test_dataset = ImagesDataset(source_root=dataset_args['test_source_root'],
                                     target_root=dataset_args['test_target_root'],
                                     source_transform=transforms_dict['transform_source'],
                                     target_transform=transforms_dict['transform_test'],
                                     opts=self.opts)
        if self.opts.use_wandb:
            self.wb_logger.log_dataset_wandb(train_dataset, dataset_name="Train")
            self.wb_logger.log_dataset_wandb(test_dataset, dataset_name="Test")
        print(f"Number of training samples: {len(train_dataset)}")
        print(f"Number of test samples: {len(test_dataset)}")
        return train_dataset, test_dataset

    def custom_datasets(self):
        dataset_args = data_configs.DATASETS['ffhq_encode']
        transforms_dict = dataset_args['transforms'](self.opts).get_transforms()

        # if self.opts.dataset_type == 'vggface2_recon':
        #     train_root = Path(self.opts.vggface2_root) / self.opts.vggface2_train_split
        #     test_root = Path(self.opts.vggface2_root) / self.opts.vggface2_test_split
        #     if not test_root.exists():
        #         print(f"[WARN] test split not found: {test_root}, fallback to train split")
        #         test_root = train_root

        #     train_dataset = ImagesDataset(
        #         source_root=str(train_root),
        #         target_root=str(train_root),
        #         source_transform=transforms_dict['transform_test'],
        #         target_transform=transforms_dict['transform_test'],
        #         opts=self.opts,
        #     )
        #     test_dataset = ImagesDataset(
        #         source_root=str(test_root),
        #         target_root=str(test_root),
        #         source_transform=transforms_dict['transform_test'],
        #         target_transform=transforms_dict['transform_test'],
        #         opts=self.opts,
        #     )

        #     print(f"Number of training samples: {len(train_dataset)}")
        #     print(f"Number of test samples: {len(test_dataset)}")
        #     return train_dataset, test_dataset

        # if self.opts.dataset_type == 'vgg_cba_sim':
        #     train_dataset = VGGCBASimFramePairDataset(
        #         fake_root=self.opts.vgg_cba_fake_train_root,
        #         real_root=self.opts.vggface2_root,
        #         real_split=self.opts.vggface2_train_split,
        #         transform_fake=transforms_dict['transform_test'],
        #         transform_real=transforms_dict['transform_test'],
        #         ratio=self.opts.vgg_cba_train_ratio,
        #         return_meta=False,
        #     )
        #     test_dataset = VGGCBASimFramePairDataset(
        #         fake_root=self.opts.vgg_cba_fake_test_root,
        #         real_root=self.opts.vggface2_root,
        #         real_split=self.opts.vggface2_test_split,
        #         transform_fake=transforms_dict['transform_test'],
        #         transform_real=transforms_dict['transform_test'],
        #         ratio=self.opts.vgg_cba_test_ratio,
        #         return_meta=False,
        #     )

        #     print(f"Number of training samples: {len(train_dataset)}")
        #     print(f"Number of test samples: {len(test_dataset)}")
        #     return train_dataset, test_dataset

        # if self.opts.debug:
        #     celeba_path = Path('/home/wsl/datasets/celebaHQ_1024/CelebA-HQ')
        #     megafs_path = Path('/home/wsl/datasets')
        # else:
        #     celeba_path = Path('/home/wsl/datasets/celebaHQ_1024/CelebA-HQ')
        #     megafs_path = Path('/home/wsl/datasets')
        # celeba_root = celeba_path / 'CelebA-HQ-img'
        # megafs_root = megafs_path / 'megafs'

        #  VGGFace2-SimSwap
        train_dataset = VGGCBASimFramePairDataset(
            fake_root="/home/wsl/datasets/VGG_CBA_Sim/",
            tgt_root="/home/wsl/datasets/VGGface2_aligned",
            src_root="/home/wsl/datasets/CelebA-HQ-img_aligned",
            mode = "train",
            transform=transforms_dict['transform_test'],
            return_src=False 
            )
        test_dataset = VGGCBASimFramePairDataset(
            fake_root="/home/wsl/datasets/VGG_CBA_Sim",
            tgt_root="/home/wsl/datasets/VGGface2_aligned",
            src_root="/home/wsl/datasets/CelebA-HQ-img_aligned",
            mode = "test",
            transform=transforms_dict['transform_test'],
            ratio=0.1,
            return_src=False
            )

        # all_dataset = MegaFSCelebAPairDataset(
        #     celeba_root=celeba_root,
        #     megafs_root=megafs_root,
        # )
        # all_pairs = all_dataset.pairs
        # total = len(all_pairs)
        # train_size = int(total * 0.95)

        # generator = torch.Generator().manual_seed(42)
        # indices = torch.randperm(total, generator=generator).tolist()
        # train_indices = indices[:train_size]
        # test_indices = indices[train_size:]

        # 创建训练集（使用 train transform）
        # train_dataset2 = MegaFSCelebAPairDataset(
        #     celeba_root=celeba_root,
        #     megafs_root=megafs_root,
        #     source_transform=transforms_dict['transform_test'],
        #     target_transform=transforms_dict['transform_test'],
        #     mode="train"
        # )

        # # # # 创建测试集（使用 test transform）
        # test_dataset2 = MegaFSCelebAPairDataset(
        #     celeba_root=celeba_root,
        #     megafs_root=megafs_root,
        #     source_transform=transforms_dict['transform_test'],
        #     target_transform=transforms_dict['transform_test'],
        #     mode="test"
        # )

        # train_dataset3 = CDFFramePairImageDataset(
        #     root_dir='/home/wsl/datasets/cdf',
        #     transform=transforms_dict['transform_test'],
        #     mode='train',
        #     ratio=1.0,
        #     split_ratio=0.9,
        #     return_name=False
        # )

        # test_dataset3 = CDFFramePairImageDataset(
        #     root_dir='/home/wsl/datasets/cdf',
        #     transform=transforms_dict['transform_test'],
        #     mode='test',
        #     split_ratio=0.9,
        #     return_name=False
        # )

        # train_dataset = MegaFSCelebASubfolderPairDataset(
        #     celeba_root=celeba_root,
        #     megafs_root=megafs_root,
        #     subfolder='FTM',
        #     source_transform=transforms_dict['transform_test'],
        #     target_transform=transforms_dict['transform_test'],
        #     ratio=1.0
        # )

        # # # 创建测试集（使用 test transform）
        # test_dataset = MegaFSCelebASubfolderPairDataset(
        #     celeba_root=celeba_root,
        #     megafs_root=megafs_root,
        #     subfolder='IDInjection',
        #     source_transform=transforms_dict['transform_test'],
        #     target_transform=transforms_dict['transform_test'],
        #     ratio=0.1
        # )
        # train_dataset = torch.utils.data.ConcatDataset([train_dataset1, train_dataset2, train_dataset3])
        # test_dataset = torch.utils.data.ConcatDataset([test_dataset1, test_dataset2, test_dataset3])

        print(f"Number of training samples: {len(train_dataset)}")
        print(f"Number of test samples: {len(test_dataset)}")
        return train_dataset, test_dataset

    def _get_scheduled_lambda(self, base_lambda, schedule, warmup_steps, min_ratio):
        if base_lambda <= 0:
            return 0.0

        warmup_steps = max(0, int(warmup_steps))
        min_ratio = float(min_ratio)
        min_ratio = min(max(min_ratio, 0.0), 1.0)

        if schedule == 'fixed' or warmup_steps == 0:
            return float(base_lambda)

        progress = min(1.0, self.global_step / float(warmup_steps))
        if schedule == 'linear_warmup':
            ratio = min_ratio + (1.0 - min_ratio) * progress
        elif schedule == 'cosine_warmup':
            ratio = min_ratio + (1.0 - min_ratio) * (0.5 - 0.5 * math.cos(math.pi * progress))
        elif schedule == 'step_warmup':
            ratio = min_ratio if self.global_step < warmup_steps else 1.0
        else:
            ratio = 1.0

        return float(base_lambda) * ratio

    def _get_current_id_lambda(self):
        return self._get_scheduled_lambda(
            self.opts.id_lambda,
            getattr(self.opts, 'id_lambda_schedule', 'fixed'),
            getattr(self.opts, 'id_lambda_warmup_steps', 0),
            getattr(self.opts, 'id_lambda_min_ratio', 0.0),
        )

    def _get_current_adv_lambda(self):
        return self._get_scheduled_lambda(
            getattr(self.opts, 'adv_lambda', 0.0),
            getattr(self.opts, 'adv_lambda_schedule', 'fixed'),
            getattr(self.opts, 'adv_lambda_warmup_steps', 0),
            getattr(self.opts, 'adv_lambda_min_ratio', 0.0),
        )

    def calc_loss(self, x, y, y_hat):
        loss_dict = {}
        loss = 0.0
        id_logs = None
        if self.opts.id_lambda > 0:
            loss_id, sim_improvement, id_logs = self.id_loss(y_hat, y, x)
            current_id_lambda = self._get_current_id_lambda()
            loss_dict['loss_id'] = float(loss_id)
            loss_dict['id_improve'] = float(sim_improvement)
            loss_dict['id_lambda_dynamic'] = float(current_id_lambda)
            loss = loss_id * current_id_lambda
        if self.opts.l2_lambda > 0:
            loss_l2 = F.mse_loss(y_hat, y)
            loss_dict['loss_l2'] = float(loss_l2)
            loss += loss_l2 * self.opts.l2_lambda
        if self.opts.lpips_lambda > 0:
            loss_lpips = self.lpips_loss(y_hat, y)
            loss_dict['loss_lpips'] = float(loss_lpips)
            loss += loss_lpips * self.opts.lpips_lambda
        if self.opts.lpips_lambda_crop > 0:
            loss_lpips_crop = self.lpips_loss(y_hat, y)
            loss_dict['loss_lpips_crop'] = float(loss_lpips_crop)
            loss += loss_lpips_crop * self.opts.lpips_lambda_crop
        if self.opts.l2_lambda_crop > 0:
            loss_l2_crop = F.mse_loss(y_hat, y)
            loss_dict['loss_l2_crop'] = float(loss_l2_crop)
            loss += loss_l2_crop * self.opts.l2_lambda_crop

        loss_dict['loss'] = float(loss)
        return loss, loss_dict, id_logs

    def log_metrics(self, metrics_dict, prefix):
        for key, value in metrics_dict.items():
            self.logger.add_scalar(f'{prefix}/{key}', value, self.global_step)
        if self.opts.use_wandb:
            self.wb_logger.log(prefix, metrics_dict, self.global_step)

    def print_metrics(self, metrics_dict, prefix):
        print(f'Metrics for {prefix}, step {self.global_step}')
        for key, value in metrics_dict.items():
            print(f'\t{key} = ', value)

    def parse_and_log_images(self, id_logs, x, y, y_hat, title, subscript=None, display_count=2):
        im_data = []
        for i in range(display_count):
            cur_im_data = {
                'input_face': common.log_input_image(x[i], self.opts),
                'target_face': common.tensor2im(y[i]),
                'output_face': common.tensor2im(y_hat[i]),
            }
            if id_logs is not None:
                for key in id_logs[i]:
                    cur_im_data[key] = id_logs[i][key]
            im_data.append(cur_im_data)
        self.log_images(title, im_data=im_data, subscript=subscript)

    def log_images(self, name, im_data, subscript=None, log_latest=False):
        fig = common.vis_faces(im_data)
        step = self.global_step
        if log_latest:
            step = 0
        if subscript:
            path = os.path.join(self.logger.log_dir, name, f'{subscript}_{step:04d}.jpg')
        else:
            path = os.path.join(self.logger.log_dir, name, f'{step:04d}.jpg')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path)
        plt.close(fig)

    def __get_save_dict(self):
        save_dict = {
            'state_dict': self.net.state_dict(),
            'opts': vars(self.opts)
        }
        # save the latent avg in state_dict for inference if truncation of w was used during training
        if self.opts.start_from_latent_avg:
            save_dict['latent_avg'] = self.net.latent_avg
        save_dict['optimizer'] = self.optimizer.state_dict()
        save_dict['scaler'] = self.scaler.state_dict()
        save_dict['global_step'] = self.global_step
        save_dict['best_val_loss'] = self.best_val_loss
        mi_estimator = getattr(self, 'mi_estimator', None)
        if mi_estimator is not None:
            save_dict['club'] = mi_estimator.state_dict()
        return save_dict

    def _try_resume_training(self):
        checkpoint_path = self._resolve_resume_checkpoint_path()
        if checkpoint_path is None:
            return

        print(f'Loading training checkpoint from {checkpoint_path}')
        ckpt = torch.load(checkpoint_path, map_location='cpu')

        state_dict = ckpt.get('state_dict')
        if state_dict is None:
            raise ValueError(f'Checkpoint {checkpoint_path} does not contain a training state_dict')

        self.net.load_state_dict(state_dict, strict=True)

        latent_avg = ckpt.get('latent_avg')
        if latent_avg is not None:
            self.net.latent_avg = latent_avg.to(self.device)

        optimizer_state = ckpt.get('optimizer')
        if optimizer_state is not None:
            self.optimizer.load_state_dict(optimizer_state)

        scaler_state = ckpt.get('scaler')
        if scaler_state is not None:
            self.scaler.load_state_dict(scaler_state)

        if 'global_step' in ckpt:
            self.global_step = int(ckpt['global_step']) + 1
        self.best_val_loss = ckpt.get('best_val_loss', self.best_val_loss)

    def _resolve_resume_checkpoint_path(self) -> Optional[str]:
        explicit_path = getattr(self.opts, 'resume_checkpoint_path', None)
        if explicit_path:
            return explicit_path

        if not getattr(self.opts, 'resume_training', False):
            return None

        latest_path = os.path.join(self.checkpoint_dir, 'iteration_latest.pt')
        if os.path.exists(latest_path):
            return latest_path

        checkpoint_files = [
            file_name for file_name in os.listdir(self.checkpoint_dir)
            if file_name.startswith('iteration_') and file_name.endswith('.pt')
        ]
        if not checkpoint_files:
            return None

        def extract_step(file_name):
            base_name = os.path.splitext(file_name)[0]
            try:
                return int(base_name.split('_')[1])
            except (IndexError, ValueError):
                return -1

        checkpoint_files.sort(key=extract_step)
        return os.path.join(self.checkpoint_dir, checkpoint_files[-1])
    
    def compute_latent_avg(self, stylegan_decoder, num_samples=100000, batch_size=1000):
        with torch.no_grad():
            latent_sum = torch.zeros(512).cuda()
            
            # 分批次送入 Mapping Network
            for _ in range(num_samples // batch_size):
                # 随机采样 z 噪声
                z = torch.randn(batch_size, 512).cuda() 
                # 通过 Mapping Network 得到 w (注意: 不同版本的 stylegan API 可能略有不同)
                w = stylegan_decoder.style(z) 
                # 累加这一个 batch 的平均值
                latent_sum += w.sum(dim=0)
                
            # 计算最终的全局平均 W
            latent_avg = latent_sum / num_samples
            
        return latent_avg.detach()

    def d_logistic_loss(self, real_pred, fake_pred):
            real_loss = F.softplus(-real_pred)
            fake_loss = F.softplus(fake_pred)
            return real_loss.mean() + fake_loss.mean()

    def g_nonsaturating_loss(self, fake_pred):
        return F.softplus(-fake_pred).mean()

"""
训练命令
PYTHONPATH=. python scripts/train.py --dataset_type=ffhq_encode \
    --max_steps=100000 \
    --checkpoint_path=  \
    --image_interval=5000 \
    --exp_dir=logs/debug \
    --workers=8 \
    --batch_size=8 \
    --test_batch_size=8 \
    --test_workers=8 \
    --val_interval=10000 \
    --save_interval=10000 \
    --encoder_type=GradualStyleEncoder \
    --lpips_lambda=0.8 \
    --l2_lambda=1 \
    --id_lambda=0.1 \
    --id_lambda_schedule=linear_warmup \
    --id_lambda_warmup_steps=10000 \
    --id_lambda_min_ratio=0.1 \
    --optim_name=adam --grad_accum_step=8 && /usr/bin/shutdown
"""