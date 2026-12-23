import os
from argparse import Namespace

from tqdm import tqdm
import time
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader
import sys
import cv2

sys.path.append(".")
sys.path.append("..")

from configs import data_configs
from datasets.inference_dataset import *
from utils.common import tensor2im, log_input_image
from options.test_options import TestOptions
from models.midr import midr

from criteria.id_loss import IDLoss


def run():
    test_opts = TestOptions().parse()
    
	#--------------------------------
    id_loss = IDLoss().cuda().eval()
	
    #--------------------------------

    if test_opts.resize_factors is not None:
        assert len(
            test_opts.resize_factors.split(',')) == 1, "When running inference, provide a single downsampling factor!"
        out_path_results = os.path.join(test_opts.exp_dir, 'inference_results',
                                        'downsampling_{}'.format(test_opts.resize_factors))
        out_path_coupled = os.path.join(test_opts.exp_dir, 'inference_coupled',
                                        'downsampling_{}'.format(test_opts.resize_factors))
    else:
        out_path_results = os.path.join(test_opts.exp_dir, 'inference_results')
        out_path_coupled = os.path.join(test_opts.exp_dir, 'inference_coupled')

    os.makedirs(out_path_results, exist_ok=True)
    os.makedirs(out_path_coupled, exist_ok=True)

    # update test options with options used during training
    ckpt = torch.load(test_opts.checkpoint_path, map_location='cpu')
    opts = ckpt['opts']
    opts.update(vars(test_opts))
    if 'learn_in_w' not in opts:
        opts['learn_in_w'] = False
    if 'output_size' not in opts:
        opts['output_size'] = 1024
    opts = Namespace(**opts)

    net = midr(opts)
    net.eval()
    net.cuda()

    print('Loading dataset for {}'.format(opts.dataset_type))
    dataset_args = data_configs.DATASETS[opts.dataset_type]
    transforms_dict = dataset_args['transforms'](opts).get_transforms()
    dataset = RealFakePairDataset(real_root="/root/pixel2style2pixel-master/testdata/real",fake_root="/root/pixel2style2pixel-master/testdata/fake",
                               transform=transforms_dict['transform_inference'],
                               opts=opts)
    dataloader = DataLoader(dataset,
                            batch_size=opts.test_batch_size,
                            shuffle=False,
                            num_workers=int(opts.test_workers),
                            drop_last=True)

    if opts.n_images is None:
        opts.n_images = len(dataset)

    global_i = 0
    global_time = []
    id_similarities = []  # 保存相似度
    for real, fake, _ in tqdm(dataloader):
        if global_i >= opts.n_images:
            break
        with torch.no_grad():
            real_cuda = real.cuda().float()
            fake_cuda = fake.cuda().float()
            tic = time.time()
            result_batch, _, _ = run_on_batch(fake_cuda, net, opts)
            toc = time.time()
            global_time.append(toc - tic)
            
            # 计算 ID 相似度：result 与 real 的相似度
            _, _, id_logs = id_loss(result_batch, real_cuda, fake_cuda)

        for i in range(opts.test_batch_size):
            result = tensor2im(result_batch[i])
            im_path = dataset.pairs[global_i][0]
            
            # 获取当前样本的相似度
            sim_score = id_logs[i]['diff_target'] if id_logs else 0.0
            id_similarities.append(sim_score)

            if opts.couple_outputs or global_i % 100 == 0:
                fake_im = log_input_image(fake[i], opts)
                resize_amount = (256, 256) if opts.resize_outputs else (opts.output_size, opts.output_size)
                if opts.resize_factors is not None:
                    # for super resolution, save the original, down-sampled, and output
                    source = Image.open(im_path)
                    res = np.concatenate([np.array(source.resize(resize_amount)),
                                          np.array(fake_im.resize(resize_amount, resample=Image.Resampling.NEAREST)),
                                          np.array(result.resize(resize_amount))], axis=1)
                else:
                    # otherwise, save the original and output
                    res = np.concatenate([np.array(fake_im.resize(resize_amount)),
                                          np.array(result.resize(resize_amount))], axis=1)
                
                # 在图片上添加相似度
                res_pil = Image.fromarray(res)
                draw = ImageDraw.Draw(res_pil)
                # 尝试使用默认字体，如果失败则使用基础字体
                try:
                    font = ImageFont.truetype("arial.ttf", 24)
                except:
                    font = ImageFont.load_default()
                
                text = f"ID Similarity: {sim_score:.4f}"
                # 在左上角添加文本
                draw.text((10, 10), text, fill=(255, 0, 0), font=font)
                
                res_pil.save(os.path.join(out_path_coupled, os.path.basename(im_path)))

            im_save_path = os.path.join(out_path_results, os.path.basename(im_path))
            Image.fromarray(np.array(result)).save(im_save_path)

            global_i += 1

    stats_path = os.path.join(opts.exp_dir, 'stats.txt')
    result_str = 'Runtime {:.4f}+-{:.4f}\n'.format(np.mean(global_time), np.std(global_time))
    
    # 添加 ID 相似度统计
    if id_similarities:
        sim_mean = np.mean(id_similarities)
        sim_std = np.std(id_similarities)
        id_str = 'ID Similarity {:.4f}+-{:.4f}'.format(sim_mean, sim_std)
        result_str += id_str
    
    print(result_str)

    with open(stats_path, 'w') as f:
        f.write(result_str)


def run_on_batch(inputs, net, opts):
    if opts.latent_mask is None:
        result_batch = net(inputs, randomize_noise=False, resize=opts.resize_outputs)
    else:
        latent_mask = [int(l) for l in opts.latent_mask.split(",")]
        result_batch = []
        for image_idx, input_image in enumerate(inputs):
            # get latent vector to inject into our input image
            vec_to_inject = np.random.randn(1, 512).astype('float32')
            _, latent_to_inject = net(torch.from_numpy(vec_to_inject).to("cuda"),
                                      input_code=True,
                                      return_latents=True)
            # get output image with injected style vector
            res = net(input_image.unsqueeze(0).to("cuda").float(),
                      latent_mask=latent_mask,
                      inject_latent=latent_to_inject,
                      alpha=opts.mix_alpha,
                      resize=opts.resize_outputs)
            result_batch.append(res)
        result_batch = torch.cat(result_batch, dim=0)
    return result_batch


if __name__ == '__main__':
    run()

"""
测试命令
python scripts/inference.py --exp_dir=./test_logs --checkpoint_path=/root/autodl-tmp/train_100000/checkpoints/best_model.pt --data_path=/autodl-fs/CelebDF_fake  --test_batch_size=1 --test_workers=4 --resize_outputs --couple_outputs"""
