import json
from argparse import ArgumentParser
from pathlib import Path

from configs.paths_config import model_paths


class TrainOptions:

	def __init__(self):
		self.parser = ArgumentParser()
		self.initialize()

	def initialize(self):
		self.parser.add_argument("--debug", action="store_true")

		self.parser.add_argument('--exp_dir', type=str, help='Path to experiment output directory')
		self.parser.add_argument('--config', default=None, type=str, help='Path to a JSON config file with training options')
		self.parser.add_argument('--dataset_type', default='ffhq_encode', type=str, help='Type of dataset/experiment to run')
		self.parser.add_argument('--vggface2_root', default='/home/wsl/datasets/vggface2_clean_align_extend', type=str,
		                        help='Root dir of vggface2_clean_align_extend')
		self.parser.add_argument('--vggface2_train_split', default='train', type=str,
		                        help='Train split folder name under vggface2_root')
		self.parser.add_argument('--vggface2_test_split', default='test', type=str,
		                        help='Test split folder name under vggface2_root')
		self.parser.add_argument('--vgg_cba_fake_train_root', default='/home/wsl/datasets/VGG_CBA_Sim', type=str,
		                        help='Fake root for VGGCBASimFramePairDataset train split')
		self.parser.add_argument('--vgg_cba_fake_test_root', default='/home/wsl/datasets/VGG_CBA_Sim_test', type=str,
		                        help='Fake root for VGGCBASimFramePairDataset test split')
		self.parser.add_argument('--vgg_cba_train_ratio', default=1.0, type=float,
		                        help='Train sampling ratio for VGGCBASimFramePairDataset')
		self.parser.add_argument('--vgg_cba_test_ratio', default=0.5, type=float,
		                        help='Test sampling ratio for VGGCBASimFramePairDataset')
		self.parser.add_argument('--encoder_type', default='GradualStyleEncoder', type=str, help='Which encoder to use')
		self.parser.add_argument('--input_nc', default=3, type=int, help='Number of input image channels to the psp encoder')
		self.parser.add_argument('--label_nc', default=0, type=int, help='Number of input label channels to the psp encoder')
		self.parser.add_argument('--output_size', default=1024, type=int, help='Output size of generator')

		self.parser.add_argument('--batch_size', default=4, type=int, help='Batch size for training')
		self.parser.add_argument('--test_batch_size', default=2, type=int, help='Batch size for testing and inference')
		self.parser.add_argument('--workers', default=4, type=int, help='Number of train dataloader workers')
		self.parser.add_argument('--test_workers', default=2, type=int, help='Number of test/inference dataloader workers')

		self.parser.add_argument('--learning_rate', default=0.0001, type=float, help='Optimizer learning rate')
		self.parser.add_argument('--optim_name', default='ranger', type=str, help='Which optimizer to use')
		self.parser.add_argument('--train_decoder', action='store_true', help='Whether to train the decoder model')
		self.parser.add_argument('--discriminator_size', default=256, type=int,
		                        help='Input resolution used to initialize the discriminator')
		self.parser.add_argument('--discriminator_channel_multiplier', default=2, type=int,
		                        help='Channel multiplier used to initialize the discriminator')
		self.parser.add_argument('--discriminator_blur_kernel', nargs='+', type=int, default=[1, 3, 3, 1],
		                        help='Blur kernel used to initialize the discriminator')
		self.parser.add_argument('--start_from_latent_avg', action='store_true', help='Whether to add average latent vector to generate codes from encoder.')
		self.parser.add_argument('--learn_in_w', action='store_true', help='Whether to learn in w space instead of w+')
		self.parser.add_argument('--grad_accum_step', default=1, type=int)

		self.parser.add_argument('--lpips_lambda', default=0.8, type=float, help='LPIPS loss multiplier factor')
		# GAN参数
		self.parser.add_argument('--adv_lambda', default=0.3, type=float, help='Adversarial loss multiplier factor')
		self.parser.add_argument('--adv_lambda_schedule', default='fix', type=str,
		                        choices=['fixed', 'step_warmup', 'linear_warmup', 'cosine_warmup'],
		                        help='Schedule type for dynamic adversarial loss weight')
		self.parser.add_argument('--adv_lambda_warmup_steps', default=2000, type=int,
		                        help='Warmup steps used by dynamic adversarial loss schedule')
		self.parser.add_argument('--adv_lambda_min_ratio', default=0.5, type=float,
		                        help='Initial ratio of adv_lambda during warmup, in [0, 1]')
		
		self.parser.add_argument('--id_lambda', default=0, type=float, help='ID loss multiplier factor')
		self.parser.add_argument('--id_lambda_schedule', default='cosine_warmup', type=str,
		                        choices=['fixed', 'linear_warmup', 'cosine_warmup'],
		                        help='Schedule type for dynamic ID loss weight')
		self.parser.add_argument('--id_lambda_warmup_steps', default=0, type=int,
		                        help='Warmup steps used by dynamic ID loss schedule')
		self.parser.add_argument('--id_lambda_min_ratio', default=0.0, type=float,
		                        help='Initial ratio of id_lambda during warmup, in [0, 1]')
		
		self.parser.add_argument('--l2_lambda', default=1.0, type=float, help='L2 loss multiplier factor')
		self.parser.add_argument('--w_norm_lambda', default=0, type=float, help='W-norm loss multiplier factor')
		self.parser.add_argument('--lpips_lambda_crop', default=0, type=float, help='LPIPS loss multiplier factor for inner image region')
		self.parser.add_argument('--l2_lambda_crop', default=0, type=float, help='L2 loss multiplier factor for inner image region')
		self.parser.add_argument('--moco_lambda', default=0, type=float, help='Moco-based feature similarity loss multiplier factor')

		self.parser.add_argument('--stylegan_weights', default=model_paths['stylegan_ffhq'], type=str, help='Path to StyleGAN model weights')
		self.parser.add_argument('--checkpoint_path', default=None, type=str, help='Path to pSp model checkpoint')
		self.parser.add_argument('--resume_training', action='store_true', help='Resume training from an experiment checkpoint')
		self.parser.add_argument('--resume_checkpoint_path', default=None, type=str,
		                        help='Path to a training checkpoint file used for resuming')

		self.parser.add_argument('--max_steps', default=500000, type=int, help='Maximum number of training steps')
		self.parser.add_argument('--image_interval', default=100, type=int, help='Interval for logging train images during training')
		self.parser.add_argument('--board_interval', default=50, type=int, help='Interval for logging metrics to tensorboard')
		self.parser.add_argument('--val_interval', default=1000, type=int, help='Validation interval')
		self.parser.add_argument('--save_interval', default=None, type=int, help='Model checkpoint interval')

		# arguments for weights & biases support
		self.parser.add_argument('--use_wandb', action="store_true", help='Whether to use Weights & Biases to track experiment.')

		# arguments for super-resolution
		self.parser.add_argument('--resize_factors', type=str, default=None, help='For super-res, comma-separated resize factors to use for inference.')

	def _load_config_defaults(self, config_path):
		config_file = Path(config_path)
		if not config_file.exists():
			raise FileNotFoundError(f'Config file not found: {config_file}')

		if config_file.suffix.lower() != '.json':
			raise ValueError(f'Only JSON config files are supported for now: {config_file}')

		with config_file.open('r') as f:
			config_dict = json.load(f)

		if not isinstance(config_dict, dict):
			raise ValueError(f'Config file must contain a JSON object: {config_file}')

		self.parser.set_defaults(**config_dict)

	def parse(self, config_path=None, args=None):
		if config_path is None:
			parsed_args, _ = self.parser.parse_known_args(args=args)
			config_path = getattr(parsed_args, 'config', None)

		if config_path:
			self._load_config_defaults(config_path)

		opts = self.parser.parse_args(args=args)
		return opts
