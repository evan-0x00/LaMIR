"""
This file runs the main training/val loop
"""
import argparse
import os
import json
import sys
import pprint
import torch
from torch.autograd.anomaly_mode import set_detect_anomaly

sys.path.append(".")
sys.path.append("..")

from options.train_options import TrainOptions
from training.coach import Coach


def _extract_config_path(argv):
	parser = argparse.ArgumentParser(add_help=False)
	parser.add_argument('--config', default=None, type=str)
	known_args, _ = parser.parse_known_args(argv)
	return known_args.config


def main():
	set_detect_anomaly(False)
	config_path = _extract_config_path(sys.argv[1:])
	opts = TrainOptions().parse(config_path=config_path)

	resume_mode = bool(getattr(opts, 'resume_training', False) or getattr(opts, 'resume_checkpoint_path', None))
	if os.path.exists(opts.exp_dir):
		if not resume_mode:
			raise Exception('Oops... {} already exists'.format(opts.exp_dir))
	else:
		os.makedirs(opts.exp_dir)

	opts_dict = vars(opts)
	pprint.pprint(opts_dict)
	opt_json_path = os.path.join(opts.exp_dir, 'opt.json')
	if not resume_mode or not os.path.exists(opt_json_path):
		with open(opt_json_path, 'w') as f:
			json.dump(opts_dict, f, indent=4, sort_keys=True)

	coach = Coach(opts)
	if opts.checkpoint_path:
		coach.load_checkpoint(opts.checkpoint_path)
	coach.train()


if __name__ == '__main__':
	main()
