import math

def aggregate_loss_dict(agg_loss_dict):
	mean_vals = {}
	for output in agg_loss_dict:
		for key in output:
			mean_vals[key] = mean_vals.setdefault(key, []) + [output[key]]
	for key in mean_vals:
		if len(mean_vals[key]) > 0:
			mean_vals[key] = sum(mean_vals[key]) / len(mean_vals[key])
		else:
			print('{} has no value'.format(key))
			mean_vals[key] = 0
	return mean_vals

class KLAnnealingScheduler:
    """
    KL 散度权重的线性退火调度器。
    在最初的 warm_up_steps 步内，权重为 0。
    随后在 anneal_steps 步内，权重从 0 线性增长到 max_weight。
    """
    def __init__(self, warm_up_steps=5000, anneal_steps=20000, max_weight=0.01):
        self.warm_up_steps = warm_up_steps
        self.anneal_steps = anneal_steps
        self.max_weight = max_weight

    def get_weight(self, current_step):
        if current_step < self.warm_up_steps:
            return 1e-6  # 在 warm-up 阶段保持一个非常小的权重，避免完全没有梯度
        elif current_step < self.warm_up_steps + self.anneal_steps:
            # 计算增长的比例 (0.0 到 1.0)
            ratio = (current_step - self.warm_up_steps) / self.anneal_steps
            return self.max_weight * ratio
        else:
            return self.max_weight