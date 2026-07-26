# -*- coding: utf-8 -*-
import torch
import gpytorch
import numpy as np
import os
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict
import random
import logging
from datetime import datetime

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

periods_list = list(range(24, 50)) # + list(range(890, 910))


def setup_logging():
    log_filename = f"timeseries_generation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    log_dir = "synthetic_logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_path = os.path.join(log_dir, log_filename)

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

    file_handler = logging.FileHandler(log_path, encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

    return log_path


def generate_periodic_kernel(base_period: float, n_periods: int = None):
    """
    生成周期性核函数

    Args:
        base_period: 基础周期
        n_periods: 周期数量

    Returns:
        kernel: GPyTorch核函数
        periods: 周期列表
        info: 周期信息
    """
    periods = []
    kernels = []

    if n_periods is None:
        prob = np.random.uniform(0., 1)
        if prob < 1.1:
            n_periods = 1
        elif 0.7 <= prob < 0.9:
            n_periods = 2
        else:
            n_periods = 3

    for i in range(n_periods):
        if i == 0:
            # 主周期
            base_amplitude = np.random.uniform(1.5, 2.0)
            length_scale = np.random.beta(1, 3) * 0.99 + 0.01

            # GPyTorch的周期核
            kernel_i = gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.PeriodicKernel(),
                outputscale_prior=gpytorch.priors.NormalPrior(base_amplitude, 0.1)
            )
            kernel_i.base_kernel.period_length = base_period
            kernel_i.base_kernel.lengthscale = length_scale

            kernels.append(kernel_i)
            periods.append(length_scale)

        elif i == 1:
            # 次要周期
            secondary_amplitude = np.random.uniform(0.5, 1.0)

            # 短周期或长周期
            short_scale = np.random.uniform(0.1, 0.5)
            long_scale = np.random.uniform(1.1, 1.5)

            chosen_scale = random.choice([short_scale, long_scale])
            chosen_period = base_period * chosen_scale

            kernel_i = gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.PeriodicKernel(),
                outputscale_prior=gpytorch.priors.NormalPrior(secondary_amplitude, 0.1)
            )
            kernel_i.base_kernel.period_length = chosen_period
            kernel_i.base_kernel.lengthscale = 1.0

            kernels.append(kernel_i)
            periods.append(chosen_scale)

        else:
            # 第三周期
            third_amplitude = np.random.uniform(0.1, 0.5)
            third_scale = np.random.uniform(0.1, 1.5)
            third_period = base_period * third_scale

            kernel_i = gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.PeriodicKernel(),
                outputscale_prior=gpytorch.priors.NormalPrior(third_amplitude, 0.1)
            )
            kernel_i.base_kernel.period_length = third_period
            kernel_i.base_kernel.lengthscale = 1.0

            kernels.append(kernel_i)
            periods.append(third_scale)

    # 组合所有周期核
    combined_kernel = kernels[0]
    for k in kernels[1:]:
        combined_kernel = combined_kernel + k

    return combined_kernel, periods


def generate_trend_kernel(trend_type: str = None):
    """
    生成趋势核函数

    Args:
        trend_type: 趋势类型

    Returns:
        kernel: 趋势核
        description: 描述
    """
    if trend_type is None:
        trend_type = random.choice(['linear', 'polynomial', 'smooth'])

    if trend_type == 'linear':
        # 线性趋势: 使用Linear kernel
        sigma_0 = random.choice([0.1, 1.0, 10.0])
        kernel = gpytorch.kernels.LinearKernel()
        kernel.variance = sigma_0
        description = f"Linear_{sigma_0}"

    elif trend_type == 'polynomial':
        # 多项式趋势: 使用RQ kernel
        alpha = random.choice([0.1, 1.0, 10.0])
        kernel = gpytorch.kernels.RQKernel()
        kernel.alpha = alpha
        description = f"Polynomial_{alpha}"

    else:  # smooth
        # 光滑趋势: 使用长周期RBF
        length_scale = random.choice([0.1, 1.0, 10.0])
        kernel = gpytorch.kernels.RBFKernel()
        kernel.lengthscale = length_scale
        description = f"Smooth_{length_scale}"

    return kernel, description


def generate_timeseries_kernel_gpytorch(
        base_period: float = 0.1,
        n_periods: int = None,
        trend_type: str = None,
        noise_level: float = None,
        include_periodic: bool = True,
        include_trend: bool = True,
        include_noise: bool = True
):
    """
    使用GPyTorch生成时间序列核函数

    Returns:
        kernel: 组合核函数
        info: 信息字典
    """
    info = {
        'periods': [],
        'trend': 'None',
        'noise': 0.0,
        'components': []
    }

    kernel = None

    # 1. 周期性成分
    if include_periodic:
        periodic_kernel, periods = generate_periodic_kernel(base_period, n_periods)
        kernel = periodic_kernel
        info['periods'] = periods
        info['components'].append(f"Periodic ({len(periods)} periods)")

    # 2. 趋势成分
    if include_trend:
        prob = np.random.uniform(0., 1)
        if prob < 0.3:
            trend_kernel, trend_desc = generate_trend_kernel(trend_type)
            if kernel is None:
                kernel = trend_kernel
            else:
                kernel = kernel + trend_kernel
            info['trend'] = trend_desc
            info['components'].append(trend_desc)

    # 3. 噪声成分
    if include_noise:
        if noise_level is None:
            noise_level = np.random.beta(1, 3) * 0.19 + 0.01
        info['noise'] = noise_level
        info['components'].append(f"Noise (σ={noise_level:.3f})")

    if kernel is None:
        raise ValueError("At least one component must be included")

    return kernel, info, noise_level


class ExactGPModel(gpytorch.models.ExactGP):
    """简单的精确GP模型用于采样"""

    def __init__(self, train_x, train_y, likelihood, kernel):
        super(ExactGPModel, self).__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = kernel

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


def generate_time_series_gpytorch(
        base_period: int = 24,
        save_dir: str = "generated_data",
        n_periods: int = None,
        trend_type: str = None,
        noise_level: float = None,
        include_periodic: bool = True,
        include_trend: bool = True,
        include_noise: bool = True,
        random_state: int = None
) -> str:
    """
    使用GPyTorch生成时间序列

    Args:
        base_period: 期望周期
        save_dir: 保存目录
        其他参数同原函数

    Returns:
        title: 生成的文件名
    """
    if random_state is not None:
        torch.manual_seed(random_state)
        np.random.seed(random_state)
        random.seed(random_state)
    else:
        random_state = np.random.randint(0, 100000)
        torch.manual_seed(random_state)

    num_period = 40
    series_length = base_period * num_period

    # 生成时间点
    X = torch.linspace(0, 1, series_length).unsqueeze(-1).to(device)

    # 生成核函数
    kernel, info, noise_val = generate_timeseries_kernel_gpytorch(
        base_period=1 / num_period,
        n_periods=n_periods,
        trend_type=trend_type,
        noise_level=noise_level,
        include_periodic=include_periodic,
        include_trend=include_trend,
        include_noise=include_noise
    )

    info["base_period"] = base_period

    # 创建likelihood和模型
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    likelihood.noise = 1e-2
    likelihood = likelihood.to(device)

    # 创建虚拟训练数据(GP prior采样不需要真实训练数据)
    train_x = X[:1]
    train_y = torch.zeros(1).to(device)

    model = ExactGPModel(train_x, train_y, likelihood, kernel).to(device)
    model.eval()
    likelihood.eval()

    # 从先验分布采样
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        # 获取先验分布
        prior_dist = model(X)
        # 采样
        y_sample = prior_dist.sample().cpu().numpy()

    if noise_val and noise_val > 0:
        # 生成与信号幅度成比例的噪声
        signal_std = np.std(y_sample)
        noise = np.random.normal(0, noise_val * signal_std, size=y_sample.shape)
        y_sample = y_sample + noise

    # MinMax归一化
    y_sample = (y_sample - y_sample.min()) / (y_sample.max() - y_sample.min())

    # 生成文件名
    title_parts = []
    data_id = periods_list.index(int(base_period))

    if info['periods']:
        periods_str = '-'.join([f"{p:.3f}" for p in info['periods']])
        title_parts.append(f"{str(base_period).zfill(3)}_{periods_str}")
    if info['trend'] != 'None':
        title_parts.append(info['trend'])
    if info['noise'] > 0:
        title_parts.append(f"Noise_{info['noise']:.3f}")

    title = '+'.join(title_parts)
    title = f"{str(data_id).zfill(3)}_{title}"

    # 保存数据
    save_dir_data = os.path.join(save_dir, "data")
    if not os.path.exists(save_dir_data):
        os.makedirs(save_dir_data, exist_ok=True)

    np.save(os.path.join(save_dir_data, f"{title}.npy"), y_sample)

    return title


def plot_time_series(y_samples, title, save_dir: str = "generated_data"):
    """绘制时间序列"""
    fig = plt.figure(figsize=(20, 3))
    plt.plot(y_samples, 'b-', linewidth=1.5, alpha=0.8)
    plt.grid(True, alpha=0.3)
    plt.title(title, fontsize=11)

    ticks = np.arange(0, len(y_samples), len(y_samples) // 40).tolist()
    ticks.append(len(y_samples))
    plt.xticks(ticks)
    plt.xlim(0, len(y_samples))
    plt.tight_layout()

    save_dir_fig = os.path.join(save_dir, "plot")
    if not os.path.exists(save_dir_fig):
        os.makedirs(save_dir_fig)

    plt.savefig(os.path.join(save_dir_fig, f"{title}.png"),
                bbox_inches='tight', dpi=150)
    plt.close(fig)

    return fig


def batch_generate_timeseries_gpu(periods_list: List[int], save_dir: str = "generated_data"):
    """
    批量生成时间序列(GPU加速版本)

    Args:
        periods_list: 周期列表
        save_dir: 保存目录
    """
    logger = logging.getLogger()

    for idx, period in enumerate(periods_list):
        try:
            title = generate_time_series_gpytorch(base_period=period, save_dir=save_dir)
            logger.info(f"ID:{idx}-Period:{period}-INFO:{title}")
        except Exception as e:
            logger.error(f"ID:{idx}-Period:{period}-ERROR:{str(e)}")


if __name__ == "__main__":
    # 设置日志
    log_file_path = setup_logging()
    logger = logging.getLogger()

    logger.info("=" * 70)
    logger.info(f"GPyTorch Time Series Generator (Device: {device}) for total {len(periods_list)}")
    logger.info("=" * 70)
    logger.info(f"Log file: {log_file_path}")

    # 批量生成
    batch_generate_timeseries_gpu(periods_list)

    # 绘制所有生成的序列
    logger.info("Plotting generated time series...")
    data_dir = "generated_data/data"
    if os.path.exists(data_dir):
        data_files = os.listdir(data_dir)
        for data_file in data_files:
            if data_file.endswith(".npy"):
                data = np.load(os.path.join(data_dir, data_file))
                png_name = data_file.replace(".npy", "")
                plot_time_series(data, png_name)

    logger.info("All done!")