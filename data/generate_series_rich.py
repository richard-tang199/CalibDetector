# -*- coding: utf-8 -*-
"""
丰富模式的周期时间序列生成器
支持：正弦、锯齿波、方波、三角波、脉冲、幅度调制、频率调制、非对称周期、多峰子结构、GP采样
所有序列保证周期性明显可见
"""
import torch
import gpytorch
import numpy as np
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import List
import random
import logging
from datetime import datetime
from scipy import signal as sp_signal
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


def setup_logging():
    log_dir = "synthetic_logs"
    os.makedirs(log_dir, exist_ok=True)
    log_filename = f"rich_generation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    log_path = os.path.join(log_dir, log_filename)

    logger = logging.getLogger("rich_gen")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    return log_path, logger


# ============================================================
# 确定性波形生成函数
# ============================================================


def gen_sine(t, period):
    """正弦波，可能叠加谐波"""
    y = np.sin(2 * np.pi * t / period)
    # 随机叠加1-2个谐波，使模式更丰富但周期不变
    n_harmonics = random.randint(0, 2)
    for h in range(2, 2 + n_harmonics):
        amp = np.random.uniform(0.1, 0.4)
        phase = np.random.uniform(0, 2 * np.pi)
        y += amp * np.sin(2 * np.pi * h * t / period + phase)
    return y, "sine"


def gen_sawtooth(t, period):
    """锯齿波"""
    y = sp_signal.sawtooth(2 * np.pi * t / period)
    return y, "sawtooth"


def gen_square(t, period):
    """方波，随机占空比"""
    duty = np.random.uniform(0.3, 0.7)
    y = sp_signal.square(2 * np.pi * t / period, duty=duty)
    return y, f"square_duty{duty:.2f}"


def gen_triangle(t, period):
    """三角波"""
    # sawtooth with width=0.5 is triangle
    y = sp_signal.sawtooth(2 * np.pi * t / period, width=0.5)
    return y, "triangle"


def gen_pulse(t, period):
    """脉冲序列：窄脉冲周期性出现"""
    pulse_width = np.random.uniform(0.05, 0.2)  # 占周期的比例
    phase = (t % period) / period
    y = np.where(phase < pulse_width, 1.0, 0.0).astype(float)
    return y, f"pulse_w{pulse_width:.2f}"


def gen_amplitude_modulated(t, period):
    """幅度调制：载波周期不变，包络缓慢变化"""
    carrier = np.sin(2 * np.pi * t / period)
    # 包络周期是载波周期的5-15倍
    env_period = period * np.random.uniform(5, 15)
    modulation_depth = np.random.uniform(0.3, 0.7)
    envelope = 1.0 + modulation_depth * np.sin(2 * np.pi * t / env_period)
    y = carrier * envelope
    return y, "amp_mod"


def gen_frequency_modulated(t, period):
    """频率调制：周期缓慢漂移但主周期仍可辨识"""
    # 调制深度控制在较小范围，确保周期仍然明显
    mod_depth = np.random.uniform(0.05, 0.15)
    mod_period = period * np.random.uniform(8, 20)
    instantaneous_freq = (1.0 / period) * (
        1 + mod_depth * np.sin(2 * np.pi * t / mod_period)
    )
    phase = np.cumsum(instantaneous_freq) * (t[1] - t[0]) * 2 * np.pi
    y = np.sin(phase)
    return y, "freq_mod"


def gen_asymmetric(t, period):
    """非对称周期：上升和下降斜率不同"""
    rise_ratio = np.random.uniform(0.2, 0.8)
    phase = (t % period) / period
    y = np.where(
        phase < rise_ratio,
        phase / rise_ratio,
        1.0 - (phase - rise_ratio) / (1.0 - rise_ratio),
    )
    # 映射到 [-1, 1]
    y = 2.0 * y - 1.0
    return y, f"asymmetric_r{rise_ratio:.2f}"


def gen_multi_peak(t, period):
    """多峰子结构：一个周期内有2-3个峰"""
    n_peaks = random.randint(2, 3)
    y = np.zeros_like(t)
    for i in range(n_peaks):
        sub_phase = np.random.uniform(0, 1)
        sub_amp = np.random.uniform(0.5, 1.0)
        sub_width = np.random.uniform(0.05, 0.15)
        # 高斯峰
        phase = (t % period) / period
        peak_center = (i + sub_phase) / n_peaks
        y += sub_amp * np.exp(-0.5 * ((phase - peak_center) / sub_width) ** 2)
    return y, f"multi_peak_{n_peaks}"


def gen_gp_periodic(t, period):
    """GP采样的周期序列，确保周期性明显"""
    series_length = len(t)
    X = torch.linspace(0, 1, series_length).unsqueeze(-1).to(device)

    num_periods_in_unit = series_length / period
    gp_period = 1.0 / num_periods_in_unit

    # 使用较大的lengthscale确保周期性明显
    lengthscale = np.random.uniform(0.3, 0.8)
    amplitude = np.random.uniform(1.5, 2.5)

    kernel = gpytorch.kernels.ScaleKernel(gpytorch.kernels.PeriodicKernel())
    kernel.base_kernel.period_length = gp_period
    kernel.base_kernel.lengthscale = lengthscale
    kernel.outputscale = amplitude
    kernel = kernel.to(device)

    # 可选叠加第二个周期核（谐波）
    if random.random() < 0.3:
        harmonic = random.choice([2, 3])
        kernel2 = gpytorch.kernels.ScaleKernel(gpytorch.kernels.PeriodicKernel())
        kernel2.base_kernel.period_length = gp_period / harmonic
        kernel2.base_kernel.lengthscale = np.random.uniform(0.3, 0.6)
        kernel2.outputscale = amplitude * np.random.uniform(0.2, 0.5)
        kernel2 = kernel2.to(device)
        kernel = kernel + kernel2

    # GP采样
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    likelihood.noise = 1e-3
    likelihood = likelihood.to(device)

    train_x = X[:1]
    train_y = torch.zeros(1).to(device)

    class _GPModel(gpytorch.models.ExactGP):
        def __init__(self, tx, ty, lik, k):
            super().__init__(tx, ty, lik)
            self.mean_module = gpytorch.means.ZeroMean()
            self.covar_module = k

        def forward(self, x):
            return gpytorch.distributions.MultivariateNormal(
                self.mean_module(x), self.covar_module(x)
            )

    model = _GPModel(train_x, train_y, likelihood, kernel).to(device)
    model.eval()
    likelihood.eval()

    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        y = model(X).sample().cpu().numpy()

    return y, f"gp_ls{lengthscale:.2f}"


# ============================================================
# 后处理：趋势叠加、噪声添加
# ============================================================

WAVEFORM_GENERATORS = [
    gen_sine,
    gen_sawtooth,
    gen_square,
    gen_triangle,
    gen_pulse,
    gen_amplitude_modulated,
    gen_frequency_modulated,
    gen_asymmetric,
    gen_multi_peak,
    gen_gp_periodic,
]


def add_optional_trend(y, t):
    """以30%概率叠加缓慢趋势"""
    if random.random() > 0.3:
        return y, "no_trend"
    trend_type = random.choice(["linear", "quadratic", "smooth"])
    t_norm = t / t[-1]
    if trend_type == "linear":
        slope = np.random.uniform(-0.3, 0.3)
        trend = slope * t_norm
    elif trend_type == "quadratic":
        coeff = np.random.uniform(-0.2, 0.2)
        trend = coeff * t_norm**2
    else:
        # 低频正弦趋势
        trend_period = len(t) * np.random.uniform(0.8, 2.0)
        amp = np.random.uniform(0.1, 0.3)
        trend = amp * np.sin(2 * np.pi * t / trend_period)
    # 趋势幅度不超过信号幅度的30%
    signal_range = y.max() - y.min()
    if signal_range > 0:
        trend = trend * (0.3 * signal_range / (np.abs(trend).max() + 1e-8))
    return y + trend, f"trend_{trend_type}"


def add_noise(y):
    """添加适量噪声，不掩盖周期性"""
    noise_level = np.random.beta(1, 5) * 0.15 + 0.01  # 偏小的噪声
    signal_std = np.std(y)
    noise = np.random.normal(0, noise_level * signal_std, size=y.shape)
    return y + noise, noise_level


def normalize(y):
    """MinMax归一化到[0,1]"""
    y_min, y_max = y.min(), y.max()
    if y_max - y_min < 1e-8:
        return np.zeros_like(y)
    return (y - y_min) / (y_max - y_min)


# ============================================================
# 主生成函数
# ============================================================


def generate_one_series(
    period: int, save_dir: str, idx: int, random_state: int = None
) -> str:
    """
    生成一条丰富模式的周期时间序列

    Args:
        period: 基础周期（采样点数）
        save_dir: 保存目录
        idx: 序列编号
        random_state: 随机种子

    Returns:
        title: 文件名
    """
    if random_state is not None:
        np.random.seed(random_state)
        random.seed(random_state)
        torch.manual_seed(random_state)

    num_periods = 40
    series_length = period * num_periods
    t = np.arange(series_length, dtype=np.float64)

    # 随机选择波形生成器
    generator = random.choice(WAVEFORM_GENERATORS)
    y, waveform_name = generator(t, period)

    # 叠加趋势
    y, trend_name = add_optional_trend(y, t)

    # 添加噪声
    y, noise_level = add_noise(y)

    # 归一化
    y = normalize(y)

    # 文件名
    title = f"{str(idx).zfill(4)}_p{period}_{waveform_name}+{trend_name}+n{noise_level:.3f}"

    # 保存
    save_dir_data = os.path.join(save_dir, "data")
    os.makedirs(save_dir_data, exist_ok=True)
    np.save(os.path.join(save_dir_data, f"{title}.npy"), y.astype(np.float32))

    return title


def plot_time_series(y, title, save_dir: str = "generated_data_rich"):
    """绘制时间序列"""
    fig = plt.figure(figsize=(20, 3))
    plt.plot(y, "b-", linewidth=1.0, alpha=0.8)
    plt.grid(True, alpha=0.3)
    plt.title(title, fontsize=10)
    plt.xlim(0, len(y))
    plt.tight_layout()

    save_dir_fig = os.path.join(save_dir, "plot")
    os.makedirs(save_dir_fig, exist_ok=True)
    plt.savefig(
        os.path.join(save_dir_fig, f"{title}.png"), bbox_inches="tight", dpi=150
    )
    plt.close(fig)


def batch_generate(
    n_series: int = 500,
    period_min: int = 24,
    period_max: int = 500,
    save_dir: str = "generated_data_rich",
    seed: int = 42,
):
    """
    批量生成丰富模式的周期时间序列

    Args:
        n_series: 生成序列总数
        period_min: 最小周期
        period_max: 最大周期
        save_dir: 保存目录
        seed: 全局随机种子
    """
    log_path, logger = setup_logging()
    logger.info("=" * 70)
    logger.info(
        f"Rich Pattern Generator | n={n_series} | period=[{period_min},{period_max}] | device={device}"
    )
    logger.info(f"Log: {log_path}")
    logger.info("=" * 70)

    np.random.seed(seed)
    random.seed(seed)

    # 为每条序列随机采样一个周期
    periods = np.random.randint(period_min, period_max + 1, size=n_series)

    for idx in tqdm(range(n_series), desc="Generating series", unit="series"):
        period = int(periods[idx])
        series_seed = seed + idx
        try:
            title = generate_one_series(
                period=period, save_dir=save_dir, idx=idx, random_state=series_seed
            )
            logger.info(f"[{idx+1}/{n_series}] {title}")

            # 绘图
            data = np.load(os.path.join(save_dir, "data", f"{title}.npy"))
            plot_time_series(data, title, save_dir)

        except Exception as e:
            logger.error(f"[{idx+1}/{n_series}] period={period} ERROR: {e}")

    logger.info("All done!")


if __name__ == "__main__":
    batch_generate(
        n_series=500,
        period_min=24,
        period_max=500,
        save_dir="generated_data_rich",
        seed=42,
    )
