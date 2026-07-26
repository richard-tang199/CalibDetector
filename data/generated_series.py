# -*- coding: utf-8 -*-
import multiprocessing
import numpy as np
import functools
import os
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF, ConstantKernel, DotProduct, ExpSineSquared,
    RationalQuadratic, WhiteKernel
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict
import random
from multiprocessing import Pool, Lock
import logging
from datetime import datetime

log_lock = Lock()

periods_list = list(range(24, 30)) #  + list(range(895, 905))

def setup_logging():
    log_filename = f"timeseries_generation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    log_dir = "synthetic_logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_path = os.path.join(log_dir, log_filename)

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter('%(asctime)s - %(processName)s - %(levelname)s - %(message)s')

    file_handler = logging.FileHandler(log_path, encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

    return log_path

def generate_periodic_component(base_period: float, n_periods: int = None) -> Tuple:
    """
    Generate periodic component (supports multiple periods combination)

    Args:
        base_period: Period
        n_periods:
    Returns:
        kernel: Periodic kernel
        periods: List of periods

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

    for i in range(0, n_periods):
        if i == 0:
            base_scale = 1
            base_period = base_period * base_scale
            base_amplitude = np.random.uniform(1.5, 2)
            length_scale = np.random.uniform(0.01, 1.0)
            base_kernel = (
                ConstantKernel(constant_value=base_amplitude) *
                ExpSineSquared(periodicity=base_period,
                               length_scale=length_scale)
            )
            kernels.append(base_kernel)
            periods.append(length_scale)
        elif i == 1:
            secondary_amplitude = np.random.uniform(0.5, 1)

            # Generate short-period kernel
            short_scale = np.random.uniform(0.1, 0.5)
            short_period = base_period * short_scale
            short_kernel = ConstantKernel(secondary_amplitude) * ExpSineSquared(short_period)

            # Generate long-period kernel
            long_scale = np.random.uniform(1.1, 1.5)
            long_period = base_period * long_scale
            long_kernel = ConstantKernel(secondary_amplitude) * ExpSineSquared(long_period)

            # Randomly choose between short or long kernel
            chosen_kernel, chosen_period = random.choice([(short_kernel, short_scale), (long_kernel, long_scale)])
            kernels.append(chosen_kernel)
            periods.append(chosen_period)
        else:
            third_amplitude = np.random.uniform(0.1, 0.5)
            third_scale = np.random.uniform(0.1, 1.5)
            third_period = base_period * third_scale
            third_kernel = ConstantKernel(third_amplitude) * ExpSineSquared(third_period)
            kernels.append(third_kernel)
            periods.append(third_scale)

    # Combine all periods
    # binary_maps = [lambda x, y: x + y, lambda x, y: x * y]
    periodic_kernel = functools.reduce(lambda x, y: x + y, kernels)

    return periodic_kernel, periods


def generate_trend_component(trend_type: str = None) -> Tuple:
    """
    Generate trend component

    Args:
        trend_type: Trend type
            - 'linear': Linear trend
            - 'polynomial': Polynomial trend
            - 'smooth': Smooth trend
            - None: Random selection

    Returns:
        kernel: Trend kernel
        description: Trend description
    """
    if trend_type is None:
        trend_type = random.choice(['linear', 'polynomial', 'smooth'])

    if trend_type == 'linear':
        linear_kernels = [
            DotProduct(sigma_0=0.1),
            DotProduct(sigma_0=1.0),
            DotProduct(sigma_0=10.0)
        ]
        kernel = random.choice(linear_kernels)
        description = f"Linear_{kernel.sigma_0}"

    elif trend_type == 'polynomial':
        polynomial_kernels = [
            RationalQuadratic(alpha=0.1),
            RationalQuadratic(alpha=1.0),
            RationalQuadratic(alpha=10.0)
        ]
        kernel = random.choice(polynomial_kernels)
        description = f"Polynomial_{kernel.alpha}"

    else:  # smooth
        # Smooth trend: Long-period RBF or RationalQuadratic
        smooth_kernels = [
            RBF(length_scale=0.1),
            RBF(length_scale=1.0),
            RBF(length_scale=10.0)
        ]
        kernel = random.choice(smooth_kernels)
        description = f"Smooth_{kernel.length_scale}"

    return kernel, description


def generate_noise_component(noise_level: float = None) -> Tuple:
    """
    Generate noise component

    Args:
        noise_level: Noise level, None for random selection

    Returns:
        kernel: Noise kernel
        noise_level: Noise level
    """
    if noise_level is None:
        noise_level = np.random.uniform(0.000, 0.003)

    kernel = WhiteKernel(
        noise_level=noise_level
    )

    return kernel, noise_level


def generate_timeseries_kernel(
        base_period: float = 0.1,
        n_periods: int = None,
        trend_type: str = None,
        noise_level: float = None,
        include_periodic: bool = True,
        include_trend: bool = True,
        include_noise: bool = True
) -> Tuple:
    """
    Generate time series kernel: Periodic + Trend + Noise

    Args:
        base_period: base time scale
        n_periods: Number of periods (None = random selection)
        trend_type: Trend type (None = random selection)
        noise_level: Noise level (None = random selection)
        include_periodic: Whether to include periodic component
        include_trend: Whether to include trend component
        include_noise: Whether to include noise component

    Returns:
        kernel: Combined kernel function
        info: Kernel information dictionary
    """
    components = []
    info = {
        'periods': [],
        'trend': 'None',
        'noise': 0.0,
        'components': []
    }

    # 1. Periodic component
    if include_periodic:
        periodic_kernel, periods = generate_periodic_component(base_period, n_periods)
        components.append(periodic_kernel)
        info['periods'] = periods
        info['components'].append(f"Periodic ({len(periods)} periods)")

    # 2. Trend component
    if include_trend:
        prob= np.random.uniform(0., 1)
        if prob < 0.3:
            trend_kernel, trend_desc = generate_trend_component(trend_type)
            components.append(trend_kernel)
            info['trend'] = trend_desc
            info['components'].append(trend_desc)

    # 3. Noise component
    if include_noise:
        noise_kernel, noise_val = generate_noise_component(noise_level)
        components.append(noise_kernel)
        info['noise'] = noise_val
        info['components'].append(f"Noise (σ={noise_val:.3f})")

    # Combine all components
    if len(components) == 0:
        raise ValueError("At least one component must be included")

    kernel = functools.reduce(lambda x, y: x + y, components)

    return kernel, info

def generate_time_series(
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
    Generate multiple diverse time series

    Args:
        base_period: Expect period
        n_periods: Number of periods (None = random for each series)
        trend_type: Trend type (None = random for each series)
        noise_level: Noise level (None = random for each series)
        include_periodic: Whether to include periodic component
        include_trend: Whether to include trend component
        include_noise: Whether to include noise component
        random_state: Random seed
        save_dir:

    Returns:
        X: Time points
        y_samples: List of generated time series
        infos: Information dictionary for each series
    """
    if random_state is not None:
        np.random.seed(random_state)
        random.seed(random_state)
    else:
        random_state = np.random.randint(0, 100000)

    num_period = 40
    series_length = base_period * num_period
    X = np.linspace(0, 1, series_length).reshape(-1, 1)
    # Generate kernel function
    kernel, info = generate_timeseries_kernel(
        base_period= 1 / num_period,
        n_periods=n_periods,
        trend_type=trend_type,
        noise_level=noise_level,
        include_periodic=include_periodic,
        include_trend=include_trend,
        include_noise=include_noise
    )

    info["base_period"] = base_period
    # Generate time series using Gaussian Process
    gp = GaussianProcessRegressor(
        kernel=kernel,
        random_state=random_state if random_state else None
    )

    y_sample = gp.sample_y(X, n_samples=1,
                           random_state=random_state if random_state else None)

    y_sample = y_sample.flatten()

    # MinMax normalization for y_sample
    y_sample = (y_sample - y_sample.min()) / (y_sample.max() - y_sample.min())

    title_parts = []
    base_period = info['base_period']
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
    save_dir_data = os.path.join(save_dir, "data")

    if not os.path.exists(save_dir_data):
        os.makedirs(save_dir_data, exist_ok=True)

    np.save(os.path.join(save_dir_data, f"{title}.npy"), y_sample)
    return title


def plot_time_series(y_samples, title, save_dir: str = "generated_data"):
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

    plt.savefig(os.path.join(save_dir_fig, f"{title}.png"), bbox_inches='tight', dpi=150)

    return fig

def process_single_period(period):
    logger = logging.getLogger()
    data_id = periods_list.index(period)
    try:
        title = generate_time_series(base_period=period)
        logger.info(f"ID:{data_id}-INFO:{title}")
        return f"finish {period}"
    except Exception as e:
        logger.error(f"ID:{data_id}-ERROR:{str(e)}")
        return f"ID:{data_id}-ERROR:{str(e)}"


if __name__ == "__main__":
    # 1. setup logging
    log_file_path = setup_logging()
    logger = logging.getLogger()

    # 2. print header
    logger.info("=" * 70)
    logger.info("Time Series Generator: Periodic + Trend + Noise (Logging Enabled)")
    logger.info("=" * 70)

    num_processes = min(multiprocessing.cpu_count() // 2, 32)
    logger.info(f"Using {num_processes} processes for {len(periods_list)} periods")
    logger.info(f"log save path: {log_file_path}")

    with Pool(processes=num_processes) as pool:
        results = pool.map(process_single_period, periods_list, chunksize=10)

    success_count = sum(1 for r in results if r.startswith("finish"))
    failed_count = len(results) - success_count

    logger.info(f"Completed: {success_count} succeeded, {failed_count} failed")

    data_files = os.listdir("generated_data/data")
    for data_file in data_files:
        if data_file.endswith(".npy"):
            data = np.load("generated_data/data/" + data_file)
            png_name = data_file.replace(".npy", "")
            plot_time_series(data, png_name)

