# -*-coding:utf-8-*-
import argparse
import functools
import random
from pathlib import Path
from typing import Optional
import matplotlib.pyplot as plt
from toolkit.tools import find_length
import numpy as np
import os
from joblib import Parallel, delayed
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF,
    ConstantKernel,
    DotProduct,
    ExpSineSquared,
    Kernel,
    RationalQuadratic,
    WhiteKernel,
)
from tqdm.auto import tqdm
from toolkit.tools import find_length

Trend_kernels = [
    DotProduct(sigma_0=0.0),
    DotProduct(sigma_0=1.0),
    DotProduct(sigma_0=10.0),
    RBF(length_scale=0.1),
    RBF(length_scale=1.0),
    RBF(length_scale=10.0),
    RationalQuadratic(alpha=0.1),
    RationalQuadratic(alpha=1.0),
    RationalQuadratic(alpha=10.0),
]

def random_binary_map(a: Kernel, b: Kernel):
    """
    Applies a random binary operator (+ or *) with equal probability
    on kernels ``a`` and ``b``.

    Parameters
    ----------
    a
        A GP kernel.
    b
        A GP kernel.

    Returns
    -------
        The composite kernel `a + b` or `a * b`.
    """
    binary_maps = [lambda x, y: x + y, lambda x, y: x * y]
    return np.random.choice(binary_maps)(a, b)

def generate_kernel_bank(max_kernels: int = 5):
    pass

def generate_time_series(index: int, period: int) -> np.ndarray:
    num_periods = 10
    series_length = num_periods * period
    X = np.linspace(0, 1, series_length).reshape(-1, 1)

    # 1. Generate periodic signal
    period_one = 1 / num_periods
    period_two = (1 / num_periods) * 0.5
    period_kernels = (
        ExpSineSquared(periodicity=period_one) + ExpSineSquared(periodicity=period_two)
        if random.random() < 0.5
        else ExpSineSquared(periodicity=period_one) * ExpSineSquared(periodicity=period_two)
    )

    # period_kernels = ExpSineSquared(periodicity=period_one)
    trend_kernel = np.random.choice(Trend_kernels)
    white_kernel = WhiteKernel(noise_level=np.random.uniform(0.001, 0.005))

    kernels = period_kernels + trend_kernel if random.random() < 0.9 else period_kernels
    kernels += white_kernel

    gpr = GaussianProcessRegressor(kernel=kernels)
    ts = gpr.sample_y(X, n_samples=1, random_state=index)
    ts = (ts - ts.min()) / (ts.max() - ts.min())

    return ts

if __name__ == '__main__':
    periods_list = list(range(24, 500)) + list(range(895, 905))
    os.makedirs("generated_data//data", exist_ok=True)
    os.makedirs("generated_data//plot", exist_ok=True)

    for index, period in enumerate(periods_list):
        print(f"Generating data for period {period}...")
        ts = generate_time_series(index=index, period=period)
        true_period = find_length(ts)

        np.save(f"generated_data//data//{str(index).zfill(3)}_gp_{period}_tp_{true_period}.npy", ts)
        figure = plt.figure(figsize=(30, 6), tight_layout=True)
        plt.plot(ts)
        plt.title(f"Generated Period {period} and True Period {true_period}")
        plt.savefig(f"generated_data//plot//{index}_gp_{period}_tp_{true_period}.png")
        plt.close(figure)
