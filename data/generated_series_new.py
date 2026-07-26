# -*- coding: utf-8 -*-
"""
Rich Periodic Time Series Generator
====================================
在保持明显周期性的前提下，通过以下机制生成形状丰富的单周期波形：
  1. 确定性波形骨架 (sawtooth, triangle, square, pulse, asymmetric peak, ...)
  2. 谐波叠加 (随机叠加整数倍谐波，产生复杂周期形状)
  3. GP 纹理 (叠加周期性 GP 采样，增加自然、非参数化的微结构)
  4. 可选的趋势 + 噪声

依赖: torch, gpytorch, numpy, scipy, matplotlib
"""

import torch
import gpytorch
import numpy as np
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal as sp_signal
from typing import List, Optional, Tuple, Dict
from tqdm import tqdm
import random
import logging
from datetime import datetime

# ── 设备 ──────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# =====================================================================
# 1. 波形骨架 (Waveform Backbone)
# =====================================================================


def _normalize_wave(y: np.ndarray) -> np.ndarray:
    """归一化到 [-1, 1]"""
    rng = y.max() - y.min()
    if rng < 1e-12:
        return np.zeros_like(y)
    return 2.0 * (y - y.min()) / rng - 1.0


def waveform_sine(phase: np.ndarray) -> np.ndarray:
    """标准正弦"""
    return np.sin(2 * np.pi * phase)


def waveform_sawtooth(phase: np.ndarray, rising_ratio: float = None) -> np.ndarray:
    """
    锯齿波 / 三角波族.
    rising_ratio=1.0 → 上升锯齿, =0.0 → 下降锯齿, =0.5 → 三角波
    """
    if rising_ratio is None:
        rising_ratio = np.random.uniform(0.0, 1.0)
    return sp_signal.sawtooth(2 * np.pi * phase, width=rising_ratio)


def waveform_square(phase: np.ndarray, duty: float = None) -> np.ndarray:
    """方波，可调占空比"""
    if duty is None:
        duty = np.random.uniform(0.15, 0.85)
    return sp_signal.square(2 * np.pi * phase, duty=duty)


def waveform_pulse(phase: np.ndarray, width: float = None) -> np.ndarray:
    """
    窄脉冲 / 尖峰波形.
    用高斯在每个周期中心产生窄峰.
    """
    if width is None:
        width = np.random.uniform(0.03, 0.15)
    frac = phase % 1.0
    # 峰值位置可以偏移
    center = np.random.uniform(0.2, 0.8)
    y = np.exp(-0.5 * ((frac - center) / width) ** 2)
    return _normalize_wave(y)


def waveform_asymmetric_peak(phase: np.ndarray) -> np.ndarray:
    """
    非对称尖峰: 快速上升 + 缓慢下降 (或反之).
    用分段指数实现.
    """
    frac = phase % 1.0
    peak_pos = np.random.uniform(0.15, 0.45)  # 峰值偏前 → 快升慢降
    rise_rate = np.random.uniform(3.0, 8.0)
    fall_rate = np.random.uniform(1.0, 4.0)

    y = np.where(
        frac < peak_pos,
        np.exp(rise_rate * (frac / peak_pos - 1.0)),
        np.exp(-fall_rate * ((frac - peak_pos) / (1.0 - peak_pos))),
    )
    return _normalize_wave(y)


def waveform_flat_top(phase: np.ndarray) -> np.ndarray:
    """
    平顶波: 顶部/底部有一段平坦区域.
    用 clipped sine 实现.
    """
    clip_level = np.random.uniform(0.3, 0.7)
    y = np.sin(2 * np.pi * phase)
    y = np.clip(y, -clip_level, clip_level)
    return _normalize_wave(y)


def waveform_bimodal(phase: np.ndarray) -> np.ndarray:
    """
    双峰波形: 每个周期内有两个不等高的峰.
    """
    frac = phase % 1.0
    pos1, pos2 = sorted(np.random.uniform(0.15, 0.85, size=2))
    w1 = np.random.uniform(0.05, 0.12)
    w2 = np.random.uniform(0.05, 0.12)
    amp1 = np.random.uniform(0.6, 1.0)
    amp2 = np.random.uniform(0.3, 0.8)
    y = amp1 * np.exp(-0.5 * ((frac - pos1) / w1) ** 2) + amp2 * np.exp(
        -0.5 * ((frac - pos2) / w2) ** 2
    )
    return _normalize_wave(y)


def waveform_rectified_sine(phase: np.ndarray) -> np.ndarray:
    """整流正弦 (全波或半波)"""
    if np.random.random() < 0.5:
        return _normalize_wave(np.abs(np.sin(2 * np.pi * phase)))
    else:
        y = np.sin(2 * np.pi * phase)
        y[y < 0] = 0
        return _normalize_wave(y)


def waveform_stepped(phase: np.ndarray) -> np.ndarray:
    """
    阶梯波: 每个周期内分为 n_steps 个等宽台阶,
    台阶高度沿正弦包络分布.
    """
    n_steps = np.random.randint(3, 8)
    frac = phase % 1.0
    step_idx = np.floor(frac * n_steps).astype(int)
    step_idx = np.clip(step_idx, 0, n_steps - 1)
    # 台阶高度: 按正弦包络
    heights = np.sin(np.linspace(0, np.pi, n_steps))
    # 随机扰动高度
    heights += np.random.normal(0, 0.1, n_steps)
    y = heights[step_idx]
    return _normalize_wave(y)


def waveform_sinc_like(phase: np.ndarray) -> np.ndarray:
    """类 sinc 波形: 中心主瓣 + 旁瓣"""
    frac = phase % 1.0
    center = 0.5
    bw = np.random.uniform(3.0, 8.0)
    x = (frac - center) * bw * np.pi
    safe_x = np.where(np.abs(x) < 1e-8, 1.0, x)
    y = np.where(np.abs(x) < 1e-8, 1.0, np.sin(safe_x) / safe_x)
    return _normalize_wave(y)


def waveform_power_sine(phase: np.ndarray) -> np.ndarray:
    """
    幂次正弦: sin^n, n越大峰越尖底越平.
    奇数幂保持正负, 偶数幂全正.
    """
    power = np.random.choice([2, 3, 4, 5, 6])
    y = np.sin(2 * np.pi * phase)
    if power % 2 == 0:
        y = np.abs(y) ** power
    else:
        y = np.sign(y) * np.abs(y) ** power
    return _normalize_wave(y)


def waveform_chirp(phase: np.ndarray) -> np.ndarray:
    """
    啁啾波: 周期内频率从低到高 (或高到低) 扫描,
    产生压缩/拉伸的振荡模式.
    """
    frac = phase % 1.0
    f0 = np.random.uniform(1.0, 3.0)
    f1 = np.random.uniform(4.0, 8.0)
    if np.random.random() < 0.5:
        f0, f1 = f1, f0  # 反向扫描
    inst_phase = 2 * np.pi * (f0 * frac + 0.5 * (f1 - f0) * frac**2)
    y = np.sin(inst_phase)
    return _normalize_wave(y)


def waveform_ecg_like(phase: np.ndarray) -> np.ndarray:
    """
    类 ECG 波形: 模拟 P-QRS-T 复合波.
    每个周期内用多个高斯叠加出心电图式的形态.
    """
    frac = phase % 1.0
    # P 波
    p_pos, p_w, p_amp = 0.15, 0.03, np.random.uniform(0.1, 0.25)
    # QRS 复合波 (Q谷 + R峰 + S谷)
    q_pos, q_w, q_amp = 0.30, 0.012, np.random.uniform(0.1, 0.2)
    r_pos, r_w, r_amp = 0.35, 0.015, np.random.uniform(0.8, 1.0)
    s_pos, s_w, s_amp = 0.40, 0.012, np.random.uniform(0.1, 0.3)
    # T 波
    t_pos, t_w, t_amp = 0.58, np.random.uniform(0.03, 0.06), np.random.uniform(0.2, 0.5)

    y = (
        p_amp * np.exp(-0.5 * ((frac - p_pos) / p_w) ** 2)
        - q_amp * np.exp(-0.5 * ((frac - q_pos) / q_w) ** 2)
        + r_amp * np.exp(-0.5 * ((frac - r_pos) / r_w) ** 2)
        - s_amp * np.exp(-0.5 * ((frac - s_pos) / s_w) ** 2)
        + t_amp * np.exp(-0.5 * ((frac - t_pos) / t_w) ** 2)
    )
    return _normalize_wave(y)


def waveform_ricker(phase: np.ndarray) -> np.ndarray:
    """
    Ricker 子波 (Mexican hat): 一个主峰 + 两侧负旁瓣.
    常见于地震信号.
    """
    frac = phase % 1.0
    center = np.random.uniform(0.35, 0.65)
    sigma = np.random.uniform(0.06, 0.15)
    t = (frac - center) / sigma
    y = (1 - t**2) * np.exp(-0.5 * t**2)
    return _normalize_wave(y)


def waveform_cusp(phase: np.ndarray) -> np.ndarray:
    """
    尖角波: 尖锐的 V 形峰或谷 (指数绝对值).
    """
    frac = phase % 1.0
    center = np.random.uniform(0.3, 0.7)
    sharpness = np.random.uniform(5.0, 15.0)
    y = np.exp(-sharpness * np.abs(frac - center))
    # 随机反转 (尖谷)
    if np.random.random() < 0.5:
        y = -y
    return _normalize_wave(y)


def waveform_trapezoid(phase: np.ndarray) -> np.ndarray:
    """
    梯形波: 线性上升 → 平顶保持 → 线性下降 → 平底保持.
    rise/hold/fall 比例随机.
    """
    frac = phase % 1.0
    rise = np.random.uniform(0.05, 0.25)
    hold_top = np.random.uniform(0.1, 0.35)
    fall = np.random.uniform(0.05, 0.25)
    # 剩余为 hold_bottom

    t1 = rise
    t2 = t1 + hold_top
    t3 = t2 + fall
    # t3~1.0 为底部保持

    y = np.piecewise(
        frac,
        [frac < t1, (frac >= t1) & (frac < t2), (frac >= t2) & (frac < t3), frac >= t3],
        [
            lambda f: f / t1,
            lambda f: 1.0,
            lambda f: 1.0 - (f - t2) / (t3 - t2),
            lambda f: 0.0,
        ],
    )
    return _normalize_wave(y)


def waveform_multi_peak(phase: np.ndarray) -> np.ndarray:
    """
    多峰波形: 3~5 个随机位置、宽度、高度的高斯峰.
    """
    frac = phase % 1.0
    n_peaks = np.random.randint(3, 6)
    positions = np.sort(np.random.uniform(0.08, 0.92, size=n_peaks))
    widths = np.random.uniform(0.02, 0.08, size=n_peaks)
    amps = np.random.uniform(0.3, 1.0, size=n_peaks)

    y = np.zeros_like(frac)
    for pos, w, a in zip(positions, widths, amps):
        y += a * np.exp(-0.5 * ((frac - pos) / w) ** 2)
    return _normalize_wave(y)


def waveform_damped_oscillation(phase: np.ndarray) -> np.ndarray:
    """
    阻尼振荡: 周期开头有一次激励, 随后振幅指数衰减.
    模拟冲击响应.
    """
    frac = phase % 1.0
    freq = np.random.uniform(3.0, 8.0)
    decay = np.random.uniform(3.0, 10.0)
    y = np.exp(-decay * frac) * np.sin(2 * np.pi * freq * frac)
    return _normalize_wave(y)


def waveform_random_fourier(phase: np.ndarray) -> np.ndarray:
    """
    随机傅里叶合成: 随机生成 4~8 个傅里叶系数,
    产生完全随机但严格周期的波形.
    """
    n_terms = np.random.randint(4, 9)
    y = np.zeros_like(phase, dtype=float)
    for k in range(1, n_terms + 1):
        a_k = np.random.normal(0, 1.0 / k)
        b_k = np.random.normal(0, 1.0 / k)
        y += a_k * np.cos(2 * np.pi * k * phase) + b_k * np.sin(2 * np.pi * k * phase)
    return _normalize_wave(y)


def waveform_plateau_valley(phase: np.ndarray) -> np.ndarray:
    """
    台地-深谷波形: 平坦高原 + 急剧下降到窄深谷 + 急剧上升.
    用 sigmoid 过渡实现光滑边缘.
    """
    frac = phase % 1.0
    valley_center = np.random.uniform(0.4, 0.7)
    valley_width = np.random.uniform(0.08, 0.2)
    steepness = np.random.uniform(20.0, 60.0)

    left_edge = valley_center - valley_width / 2
    right_edge = valley_center + valley_width / 2

    # sigmoid 下降 + sigmoid 上升 = 一个凹槽
    sig_down = 1.0 / (1.0 + np.exp(steepness * (frac - left_edge)))
    sig_up = 1.0 / (1.0 + np.exp(-steepness * (frac - right_edge)))
    y = sig_down + sig_up
    return _normalize_wave(y)


# ── 波形注册表 ──────────────────────────────────────────
WAVEFORM_REGISTRY = {
    "sine": waveform_sine,
    "sawtooth": waveform_sawtooth,
    "square": waveform_square,
    "pulse": waveform_pulse,
    "asymmetric_peak": waveform_asymmetric_peak,
    "flat_top": waveform_flat_top,
    "bimodal": waveform_bimodal,
    "rectified_sine": waveform_rectified_sine,
    "stepped": waveform_stepped,
    "sinc_like": waveform_sinc_like,
    "power_sine": waveform_power_sine,
    "chirp": waveform_chirp,
    "ecg_like": waveform_ecg_like,
    "ricker": waveform_ricker,
    "cusp": waveform_cusp,
    "trapezoid": waveform_trapezoid,
    "multi_peak": waveform_multi_peak,
    "damped_oscillation": waveform_damped_oscillation,
    "random_fourier": waveform_random_fourier,
    "plateau_valley": waveform_plateau_valley,
}


# =====================================================================
# 2. 谐波叠加 (Harmonic Enrichment)
# =====================================================================


def add_harmonics(
    phase: np.ndarray,
    base_wave: np.ndarray,
    n_harmonics: int = None,
    max_harmonic_order: int = 5,
) -> Tuple[np.ndarray, List[dict]]:
    """
    在基础波形上叠加随机谐波, 保持周期不变.

    Returns:
        enriched: 叠加后的波形
        harmonic_info: 各谐波信息
    """
    if n_harmonics is None:
        n_harmonics = np.random.randint(0, 4)  # 0~3 个谐波

    if n_harmonics == 0:
        return base_wave.copy(), []

    harmonic_info = []
    y = base_wave.copy()

    for _ in range(n_harmonics):
        order = np.random.randint(2, max_harmonic_order + 1)
        amp = np.random.uniform(0.05, 0.35)
        phi = np.random.uniform(0, 2 * np.pi)

        h = amp * np.sin(2 * np.pi * order * phase + phi)
        y = y + h
        harmonic_info.append(
            {"order": order, "amp": round(amp, 3), "phase": round(phi, 3)}
        )

    return _normalize_wave(y), harmonic_info


# =====================================================================
# 3. GP 纹理叠加 (GP Texture Overlay)
# =====================================================================


class PriorGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood, kernel):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = kernel

    def forward(self, x):
        mean = self.mean_module(x)
        covar = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean, covar)


def sample_gp_texture(
    series_length: int,
    base_period_norm: float,
    texture_type: str = None,
    amplitude: float = None,
) -> Tuple[np.ndarray, str]:
    """
    采样一条 GP 纹理信号, 与骨架叠加后增加自然微结构.

    texture_type:
        'periodic'   – 与主周期同频的周期 GP (增加周期内随机形变)
        'smooth'     – 长 lengthscale RBF (缓慢包络调制)
        'fine_grain' – 短 lengthscale RBF (高频纹理)
        'matern'     – Matérn kernel (中等粗糙纹理)
    """
    if texture_type is None:
        texture_type = random.choice(["periodic", "smooth", "fine_grain", "matern"])

    if amplitude is None:
        amplitude = np.random.uniform(0.05, 0.30)

    X = torch.linspace(0, 1, series_length).unsqueeze(-1).to(device)

    if texture_type == "periodic":
        kernel = gpytorch.kernels.ScaleKernel(gpytorch.kernels.PeriodicKernel())
        kernel.base_kernel.period_length = base_period_norm
        kernel.base_kernel.lengthscale = np.random.uniform(0.05, 0.5)
        kernel.outputscale = amplitude

    elif texture_type == "smooth":
        kernel = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())
        kernel.base_kernel.lengthscale = np.random.uniform(0.15, 0.5)
        kernel.outputscale = amplitude

    elif texture_type == "fine_grain":
        kernel = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())
        kernel.base_kernel.lengthscale = np.random.uniform(0.005, 0.03)
        kernel.outputscale = amplitude

    else:  # matern
        kernel = gpytorch.kernels.ScaleKernel(gpytorch.kernels.MaternKernel(nu=1.5))
        kernel.base_kernel.lengthscale = np.random.uniform(0.01, 0.08)
        kernel.outputscale = amplitude

    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    likelihood.noise = 1e-4
    likelihood = likelihood.to(device)

    dummy_x = X[:1]
    dummy_y = torch.zeros(1).to(device)

    model = PriorGPModel(dummy_x, dummy_y, likelihood, kernel).to(device)
    model.eval()
    likelihood.eval()

    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        dist = model(X)
        sample = dist.sample().cpu().numpy()

    return sample, texture_type


# =====================================================================
# 4. 趋势 & 噪声 (保留原有逻辑, 略微简化)
# =====================================================================


def generate_trend(length: int, trend_type: str = None) -> Tuple[np.ndarray, str]:
    """生成确定性趋势成分"""
    if trend_type is None:
        trend_type = random.choice(["none", "none", "linear", "quadratic", "smooth"])
    # "none" 概率较高

    t = np.linspace(0, 1, length)

    if trend_type == "linear":
        slope = np.random.uniform(-0.3, 0.3)
        return slope * t, f"linear_{slope:.3f}"

    elif trend_type == "quadratic":
        a = np.random.uniform(-0.4, 0.4)
        b = np.random.uniform(-0.2, 0.2)
        return a * t**2 + b * t, f"quad_{a:.2f}_{b:.2f}"

    elif trend_type == "smooth":
        # 用少量正弦产生缓慢起伏
        n_modes = np.random.randint(1, 3)
        y = np.zeros(length)
        for _ in range(n_modes):
            freq = np.random.uniform(0.3, 2.0)
            amp = np.random.uniform(0.05, 0.2)
            phi = np.random.uniform(0, 2 * np.pi)
            y += amp * np.sin(2 * np.pi * freq * t + phi)
        return y, "smooth_trend"

    else:
        return np.zeros(length), "none"


def add_noise(y: np.ndarray, noise_level: float = None) -> Tuple[np.ndarray, float]:
    if noise_level is None:
        noise_level = np.random.uniform(0.0, 0.08)
    signal_std = np.std(y) if np.std(y) > 1e-8 else 1.0
    noise = np.random.normal(0, noise_level * signal_std, size=y.shape)
    return y + noise, noise_level


# =====================================================================
# 5. 主生成函数
# =====================================================================


def generate_rich_timeseries(
    base_period: int = 24,
    save_dir: str = "generated_data_rich",
    waveform_type: str = None,
    n_harmonics: int = None,
    texture_type: str = None,
    texture_amplitude: float = None,
    trend_type: str = None,
    noise_level: float = None,
    include_gp_texture: bool = True,
    include_trend: bool = True,
    include_noise: bool = True,
    num_periods: int = 40,
    random_state: int = None,
    **kwargs,
) -> str:
    """
    生成形状丰富的周期时间序列.

    Pipeline:
        骨架波形 → + 谐波 → + GP纹理 → + 趋势 → + 噪声 → MinMax归一化

    Args:
        base_period:      每个周期的点数 (采样率)
        waveform_type:    指定波形类型, None则随机选择
        n_harmonics:      叠加谐波数, None则随机 [0,3]
        texture_type:     GP纹理类型, None则随机
        texture_amplitude:GP纹理幅度
        trend_type:       趋势类型
        noise_level:      噪声水平
        num_periods:      总周期数

    Returns:
        title: 文件名 (不含扩展名)
    """
    # ── 随机种子 ──
    # 不在此处重置全局种子, 由 batch_generate 统一控制可复现性.
    # random_state 仅用于 torch GP 采样的局部确定性.
    if random_state is None:
        random_state = np.random.randint(0, 100000)
    torch.manual_seed(random_state)

    series_length = base_period * num_periods

    # ── Step 1: 波形骨架 ──
    if waveform_type is None:
        waveform_type = random.choice(list(WAVEFORM_REGISTRY.keys()))
    waveform_fn = WAVEFORM_REGISTRY[waveform_type]
    phase = np.arange(series_length) / base_period  # 连续相位
    backbone = waveform_fn(phase)

    # ── Step 2: 谐波叠加 ──
    enriched, harmonic_info = add_harmonics(phase, backbone, n_harmonics=n_harmonics)

    # ── Step 3: GP 纹理 ──
    gp_tex_desc = "none"
    if include_gp_texture:
        base_period_norm = 1.0 / num_periods  # 归一化周期
        gp_texture, gp_tex_desc = sample_gp_texture(
            series_length, base_period_norm, texture_type, texture_amplitude
        )
        enriched = enriched + gp_texture

    # ── Step 4: 趋势 ──
    trend_desc = "none"
    if include_trend:
        trend, trend_desc = generate_trend(series_length, trend_type)
        enriched = enriched + trend

    # ── Step 5: 噪声 ──
    actual_noise = 0.0
    if include_noise:
        enriched, actual_noise = add_noise(enriched, noise_level)

    # ── MinMax 归一化 ──
    y_min, y_max = enriched.min(), enriched.max()
    if y_max - y_min > 1e-12:
        enriched = (enriched - y_min) / (y_max - y_min)
    else:
        enriched = np.zeros_like(enriched)

    # ── 构建文件名 ──
    # sample_index 由外层调用者通过参数传入, 默认用随机数兜底
    n_harm = len(harmonic_info)
    sid = kwargs.get("sample_index", random_state % 100000)
    title = (
        f"{str(sid).zfill(5)}_{base_period}"
        f"_{waveform_type}"
        f"_H{n_harm}"
        f"_tex-{gp_tex_desc}"
        f"_trend-{trend_desc}"
        f"_noise-{actual_noise:.3f}"
    )

    # ── 保存 ──
    save_dir_data = os.path.join(save_dir, "data")
    os.makedirs(save_dir_data, exist_ok=True)
    np.save(os.path.join(save_dir_data, f"{title}.npy"), enriched)

    return title


# =====================================================================
# 6. 绘图
# =====================================================================


def plot_time_series(y: np.ndarray, title: str, save_dir: str = "generated_data_rich"):
    fig, axes = plt.subplots(
        2, 1, figsize=(20, 5), gridspec_kw={"height_ratios": [3, 1]}
    )

    # 完整序列
    axes[0].plot(y, "b-", linewidth=0.8, alpha=0.8)
    axes[0].set_title(title, fontsize=9)
    axes[0].set_xlim(0, len(y))
    axes[0].grid(True, alpha=0.3)

    # 放大前 5 个周期 (从文件名提取 period)
    try:
        # title 格式: {sid}_{period}_{waveform}_...
        period = int(title.split("_")[1])
    except (IndexError, ValueError):
        period = len(y) // 40
    zoom_len = min(5 * period, len(y))
    axes[1].plot(y[:zoom_len], "r-", linewidth=1.2, alpha=0.9)
    axes[1].set_title(
        f"Zoom: first {zoom_len} points ({zoom_len // period} periods)", fontsize=9
    )
    axes[1].set_xlim(0, zoom_len)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    save_dir_fig = os.path.join(save_dir, "plot")
    os.makedirs(save_dir_fig, exist_ok=True)
    plt.savefig(
        os.path.join(save_dir_fig, f"{title}.png"), bbox_inches="tight", dpi=150
    )
    plt.close(fig)


# =====================================================================
# 7. 批量生成
# =====================================================================


def setup_logging():
    log_dir = "synthetic_logs"
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(
        log_dir, f"rich_ts_gen_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )
    logger = logging.getLogger("rich_ts")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger, log_path


def batch_generate(
    n_samples: int = 500,
    period_min: int = 24,
    period_max: int = 500,
    num_periods: int = 40,
    noise_level: float = None,
    save_dir: str = "generate_new",
    plot: bool = True,
    seed: int = 42,
):
    """
    生成指定数量的时间序列, period 在 [period_min, period_max] 间随机采样.

    Args:
        n_samples:   要生成的序列总数 (默认 500)
        period_min:  基础周期最小值 (含)
        period_max:  基础周期最大值 (含)
        num_periods: 每条序列包含的周期数 (默认 40)
        noise_level: 噪声幅值比例, None 则随机 [0, 0.08]
        save_dir:    保存目录 (默认 generate_new)
        plot:        是否同时生成 png 图 (默认 True)
        seed:        全局随机种子, 相同种子 → 相同结果 (默认 42)
    """
    # ── 全局种子: 保证可复现 ──
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)

    logger, log_path = setup_logging()
    logger.info(f"{'=' * 70}")
    logger.info(
        f"Rich TS Generator | save_dir={save_dir} | device={device} | n_samples={n_samples} "
        f"| period=[{period_min}, {period_max}] | num_periods={num_periods} "
        f"| noise_level={noise_level} | seed={seed}"
    )
    logger.info(f"Save dir: {save_dir}  |  Log: {log_path}")
    logger.info(f"{'=' * 70}")

    total_points = 0
    series_lengths = []

    for i in tqdm(range(n_samples), desc="Generating", unit="ts"):
        period = np.random.randint(period_min, period_max + 1)
        try:
            title = generate_rich_timeseries(
                base_period=period,
                save_dir=save_dir,
                num_periods=num_periods,
                noise_level=noise_level,
                sample_index=i,
            )

            data_path = os.path.join(save_dir, "data", f"{title}.npy")
            y = np.load(data_path)
            total_points += len(y)
            series_lengths.append(
                {"index": i, "period": period, "length": len(y), "file": f"{title}.npy"}
            )

            if plot:
                plot_time_series(y, title, save_dir)

            logger.info(f"[{i + 1}/{n_samples}] period={period} → {title}")
        except Exception as e:
            logger.error(f"[{i + 1}/{n_samples}] period={period} ERROR: {e}")

    # ── 保存元信息 ──
    import json

    meta = {
        "n_samples": n_samples,
        "n_generated": len(series_lengths),
        "total_points": total_points,
        "period_min": period_min,
        "period_max": period_max,
        "num_periods": num_periods,
        "noise_level": noise_level,
        "seed": seed,
        "avg_length": total_points / len(series_lengths) if series_lengths else 0,
        "series": series_lengths,
    }
    meta_path = os.path.join(save_dir, "meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    logger.info(
        f"Total points: {total_points:,} | Avg length: {meta['avg_length']:.1f}"
    )
    logger.info(f"Meta saved to: {meta_path}")
    logger.info("All done!")


# =====================================================================
# 8. Demo: 每种波形各生成一条并绘图
# =====================================================================


def demo(base_period: int = 100, save_dir: str = "demo_output"):
    """为每种波形类型各生成一条序列, 方便快速预览."""
    os.makedirs(save_dir, exist_ok=True)

    for wf_name in WAVEFORM_REGISTRY:
        title = generate_rich_timeseries(
            base_period=base_period,
            save_dir=save_dir,
            waveform_type=wf_name,
            n_harmonics=2,
            include_gp_texture=True,
            include_trend=False,
            include_noise=True,
            num_periods=10,
        )
        y = np.load(os.path.join(save_dir, "data", f"{title}.npy"))
        plot_time_series(y, title, save_dir)
        print(f"  ✓ {wf_name:20s} → {title}")

    print(f"\nPlots saved to {save_dir}/plot/")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Rich Periodic Time Series Generator")
    sub = parser.add_subparsers(dest="cmd", help="子命令")

    # ── demo ──
    p_demo = sub.add_parser("demo", help="每种波形各生成一条, 快速预览")
    p_demo.add_argument("--period", type=int, default=100)
    p_demo.add_argument("--save_dir", type=str, default="demo_output")

    # ── generate (默认) ──
    p_gen = sub.add_parser("generate", help="批量生成")
    p_gen.add_argument(
        "-n", "--n_samples", type=int, default=1000, help="生成序列总数 (默认 500)"
    )
    p_gen.add_argument("--period_min", type=int, default=24, help="周期最小值 (含)")
    p_gen.add_argument("--period_max", type=int, default=600, help="周期最大值 (含)")
    p_gen.add_argument(
        "--num_periods", type=int, default=40, help="每条序列的周期数 (默认 40)"
    )
    p_gen.add_argument(
        "--noise_level",
        type=float,
        default=None,
        help="噪声幅值比例, 不指定则随机 [0, 0.08]",
    )
    p_gen.add_argument("--save_dir", type=str, default="./data/generated_large")
    p_gen.add_argument("--no_plot", action="store_true", help="不生成 png 图")
    p_gen.add_argument("--seed", type=int, default=42, help="全局随机种子 (默认 42)")

    args = parser.parse_args()

    if args.cmd == "demo":
        demo(base_period=args.period, save_dir=args.save_dir)
    elif args.cmd == "generate":
        batch_generate(
            n_samples=args.n_samples,
            period_min=args.period_min,
            period_max=args.period_max,
            num_periods=args.num_periods,
            noise_level=args.noise_level,
            save_dir=args.save_dir,
            plot=not args.no_plot,
            seed=args.seed,
        )
    else:
        parser.print_help()
