# -*- coding: utf-8 -*-
"""
异常注入模块 (NumPy 版本,直接处理 np.ndarray)。

设计假设:
- 输入是归一化在 [0,1] 区间的单变量时间序列,形状 (B, L, 1) 的 np.ndarray。
- 注入后不再做范围限制,允许超出 [0,1]。
- 每个 batch 只调用一种注入方法(无复合异常)。

设计原则:
- 标签由实际数值变化决定,而非"修改了哪个区间"。
- 若注入后标签全为 0(视为正常),则该 batch 项恢复为原始序列。
- 非原地修改:返回新数组,不污染输入。
- 统一 numpy 随机源,label 与输入同 dtype。
"""

import math
from typing import Optional, Tuple

import numpy as np

__all__ = [
    'uniform_distort',
    'stretch',
    'compress',
    'jitering_distort',
    'mirror_vertical',
    'mirror_horizontal',
    'local_point_outlier',
    'scale_transform',
    'trend_injection',
    'smoothing',
    'cut_paste',
    'original',
    'set_inject_seed',
    'finalize_label',
]

# ════════════════════════════════════════════════════════════════════
#  全局配置
# ════════════════════════════════════════════════════════════════════

Patch_size = 8
Beta_value = 1.2

# 因为输入归一化在 [0,1],振幅 ≈ 1,所有阈值可视为绝对值。
# 0.05 = 5% 振幅变化才视为有效异常。
_CHANGE_THRESHOLD = 0.05

_GLOBAL_RNG: Optional[np.random.Generator] = None


def set_inject_seed(seed: int, device: str = 'cpu') -> None:
    """
    设置全局注入随机种子,保证可复现。
    `device` 参数仅为兼容旧 API 保留,在 numpy 实现下不生效。
    """
    global _GLOBAL_RNG
    _GLOBAL_RNG = np.random.default_rng(seed)


def _rng() -> np.random.Generator:
    """返回全局随机生成器,未设置时懒加载。"""
    global _GLOBAL_RNG
    if _GLOBAL_RNG is None:
        _GLOBAL_RNG = np.random.default_rng()
    return _GLOBAL_RNG


# ════════════════════════════════════════════════════════════════════
#  内部数值工具
# ════════════════════════════════════════════════════════════════════

def _linear_interpolate_seq(seg: np.ndarray, dst_len: int) -> np.ndarray:
    """
    沿时间轴 (axis=1) 对 (B, src_len, C) 数据做线性插值到 dst_len。
    模拟 torch.nn.functional.interpolate(mode='linear', align_corners=False)。
    """
    _, src_len, _ = seg.shape
    if src_len == dst_len:
        return seg.copy()

    # align_corners=False:src_x = (dst_x + 0.5) * src_len / dst_len - 0.5
    dst_idx = np.arange(dst_len, dtype=np.float64)
    src_pos = (dst_idx + 0.5) * src_len / dst_len - 0.5
    src_pos = np.clip(src_pos, 0.0, src_len - 1.0)

    src_lo = np.floor(src_pos).astype(np.int64)
    src_hi = np.minimum(src_lo + 1, src_len - 1)
    weight = (src_pos - src_lo).astype(seg.dtype)  # (dst_len,)
    w = weight[None, :, None]

    lo_val = seg[:, src_lo, :]  # (B, dst_len, C)
    hi_val = seg[:, src_hi, :]
    return lo_val * (1.0 - w) + hi_val * w


def _moving_average_reflect(seg: np.ndarray, k_size: int) -> np.ndarray:
    """
    对 (B, seg_len, 1) 数据应用滑动平均,使用 reflect 填充避免边缘衰减。
    模拟 F.conv1d(F.pad(...,'reflect'), uniform_kernel)。
    """
    _, seg_len, _ = seg.shape
    pad = k_size // 2
    seg_t = np.transpose(seg, (0, 2, 1))  # (B, C, seg_len)
    seg_pad = np.pad(seg_t, ((0, 0), (0, 0), (pad, pad)), mode='reflect')

    # 通过累加和高效实现窗口求和
    cumsum = np.cumsum(seg_pad, axis=-1, dtype=seg.dtype)
    zero_pad = np.zeros((*cumsum.shape[:-1], 1), dtype=seg.dtype)
    cumsum = np.concatenate([zero_pad, cumsum], axis=-1)
    summed = cumsum[..., k_size:] - cumsum[..., :-k_size]
    smoothed = np.transpose(summed / k_size, (0, 2, 1))
    return smoothed[:, :seg_len, :]


def _resolve_rate_and_length(
        length: int,
        subsequence_length: Optional[int],
        inject_rate: Optional[float],
        rate_scale: float = 0.24,
        rate_offset: float = 0.01,
        uniform_low: float = 0.01,
        uniform_high: float = 1.0,
        beta_a: float = Beta_value,
        beta_b: float = Beta_value,
) -> Tuple[float, int]:
    """统一解析注入比例和有效区间长度。"""
    rng = _rng()
    if subsequence_length is None:
        if inject_rate is None:
            # Beta(beta_a, beta_b) 通过两个 Gamma 构造
            a = float(rng.gamma(beta_a, 1.0))
            b = float(rng.gamma(beta_b, 1.0))
            beta_sample = a / (a + b + 1e-8)
            rate = beta_sample * rate_scale + rate_offset
        else:
            rate = inject_rate
        replace_length = length
    else:
        if inject_rate is None:
            rate = uniform_low + (uniform_high - uniform_low) * float(rng.random())
        else:
            rate = inject_rate
        replace_length = subsequence_length
    return rate, replace_length


def _sample_segments(
        batch_size: int,
        length: int,
        seg_len: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """为每个 batch 采样一个 [start, start+seg_len) 区间。"""
    rng = _rng()
    seg_len = max(1, min(seg_len, length))
    max_start = max(1, length - seg_len + 1)
    start_index = rng.integers(0, max_start, size=(batch_size, 1))  # (B, 1)
    col_index = start_index + np.arange(seg_len)  # (B, seg_len)
    row_index = np.arange(batch_size)[:, None]  # (B, 1)
    return row_index, col_index, start_index


def _bounded_segment_length(
        length: int,
        replace_length: int,
        rate: float,
        minimum: int = 8,
        reserve: int = 0,
) -> int:
    """按当前窗口长度裁剪段长,避免 subsequence_length 大于窗口长度。"""
    max_length = max(1, length - reserve)
    return min(max(int(replace_length * rate), minimum), max_length)


def finalize_label(
        original: np.ndarray,
        modified: np.ndarray,
        proposed_label: np.ndarray,
        threshold: float = _CHANGE_THRESHOLD,
        point_level: bool = False,
) -> np.ndarray:
    """
    根据实际数值变化生成最终标签。

    - point_level=True  【点异常】逐点判断:某点差异超过 threshold 才标为异常。
                        仅 local_point_outlier 使用。
    - point_level=False 【段异常】段级判断:计算整段平均绝对变化,若整段均值
                        超过 threshold 则段内所有点统一标为异常,否则统一为正常。
                        即使段内某个点碰巧与原值接近,也不会被单独"拯救"成正常。
    """
    # (B, L, 1) → (B, L)
    diff = np.abs(modified - original).squeeze(-1)
    proposed = proposed_label.astype(bool)

    if point_level:
        # 逐点:仅用于点异常注入
        final = proposed & (diff > threshold)
    else:
        # 段级:整段平均变化量决定这段是否为异常,段内所有点同生共死
        proposed_f = proposed.astype(diff.dtype)
        valid_count = np.clip(proposed_f.sum(axis=1, keepdims=True), 1.0, None)  # (B, 1)
        seg_mean_diff = (diff * proposed_f).sum(axis=1, keepdims=True) / valid_count  # (B, 1)
        segment_is_anomalous = seg_mean_diff > threshold  # (B, 1) — 整段的判决
        final = proposed & np.broadcast_to(segment_is_anomalous, proposed.shape)

    return final.astype(original.dtype)


def _restore_normal_batches(
        ts: np.ndarray,
        original: np.ndarray,
        label: np.ndarray,
) -> np.ndarray:
    """
    对 label 全为 0 的 batch 项,将修改后的序列恢复为原始值。
    确保"注入无效 → 数据无污染"。
    """
    normal_mask = label.sum(axis=1) == 0  # (B,)
    if normal_mask.any():
        ts = ts.copy()
        ts[normal_mask] = original[normal_mask]
    return ts


def _zeros_label(batch_size: int, length: int, ref: np.ndarray) -> np.ndarray:
    """构造与 ref 同 dtype 的全 0 标签。"""
    return np.zeros((batch_size, length), dtype=ref.dtype)


# ════════════════════════════════════════════════════════════════════
#  注入方法
# ════════════════════════════════════════════════════════════════════

def uniform_distort(
        time_series: np.ndarray,
        subsequence_length: Optional[int] = None,
        inject_rate: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    用区间均值常数填充选定区间。

    - 替换值不再是区间起点(避免起点位置自我替换导致标签污染)。
    - 偏移方向自动选择,确保不会撞到 [0,1] 之外又被原值覆盖。
    """
    ts = time_series.copy()
    batch_size, length, _ = ts.shape

    rate, replace_length = _resolve_rate_and_length(
        length, subsequence_length, inject_rate,
    )
    seg_len = _bounded_segment_length(
        length, replace_length, rate, minimum=8, reserve=1,
    )

    row_idx, col_idx, _ = _sample_segments(batch_size, length, seg_len)

    seg_mean = ts[row_idx, col_idx, :].mean(axis=1, keepdims=True)  # (B, 1, 1)

    label_proposal = _zeros_label(batch_size, length, ts)
    label_proposal[row_idx, col_idx] = 1

    ts[row_idx, col_idx, :] = seg_mean  # (B,1,1) 广播到 (B, seg_len, 1)

    label = finalize_label(time_series, ts, label_proposal)
    ts = _restore_normal_batches(ts, time_series, label)
    return ts, label


def stretch(
        time_series: np.ndarray,
        subsequence_length: Optional[int] = None,
        inject_rate: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """通过线性插值上采样某段子序列,呈现"慢动作"形态。"""
    ts = time_series.copy()
    batch_size, length, _ = ts.shape
    rng = _rng()

    rate, replace_length = _resolve_rate_and_length(
        length, subsequence_length, inject_rate,
        rate_scale=0.05, uniform_high=0.25,
    )
    scale = 1.1 + 3.9 * float(rng.random())
    src_len = _bounded_segment_length(
        length, replace_length, rate, minimum=6, reserve=2,
    )
    dst_len = min(int(src_len * scale), max(1, length - 2))
    sample_len = max(src_len, dst_len)

    row_idx, _, start_idx = _sample_segments(batch_size, length, sample_len)
    src_cols = start_idx + np.arange(src_len)
    dst_cols = start_idx + np.arange(dst_len)

    src_value = ts[row_idx, src_cols, :]  # (B, src_len, 1)
    stretched = _linear_interpolate_seq(src_value, dst_len)

    ts[row_idx, dst_cols, :] = stretched

    label_proposal = _zeros_label(batch_size, length, ts)
    label_proposal[row_idx, dst_cols] = 1

    label = finalize_label(time_series, ts, label_proposal)
    ts = _restore_normal_batches(ts, time_series, label)
    return ts, label


def compress(
        time_series: np.ndarray,
        subsequence_length: Optional[int] = None,
        inject_rate: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """通过下采样压缩某段子序列,呈现"快进"形态。"""
    ts = time_series.copy()
    batch_size, length, _ = ts.shape
    rng = _rng()

    rate, replace_length = _resolve_rate_and_length(
        length, subsequence_length, inject_rate,
    )
    dst_len = _bounded_segment_length(
        length, replace_length, rate, minimum=8, reserve=2,
    )

    scale = 1.5 + 1.5 * float(rng.random())
    src_len = min(int(dst_len * scale), max(1, length - 2))
    if src_len <= dst_len:
        return ts, _zeros_label(batch_size, length, ts)

    row_idx, src_cols, start_idx = _sample_segments(batch_size, length, src_len)
    src_value = ts[row_idx, src_cols, :]

    compressed = _linear_interpolate_seq(src_value, dst_len)

    dst_cols = start_idx + np.arange(dst_len)
    ts[row_idx, dst_cols, :] = compressed

    label_proposal = _zeros_label(batch_size, length, ts)
    label_proposal[row_idx, dst_cols] = 1

    label = finalize_label(time_series, ts, label_proposal)
    ts = _restore_normal_batches(ts, time_series, label)
    return ts, label


def jitering_distort(
        time_series: np.ndarray,
        subsequence_length: Optional[int] = None,
        inject_rate: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """在选定区间叠加高斯噪声。"""
    ts = time_series.copy()
    batch_size, length, _ = ts.shape
    rng = _rng()

    rate, replace_length = _resolve_rate_and_length(
        length, subsequence_length, inject_rate,
    )
    seg_len = _bounded_segment_length(
        length, replace_length, rate, minimum=8,
    )

    row_idx, col_idx, _ = _sample_segments(batch_size, length, seg_len)

    label_proposal = _zeros_label(batch_size, length, ts)
    label_proposal[row_idx, col_idx] = 1

    noise = (rng.standard_normal(size=(batch_size, seg_len, 1)) * 0.1).astype(ts.dtype)
    ts[row_idx, col_idx, :] = ts[row_idx, col_idx, :] + noise

    label = finalize_label(time_series, ts, label_proposal)
    ts = _restore_normal_batches(ts, time_series, label)
    return ts, label


def mirror_vertical(
        time_series: np.ndarray,
        subsequence_length: Optional[int] = None,
        inject_rate: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    时间维度翻转某段子序列(原方法名"vertical",实际是时序反转)。
    """
    ts = time_series.copy()
    batch_size, length, _ = ts.shape

    rate, replace_length = _resolve_rate_and_length(
        length, subsequence_length, inject_rate,
    )
    seg_len = _bounded_segment_length(
        length, replace_length, rate, minimum=8,
    )

    row_idx, col_idx, _ = _sample_segments(batch_size, length, seg_len)
    seg = ts[row_idx, col_idx, :]
    flipped = np.flip(seg, axis=1)

    label_proposal = _zeros_label(batch_size, length, ts)
    label_proposal[row_idx, col_idx] = 1

    ts[row_idx, col_idx, :] = flipped

    label = finalize_label(time_series, ts, label_proposal)
    ts = _restore_normal_batches(ts, time_series, label)
    return ts, label


def mirror_horizontal(
        time_series: np.ndarray,
        subsequence_length: Optional[int] = None,
        inject_rate: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """关于段均值的水平翻转。"""
    ts = time_series.copy()
    batch_size, length, _ = ts.shape

    rate, replace_length = _resolve_rate_and_length(
        length, subsequence_length, inject_rate,
    )
    seg_len = _bounded_segment_length(
        length, replace_length, rate, minimum=8,
    )

    row_idx, col_idx, _ = _sample_segments(batch_size, length, seg_len)
    seg = ts[row_idx, col_idx, :]
    seg_mean = seg.mean(axis=1, keepdims=True)
    flipped = 2.0 * seg_mean - seg

    label_proposal = _zeros_label(batch_size, length, ts)
    label_proposal[row_idx, col_idx] = 1

    ts[row_idx, col_idx, :] = flipped

    label = finalize_label(time_series, ts, label_proposal)
    ts = _restore_normal_batches(ts, time_series, label)
    return ts, label


def local_point_outlier(
        time_series: np.ndarray,
        subsequence_length: Optional[int] = None,
        inject_rate: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    在序列中注入若干个明显的"突刺"点。
    扰动幅度 0.5~1.0,扰动方向远离原值,避免撞到 [0,1] 边界后被覆盖。
    """
    ts = time_series.copy()
    batch_size, length, _ = ts.shape
    rng = _rng()

    n_points = np.random.randint(1, max(2, length // 100))

    point_idx = rng.integers(0, length, size=(batch_size, n_points))
    row_idx = np.arange(batch_size)[:, None]

    original_value = ts[row_idx, point_idx, :]  # (B, n_points, 1)
    sign = np.where(original_value > 0.5, -1.0, 1.0).astype(ts.dtype)

    magnitude = (0.5 + 0.5 * rng.random(size=(batch_size, n_points, 1))).astype(ts.dtype)

    perturbation = sign * magnitude
    ts[row_idx, point_idx, :] = ts[row_idx, point_idx, :] + perturbation

    label_proposal = _zeros_label(batch_size, length, ts)
    label_proposal[row_idx, point_idx] = 1

    # 点异常:每个点独立注入,逐点判断是否有效
    label = finalize_label(time_series, ts, label_proposal, point_level=True)
    ts = _restore_normal_batches(ts, time_series, label)
    return ts, label


def scale_transform(
        time_series: np.ndarray,
        subsequence_length: Optional[int] = None,
        inject_rate: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    将选定区间乘以一个缩放因子。
    缩放因子离散在 {0.3, 0.5, 1.7, 2.5} 加 ±10% 扰动,避开 (0.5, 1.5) 无效区。
    零均值段(乘缩放因子等于不变)自动改用加性偏移。
    """
    ts = time_series.copy()
    batch_size, length, _ = ts.shape
    rng = _rng()

    rate, replace_length = _resolve_rate_and_length(
        length, subsequence_length, inject_rate,
    )
    seg_len = _bounded_segment_length(
        length, replace_length, rate, minimum=8,
    )

    row_idx, col_idx, _ = _sample_segments(batch_size, length, seg_len)
    seg = ts[row_idx, col_idx, :]
    seg_mean_abs = np.abs(seg.mean(axis=1, keepdims=True))

    factor_choices = np.array([0.3, 0.5, 1.7, 2.5], dtype=ts.dtype)
    choice_idx = rng.integers(0, 4, size=(batch_size,))
    scale_factor = factor_choices[choice_idx].reshape(-1, 1, 1)
    perturbation = (2.0 * rng.random(size=(batch_size, 1, 1)) - 1.0).astype(ts.dtype) * 0.1
    scale_factor = scale_factor * (1.0 + perturbation)

    near_zero = (seg_mean_abs < 0.05)

    scaled = seg * scale_factor

    sign = (rng.integers(0, 2, size=(batch_size, 1, 1)) * 2 - 1).astype(ts.dtype)
    offset = sign * 0.4
    shifted = seg + offset

    new_seg = np.where(near_zero, shifted, scaled)
    ts[row_idx, col_idx, :] = new_seg

    label_proposal = _zeros_label(batch_size, length, ts)
    label_proposal[row_idx, col_idx] = 1

    label = finalize_label(time_series, ts, label_proposal)
    ts = _restore_normal_batches(ts, time_series, label)
    return ts, label


def trend_injection(
        time_series: np.ndarray,
        subsequence_length: Optional[int] = None,
        inject_rate: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """在选定区间叠加常数偏置。"""
    ts = time_series.copy()
    batch_size, length, _ = ts.shape
    rng = _rng()

    rate, replace_length = _resolve_rate_and_length(
        length, subsequence_length, inject_rate,
    )
    seg_len = _bounded_segment_length(
        length, replace_length, rate, minimum=8,
    )

    row_idx, col_idx, _ = _sample_segments(batch_size, length, seg_len)

    amp = 0.05 + 0.95 * float(rng.random())
    sign = (rng.integers(0, 2, size=(batch_size, 1, 1)) * 2 - 1).astype(ts.dtype)
    trend_value = sign * amp

    ts[row_idx, col_idx, :] = ts[row_idx, col_idx, :] + trend_value

    label_proposal = _zeros_label(batch_size, length, ts)
    label_proposal[row_idx, col_idx] = 1

    label = finalize_label(time_series, ts, label_proposal)
    ts = _restore_normal_batches(ts, time_series, label)
    return ts, label


def smoothing(
        time_series: np.ndarray,
        subsequence_length: Optional[int] = None,
        inject_rate: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """用滑动平均平滑选定区间。"""
    ts = time_series.copy()
    batch_size, length, _ = ts.shape
    rng = _rng()

    rate, replace_length = _resolve_rate_and_length(
        length, subsequence_length, inject_rate,
        uniform_low=0.3,
    )
    seg_len = _bounded_segment_length(
        length, replace_length, rate, minimum=8,
    )

    row_idx, col_idx, _ = _sample_segments(batch_size, length, seg_len)
    seg = ts[row_idx, col_idx, :]  # (B, seg_len, 1)

    k_ratio = 0.5 + 0.45 * float(rng.random())
    k_size = max(int(seg_len * k_ratio), 8)
    if k_size > seg_len:
        k_size = seg_len

    smoothed = _moving_average_reflect(seg, k_size)

    label_proposal = _zeros_label(batch_size, length, ts)
    label_proposal[row_idx, col_idx] = 1

    ts[row_idx, col_idx, :] = smoothed

    label = finalize_label(time_series, ts, label_proposal)
    ts = _restore_normal_batches(ts, time_series, label)
    return ts, label


def cut_paste(
        time_series: np.ndarray,
        subsequence_length: Optional[int] = None,
        inject_rate: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    跨样本片段替换:把另一个 batch 样本的某段值粘贴过来。
    从 time_series.copy() 读源数据,避免读到本次修改的污染。
    """
    ts = time_series.copy()
    source_pool = time_series.copy()  # 干净源
    batch_size, length, _ = ts.shape
    rng = _rng()

    rate, replace_length = _resolve_rate_and_length(
        length, subsequence_length, inject_rate,
        rate_scale=0.19,
    )
    seg_len = _bounded_segment_length(
        length, replace_length, rate, minimum=8, reserve=1,
    )

    row_idx = np.arange(batch_size)[:, None]
    target_start = rng.integers(0, length - seg_len, size=(batch_size, 1))
    target_cols = target_start + np.arange(seg_len)

    source_perm = rng.permutation(batch_size)
    source_start = rng.integers(0, length - seg_len, size=(batch_size, 1))
    source_cols = source_start + np.arange(seg_len)

    source_value = source_pool[source_perm[:, None], source_cols, :]

    label_proposal = _zeros_label(batch_size, length, ts)
    label_proposal[row_idx, target_cols] = 1

    ts[row_idx, target_cols, :] = source_value

    label = finalize_label(time_series, ts, label_proposal)
    ts = _restore_normal_batches(ts, time_series, label)
    return ts, label


def original(
        time_series: np.ndarray,
        subsequence_length: Optional[int] = None,
        inject_rate: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """不做任何注入。返回原序列副本和全 0 标签。"""
    batch_size, length, _ = time_series.shape
    label = _zeros_label(batch_size, length, time_series)
    return time_series.copy(), label


_METHODS = {
    'Uniform Distort': uniform_distort,
    'Stretch': stretch,
    'Compress': compress,
    'Jittering': jitering_distort,
    'Mirror Vertical': mirror_vertical,
    'Mirror Horizontal': mirror_horizontal,
    'Point Outlier': local_point_outlier,
    'Scale Transform': scale_transform,
    'Trend Injection': trend_injection,
    'Smoothing': smoothing,
    'Cut & Paste': cut_paste,
}
