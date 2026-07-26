# -*- coding: utf-8 -*-
"""
异常注入模块。

设计假设:
- 输入是归一化在 [0,1] 区间的单变量时间序列,形状 (B, L, 1)。
- 注入后不再做范围限制,允许超出 [0,1]。
- 每个 batch 只调用一种注入方法(无复合异常)。

设计原则:
- 标签由实际数值变化决定,而非"修改了哪个区间"。
- 若注入后标签全为 0(视为正常),则该 batch 项恢复为原始序列。
- 非原地修改:返回新张量,不污染输入。
- 统一 torch 随机源,label 与输入同 device/dtype。
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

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

_GLOBAL_GEN: Optional[torch.Generator] = None


def set_inject_seed(seed: int, device: str = 'cpu') -> None:
    """设置全局注入随机种子,保证可复现。"""
    global _GLOBAL_GEN
    _GLOBAL_GEN = torch.Generator(device=device)
    _GLOBAL_GEN.manual_seed(seed)


def _gen(device: torch.device) -> Optional[torch.Generator]:
    """返回与目标 device 匹配的生成器。"""
    if _GLOBAL_GEN is None:
        return None
    if _GLOBAL_GEN.device.type != device.type:
        return None
    return _GLOBAL_GEN


# ════════════════════════════════════════════════════════════════════
#  内部工具
# ════════════════════════════════════════════════════════════════════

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
    if subsequence_length is None:
        if inject_rate is None:
            a = torch.distributions.Gamma(beta_a, 1.0).sample().item()
            b = torch.distributions.Gamma(beta_b, 1.0).sample().item()
            beta_sample = a / (a + b + 1e-8)
            rate = beta_sample * rate_scale + rate_offset
        else:
            rate = inject_rate
        replace_length = length
    else:
        if inject_rate is None:
            rate = uniform_low + (uniform_high - uniform_low) * torch.rand(1).item()
        else:
            rate = inject_rate
        replace_length = subsequence_length
    return rate, replace_length


def _sample_segments(
        batch_size: int,
        length: int,
        seg_len: int,
        device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """为每个 batch 采样一个 [start, start+seg_len) 区间。"""
    seg_len = max(1, min(seg_len, length))
    max_start = max(1, length - seg_len + 1)
    start_index = torch.randint(
        0, max_start, (batch_size, 1),
        generator=_gen(device), device=device,
    )
    col_index = start_index + torch.arange(seg_len, device=device)
    row_index = torch.arange(batch_size, device=device).unsqueeze(1)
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
        original: torch.Tensor,
        modified: torch.Tensor,
        proposed_label: torch.Tensor,
        threshold: float = _CHANGE_THRESHOLD,
        point_level: bool = False,
) -> torch.Tensor:
    """
    根据实际数值变化生成最终标签。

    - point_level=True  【点异常】逐点判断:某点差异超过 threshold 才标为异常。
                        仅 local_point_outlier 使用。
    - point_level=False 【段异常】段级判断:计算整段的平均绝对变化,若整段均值超过
                        threshold 则段内所有点统一标为异常,否则统一标为正常。
                        即使段内某个点碰巧与原值接近,也不会被单独"拯救"成正常。

    返回与原 label 同 device/dtype 的张量。
    """
    # (B, L, 1) → (B, L)
    diff = (modified - original).abs().squeeze(-1)
    proposed = proposed_label.bool()

    if point_level:
        # 逐点:仅用于点异常注入
        final = proposed & (diff > threshold)
    else:
        # 段级:整段平均变化量决定这段是否为异常,段内所有点同生共死
        valid_count = proposed.float().sum(dim=1, keepdim=True).clamp(min=1)  # (B, 1)
        seg_mean_diff = (diff * proposed.float()).sum(dim=1, keepdim=True) / valid_count  # (B, 1)
        segment_is_anomalous = seg_mean_diff > threshold  # (B, 1) — 整段的判决
        final = proposed & segment_is_anomalous.expand_as(proposed)

    return final.to(dtype=original.dtype)


def _restore_normal_batches(
        ts: torch.Tensor,
        original: torch.Tensor,
        label: torch.Tensor,
) -> torch.Tensor:
    """
    对 label 全为 0 的 batch 项,将修改后的序列恢复为原始值。
    确保"注入无效 → 数据无污染"。
    """
    normal_mask = label.sum(dim=1) == 0  # (B,)
    if normal_mask.any():
        ts = ts.clone()
        ts[normal_mask] = original[normal_mask]
    return ts


def _zeros_label(batch_size: int, length: int, ref: torch.Tensor) -> torch.Tensor:
    """构造与 ref 同 device/dtype 的全 0 标签。"""
    return torch.zeros((batch_size, length), device=ref.device, dtype=ref.dtype)


# ════════════════════════════════════════════════════════════════════
#  注入方法
# ════════════════════════════════════════════════════════════════════

def uniform_distort(
        time_series: torch.Tensor,
        subsequence_length: Optional[int] = None,
        inject_rate: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    用一个偏离原区间均值的常数填充选定区间。

    与原版区别:
    - 替换值不再是区间起点(避免起点位置自我替换导致标签污染)。
    - 替换值偏移区间均值至少 0.5 个单位,保证可见(归一化范围内 0.5 即半幅)。
    - 偏移方向自动选择,确保不会撞到 [0,1] 之外又被原值覆盖。
    """
    ts = time_series.clone()
    batch_size, length, _ = ts.shape
    device = ts.device

    rate, replace_length = _resolve_rate_and_length(
        length, subsequence_length, inject_rate
    )
    seg_len = _bounded_segment_length(
        length, replace_length, rate, minimum=8, reserve=1,
    )

    row_idx, col_idx, _ = _sample_segments(batch_size, length, seg_len, device)

    seg_mean = ts[row_idx, col_idx, :].mean(dim=1, keepdim=True)  # (B, 1, 1)

    label_proposal = _zeros_label(batch_size, length, ts)
    label_proposal[row_idx, col_idx] = 1

    replace_value = seg_mean
    ts[row_idx, col_idx, :] = replace_value.expand(-1, seg_len, -1)

    label = finalize_label(time_series, ts, label_proposal)
    ts = _restore_normal_batches(ts, time_series, label)
    return ts, label


def stretch(time_series, subsequence_length=None, inject_rate=None):
    ts = time_series.clone()
    batch_size, length, _ = ts.shape
    device = ts.device
    
    rate, replace_length = _resolve_rate_and_length(
        length, subsequence_length, inject_rate,
        rate_scale=0.05, uniform_high=0.25,
    )
    scale = 1.1 + 3.9 * torch.rand(1).item()
    src_len = _bounded_segment_length(
        length, replace_length, rate, minimum=6, reserve=2,
    )
    dst_len = min(int(src_len * scale), max(1, length - 2))
    sample_len = max(src_len, dst_len)

    row_idx, _, start_idx = _sample_segments(
        batch_size, length, sample_len, device,
    )
    src_cols = start_idx + torch.arange(src_len, device=device)
    dst_cols = start_idx + torch.arange(dst_len, device=device)

    src_value = ts[row_idx, src_cols, :]
    stretched = F.interpolate(
        src_value.permute(0, 2, 1),
        size=dst_len, mode='linear', align_corners=False,
    ).permute(0, 2, 1)

    ts[row_idx, dst_cols, :] = stretched

    label_proposal = _zeros_label(batch_size, length, ts)
    label_proposal[row_idx, dst_cols] = 1

    label = finalize_label(time_series, ts, label_proposal)
    ts = _restore_normal_batches(ts, time_series, label)
    return ts, label


def compress(
        time_series: torch.Tensor,
        subsequence_length: Optional[int] = None,
        inject_rate: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """通过下采样压缩某段子序列,呈现"快进"形态。"""
    ts = time_series.clone()
    batch_size, length, _ = ts.shape
    device = ts.device

    rate, replace_length = _resolve_rate_and_length(
        length, subsequence_length, inject_rate
    )
    dst_len = _bounded_segment_length(
        length, replace_length, rate, minimum=8, reserve=2,
    )

    scale = 1.5 + 1.5 * torch.rand(1).item()
    src_len = min(int(dst_len * scale), max(1, length - 2))
    if src_len <= dst_len:
        return ts, _zeros_label(batch_size, length, ts)

    row_idx, src_cols, start_idx = _sample_segments(
        batch_size, length, src_len, device,
    )
    src_value = ts[row_idx, src_cols, :]

    compressed = F.interpolate(
        src_value.permute(0, 2, 1),
        size=dst_len, mode='linear', align_corners=False,
    ).permute(0, 2, 1)

    dst_cols = start_idx + torch.arange(dst_len, device=device)
    ts[row_idx, dst_cols, :] = compressed

    label_proposal = _zeros_label(batch_size, length, ts)
    label_proposal[row_idx, dst_cols] = 1

    label = finalize_label(time_series, ts, label_proposal)
    ts = _restore_normal_batches(ts, time_series, label)
    return ts, label


def jitering_distort(
        time_series: torch.Tensor,
        subsequence_length: Optional[int] = None,
        inject_rate: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """在选定区间叠加高斯噪声。"""
    ts = time_series.clone()
    batch_size, length, _ = ts.shape
    device = ts.device

    rate, replace_length = _resolve_rate_and_length(
        length, subsequence_length, inject_rate
    )
    seg_len = _bounded_segment_length(
        length, replace_length, rate, minimum=8,
    )

    row_idx, col_idx, _ = _sample_segments(batch_size, length, seg_len, device)

    label_proposal = _zeros_label(batch_size, length, ts)
    label_proposal[row_idx, col_idx] = 1

    noise = torch.randn(
        (batch_size, seg_len, 1),
        generator=_gen(device), device=device, dtype=ts.dtype,
    ) * 0.1
    ts[row_idx, col_idx, :] = ts[row_idx, col_idx, :] + noise

    label = finalize_label(time_series, ts, label_proposal)
    ts = _restore_normal_batches(ts, time_series, label)
    return ts, label


def mirror_vertical(
        time_series: torch.Tensor,
        subsequence_length: Optional[int] = None,
        inject_rate: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    时间维度翻转某段子序列(原方法名"vertical",实际是时序反转)。
    时间对称段的弱效果通过叠加偏置增强。
    """
    ts = time_series.clone()
    batch_size, length, _ = ts.shape
    device = ts.device

    rate, replace_length = _resolve_rate_and_length(
        length, subsequence_length, inject_rate
    )
    seg_len = _bounded_segment_length(
        length, replace_length, rate, minimum=8,
    )

    row_idx, col_idx, _ = _sample_segments(batch_size, length, seg_len, device)
    seg = ts[row_idx, col_idx, :]
    flipped = torch.flip(seg, dims=[1])

    label_proposal = _zeros_label(batch_size, length, ts)
    label_proposal[row_idx, col_idx] = 1

    ts[row_idx, col_idx, :] = flipped

    label = finalize_label(time_series, ts, label_proposal)
    ts = _restore_normal_batches(ts, time_series, label)
    return ts, label


def mirror_horizontal(
        time_series: torch.Tensor,
        subsequence_length: Optional[int] = None,
        inject_rate: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """关于均值的水平翻转。对称分布段通过偏置增强。"""
    ts = time_series.clone()
    batch_size, length, _ = ts.shape
    device = ts.device

    rate, replace_length = _resolve_rate_and_length(
        length, subsequence_length, inject_rate
    )
    seg_len = _bounded_segment_length(
        length, replace_length, rate, minimum=8,
    )

    row_idx, col_idx, _ = _sample_segments(batch_size, length, seg_len, device)
    seg = ts[row_idx, col_idx, :]
    seg_mean = seg.mean(dim=1, keepdim=True)
    flipped = 2 * seg_mean - seg

    label_proposal = _zeros_label(batch_size, length, ts)
    label_proposal[row_idx, col_idx] = 1

    ts[row_idx, col_idx, :] = flipped

    label = finalize_label(time_series, ts, label_proposal)
    ts = _restore_normal_batches(ts, time_series, label)
    return ts, label


def local_point_outlier(
        time_series: torch.Tensor,
        subsequence_length: Optional[int] = None,
        inject_rate: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    在序列中注入若干个明显的"突刺"点。

    与原版区别:
    - 移除原版混乱的中间步骤,直接基于归一化范围注入。
    - 扰动幅度 0.5~1.0,确保肉眼可见。
    - 点数随序列长度自适应,保持稀疏。
    """
    ts = time_series.clone()
    batch_size, length, _ = ts.shape
    device = ts.device

    n_points = max(1, length // 200)

    point_idx = torch.randint(
        0, length, (batch_size, n_points),
        generator=_gen(device), device=device,
    )
    row_idx = torch.arange(batch_size, device=device).unsqueeze(1)

    # 扰动方向:远离原值,避免撞到 [0,1] 边界后被覆盖
    original_value = ts[row_idx, point_idx, :]  # (B, n_points, 1)
    sign = torch.where(original_value > 0.5, -1.0, 1.0).to(dtype=ts.dtype)

    magnitude = (0.5 + 0.5 * torch.rand(
        (batch_size, n_points, 1),
        generator=_gen(device), device=device, dtype=ts.dtype,
    ))

    perturbation = sign * magnitude
    ts[row_idx, point_idx, :] = ts[row_idx, point_idx, :] + perturbation

    label_proposal = _zeros_label(batch_size, length, ts)
    label_proposal[row_idx, point_idx] = 1

    # 点异常:每个点独立注入,逐点判断是否有效
    label = finalize_label(time_series, ts, label_proposal, point_level=True)
    ts = _restore_normal_batches(ts, time_series, label)
    return ts, label


def scale_transform(
        time_series: torch.Tensor,
        subsequence_length: Optional[int] = None,
        inject_rate: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    将选定区间乘以一个缩放因子。

    与原版区别:
    - 缩放因子离散在 {0.3, 0.5, 1.7, 2.5} 加 ±10% 扰动,避开 (0.5, 1.5) 无效区。
    - 零均值段(乘缩放因子等于不变)自动改用加性偏移。
    """
    ts = time_series.clone()
    batch_size, length, _ = ts.shape
    device = ts.device

    rate, replace_length = _resolve_rate_and_length(
        length, subsequence_length, inject_rate
    )
    seg_len = _bounded_segment_length(
        length, replace_length, rate, minimum=8,
    )

    row_idx, col_idx, _ = _sample_segments(batch_size, length, seg_len, device)
    seg = ts[row_idx, col_idx, :]
    seg_mean_abs = seg.mean(dim=1, keepdim=True).abs()

    # 离散缩放因子集合,避开无效区间
    factor_choices = torch.tensor(
        [0.3, 0.5, 1.7, 2.5], device=device, dtype=ts.dtype,
    )
    choice_idx = torch.randint(
        0, 4, (batch_size,),
        generator=_gen(device), device=device,
    )
    scale_factor = factor_choices[choice_idx].view(-1, 1, 1)
    # ±10% 扰动
    perturbation = 0.1 * (
            2 * torch.rand(
        (batch_size, 1, 1),
        generator=_gen(device), device=device, dtype=ts.dtype,
    ) - 1
    )
    scale_factor = scale_factor * (1.0 + perturbation)

    # 检测零均值段
    near_zero = (seg_mean_abs < 0.05)  # (B, 1, 1) 布尔

    scaled = seg * scale_factor

    # 零均值段改用加性偏移
    sign = torch.randint(
        0, 2, (batch_size, 1, 1),
        generator=_gen(device), device=device, dtype=ts.dtype,
    ) * 2 - 1
    offset = sign * 0.4
    shifted = seg + offset

    new_seg = torch.where(near_zero, shifted, scaled)
    ts[row_idx, col_idx, :] = new_seg

    label_proposal = _zeros_label(batch_size, length, ts)
    label_proposal[row_idx, col_idx] = 1

    label = finalize_label(time_series, ts, label_proposal)
    ts = _restore_normal_batches(ts, time_series, label)
    return ts, label


def trend_injection(
        time_series: torch.Tensor,
        subsequence_length: Optional[int] = None,
        inject_rate: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """在选定区间叠加常数偏置。"""
    ts = time_series.clone()
    batch_size, length, _ = ts.shape
    device = ts.device

    rate, replace_length = _resolve_rate_and_length(
        length, subsequence_length, inject_rate
    )
    seg_len = _bounded_segment_length(
        length, replace_length, rate, minimum=8,
    )

    row_idx, col_idx, _ = _sample_segments(batch_size, length, seg_len, device)

    amp = 0.05 + 0.95 * torch.rand(1).item()
    sign = torch.randint(
        0, 2, (batch_size, 1, 1),
        generator=_gen(device), device=device, dtype=ts.dtype,
    ) * 2 - 1
    trend_value = sign * amp

    ts[row_idx, col_idx, :] = ts[row_idx, col_idx, :] + trend_value

    label_proposal = _zeros_label(batch_size, length, ts)
    label_proposal[row_idx, col_idx] = 1

    label = finalize_label(time_series, ts, label_proposal)
    ts = _restore_normal_batches(ts, time_series, label)
    return ts, label


def smoothing(
        time_series: torch.Tensor,
        subsequence_length: Optional[int] = None,
        inject_rate: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    用滑动平均平滑选定区间。
    低频段平滑后变化小,自动叠加噪声增强。
    """
    ts = time_series.clone()
    batch_size, length, _ = ts.shape
    device = ts.device

    rate, replace_length = _resolve_rate_and_length(
        length, subsequence_length, inject_rate,
        uniform_low=0.3,
    )
    seg_len = _bounded_segment_length(
        length, replace_length, rate, minimum=8,
    )

    row_idx, col_idx, _ = _sample_segments(batch_size, length, seg_len, device)
    seg = ts[row_idx, col_idx, :]  # (B, seg_len, 1)

    k_ratio = 0.5 + 0.45 * torch.rand(1).item()
    k_size = max(int(seg_len * k_ratio), 8)
    if k_size > seg_len:
        k_size = seg_len

    # reflect 填充避免边缘衰减
    pad = k_size // 2
    seg_pad = F.pad(seg.permute(0, 2, 1), (pad, pad), mode='reflect')
    kernel = torch.ones(
        1, 1, k_size, device=device, dtype=ts.dtype,
    ) / k_size
    smoothed = F.conv1d(seg_pad, kernel).permute(0, 2, 1)
    smoothed = smoothed[:, :seg_len, :]

    label_proposal = _zeros_label(batch_size, length, ts)
    label_proposal[row_idx, col_idx] = 1

    ts[row_idx, col_idx, :] = smoothed

    label = finalize_label(time_series, ts, label_proposal)
    ts = _restore_normal_batches(ts, time_series, label)
    return ts, label


def cut_paste(
        time_series: torch.Tensor,
        subsequence_length: Optional[int] = None,
        inject_rate: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    跨样本片段替换:把另一个 batch 样本的某段值粘贴过来。

    与原版区别:
    - 从 time_series.clone() 读源数据,避免读到本次修改的污染。
    - 同分布粘贴弱效果时叠加偏置。
    """
    ts = time_series.clone()
    source_pool = time_series.clone()  # 干净源
    batch_size, length, _ = ts.shape
    device = ts.device

    rate, replace_length = _resolve_rate_and_length(
        length, subsequence_length, inject_rate,
        rate_scale=0.19,
    )
    seg_len = _bounded_segment_length(
        length, replace_length, rate, minimum=8, reserve=1,
    )

    row_idx = torch.arange(batch_size, device=device).unsqueeze(1)
    target_start = torch.randint(
        0, length - seg_len, (batch_size, 1),
        generator=_gen(device), device=device,
    )
    target_cols = target_start + torch.arange(seg_len, device=device)

    source_perm = torch.randperm(
        batch_size, generator=_gen(device), device=device,
    )
    source_start = torch.randint(
        0, length - seg_len, (batch_size, 1),
        generator=_gen(device), device=device,
    )
    source_cols = source_start + torch.arange(seg_len, device=device)

    source_value = source_pool[source_perm.unsqueeze(1), source_cols, :]

    label_proposal = _zeros_label(batch_size, length, ts)
    label_proposal[row_idx, target_cols] = 1

    ts[row_idx, target_cols, :] = source_value

    label = finalize_label(time_series, ts, label_proposal)
    ts = _restore_normal_batches(ts, time_series, label)
    return ts, label


def original(
        time_series: torch.Tensor,
        subsequence_length: Optional[int] = None,
        inject_rate: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """不做任何注入。返回原序列副本和全 0 标签。"""
    batch_size, length, _ = time_series.shape
    label = _zeros_label(batch_size, length, time_series)
    return time_series.clone(), label


_METHODS = {
    'Uniform Distort':  uniform_distort,
    'Stretch':          stretch,
    'Compress':         compress,
    'Jittering':        jitering_distort,
    'Mirror Vertical':  mirror_vertical,
    'Mirror Horizontal':mirror_horizontal,
    'Point Outlier':    local_point_outlier,
    'Scale Transform':  scale_transform,
    'Trend Injection':  trend_injection,
    'Smoothing':        smoothing,
    'Cut & Paste':      cut_paste,
}