# -*-coding:utf-8-*-
# compare_interp_plot.py
import numpy as np
import matplotlib.pyplot as plt
from typing import List
from numba import njit, prange

# plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


@njit(fastmath=True, cache=True)
def _extract_fft_features_core_inplace(p, out_slice):
    """
    无内存分配的纯计算核心（In-place 模式）。
    直接将计算结果写入 out_slice。
    """
    L = len(p)
    target_len = len(out_slice)

    # 1. 计算均值
    mean_val = 0.0
    for n in range(L):
        mean_val += p[n]
    mean_val /= L

    # 2. 计算标准差 (修复 Epsilon 陷阱)
    var_val = 0.0
    for n in range(L):
        var_val += (p[n] - mean_val) ** 2
    std_val = (var_val / L) ** 0.5 + 1e-8

    # 提前计算标准差的倒数，将内层循环的除法转换为乘法
    inv_std = 1.0 / std_val

    # 3. 计算目标频点的 DFT
    for k in range(target_len):
        if k < (L // 2 + 1):
            real_part = 0.0
            imag_part = 0.0

            for n in range(L):
                angle = -2.0 * np.pi * k * n / L
                norm_val = (p[n] - mean_val) * inv_std  # 使用乘法加速
                real_part += norm_val * np.cos(angle)
                imag_part += norm_val * np.sin(angle)

            # 计算幅值
            mag = (real_part ** 2 + imag_part ** 2) ** 0.5

            # 能量补偿：强制将短信号能量映射到长度为 8 时的尺度
            mag *= (8.0 / L)

            # 补偿偶数长度信号原始 Nyquist 频率的共轭能量
            if L % 2 == 0 and k == (L // 2):
                mag *= 0.5

            # 直接写入外层传入的内存地址，无返回，无 allocation
            out_slice[k] = np.log1p(mag)
        else:
            # 超过原始 Nyquist 频率的部分补零
            out_slice[k] = 0.0


@njit(fastmath=True, parallel=True, cache=True)
def batch_extract_freq_features(all_patches_data, all_patches_starts, all_patches_lengths,
                                target_len, x_new):
    """
    基于频域对齐的批量特征提取函数（Numba JIT 极速版）。

    参数与 Catmull 插值接口完全保持一致。
    """
    n_patches = len(all_patches_starts)
    # 在循环外部一次性分配好所有的内存
    result = np.empty((n_patches, target_len), dtype=np.float64)

    for i in prange(n_patches):
        start = all_patches_starts[i]
        length = all_patches_lengths[i]
        p = all_patches_data[start:start + length]

        # 将 result[i] 的内存视图传入，直接修改内存，实现真正的零拷贝提速
        _extract_fft_features_core_inplace(p, result[i])

    return result

@njit(fastmath=True)
def _catmull_rom_1d(p, x_new):
    """
    Catmull-Rom 三次样条插值（均匀节点，C1 连续）
    p     : 原始序列（长度 n >= 2）
    x_new : 归一化查询点 [0, 1]
    """
    n = len(p)
    m = len(x_new)
    result = np.empty(m, dtype=np.float64)
    h = 1.0 / (n - 1)          # 原始均匀节点间距

    for j in range(m):
        x = x_new[j]

        # 定位区间，夹紧到 [0, n-2]
        k = int(x / h)
        if k >= n - 1:
            k = n - 2
        t = (x - k * h) / h    # 局部参数 ∈ [0, 1]

        y0 = p[k]
        y1 = p[k + 1]
        # 边界外用"镜像"虚拟点，保证端点斜率自然
        ym1 = p[k - 1]     if k > 0     else 2.0 * p[0]     - p[1]
        y2  = p[k + 2]     if k + 2 < n else 2.0 * p[n - 1] - p[n - 2]

        # Catmull-Rom 切线（均匀节点 h 约掉）
        m0 = (y1 - ym1) * 0.5
        m1 = (y2 - y0)  * 0.5

        # Hermite 基函数
        t2 = t * t
        t3 = t2 * t
        h00 =  2*t3 - 3*t2 + 1
        h10 =    t3 - 2*t2 + t
        h01 = -2*t3 + 3*t2
        h11 =    t3 -   t2

        result[j] = h00*y0 + h10*m0 + h01*y1 + h11*m1

    return result

@njit(fastmath=True, parallel=True, cache=True)
def batch_interp_1d_catmull(all_patches_data, all_patches_starts, all_patches_lengths,
                     target_len, x_new):
    """
    基于 Catmull-Rom 三次样条的批量一维插值函数（Numba JIT 并行加速）。

    将多个长度不一的 patch 统一重采样到 target_len 个点，所有 patch 数据
    以扁平化连续数组的形式传入，通过起始索引和长度数组定位每条 patch。

    Parameters
    ----------
    all_patches_data : np.ndarray, shape (total_samples,), dtype float64
        所有 patch 拼接而成的一维连续数组。
    all_patches_starts : np.ndarray, shape (n_patches,), dtype int64
        每个 patch 在 all_patches_data 中的起始下标。
    all_patches_lengths : np.ndarray, shape (n_patches,), dtype int64
        每个 patch 的原始长度。
    target_len : int
        插值目标长度，即输出每条 patch 的点数。
    x_new : np.ndarray, shape (target_len,), dtype float64
        归一化查询坐标，取值范围 [0, 1]，通常由
        ``np.linspace(0.0, 1.0, target_len)`` 生成。

    Returns
    -------
    result : np.ndarray, shape (n_patches, target_len), dtype float64
        重采样后的 patch 矩阵，每行对应一个 patch 插值到 target_len 的结果。

    Notes
    -----
    - 若某条 patch 的原始长度恰好等于 target_len，则直接复制，不做插值。
    - 若某条 patch 长度为 1，则输出全为该单一值的常数序列。
    - 其余情况调用 ``_catmull_rom_1d`` 进行 Catmull-Rom 三次样条插值，
      端点处采用镜像虚拟点保证自然边界斜率（C1 连续）。
    - 使用 ``prange`` 实现跨 patch 的 Numba 并行加速，适合大批量场景。
    """
    n_patches = len(all_patches_starts)
    result = np.empty((n_patches, target_len), dtype=np.float64)

    for i in prange(n_patches):
        start  = all_patches_starts[i]
        length = all_patches_lengths[i]
        p = all_patches_data[start:start + length]

        if length == target_len:
            result[i] = p
        elif length == 1:
            for j in range(target_len):
                result[i, j] = p[0]
        else:
            result[i] = _catmull_rom_1d(p, x_new)   # 替换 np.interp

    return result

def batch_interp_1d_fourier(all_patches_data, all_patches_starts, all_patches_lengths,
                            target_len):
    """
    基于傅里叶变换（sinc 插值）的批量一维重采样函数。

    在频域对每条 patch 进行截断（下采样）或补零（上采样），再经 IFFT 得到
    目标长度序列，等价于理想带限 sinc 插值。

    原理
    ----
    对长度为 n 的序列 p 做实值 FFT（rfft），得到频谱 P（长度 n//2+1）：

    - **上采样**（target_len > n）：在频谱末端补零至 target_len//2+1，
      再做 irfft。若原始长度为偶数，需将 Nyquist 分量减半以避免能量
      重复（与 scipy.signal.resample 行为一致）。
    - **下采样**（target_len < n）：截取低频部分（target_len//2+1 个分量），
      若 target_len 为偶数，将新 Nyquist 分量加倍以补偿截断损失的共轭
      对称能量。

    最终乘以缩放因子 ``target_len / n`` 保持幅值一致。

    Parameters
    ----------
    all_patches_data : np.ndarray, shape (total_samples,), dtype float64
        所有 patch 拼接而成的一维连续数组。
    all_patches_starts : np.ndarray, shape (n_patches,), dtype int64
        每个 patch 在 all_patches_data 中的起始下标。
    all_patches_lengths : np.ndarray, shape (n_patches,), dtype int64
        每个 patch 的原始长度。
    target_len : int
        重采样目标长度。

    Returns
    -------
    result : np.ndarray, shape (n_patches, target_len), dtype float64
        重采样后的 patch 矩阵。

    Notes
    -----
    - 该函数为纯 NumPy 实现，不依赖 Numba；大批量场景下速度略低于 Numba
      并行版本，但对平稳/近似周期信号精度更高（理论最优带限插值）。
    - 对含突变、阶跃或非周期性边界的信号可能出现 **Gibbs 振铃**，此时
      建议改用 Catmull-Rom 或线性插值。
    - 等效于 ``scipy.signal.resample(p, target_len)``，但此处手动实现
      以避免额外依赖并便于集成。
    """
    n_patches = len(all_patches_starts)
    result = np.empty((n_patches, target_len), dtype=np.float64)

    for i in range(n_patches):
        start  = all_patches_starts[i]
        length = int(all_patches_lengths[i])
        p = all_patches_data[start:start + length]

        if length == target_len:
            result[i] = p
        elif length == 1:
            result[i] = p[0]
        else:
            P = np.fft.rfft(p)                          # 实值 FFT，长度 length//2+1

            n_out_freq = target_len // 2 + 1
            P_new = np.zeros(n_out_freq, dtype=np.complex128)

            if target_len > length:
                # ── 上采样：频谱末端补零 ──────────────────────────
                n_in_freq = length // 2 + 1
                P_new[:n_in_freq] = P
                # 若原始长度为偶数，Nyquist 分量需减半（共轭对称补偿）
                if length % 2 == 0:
                    P_new[n_in_freq - 1] *= 0.5
            else:
                # ── 下采样：截取低频部分 ──────────────────────────
                P_new[:] = P[:n_out_freq]
                # 若目标长度为偶数，将新 Nyquist 加倍
                if target_len % 2 == 0:
                    P_new[-1] *= 2.0

            resampled = np.fft.irfft(P_new, n=target_len)
            result[i] = resampled * (target_len / length)   # 幅值归一化

    return result


@njit(fastmath=True, parallel=True, cache=True)
def batch_interp_1d_linear(all_patches_data, all_patches_starts, all_patches_lengths,
                     target_len, x_new):
    """Numba 加速的批量插值函数 —— 直接写入 pre-allocated result buffer"""
    n_patches = len(all_patches_starts)
    result = np.empty((n_patches, target_len), dtype=np.float64)

    for i in prange(n_patches):
        start = all_patches_starts[i]
        length = all_patches_lengths[i]
        p = all_patches_data[start:start + length]

        if length == target_len:
            result[i] = p
        elif length == 1:
            for j in range(target_len):
                result[i, j] = p[0]
        else:
            x_old = np.linspace(0.0, 1.0, length)
            result[i] = np.interp(x_new, x_old, p)

    return result


def resample(patch_list: List[List[np.ndarray]], target_len: int,
             method: str = "catmull") -> List[List[np.ndarray]]:
    """
    高性能版本：使用 Numba JIT 编译加速插值过程

    Args:
        patch_list: 双层列表 [n_windows, [n_patches_per_window, patch_len]]
        target_len: 目标插值长度
        method: 插值方法，可选 "catmull"（默认）、"linear"、"fourier"

    Returns:
        resampled_list: 结构相同的双层列表，每个 patch 长度为 target_len
    """
    # Step 1: 记录窗口结构信息
    window_patch_counts = [len(window_patches) for window_patches in patch_list]

    # Step 2: 展平所有 patches 为连续数组
    all_patches_data = np.concatenate([
        np.asarray(patch, dtype=np.float64)
        for window_patches in patch_list
        for patch in window_patches
    ])

    # Step 3: 记录每个 patch 的起始位置和长度
    all_patches_starts = []
    all_patches_lengths = []
    current_start = 0

    for window_patches in patch_list:
        for patch in window_patches:
            patch_len = len(patch)
            all_patches_starts.append(current_start)
            all_patches_lengths.append(patch_len)
            current_start += patch_len

    all_patches_starts = np.array(all_patches_starts, dtype=np.int64)
    all_patches_lengths = np.array(all_patches_lengths, dtype=np.int64)

    # Step 4: 预计算插值坐标
    x_new = np.linspace(0.0, 1.0, target_len, dtype=np.float64)

    # Step 5: 批量插值（Numba 并行加速）
    if method == "catmull":
        result = batch_interp_1d_catmull(
            all_patches_data, all_patches_starts, all_patches_lengths,
            target_len, x_new
        )
    elif method == "linear":
        result = batch_interp_1d_linear(
            all_patches_data, all_patches_starts, all_patches_lengths,
            target_len, x_new
        )
    elif method == "fourier":
        result = batch_extract_freq_features(
            all_patches_data, all_patches_starts, all_patches_lengths,
            target_len, x_new
        )
    else:
        raise ValueError(f"未知插值方法: {method!r}，可选 'catmull' / 'linear' / 'fourier'")

    # Step 6: 重组为原始窗口结构
    resampled_list = []
    start_idx = 0
    for count in window_patch_counts:
        end_idx = start_idx + count
        window_result = [result[i].copy() for i in range(start_idx, end_idx)]
        resampled_list.append(window_result)
        start_idx = end_idx

    return resampled_list

def make_signal(length: int) -> np.ndarray:
    t = np.linspace(0, 1, length)
    freq = np.random.uniform(1, 5)          # 1~5 个完整周期
    amplitude = np.random.uniform(0.5, 2.0)
    phase = np.random.uniform(0, 2 * np.pi)
    periodic = amplitude * np.sin(2 * np.pi * freq * t + phase)

    slope = np.random.uniform(-2, 2)
    trend = slope * t

    noise = np.random.randn(length) * 0.1

    return periodic + trend + noise


if __name__ == "__main__":
    import time

    configs = [
        {"name": "小规模", "n_windows": 1024,   "n_patches": 64, "base_len": 32},
        {"name": "中规模", "n_windows": 2048,  "n_patches": 64, "base_len": 32},
        {"name": "大规模", "n_windows": 4096, "n_patches": 64, "base_len": 32},
    ]

    target_len = 16
    times = []

    # Bug Fix 1: 用独立变量保存第一次的 input/output，确保绘图时二者对应同一份数据
    plot_input = None
    plot_result = None

    print("开始性能测试...")
    for cfg in configs:
        sample_input = [
            [make_signal(np.random.randint(4, 64))
             for _ in range(cfg["n_patches"])]
            for _ in range(cfg["n_windows"])
        ]

        start_time = time.time()
        resampled = resample(patch_list=sample_input, target_len=target_len, method="fourier")
        end_time = time.time()

        elapsed = end_time - start_time
        times.append(elapsed)
        print(f"{cfg['name']} (窗口:{cfg['n_windows']}, "
              f"Patches:{cfg['n_windows'] * cfg['n_patches']}): {elapsed:.4f} 秒")

        # Bug Fix 1: 同步保存同一配置的 input 和 output
        if plot_input is None:
            plot_input = sample_input
            plot_result = resampled

    # 绘图
    # 绘图
    fig = plt.gcf()
    fig.set_size_inches(14, 12)          # 高度加大以容纳三行
    plt.clf()

    from matplotlib.gridspec import GridSpec
    import random
    random.seed(0)

    gs = GridSpec(4, 3, height_ratios=[0.8, 1.4, 1.4, 1.4], hspace=0.55, wspace=0.28)

    # ── 顶部：性能柱状图（不变）──────────────────────────────────────────
    ax_perf = fig.add_subplot(gs[0, :])
    labels = [f"{c['name']}\n({c['n_windows']}窗)" for c in configs]
    ax_perf.bar(labels, times, color=['skyblue', 'lightgreen', 'salmon'])
    ax_perf.set_ylabel('耗时 (秒)')
    ax_perf.set_title('不同规模数据集插值耗时对比')
    for i, v in enumerate(times):
        ax_perf.text(i, v + max(times) * 0.02, f'{v:.4f}s', ha='center')

    # ── 展平并分类 patch 对 ───────────────────────────────────────────────
    all_pairs = [
        (np.asarray(raw_p, dtype=np.float64),
         np.asarray(interp_p, dtype=np.float64))
        for w_in, w_out in zip(plot_input, plot_result)
        for raw_p, interp_p in zip(w_in, w_out)
    ]

    lo, hi = target_len * 0.75, target_len * 1.25
    categories = [
        (f"上采样  (raw_len < {target_len})",
         [(r, p) for r, p in all_pairs if len(r) < lo]),
        (f"近似等长 (raw_len ≈ {target_len})",
         [(r, p) for r, p in all_pairs if lo <= len(r) <= hi]),
        (f"下采样  (raw_len > {target_len})",
         [(r, p) for r, p in all_pairs if len(r) > hi]),
    ]

    # ── 三行各展示 3 个样本 ───────────────────────────────────────────────
    N_COL = 3
    for row_idx, (cat_name, pairs) in enumerate(categories):
        samples = random.sample(pairs, min(N_COL, len(pairs)))

        for col_idx in range(N_COL):
            ax = fig.add_subplot(gs[row_idx + 1, col_idx])

            if col_idx >= len(samples):
                ax.set_visible(False)
                continue

            raw, interp = samples[col_idx]
            x_raw    = np.linspace(0, 1, len(raw))
            x_interp = np.linspace(0, 1, len(interp))

            ax.plot(x_raw, raw,
                    color='tab:orange', linestyle='-', linewidth=1.8, alpha=0.9,
                    label=f'原始 (len={len(raw)})')
            ax.plot(x_interp, interp,
                    color='tab:blue', linestyle='--', linewidth=2.0, alpha=0.95,
                    marker='o', markersize=5, markerfacecolor='white', markeredgewidth=1.5,
                    label=f'插值 (len={len(interp)})')

            interp_on_raw = _catmull_rom_1d(interp, x_raw)
            mae = np.mean(np.abs(interp_on_raw - raw))

            ax.set_title(f'{cat_name}\nMAE={mae:.4f}', fontsize=8)
            ax.set_xlabel('归一化时间', fontsize=7)
            if col_idx == 0:
                ax.set_ylabel('数值', fontsize=7)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)

    plt.tight_layout()
    plt.show()