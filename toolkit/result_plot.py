# -*- coding: utf-8 -*-
"""
toolkit/visualizer.py（修复版）
--------------------------------
对原版的全面梳理：
  1) 统一坐标轴配置：所有子图用 MaxNLocator(nbins<=20)，彻底消除 MAXTICKS 警告
  2) 统一 legend 策略：每个子图的 legend 只在「需要的位置」调用一次，
     不再出现 _configure_axis 自动 legend(upper right) 覆盖外层 legend(upper left) 的问题
  3) 修复 tsne_plot 中 `ax_` 残留语法（原文件第 ~430 行）
  4) 防御性处理：legend 仅在存在 labeled artist 时才调用，避免 matplotlib 警告
  5) gap 自适应：当 gap 太小导致刻度爆炸时自动放大
"""

from typing import List, Dict, Optional, Tuple
import os
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import tqdm
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy import stats
from scipy.spatial import cKDTree
from scipy.special import digamma, gamma
from sklearn.manifold import TSNE
from scipy.signal import find_peaks

warnings.filterwarnings("ignore")

matplotlib.use("agg")

__all__ = [
    "recon_plot",
    "tsne_plot",
    "get_segments",
    "estimate_entropy_knn",
    "score_plot",
]


# =========================================================================
# 通用工具
# =========================================================================

def get_segments(label_data: np.ndarray) -> list:
    """从二值标签数组中提取异常片段的起止索引。"""
    segments = []
    in_segment = False
    start = 0

    for i, label in enumerate(label_data):
        if label and not in_segment:
            start = i
            in_segment = True
        elif not label and in_segment:
            segments.append((start, i - 1))
            in_segment = False

    if in_segment:
        segments.append((start, len(label_data) - 1))

    return segments


def estimate_entropy_knn(X, k: int = 10) -> float:
    """使用 k-NN 估算微分熵 (Kozachenko-Leonenko 估计)。"""
    n, d = X.shape
    tree = cKDTree(X)
    dists, _ = tree.query(X, k=k + 1, p=2)
    r_k = np.maximum(dists[:, -1], 1e-10)

    const = digamma(n) - digamma(k) + d * np.log(np.pi) - np.log(gamma(d / 2 + 1))
    entropy = const + (d / n) * np.sum(np.log(r_k))
    return entropy


def _ensure_2d(data: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """确保数据为 2D 数组。"""
    if data is None:
        return None
    return data[:, np.newaxis] if data.ndim == 1 else data


def _auto_figure_size(total_len: int, n_channels: int) -> Tuple[int, int]:
    """自动计算合适的图表尺寸。"""
    if total_len >= 2000 and n_channels >= 8:
        return total_len // 100, n_channels * 5
    return 20, 15


# =========================================================================
# 统一的 axis / legend 工具（核心修复点）
# =========================================================================

# 全局：单个子图最多 nbins，避免 MAXTICKS 警告
_MAX_NBINS = 20


def _setup_axis(
    ax,
    data_len: int,
    gap: Optional[float] = None,
    grid: bool = True,
):
    """
    统一的轴配置：
      - x 范围 = [0, data_len]
      - 刻度由 MaxNLocator 控制，最多 _MAX_NBINS 个，永远不会触发 MAXTICKS
      - 不调用 legend，由调用方自行决定
    """
    ax.set_xlim(0, max(data_len, 1))
    if grid:
        ax.grid(True, alpha=0.3, linestyle="--")

    # 根据 gap 估算合理 nbins（仅作下限参考），上限固定 _MAX_NBINS
    if gap is not None and gap > 0:
        suggested = max(5, int(data_len // max(int(gap), 1)))
        nbins = min(_MAX_NBINS, suggested)
    else:
        nbins = _MAX_NBINS

    ax.xaxis.set_major_locator(
        MaxNLocator(nbins=nbins, prune="both", integer=True)
    )


def _safe_legend(ax, fontsize: int = 10, loc: str = "upper right",
                 bbox_to_anchor: Optional[Tuple[float, float]] = None,
                 framealpha: float = 0.85):
    """
    仅当 axes 上存在 labeled artist 时才调用 legend，避免 matplotlib 空 legend 警告。
    支持 bbox_to_anchor 用于强制锚定位置。
    """
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return None

    kwargs = dict(fontsize=fontsize, loc=loc, framealpha=framealpha)
    if bbox_to_anchor is not None:
        kwargs["bbox_to_anchor"] = bbox_to_anchor

    return ax.legend(**kwargs)


def _add_anomaly_highlights(ax, segments):
    """在图表上添加异常区域高亮。"""
    if segments is None:
        return

    for start, end in segments:
        if start == end or end - start <= 1:
            ax.axvline(x=start, color="red", alpha=0.5, linewidth=2)
        else:
            ax.axvspan(start, end, facecolor="red", alpha=0.3)


# =========================================================================
# recon_plot 主函数
# =========================================================================

def recon_plot(
    save_path: str,
    gap: float,
    test_data: np.ndarray,
    train_data: np.ndarray,
    threshold: Optional[float] = None,
    figure_length: Optional[int] = None,
    figure_width: Optional[int] = None,
    font_size: Optional[int] = None,
    recon_test_data: Optional[np.ndarray] = None,
    recon_train_data: Optional[np.ndarray] = None,
    test_anomaly_score: Optional[np.ndarray] = None,
    train_anomaly_score: Optional[np.ndarray] = None,
    test_label: Optional[np.ndarray] = None,
    train_label: Optional[np.ndarray] = None,
    plot_diff: bool = False,
    dpi: int = 100,
):
    """
    绘制时间序列异常检测的可视化结果，对比训练集和测试集。
    （函数签名与原版完全一致，调用方无需修改。）
    """
    # 数据预处理
    train_data = _ensure_2d(train_data)
    test_data = _ensure_2d(test_data)
    recon_train_data = _ensure_2d(recon_train_data) if recon_train_data is not None else None
    recon_test_data = _ensure_2d(recon_test_data) if recon_test_data is not None else None

    train_len, n_channels = train_data.shape
    test_len = test_data.shape[0]
    total_len = train_len + test_len

    if figure_length is None or figure_width is None:
        figure_length, figure_width = _auto_figure_size(total_len, n_channels)

    if font_size is None:
        # 单通道时 // n_channels 容易过大，加 8~14 区间限制
        font_size = max(8, min(14, min(figure_length, figure_width) // max(n_channels, 1)))

    n_rows = n_channels + 1
    ratio = max(train_len / max(test_len, 1), 1e-3)

    fig, axs = plt.subplots(
        nrows=n_rows, ncols=2,
        figsize=(figure_length, figure_width),
        tight_layout=True,
        gridspec_kw={"width_ratios": [ratio, 1]},
    )

    if n_rows == 1:
        axs = axs.reshape(1, -1)

    train_segments = get_segments(train_label) if train_label is not None else None
    test_segments = get_segments(test_label) if test_label is not None else None

    diff_train_list, diff_test_list = [], []

    # 各通道
    for ch in range(n_channels):
        _plot_channel(
            axs[ch], ch,
            train_data[:, ch], test_data[:, ch],
            recon_train_data[:, ch] if recon_train_data is not None else None,
            recon_test_data[:, ch] if recon_test_data is not None else None,
            train_segments, test_segments,
            gap, font_size, plot_diff,
            diff_train_list, diff_test_list,
        )

    # 异常分数（若未提供则用 diff 均值估算）
    if train_anomaly_score is None and recon_train_data is not None and diff_train_list:
        train_anomaly_score = np.mean(diff_train_list, axis=0)
    if test_anomaly_score is None and recon_test_data is not None and diff_test_list:
        test_anomaly_score = np.mean(diff_test_list, axis=0)

    _plot_anomaly_scores(
        axs[-1],
        train_anomaly_score, test_anomaly_score,
        train_segments, test_segments,
        threshold, gap, train_len, test_len,
    )

    plt.savefig(save_path, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_channel(
    ax_pair, channel_idx: int,
    train_data: np.ndarray, test_data: np.ndarray,
    recon_train: Optional[np.ndarray], recon_test: Optional[np.ndarray],
    train_segments, test_segments,
    gap: float, font_size: int, plot_diff: bool,
    diff_train_list: list, diff_test_list: list,
):
    """绘制单个通道的训练和测试数据。"""
    ax_train, ax_test = ax_pair

    # ---- train ----
    ax_train.set_title(f"Train Data - Channel {channel_idx + 1}",
                       fontsize=font_size, loc="left")
    ax_train.plot(train_data, label="Raw", linewidth=1)

    if recon_train is not None:
        ax_train.plot(recon_train, label="Reconstructed", linewidth=1, alpha=0.8)
        diff_train = np.abs(train_data - recon_train) * 0.8
        diff_train_list.append(diff_train)
        if plot_diff:
            ax_train.plot(diff_train, label="Difference", linewidth=1, alpha=0.6)

    _add_anomaly_highlights(ax_train, train_segments)
    _setup_axis(ax_train, len(train_data), gap)
    _safe_legend(ax_train, fontsize=font_size, loc="upper right")

    # ---- test ----
    ax_test.set_title(f"Test Data - Channel {channel_idx + 1}",
                      fontsize=font_size, loc="left")
    ax_test.plot(test_data, label="Raw", linewidth=1)

    if recon_test is not None:
        ax_test.plot(recon_test, label="Reconstructed", linewidth=1, alpha=0.8)
        diff_test = np.abs(test_data - recon_test) * 0.8
        diff_test_list.append(diff_test)
        if plot_diff:
            ax_test.plot(diff_test, label="Difference", linewidth=1, alpha=0.6)

    _add_anomaly_highlights(ax_test, test_segments)
    _setup_axis(ax_test, len(test_data), gap)
    _safe_legend(ax_test, fontsize=font_size, loc="upper right")

    # 统一 Y 范围
    y_max = max(train_data.max(), test_data.max(), 1) + 0.1
    y_min = min(train_data.min(), test_data.min(), 0) - 0.2
    ax_train.set_ylim(y_min, y_max)
    ax_test.set_ylim(y_min, y_max)


def _plot_anomaly_scores(
    ax_pair,
    train_score: Optional[np.ndarray],
    test_score: Optional[np.ndarray],
    train_segments, test_segments,
    threshold: Optional[float],
    gap: float, train_len: int, test_len: int,
    peak_distance: int = 500,       # 两峰之间最小间隔（点数），按需调整
    n_top_peaks: int = 3,           # 标注前 n 个最高峰
):
    ax_train, ax_test = ax_pair
    peak_distance = gap

    # ---- train ----
    if train_score is not None:
        ax_train.plot(train_score, linewidth=1.5, color="blue", label="train_score")
        ax_train.set_title("Train Anomaly Score", fontsize=10, loc="left")
        _add_anomaly_highlights(ax_train, train_segments)
        _setup_axis(ax_train, train_len, gap)
        _safe_legend(ax_train, fontsize=10, loc="upper right")

    # ---- test ----
    if test_score is not None:
        ax_test.plot(test_score, linewidth=1.5, color="blue")
        ax_test.set_title("Test Anomaly Score", fontsize=10, loc="left")
        _add_anomaly_highlights(ax_test, test_segments)

        # find_peaks 找出间隔>=peak_distance的所有峰，再按高度取前 n 个
        peak_indices, _ = find_peaks(test_score, distance=peak_distance)

        mark_styles = [
            ("1st", "red",    "-",  3, 1.0),
            ("2nd", "orange", "-.", 3, 1),
            ("3rd", "green",  ":",  3, 1),
        ]

        if len(peak_indices) == 0:
            # 退化情况：序列里找不到任何峰，回退到全局最大值
            peak_indices = np.array([int(np.argmax(test_score))])

        # 按峰高降序，取前 n_top_peaks 个
        top_peaks = peak_indices[np.argsort(test_score[peak_indices])[::-1]][:n_top_peaks]

        for i, pidx in enumerate(top_peaks):
            prefix, color, ls, lw, alpha = mark_styles[i] if i < len(mark_styles) else (
                f"{i+1}th", "gray", ":", 1.0, 0.6
            )
            val = float(test_score[pidx])
            ax_test.axhline(
                y=val, color=color, linestyle=ls,
                linewidth=lw, alpha=alpha,
                label=f"{prefix}={val:.3f} @{pidx}",   # @位置方便对照
            )
            # 在峰顶画一个竖向标记
            ax_test.axvline(
                x=pidx, color=color, linestyle="--",
                linewidth=3, alpha=1,
            )

        if threshold is not None:
            ax_test.axhline(
                y=threshold, color="red", linestyle="--",
                linewidth=2, alpha=0.7, label=f"Threshold={threshold:.3f}",
            )

        _safe_legend(
            ax_test, fontsize=12, loc="upper left",
            bbox_to_anchor=(0.01, 0.99),
        )
        _setup_axis(ax_test, test_len, gap)


# =========================================================================
# score_plot（保留原签名，统一刻度策略）
# =========================================================================

def score_plot(
    save_path: str,
    gap: float,
    test_data: np.ndarray,
    train_data: np.ndarray,
    threshold: Optional[float] = None,
    figure_length: Optional[int] = None,
    figure_width: Optional[int] = None,
    font_size: Optional[int] = None,
    recon_test_data: Optional[np.ndarray] = None,
    recon_train_data: Optional[np.ndarray] = None,
    test_anomaly_score: Optional[np.ndarray] = None,
    train_anomaly_score: Optional[np.ndarray] = None,
    test_label: Optional[np.ndarray] = None,
    train_label: Optional[np.ndarray] = None,
    plot_diff: bool = False,
):
    """对每个通道分别绘制 raw / recon / anomaly_score 的子图（已统一刻度策略）。"""
    sequence_length = test_data.shape[0] + train_data.shape[0]
    dim_size = train_data.shape[1]

    if figure_length is None or figure_width is None:
        if sequence_length >= 2000 and dim_size >= 8:
            figure_length, figure_width = sequence_length // 100, int(dim_size * 5)
        else:
            figure_length, figure_width = 20, 15

    if font_size is None:
        font_size = max(8, min(14, min(figure_length, figure_width) // max(dim_size, 1)))

    n_dim = dim_size + 1
    ratio = max(train_data.shape[0] / max(test_data.shape[0], 1), 1e-3)

    fig, axs = plt.subplots(
        nrows=n_dim, ncols=2,
        sharey=False, sharex=False,
        figsize=(figure_length, figure_width),
        tight_layout=True,
        gridspec_kw={"width_ratios": [ratio, 1]},
    )

    train_anomaly_segments = get_segments(train_label) if train_label is not None else None
    test_anomaly_segments = get_segments(test_label) if test_label is not None else None

    diff_train, diff_test = [], []

    for dim in tqdm.trange(1, dim_size + 1, desc="plotting dim", unit="dim"):
        dim_train = train_data[:, dim - 1]
        dim_test = test_data[:, dim - 1]
        dim_train_anomaly_score = (
            train_anomaly_score[:, dim - 1] if train_anomaly_score is not None else None
        )
        dim_test_anomaly_score = (
            test_anomaly_score[:, dim - 1] if test_anomaly_score is not None else None
        )

        # ---- train 子图 ----
        ax_t = axs[dim - 1][0]
        ax_t.text(0.5, 0.8, f"train_data {dim}", fontsize=font_size, transform=ax_t.transAxes)
        ax_t.plot(dim_train, label="raw")
        if dim_train_anomaly_score is not None:
            ax_t.plot(dim_train_anomaly_score, label="anomaly_score",
                      color="black", linestyle="--")

        if recon_train_data is not None:
            ax_t.plot(recon_train_data[:, dim - 1], label="recon")
            diff_train_dim = abs(dim_train - recon_train_data[:, dim - 1]) * 0.8 - 0.2
            diff_train.append(diff_train_dim)
            if plot_diff:
                ax_t.plot(diff_train_dim, label="diff")

        _add_anomaly_highlights(ax_t, train_anomaly_segments)
        _setup_axis(ax_t, train_data.shape[0], gap)
        _safe_legend(ax_t, fontsize=font_size, loc="upper right")

        # ---- test 子图 ----
        ax_te = axs[dim - 1][1]
        ax_te.text(0.5, 0.8, f"test_data {dim}", fontsize=font_size, transform=ax_te.transAxes)
        ax_te.plot(dim_test, label="raw")
        if dim_test_anomaly_score is not None:
            ax_te.plot(dim_test_anomaly_score, label="anomaly",
                       color="black", linestyle="--")

        if recon_test_data is not None:
            ax_te.plot(recon_test_data[:, dim - 1], label="recon")
            diff_test_dim = abs(dim_test - recon_test_data[:, dim - 1]) * 0.8 - 0.2
            diff_test.append(diff_test_dim)
            if plot_diff:
                ax_te.plot(diff_test_dim, label="diff")

        _add_anomaly_highlights(ax_te, test_anomaly_segments)
        _setup_axis(ax_te, test_data.shape[0], gap)
        _safe_legend(ax_te, fontsize=font_size, loc="upper right")

        # 统一 Y 范围
        y_max = max(dim_train.max(), dim_test.max(), 1) + 0.1
        y_min = min(dim_train.min(), dim_test.min(), 0) - 0.2
        ax_t.set_ylim(y_min, y_max)
        ax_te.set_ylim(y_min, y_max)

    # ---- 末行：聚合的异常分数 ----
    if train_anomaly_score is None and recon_train_data is not None and diff_train:
        train_anomaly_score = np.array(diff_train).mean(0)
    if test_anomaly_score is None and recon_test_data is not None and diff_test:
        test_anomaly_score = np.array(diff_test).mean(0)

    if train_anomaly_score is not None:
        agg = (train_anomaly_score.mean(-1)
               if train_anomaly_score.ndim > 1 else train_anomaly_score)
        axs[-1][0].plot(agg, label="train_anomaly")
    _add_anomaly_highlights(axs[-1][0], train_anomaly_segments)
    _setup_axis(axs[-1][0], train_data.shape[0], gap)
    _safe_legend(axs[-1][0], fontsize=10, loc="upper right")

    if test_anomaly_score is not None:
        agg = (test_anomaly_score.mean(-1)
               if test_anomaly_score.ndim > 1 else test_anomaly_score)
        axs[-1][1].plot(agg, label="test_anomaly")
    _add_anomaly_highlights(axs[-1][1], test_anomaly_segments)
    if threshold is not None:
        axs[-1][1].axhline(y=threshold, color="red", alpha=0.5,
                           label=f"Threshold={threshold:.3f}")
    _setup_axis(axs[-1][1], test_data.shape[0], gap)
    _safe_legend(axs[-1][1], fontsize=10, loc="upper right")

    plt.savefig(save_path, format="png", dpi=50)
    plt.close(fig)


# =========================================================================
# tsne_plot（修复 ax_ 残留语法 + 防御式 legend）
# =========================================================================

def tsne_plot(
    initial_feature_dict: Dict[str, np.ndarray],
    residual_feature_dict: Dict[str, np.ndarray],
    test_label_dict: Dict[str, np.ndarray],
    use_points_num: int = 100,
    save_dir: str = "./figures",
    save_type: str = "svg",
):
    """
    Color 表示数据集来源，shape 表示标签（圆/三角）。
    边缘分布图按标签分色（normal/anomaly）。
    """
    # ---- 颜色 / 形状映射 ----
    colors = plt.cm.tab10(np.linspace(0, 1, len(initial_feature_dict)))
    color_map = {name: colors[i] for i, name in enumerate(initial_feature_dict.keys())}
    shape_map = {0: "o", 1: "^"}
    name_map = {0: "normal", 1: "anomaly"}
    label_colors = {0: "#2E86AB", 1: "#A23B72"}

    # ---- 收集 + 采样 ----
    all_initial, all_residual, all_labels, all_data_names = [], [], [], []
    for data_name in initial_feature_dict.keys():
        cur_init = initial_feature_dict[data_name]
        cur_res = residual_feature_dict[data_name]
        cur_lab = test_label_dict[data_name]

        B, N, D = cur_init.shape
        cur_init = cur_init.reshape(B * N, D)
        cur_res = cur_res.reshape(B * N, D)
        cur_lab = cur_lab.reshape(B * N)

        idx_normal = np.where(cur_lab == 0)[0]
        idx_anomaly = np.where(cur_lab == 1)[0]

        if len(idx_normal) > use_points_num:
            idx_normal = np.random.choice(idx_normal, use_points_num, replace=False)

        sel = np.concatenate([idx_normal, idx_anomaly])
        all_initial.append(cur_init[sel])
        all_residual.append(cur_res[sel])
        all_labels.append(cur_lab[sel])
        all_data_names.extend([data_name] * len(sel))

    all_initial = np.vstack(all_initial)
    all_residual = np.vstack(all_residual)
    all_labels = np.concatenate(all_labels)
    all_data_names = np.array(all_data_names)

    # ---- TSNE ----
    print("Performing TSNE on initial features...")
    initial_2d = TSNE(
        n_components=2, random_state=42,
        perplexity=min(30, len(all_initial) - 1),
    ).fit_transform(all_initial)

    print("Performing TSNE on residual features...")
    residual_2d = TSNE(
        n_components=2, random_state=42,
        perplexity=min(30, len(all_residual) - 1),
    ).fit_transform(all_residual)

    # ---- 布局 ----
    fig = plt.figure(figsize=(27, 9))
    gs = GridSpec(
        2, 4, figure=fig,
        height_ratios=[1, 8],
        width_ratios=[8, 1, 8, 1],
        hspace=0.05, wspace=0.05,
    )

    ax_initial_top = fig.add_subplot(gs[0, 0])
    ax_initial_main = fig.add_subplot(gs[1, 0])
    ax_initial_right = fig.add_subplot(gs[1, 1])

    ax_residual_top = fig.add_subplot(gs[0, 2])
    ax_residual_main = fig.add_subplot(gs[1, 2])
    ax_residual_right = fig.add_subplot(gs[1, 3])

    # ==================== Initial Feature ====================
    for data_name in initial_feature_dict.keys():
        for label in [0, 1]:
            mask = (all_data_names == data_name) & (all_labels == label)
            if not mask.any():
                continue
            ax_initial_main.scatter(
                initial_2d[mask, 0], initial_2d[mask, 1],
                c=[color_map[data_name]],
                marker=shape_map[label],
                alpha=0.6, s=50,
            )

    for label in [0, 1]:
        mask = all_labels == label
        if mask.sum() <= 1:
            continue
        # 上方分布（X 维）
        kde_x = stats.gaussian_kde(initial_2d[mask, 0])
        x_range = np.linspace(initial_2d[mask, 0].min(), initial_2d[mask, 0].max(), 200)
        density = kde_x(x_range)
        ax_initial_top.fill_between(
            x_range, density, alpha=0.5,
            color=label_colors[label], label=name_map[label],
        )
        ax_initial_top.plot(x_range, density, color=label_colors[label], linewidth=2)

        # 右侧分布（Y 维）
        kde_y = stats.gaussian_kde(initial_2d[mask, 1])
        y_range = np.linspace(initial_2d[mask, 1].min(), initial_2d[mask, 1].max(), 200)
        density_y = kde_y(y_range)
        ax_initial_right.fill_betweenx(
            y_range, density_y, alpha=0.5, color=label_colors[label],
        )
        ax_initial_right.plot(density_y, y_range, color=label_colors[label], linewidth=2)

    initial_2d_0 = initial_2d[all_labels == 0]
    initial_M = (
        estimate_entropy_knn(initial_2d_0)
        if len(initial_2d_0) > 10 else float("nan")
    )

    # ==================== Residual Feature ====================
    for data_name in initial_feature_dict.keys():
        for label in [0, 1]:
            mask = (all_data_names == data_name) & (all_labels == label)
            if not mask.any():
                continue
            ax_residual_main.scatter(
                residual_2d[mask, 0], residual_2d[mask, 1],
                c=[color_map[data_name]],
                marker=shape_map[label],
                alpha=0.6, s=50,
            )

    for label in [0, 1]:
        mask = all_labels == label
        if mask.sum() <= 1:
            continue
        kde_x = stats.gaussian_kde(residual_2d[mask, 0])
        x_range = np.linspace(residual_2d[mask, 0].min(), residual_2d[mask, 0].max(), 200)
        density = kde_x(x_range)
        ax_residual_top.fill_between(
            x_range, density, alpha=0.5,
            color=label_colors[label], label=name_map[label],
        )
        ax_residual_top.plot(x_range, density, color=label_colors[label], linewidth=2)

        kde_y = stats.gaussian_kde(residual_2d[mask, 1])
        y_range = np.linspace(residual_2d[mask, 1].min(), residual_2d[mask, 1].max(), 200)
        density_y = kde_y(y_range)
        ax_residual_right.fill_betweenx(
            y_range, density_y, alpha=0.5, color=label_colors[label],
        )
        ax_residual_right.plot(density_y, y_range, color=label_colors[label], linewidth=2)

    residual_2d_0 = residual_2d[all_labels == 0]
    residual_M = (
        estimate_entropy_knn(residual_2d_0)
        if len(residual_2d_0) > 10 else float("nan")
    )

    # ==================== 子图美化（修复原 ax_ 残留语法） ====================
    legend_elements_initial = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="gray",
               markersize=10, label="Normal", alpha=0.6),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="gray",
               markersize=10, label="Anomaly", alpha=0.6),
    ]
    legend_elements_residual = legend_elements_initial.copy()

    # Initial 主图
    ax_initial_main.set_xlabel("TSNE Component 1", fontsize=11)
    ax_initial_main.set_ylabel("TSNE Component 2", fontsize=11)
    ax_initial_main.grid(True, alpha=0.3)
    ax_initial_main.legend(handles=legend_elements_initial, loc="best", fontsize=10)

    # Residual 主图
    ax_residual_main.set_xlabel("TSNE Component 1", fontsize=11)
    ax_residual_main.grid(True, alpha=0.3)
    ax_residual_main.legend(handles=legend_elements_residual, loc="best", fontsize=10)

    # Initial 上方分布
    ax_initial_top.set_title(
        f"Initial Feature TSNE with Entropy {initial_M:.4e}",
        fontsize=18, fontweight="bold", pad=10,
    )
    ax_initial_top.set_xlim(ax_initial_main.get_xlim())
    _safe_legend(ax_initial_top, fontsize=8, loc="upper right")
    ax_initial_top.tick_params(labelbottom=False)
    ax_initial_top.grid(True, alpha=0.3, axis="x")

    # Initial 右侧分布
    ax_initial_right.set_ylim(ax_initial_main.get_ylim())
    ax_initial_right.tick_params(labelleft=False)
    ax_initial_right.grid(True, alpha=0.3, axis="y")

    # Residual 上方分布
    ax_residual_top.set_title(
        f"Residual Feature TSNE with Entropy {residual_M:.4e}",
        fontsize=18, fontweight="bold", pad=10,
    )
    ax_residual_top.set_xlim(ax_residual_main.get_xlim())
    _safe_legend(ax_residual_top, fontsize=8, loc="upper right")
    ax_residual_top.tick_params(labelbottom=False)
    ax_residual_top.grid(True, alpha=0.3, axis="x")

    # Residual 右侧分布
    ax_residual_right.set_ylim(ax_residual_main.get_ylim())
    ax_residual_right.tick_params(labelleft=False)
    ax_residual_right.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    ext = save_type if save_type in ("svg", "pdf", "png") else "png"
    plt.savefig(os.path.join(save_dir, f"tsne.{ext}"),
                bbox_inches="tight", dpi=300)
    plt.close(fig)

    return fig


# =========================================================================
# 自测
# =========================================================================

if __name__ == "__main__":
    # 1) get_segments 自测
    segs = get_segments(np.array([1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1]))
    print("segments:", segs)

    # 2) recon_plot 长序列自测（验证 MAXTICKS 警告已消除）
    rng = np.random.default_rng(0)
    train = rng.standard_normal((50000, 1))
    test = rng.standard_normal((156978, 1))
    score = rng.random(156978)
    label = (score > 0.95).astype(int)

    recon_plot(
        save_path="/tmp/recon_plot_test.png",
        gap=100,
        train_data=train,
        test_data=test,
        test_anomaly_score=score,
        test_label=label,
        threshold=0.9,
    )
    print("recon_plot saved to /tmp/recon_plot_test.png")