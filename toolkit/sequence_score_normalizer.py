# -*- coding: utf-8 -*-
"""
toolkit/sequence_score_normalizer.py（修复版）
-----------------------------------------------
解决"初始段异常分数过大"问题。

🔍 原版的三个隐性 bug：

  1. warmup 段尺度不一致
     旧实现：warmup 段做 (s - μ_global)，归一化段做 (s - μ) / σ
     → warmup 段量级 ~O(原始分数) 远大于归一化段的 z-score 量级

  2. 小样本 σ 估计不稳
     旧实现：t < W 时 σ 用窗口内仅有 t+1 个样本估计
     → 数据稀少时 σ 偏小 → z-score 被错误放大
     → 初始段任何小波动都会被夸大成"异常"

  3. head 屏蔽段（值=0）污染滚动统计
     旧实现：滚动窗口包含前段 0 值，把 μ 拉低、σ 抬高
     → t 略大于 head_len 时，正常分数 (s - μ_low) / σ_high 反而很大

🔧 修复策略：

  - **统一尺度**：warmup 段也做 (s - μ_pilot) / σ_pilot，与后续段同量级
  - **σ 下限保护**：滚动 σ 不低于 σ_pilot × ratio，防止小样本失真
  - **0 值过滤**：估算 pilot 和滚动统计时排除值=0 的点（屏蔽段不参与）
  - **0 值保护**：归一化输出后强制把原本为 0 的位置恢复为 0
"""

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class SequenceScoreNormalizer:
    """
    点级序列分数的滚动归一化器（修复版）。

    Args:
        window_points     : 滚动窗口大小（点数）。建议 = test_seq_len 的 8~15%
        warmup_points     : warmup 段长度（点数）。前 warmup_points 个有效点用 pilot
                            统计归一化，之后用滚动统计。0 = 自动取 window_points/4
        method            : 'zscore' | 'percentile'
        causal            : True/False
        clip_sigma        : zscore 截断
        eps               : σ 下限
        sigma_floor_ratio : σ 下限 = sigma_floor_ratio × σ_pilot。默认 0.5
                            None 或 0 表示不启用下限保护
        use_global_sigma  : True 则整段都用 σ_pilot（仅滚动 μ），全局尺度可比
        log_summary       : 是否打印分位数摘要
    """

    METHODS = ("zscore", "percentile")

    def __init__(
        self,
        window_points: int,
        warmup_points: int = 0,
        method: str = "zscore",
        causal: bool = True,
        clip_sigma: Optional[float] = 10.0,
        eps: float = 1e-8,
        sigma_floor_ratio: Optional[float] = 0.5,
        use_global_sigma: bool = False,
        log_summary: bool = True,
    ):
        assert method in self.METHODS
        assert window_points > 1

        self.window_points = int(window_points)
        self.warmup_points = (
            int(warmup_points) if warmup_points > 0
            else max(128, window_points // 4)
        )
        self.method = method
        self.causal = causal
        self.clip_sigma = clip_sigma
        self.eps = eps
        self.sigma_floor_ratio = sigma_floor_ratio
        self.use_global_sigma = use_global_sigma
        self.log_summary = log_summary

    # ------------------------------------------------------------------ #
    #  主接口
    # ------------------------------------------------------------------ #

    def normalize(self, scores: np.ndarray) -> np.ndarray:
        squeeze = scores.ndim == 1
        if squeeze:
            scores = scores[:, np.newaxis]
        assert scores.ndim == 2

        T, C = scores.shape
        out = np.zeros((T, C), dtype=np.float64)

        for c in range(C):
            s = scores[:, c].astype(np.float64)
            if self.method == "zscore":
                out[:, c] = self._rolling_zscore(s)
            elif self.method == "percentile":
                out[:, c] = self._rolling_percentile(s)

        result = out.astype(np.float32)
        if self.log_summary:
            self._log_summary(scores, result)
        return result.squeeze(-1) if squeeze else result

    # ------------------------------------------------------------------ #
    #  滚动 z-score（修复版核心）
    # ------------------------------------------------------------------ #

    def _rolling_zscore(self, s: np.ndarray) -> np.ndarray:
        T = len(s)
        W = self.window_points

        # =====================================================================
        # 1. Pilot 统计：从开头取首个有效连续段估算"基准 μ_pilot, σ_pilot"
        #    - 跳过 s == 0 的屏蔽段（head_len 内的零值）
        #    - 取屏蔽段之后的前 warmup_points 个非零点
        # =====================================================================
        nonzero_mask_full = s != 0
        nonzero_indices = np.where(nonzero_mask_full)[0]

        if len(nonzero_indices) < 8:
            # 几乎没有有效数据 → 直接返回零中心
            return s - s.mean() if s.mean() != 0 else s.copy()

        first_valid = nonzero_indices[0]   # 第一个非零位置
        pilot_n = min(self.warmup_points, len(nonzero_indices))
        pilot_data = s[nonzero_indices[:pilot_n]]   # 前 pilot_n 个非零值

        mu_pilot = pilot_data.mean()
        sigma_pilot = pilot_data.std() + self.eps

        # σ 下限保护
        sigma_floor = (
            sigma_pilot * self.sigma_floor_ratio
            if (self.sigma_floor_ratio is not None and self.sigma_floor_ratio > 0)
            else 0.0
        )
        sigma_pilot_protected = max(sigma_pilot, sigma_floor)

        # =====================================================================
        # 2. 滚动 μ, σ：用累加和 O(T) 实现
        #    关键：屏蔽段（s==0）的 0 值会污染滚动统计
        #    解决：用 mask 排除 0，重新计算 sum_x / sum_x2 / count
        # =====================================================================
        # 把 0 值视为"无效"，不参与累加
        s_valid = np.where(nonzero_mask_full, s, 0.0)
        cnt = nonzero_mask_full.astype(np.float64)

        cs1 = np.concatenate(([0.0], np.cumsum(s_valid)))
        cs2 = np.concatenate(([0.0], np.cumsum(s_valid ** 2)))
        cs_n = np.concatenate(([0.0], np.cumsum(cnt)))

        if self.causal:
            lo = np.maximum(0, np.arange(T) - W + 1)
            hi = np.arange(T) + 1
        else:
            half = W // 2
            lo = np.maximum(0, np.arange(T) - half)
            hi = np.minimum(T, np.arange(T) + half + 1)

        sum_x = cs1[hi] - cs1[lo]
        sum_x2 = cs2[hi] - cs2[lo]
        n_eff = cs_n[hi] - cs_n[lo]   # 窗口内有效（非零）样本数

        # 防止除零：n_eff < 2 的位置 fallback 到 pilot
        safe_n = np.maximum(n_eff, 2.0)
        mu_rolling = sum_x / safe_n
        var = np.maximum(sum_x2 / safe_n - mu_rolling ** 2, 0.0)
        sigma_rolling = np.sqrt(var)

        # n_eff < 8 的位置（小样本不稳）→ 强制用 pilot
        small_sample = n_eff < 8
        mu_rolling = np.where(small_sample, mu_pilot, mu_rolling)
        sigma_rolling = np.where(small_sample, sigma_pilot, sigma_rolling)

        # σ 下限保护
        sigma_rolling = np.maximum(sigma_rolling, sigma_floor)

        # =====================================================================
        # 3. 分段归一化：warmup 段用 pilot，之后用滚动
        #    warmup 段的边界：从 first_valid 起算，跨越 warmup_points 个有效点
        # =====================================================================
        out = np.zeros(T, dtype=np.float64)

        # 找 warmup 段的结束索引（在原序列中的位置）
        if pilot_n < len(nonzero_indices):
            warm_end_idx = nonzero_indices[pilot_n]   # 第一个不属于 warmup 的非零点
        else:
            warm_end_idx = T

        # warmup 段（从 first_valid 到 warm_end_idx）
        warm_slice = slice(first_valid, warm_end_idx)
        out[warm_slice] = (s[warm_slice] - mu_pilot) / sigma_pilot_protected

        # 归一化段（从 warm_end_idx 到 T）
        if warm_end_idx < T:
            mu_use = mu_rolling[warm_end_idx:]
            sigma_use = (
                np.full_like(mu_use, sigma_pilot_protected)
                if self.use_global_sigma
                else sigma_rolling[warm_end_idx:]
            )
            out[warm_end_idx:] = (s[warm_end_idx:] - mu_use) / (sigma_use + self.eps)

        # =====================================================================
        # 4. 屏蔽段保留 0：原本 s == 0 的位置（head_len 屏蔽段）输出强制为 0
        # =====================================================================
        out[~nonzero_mask_full] = 0.0

        # =====================================================================
        # 5. 极值截断
        # =====================================================================
        if self.clip_sigma is not None:
            out = np.clip(out, -self.clip_sigma, self.clip_sigma)

        return out

    # ------------------------------------------------------------------ #
    #  滚动 percentile（同样修复 0 值污染）
    # ------------------------------------------------------------------ #

    def _rolling_percentile(self, s: np.ndarray) -> np.ndarray:
        T = len(s)
        W = self.window_points
        out = np.zeros(T, dtype=np.float64)

        nonzero_mask = s != 0
        nonzero_indices = np.where(nonzero_mask)[0]

        if len(nonzero_indices) < 8:
            return out

        first_valid = nonzero_indices[0]
        pilot_n = min(self.warmup_points, len(nonzero_indices))
        pilot_sorted = np.sort(s[nonzero_indices[:pilot_n]])

        # warmup 段：用 pilot 排序数组
        if pilot_n < len(nonzero_indices):
            warm_end_idx = nonzero_indices[pilot_n]
        else:
            warm_end_idx = T

        for t in range(first_valid, warm_end_idx):
            if s[t] == 0:
                continue
            rank = np.searchsorted(pilot_sorted, s[t], side="right")
            out[t] = rank / float(len(pilot_sorted))

        # 后续段
        if self.causal:
            for t in range(warm_end_idx, T):
                if s[t] == 0:
                    continue
                lo = max(0, t - W + 1)
                window = s[lo: t + 1]
                window = window[window != 0]
                if len(window) < 2:
                    out[t] = 0.5
                    continue
                rank = np.searchsorted(np.sort(window), s[t], side="right")
                out[t] = rank / float(len(window))
        else:
            half = W // 2
            for t in range(warm_end_idx, T):
                if s[t] == 0:
                    continue
                lo = max(0, t - half)
                hi = min(T, t + half + 1)
                window = s[lo:hi]
                window = window[window != 0]
                if len(window) < 2:
                    out[t] = 0.5
                    continue
                rank = np.searchsorted(np.sort(window), s[t], side="right")
                out[t] = rank / float(len(window))

        return out

    # ------------------------------------------------------------------ #
    #  日志
    # ------------------------------------------------------------------ #

    def _log_summary(self, raw: np.ndarray, normalized: np.ndarray):
        try:
            r_p = np.percentile(raw, [50, 95, 99, 100])
            n_p = np.percentile(normalized, [50, 95, 99, 100])
            logger.info(
                f"[SeqNorm] method={self.method} W={self.window_points} "
                f"warmup={self.warmup_points} causal={self.causal} | "
                f"raw   p50/p95/p99/max={r_p[0]:.4f}/{r_p[1]:.4f}/{r_p[2]:.4f}/{r_p[3]:.4f} | "
                f"norm  p50/p95/p99/max={n_p[0]:.4f}/{n_p[1]:.4f}/{n_p[2]:.4f}/{n_p[3]:.4f}"
            )
        except Exception:
            pass


# =========================================================================
# 自适应 window 推荐
# =========================================================================

def recommend_window_points(
    test_seq_len: int,
    anomaly_length: Optional[int] = None,
    target_ratio: float = 0.10,
    min_window: int = 512,
    max_window: int = 8192,
    warmup_ratio: float = 0.25,
):
    """W = clip(max(N_test × 0.10, L_anom × 8), 512, 8192)"""
    base = int(test_seq_len * target_ratio)
    if anomaly_length is not None and anomaly_length > 0:
        recommended = max(base, anomaly_length * 8)
    else:
        recommended = base
    window = int(np.clip(recommended, min_window, max_window))
    warmup = max(128, int(window * warmup_ratio))
    return window, warmup


if __name__ == "__main__":
    # ===== 复现并验证修复 =====
    np.random.seed(0)

    head_len = 512
    body_len = 30000
    T = head_len + body_len

    # 构造场景：基线漂移 1.0 → 0.4，前段+末段各注入异常
    t_arr = np.arange(body_len)
    baseline = 1.0 - 0.6 * (t_arr / body_len)
    body = baseline + 0.15 * np.random.randn(body_len)
    body[5000:5050] += 1.5    # 早段异常
    body[20000:20050] += 2.5  # 末段异常

    # head 屏蔽段（模拟 obtain_results 中 scores[:head_len] = 0）
    scores = np.concatenate([np.zeros(head_len), body])

    print("=" * 70)
    print("场景：head_len=512 屏蔽 + 30000 body + 早段/末段异常")
    print("=" * 70)
    print(f"原始分数:")
    print(f"  head    [0:{head_len}]              : all 0")
    print(f"  init    [{head_len}:5000]            : "
          f"mean={scores[head_len:5000].mean():.3f}, max={scores[head_len:5000].max():.3f}")
    print(f"  early-A [5000:5050]                  : max={scores[5000:5050].max():.3f}")
    print(f"  late-A  [20000:20050]                : max={scores[20000:20050].max():.3f}")
    print()

    W, warmup = recommend_window_points(test_seq_len=T, anomaly_length=50)
    print(f"自动推荐：W={W}, warmup={warmup}")
    print()

    normalizer = SequenceScoreNormalizer(
        window_points=W, warmup_points=warmup,
        method="zscore", causal=True,
        clip_sigma=10.0, sigma_floor_ratio=0.5,
        log_summary=False,
    )
    norm = normalizer.normalize(scores)

    print(f"归一化分数:")
    print(f"  head    [0:{head_len}]              : "
          f"max abs = {np.abs(norm[:head_len]).max():.3f}  (期望 0)")
    print(f"  init    [{head_len}:5000]            : "
          f"mean={norm[head_len:5000].mean():.3f}, max={norm[head_len:5000].max():.3f}  ← 应远小于异常段")
    print(f"  early-A [5000:5050]                  : max={norm[5000:5050].max():.3f}")
    print(f"  late-A  [20000:20050]                : max={norm[20000:20050].max():.3f}")
    print()

    # 验收条件
    init_max = norm[head_len:5000].max()
    early_max = norm[5000:5050].max()
    late_max = norm[20000:20050].max()
    head_max = np.abs(norm[:head_len]).max()

    print("验收：")
    print(f"  ① head 屏蔽段保持 0     : {'✓' if head_max < 1e-5 else '✗'} (max abs = {head_max:.6f})")
    print(f"  ② 初始正常段 << 异常段  : {'✓' if init_max < early_max * 0.6 else '✗'} "
          f"(init {init_max:.2f} vs early {early_max:.2f})")
    print(f"  ③ 末段大异常 > 早段异常 : {'✓' if late_max > early_max else '✗'} "
          f"(late {late_max:.2f} vs early {early_max:.2f})")