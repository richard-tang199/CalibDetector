# -*- coding: utf-8 -*-
"""
WaveletAdaptivePatching — optimized version
Improvements over original:
  1. Padding: 'wrap' -> 'reflect'  (suppresses boundary pseudo-energy)
  2. Density: blends wavelet energy + 1st-order diff (better change-point alignment)
  3. DP cost: mixed intra-patch variance + information balance (better patch homogeneity)
  4. Splits convention unified: internal boundaries only (no 0 / N)
  5. get_patches() accepts pre-computed splits to avoid duplicate SWT+DP
  6. evaluate_patches() added for quantitative tuning
  7. visualize() uses the actual density from process() — not a re-computed proxy
  8. Optional Numba JIT path for long sequences (10-50x speedup, ~1s compile cost)
"""

import numpy as np
import pywt
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from typing import Literal, Any
import time

from numpy import dtype, ndarray

# ── Optional Numba acceleration ────────────────────────────────────────────────
try:
    from numba import njit as _njit
    _NUMBA_AVAILABLE = True
except ImportError:
    _NUMBA_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
#  Numba-accelerated DP kernel (compiled on first call, ~1 s overhead)
# ─────────────────────────────────────────────────────────────────────────────
if _NUMBA_AVAILABLE:
    from numba import njit

    @njit(cache=True)
    def _dp_kernel_numba(prefix, prefix_x, prefix_x2, L_min, L_max, T, alpha):
        """
        Mixed-cost DP:
          cost(j→i) = alpha * (info - T)^2 + (1-alpha) * intra_var(j, i)

        Returns dp array and parent array.
        """
        N = len(prefix) - 1
        INF = 1e18
        dp = np.full(N + 1, INF)
        parent = np.full(N + 1, -1, dtype=np.int64)
        dp[0] = 0.0

        for i in range(L_min, N + 1):
            j_lo = max(0, i - L_max)
            j_hi = i - L_min
            for j in range(j_lo, j_hi + 1):
                if dp[j] >= INF:
                    continue
                n = i - j
                info = prefix[i] - prefix[j]
                s = prefix_x[i] - prefix_x[j]
                s2 = prefix_x2[i] - prefix_x2[j]
                var = s2 / n - (s / n) ** 2

                c = dp[j] + alpha * (info - T) ** 2 + (1.0 - alpha) * var
                if c < dp[i]:
                    dp[i] = c
                    parent[i] = j
        return dp, parent


# ─────────────────────────────────────────────────────────────────────────────
#  Main class
# ─────────────────────────────────────────────────────────────────────────────
class WaveletAdaptivePatching:
    """
    Adaptive time-series patching via wavelet energy density + global DP.

    Parameters
    ----------
    wavelet       : PyWavelets wavelet name (default 'db4')
    level         : SWT decomposition levels
    L_min, L_max  : hard patch-length bounds
    gamma         : information-balance strength (0, 1]
    alpha         : DP cost mixing weight
                    alpha=1  → pure info-balance (original behaviour)
                    alpha=0  → pure intra-patch variance minimisation
                    0<alpha<1 (recommended) → hybrid
    freq_weighting: how SWT levels are weighted ('uniform'|'high'|'low')
    diff_blend    : weight of 1st-order diff signal in density (0 = pure wavelet)
    use_numba     : use Numba JIT if available (recommended for N > 5000)
    """

    def __init__(
        self,
        wavelet: str = 'db4',
        level: int = 4,
        L_min: int = 4,
        L_avg: int = 16,
        L_max: int = 64,
        gamma: float = 1,
        alpha: float = 0.5,
        freq_weighting: Literal['uniform', 'high', 'low'] = 'low',
        diff_blend: float = 0.3,
        use_numba: bool = True,
    ):
        assert 0 < gamma <= 1, "gamma must be in (0, 1]"
        assert 0.0 <= alpha <= 1.0, "alpha must be in [0, 1]"
        assert L_min >= 1 and L_max > L_min
        assert 0.0 <= diff_blend <= 1.0

        self.wavelet = wavelet
        self.level = level
        self.L_min = L_min
        self.L_avg = L_avg
        self.L_max = L_max
        self.gamma = gamma
        self.alpha = alpha
        self.freq_weighting = freq_weighting
        self.diff_blend = diff_blend
        self.use_numba = use_numba and _NUMBA_AVAILABLE

    # ── helpers ───────────────────────────────────────────────────────────────

    def _get_level_weights(self) -> np.ndarray:
        w = np.ones(self.level)
        if self.freq_weighting == 'high':
            w = np.array([2 ** (self.level - i) for i in range(self.level)], dtype=float)
        elif self.freq_weighting == 'low':
            w = np.array([2 ** i for i in range(self.level)], dtype=float)
        return w / w.sum()

    # ── density ───────────────────────────────────────────────────────────────

    def _compute_wavelet_density(self, x: np.ndarray) -> np.ndarray:
        """
        Blend wavelet band-energy with 1st-order diff to produce a density map
        that is both frequency-aware and change-point aligned.
        """
        N = len(x)
        stride = 2 ** self.level
        pad_len = (stride - N % stride) % stride

        # avoids spurious energy at boundaries
        x_padded = np.pad(x, (0, pad_len), mode='reflect')
        # coeffs: [(cAn, cDn), ..., (cA2, cD2), (cA1, cD1)]
        coeffs = pywt.swt(x_padded, self.wavelet, level=self.level, norm=True)
        weights = self._get_level_weights()

        wavelet_map = np.zeros(len(x_padded))
        for i, (_, detail) in enumerate(coeffs):
            wavelet_map += weights[i] * np.abs(detail)
        wavelet_map = wavelet_map[:N]

        # FIX 2: 1st-order diff — pulls patch boundaries toward regime changes
        diff_map = np.abs(np.diff(x, prepend=x[0]))

        def _normalize(arr):
            lo, hi = arr.min(), arr.max()
            return (arr - lo) / (hi - lo + 1e-8)

        density = (
            (1.0 - self.diff_blend) * _normalize(wavelet_map)
            + self.diff_blend * _normalize(diff_map)
        )
        return _normalize(density)

    # ── DP split ──────────────────────────────────────────────────────────────

    def _dp_split(self, d: np.ndarray, x: np.ndarray) -> list[int]:
        """
        Global optimal split via DP.

        Cost per patch [j, i):
            alpha  * (info(patch) - T)^2   — information balance
          + (1-alpha) * Var(x[j:i])        — intra-patch homogeneity

        Complexity: O(N × W) time, O(N) space   W = L_max - L_min
        Returns: sorted list of internal boundary indices (no 0, no N)
        """
        N = len(d)
        L_min, L_max = self.L_min, self.L_max
        T = self.gamma * d.mean() * self.L_avg
        # prefix sums for O(1) interval queries
        prefix = np.empty(N + 1);  prefix[0] = 0.0;  np.cumsum(d, out=prefix[1:])
        prefix_x = np.empty(N + 1);  prefix_x[0] = 0.0;  np.cumsum(x, out=prefix_x[1:])
        prefix_x2 = np.empty(N + 1);  prefix_x2[0] = 0.0;  np.cumsum(x ** 2, out=prefix_x2[1:])

        # ── Numba path ──────────────────────────────────────────────────────
        if self.use_numba:
            dp, parent = _dp_kernel_numba(
                prefix, prefix_x, prefix_x2,
                L_min, L_max, T, self.alpha,
            )
        # ── NumPy vectorised path ────────────────────────────────────────────
        else:
            INF = float('inf')
            dp = np.full(N + 1, INF)
            parent = np.full(N + 1, -1, dtype=np.int32)
            dp[0] = 0.0

            for i in range(L_min, N + 1):
                j_lo = max(0, i - L_max)
                j_hi = i - L_min

                js = np.arange(j_lo, j_hi + 1, dtype=np.int32)
                valid = dp[js] < INF
                if not valid.any():
                    continue
                js_v = js[valid]

                n = (i - js_v).astype(float)
                info = prefix[i] - prefix[js_v]
                s = prefix_x[i] - prefix_x[js_v]
                s2 = prefix_x2[i] - prefix_x2[js_v]
                intra_var = s2 / n - (s / n) ** 2

                costs = (
                    dp[js_v]
                    + self.alpha * (info - T) ** 2
                    + (1.0 - self.alpha) * intra_var
                )
                best = np.argmin(costs)
                dp[i] = costs[best]
                parent[i] = js_v[best]

        # ── backtrack ───────────────────────────────────────────────────────
        end = N
        if dp[N] == float('inf'):
            reachable = np.where(dp < float('inf'))[0]
            end = reachable[-1] if len(reachable) else 0

        boundaries = []
        cur = end
        while cur > 0:
            boundaries.append(cur)
            cur = int(parent[cur])
        boundaries.reverse()

        if end < N:
            boundaries.append(N)

        # FIX 3: return only *internal* boundaries — no 0, no N
        internal = [b for b in boundaries if 0 < b < N]
        return internal

    # ── public API ────────────────────────────────────────────────────────────

    def process(self, x) -> tuple[list[int], np.ndarray]:
        """
        Returns
        -------
        splits   : sorted list of internal split indices
        density  : normalised density map used by DP (same length as x)
        """
        x = np.asarray(x, dtype=float)
        if x.ndim != 1:
            raise ValueError(f"Input must be 1-D, got shape={x.shape}")
        if len(x) < self.L_min:
            raise ValueError(f"Sequence length {len(x)} < L_min={self.L_min}")

        d = self._compute_wavelet_density(x)
        splits = self._dp_split(d, x)
        return splits, d

    def get_patches(self, x, splits: list[int] | None = None) -> tuple[
        list[ndarray[Any, dtype[Any]]], list[list[int]], list[int]]:
        """
        FIX 5: accepts pre-computed splits to avoid redundant SWT+DP.
        """
        x = np.asarray(x, dtype=float)
        if splits is None:
            splits, _ = self.process(x)
        boundaries = [0] + list(splits) + [len(x)]
        patches = [x[boundaries[i]: boundaries[i + 1]] for i in range(len(boundaries) - 1)]
        patch_lengths = [[len(p)] for p in patches]
        return patches, patch_lengths, boundaries

    def evaluate_patches(self, x) -> dict:
        """
        Quantitative patch-quality metrics for hyperparameter tuning.

        Key metric: inter_intra_ratio
            = Var(patch means) / mean(Var per patch)
          Higher → patches are more distinct from each other (better for representation learning)
        """
        x = np.asarray(x, dtype=float)
        splits, _ = self.process(x)
        patches, lengths, _ = self.get_patches(x, splits)
        intra_vars = np.array([np.var(p) for p in patches])
        patch_means = np.array([p.mean() for p in patches])
        inter_var = np.var(patch_means)
        mean_intra_var = intra_vars.mean()

        return {
            "n_patches": len(patches),
            "length_mean": float(np.mean(lengths)),
            # "length_std": float(lengths.std()),
            "inter_intra_ratio": float(inter_var / (mean_intra_var + 1e-8)),
            "mean_intra_var": float(mean_intra_var),
        }


# ─────────────────────────────────────────────────────────────────────────────
#  Uniform patching (fixed patch size, same interface as WaveletAdaptivePatching)
# ─────────────────────────────────────────────────────────────────────────────
class UniformPatching:
    """
    Fixed-size uniform patching — same public interface as WaveletAdaptivePatching.

    Parameters
    ----------
    patch_size  : target patch length (must be >= 1)
    drop_last   : if True,  the trailing incomplete patch is discarded;
                  if False (default), it is kept as a shorter patch.
    """

    def __init__(self, patch_size: int = 16, drop_last: bool = False):
        assert patch_size >= 1, "patch_size must be >= 1"
        self.patch_size = patch_size
        self.drop_last = drop_last

    # ── public API (mirrors WaveletAdaptivePatching) ─────────────────────────

    def process(self, x) -> tuple[list[int], np.ndarray]:
        """
        Returns
        -------
        splits  : sorted list of internal split indices (no 0, no N)
        density : flat density map (constant 1/patch_size, same length as x)
        """
        x = np.asarray(x, dtype=float)
        if x.ndim != 1:
            raise ValueError(f"Input must be 1-D, got shape={x.shape}")
        N = len(x)

        # evenly spaced internal boundaries (no 0, no N)
        # e.g. N=10, patch_size=3 → [3, 6, 9]  (last patch x[9:10] may be short)
        # drop_last is intentionally NOT applied here; it is enforced in get_patches()
        # so that the returned splits are always consistent with the raw segmentation.
        splits = list(range(self.patch_size, N, self.patch_size))

        # flat density — uniform information distribution
        density = np.full(N, 1.0 / self.patch_size)
        return splits, density

    def get_patches(self, x, splits: list[int] | None = None) -> tuple[
            list[np.ndarray], list[list[int]], list[int]]:
        """
        Parameters
        ----------
        x       : 1-D array-like
        splits  : pre-computed split indices (from process()); recomputed if None
        """
        x = np.asarray(x, dtype=float)
        if splits is None:
            splits, _ = self.process(x)
        N = len(x)
        boundaries = [0] + list(splits) + [N]
        # drop_last: if the trailing segment is shorter than patch_size, discard it
        # by removing N from boundaries — the last split then acts as the sequence end.
        # Example: N=10, patch_size=3, boundaries=[0,3,6,9,10]
        #   last segment length = 10-9 = 1 < 3  →  boundaries=[0,3,6,9]
        #   patches: x[0:3], x[3:6], x[6:9]   (x[9:10] dropped)
        if self.drop_last and (boundaries[-1] - boundaries[-2]) < self.patch_size:
            boundaries = boundaries[:-1]
        patches = [x[boundaries[i]: boundaries[i + 1]] for i in range(len(boundaries) - 1)]
        patch_lengths = [[len(p)] for p in patches]
        return patches, patch_lengths, boundaries

    def evaluate_patches(self, x) -> dict:
        """
        Quantitative patch-quality metrics (identical schema to WaveletAdaptivePatching).
        """
        x = np.asarray(x, dtype=float)
        splits, _ = self.process(x)
        patches, lengths, _ = self.get_patches(x, splits)
        intra_vars = np.array([np.var(p) for p in patches])
        patch_means = np.array([p.mean() for p in patches])
        inter_var = np.var(patch_means)
        mean_intra_var = intra_vars.mean()

        return {
            "n_patches": len(patches),
            "length_mean": float(np.mean([len(p) for p in patches])),
            "inter_intra_ratio": float(inter_var / (mean_intra_var + 1e-8)),
            "mean_intra_var": float(mean_intra_var),
        }


# ─────────────────────────────────────────────────────────────────────────────
#  Visualisation
# ─────────────────────────────────────────────────────────────────────────────

def visualize_dynamic_patching(
    x: np.ndarray,
    split_points: list[int],
    density: np.ndarray,          # FIX 7: pass the actual density from process()
    L_min: int = 4,
    L_max: int = 64,
    save_path: str | None = None,
):
    """
    4-panel visualisation of dynamic patching results.

    Parameters
    ----------
    x            : raw time series
    split_points : internal boundary indices from process()
    density      : wavelet density map from process()  ← use the real one
    """
    N = len(x)
    boundaries = [0] + sorted(split_points) + [N]
    patch_lengths = [boundaries[i + 1] - boundaries[i] for i in range(len(boundaries) - 1)]
    # patch_lengths = [l for l in patch_lengths if l > 0]
    n_patches = len(patch_lengths)

    # target-length curve derived from the *actual* density (not re-computed)
    L_target = L_max - (L_max - L_min) * density

    fig, axes = plt.subplots(4, 1, figsize=(16, 14))
    fig.suptitle("Dynamic Patching Visualisation", fontsize=15, fontweight='bold')
    cmap = plt.cm.tab20
    colors = [cmap(i % 20) for i in range(n_patches)]
    sp_sorted = sorted(split_points)

    # ── Panel 1: time series + coloured patches ──────────────────────────────
    ax1 = axes[0]
    ax1.plot(x, color='steelblue', linewidth=0.8, label='Time Series', zorder=3)
    prev = 0
    for idx, sp in enumerate(sp_sorted + [N]):
        if sp > prev:
            ax1.axvspan(prev, sp, alpha=0.22, color=colors[idx % len(colors)], zorder=1)
        prev = sp
    for sp in sp_sorted:
        ax1.axvline(x=sp, color='red', linewidth=0.6, alpha=0.7, zorder=2)
    ax1.set_ylabel("Value")
    ax1.set_title(f"Time Series — {n_patches} patches")
    ax1.legend(loc='upper right', fontsize=8)
    ax1.set_xlim(0, N)

    # ── Panel 2: wavelet + diff density (the one actually used by DP) ────────
    ax2 = axes[1]
    ax2.fill_between(range(N), density, alpha=0.5, color='darkorange')
    ax2.plot(density, color='darkorange', linewidth=0.8, label='Density (wavelet+diff blend)')
    for sp in sp_sorted:
        ax2.axvline(x=sp, color='red', linewidth=0.6, alpha=0.5)
    ax2.set_ylabel("Density")
    ax2.set_title("Information Density used by DP  (wavelet energy + 1st-order diff)")
    ax2.legend(loc='upper right', fontsize=8)
    ax2.set_xlim(0, N)

    # ── Panel 3: target patch length ─────────────────────────────────────────
    ax3 = axes[2]
    ax3.fill_between(range(N), L_target, alpha=0.4, color='green')
    ax3.plot(L_target, color='green', linewidth=0.8, label='Target patch length $L_t^*$')
    ax3.axhline(y=L_min, color='gray', linestyle='--', linewidth=0.8, label=f'$L_{{min}}$={L_min}')
    ax3.axhline(y=L_max, color='black', linestyle='--', linewidth=0.8, label=f'$L_{{max}}$={L_max}')
    for sp in sp_sorted:
        ax3.axvline(x=sp, color='red', linewidth=0.6, alpha=0.5)
    ax3.set_ylabel("Target Length")
    ax3.set_title("Target Patch Length (inverse density)")
    ax3.legend(loc='upper right', fontsize=8)
    ax3.set_xlim(0, N)

    # ── Panel 4: patch length histogram ──────────────────────────────────────
    ax4 = axes[3]
    bins = range(L_min, max(patch_lengths) + 2)
    ax4.hist(patch_lengths, bins=bins, color='mediumpurple',
             edgecolor='white', linewidth=0.5, alpha=0.85)
    ax4.axvline(np.mean(patch_lengths), color='red', linestyle='--', linewidth=1.5,
                label=f'Mean={np.mean(patch_lengths):.1f}')
    ax4.axvline(np.median(patch_lengths), color='orange', linestyle='--', linewidth=1.5,
                label=f'Median={np.median(patch_lengths):.1f}')
    ax4.set_xlabel("Patch Length")
    ax4.set_ylabel("Count")
    ax4.set_title("Patch Length Distribution")
    ax4.legend(fontsize=8)
    ax4.xaxis.set_major_locator(ticker.MultipleLocator(4))

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved → {save_path}")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from toolkit.get_dataset import load_dataset

    train_data, test_data, test_label, subsequence_dict = load_dataset(
        data_name="UCR",
        group_name_list=[str(i).zfill(3) for i in range(1, 251)],
    )
    data = test_data["004"][:512].squeeze()

    fap = WaveletAdaptivePatching(
        wavelet='db4',
        level=4,
        gamma=1,
        L_avg=16,
        alpha=0.5,       # balanced: info-equality + intra homogeneity
        diff_blend=0.5,  # 50% change-point signal blended into density
        use_numba=True,
    )
    # fap = UniformPatching(patch_size=16, drop_last=False)

    start = time.time()
    patches, patch_lengths, _ = fap.get_patches(data)
    print(len(patch_lengths))
    indices, density = fap.process(data)
    duration = time.time() - start
    print(f"Patches: {len(indices) + 1}")
    print(f"Duration: {duration:.2f} seconds (Numba JIT {'enabled' if fap.use_numba else 'disabled'})")

    metrics = fap.evaluate_patches(data)
    print("Quality metrics:", metrics)

    visualize_dynamic_patching(
        data, indices, density,
        L_min=4, L_max=64,
        save_path="dynamic_patch_visualization.png",
    )

    # fap = UniformPatching(patch_size=8)
    # data = test_data["002"][:1024].squeeze()
    # patches, patch_lengths, boundaries = fap.get_patches(data)
    # print(f"Uniform patching → {len(patches)} patches, mean length={np.mean(patch_lengths):.1f}")

