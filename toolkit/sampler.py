import abc
from typing import Union
import numpy as np
import torch
import tqdm


class IdentitySampler:
    def run(
        self, features: Union[torch.Tensor, np.ndarray]
    ) -> Union[torch.Tensor, np.ndarray]:
        return features


class BaseSampler(abc.ABC):
    def __init__(self, percentage: float):
        if not 0 < percentage <= 1:
            raise ValueError("Percentage value not in (0, 1).")
        self.percentage = percentage

    @abc.abstractmethod
    def run(
        self, features: Union[torch.Tensor, np.ndarray]
    ) -> Union[torch.Tensor, np.ndarray]:
        pass

    def _store_type(self, features: Union[torch.Tensor, np.ndarray]) -> None:
        self.features_is_numpy = isinstance(features, np.ndarray)
        if not self.features_is_numpy:
            self.features_device = features.device

    def _restore_type(self, features: torch.Tensor) -> Union[torch.Tensor, np.ndarray]:
        if self.features_is_numpy:
            return features.cpu().numpy()
        return features.to(self.features_device)


class GreedyCoresetSampler(BaseSampler):
    def __init__(
        self,
        percentage: float,
        device: torch.device,
        dimension_to_project_features_to=128,
    ):
        """Greedy Coreset sampling base class."""
        super().__init__(percentage)

        self.device = device
        self.dimension_to_project_features_to = dimension_to_project_features_to

    def _reduce_features(self, features):
        if features.shape[1] == self.dimension_to_project_features_to:
            return features
        mapper = torch.nn.Linear(
            features.shape[1], self.dimension_to_project_features_to, bias=False
        )
        _ = mapper.to(self.device)
        features = features.to(self.device)
        return mapper(features)

    def run(
        self, features: Union[torch.Tensor, np.ndarray]
    ) -> Union[torch.Tensor, np.ndarray]:
        """Subsamples features using Greedy Coreset.

        Args:
            features: [N x D]
        """
        if self.percentage == 1:
            return features
        self._store_type(features)
        if isinstance(features, np.ndarray):
            features = torch.from_numpy(features)
        reduced = self._reduce_features(features)
        indices = self._compute_greedy_coreset_indices(reduced.detach())
        return self._restore_type(features[indices])

    @staticmethod
    def _compute_batchwise_differences(
        matrix_a: torch.Tensor, matrix_b: torch.Tensor
    ) -> torch.Tensor:
        """Computes batchwise Euclidean distances using PyTorch."""
        a_times_a = matrix_a.unsqueeze(1).bmm(matrix_a.unsqueeze(2)).reshape(-1, 1)
        b_times_b = matrix_b.unsqueeze(1).bmm(matrix_b.unsqueeze(2)).reshape(1, -1)
        a_times_b = matrix_a.mm(matrix_b.T)

        return (-2 * a_times_b + a_times_a + b_times_b).clamp(0, None).sqrt()

    def _compute_greedy_coreset_indices(self, features: torch.Tensor) -> np.ndarray:
        """Runs iterative greedy coreset selection.

        Args:
            features: [NxD] input feature bank to sample.
        """
        distance_matrix = self._compute_batchwise_differences(features, features)
        coreset_anchor_distances = torch.norm(distance_matrix, dim=1)

        coreset_indices = []
        num_coreset_samples = int(len(features) * self.percentage)

        for _ in range(num_coreset_samples):
            select_idx = torch.argmax(coreset_anchor_distances).item()
            coreset_indices.append(select_idx)

            coreset_select_distance = distance_matrix[
                :, select_idx : select_idx + 1  # noqa E203
            ]
            coreset_anchor_distances = torch.cat(
                [coreset_anchor_distances.unsqueeze(-1), coreset_select_distance], dim=1
            )
            coreset_anchor_distances = torch.min(coreset_anchor_distances, dim=1).values

        return np.array(coreset_indices)


class ApproximateGreedyCoresetSampler(GreedyCoresetSampler):
    def __init__(
        self,
        percentage: float,
        device: torch.device,
        number_of_starting_points: int = 1024,
        dimension_to_project_features_to: int = 128,
        layer_hint: str = "",
    ):
        """Approximate Greedy Coreset sampling base class."""
        self.number_of_starting_points = number_of_starting_points
        self.layer_hint = layer_hint
        super().__init__(percentage, device, dimension_to_project_features_to)

    def _compute_greedy_coreset_indices(self, features: torch.Tensor) -> np.ndarray:
        """Runs approximate iterative greedy coreset selection (optimised).

        This greedy coreset implementation does not require computation of the
        full N x N distance matrix and thus requires a lot less memory.

        Key optimisations over the naive approach:
        1. Pre-compute squared L2 norms once and reuse in every iteration,
           leveraging the identity ||a-b||² = ||a||² - 2<a,b> + ||b||².
        2. Replace broadcast-subtraction + norm (which allocates an [N,D]
           temporary tensor each iteration) with a single BLAS gemv call
           `features.mv(selected)` that produces an [N] result directly.
        3. Operate entirely in squared-distance space.  For non-negative
           values, argmax(d²) = argmax(d) and min(d₁²,d₂²) = (min(d₁,d₂))²,
           so the selected indices are identical while all sqrt calls are
           eliminated (saves N sqrt operations per iteration).
        4. Initialisation also uses pre-computed norms + mm instead of the
           bmm-based _compute_batchwise_differences, avoiding redundant work.

        Args:
            features: [NxD] input feature bank to sample, on self.device.
        """
        N = len(features)
        number_of_starting_points = np.clip(self.number_of_starting_points, None, N)
        start_points = np.random.choice(
            N, number_of_starting_points, replace=False
        ).tolist()

        # Pre-compute squared L2 norms for ALL features once — reused every iter.
        # Shape: [N]
        features_norm_sq = (features * features).sum(dim=1)

        # --- Initialise anchor distances (squared) from random starting points ---
        # Avoid _compute_batchwise_differences (bmm-based norms) — use mm + norms.
        start_norm_sq = features_norm_sq[start_points]           # [K]
        dot_init = features.mm(features[start_points].T)         # [N, K]
        dist_sq_init = (
            features_norm_sq.unsqueeze(1) - 2.0 * dot_init + start_norm_sq
        ).clamp_(0)                                              # [N, K], in-place clamp
        # Mean of squared distances as initial anchor estimate [N]
        approx_anchor_dists_sq = dist_sq_init.mean(dim=1)

        num_coreset_samples = int(N * self.percentage)
        coreset_indices = np.empty(num_coreset_samples, dtype=np.int64)

        desc = f"Subsampling layer {self.layer_hint}..." if self.layer_hint else "Subsampling..."
        with torch.no_grad():
            for i in tqdm.tqdm(
                range(num_coreset_samples), desc=desc, position=2, leave=True, miniters=50
            ):
                select_idx = torch.argmax(approx_anchor_dists_sq).item()
                coreset_indices[i] = select_idx

                # ||f_i - f_s||² = ||f_i||² - 2·<f_i, f_s> + ||f_s||²
                # mv is BLAS gemv: [N,D]·[D] → [N], zero large temp allocation.
                dot = features.mv(features[select_idx])          # [N]
                new_dist_sq = (
                    features_norm_sq - 2.0 * dot + features_norm_sq[select_idx]
                ).clamp_(0)                                      # in-place clamp

                # argmax and minimum are both monotone for non-negative values,
                # so working with d² gives identical index selection to using d.
                approx_anchor_dists_sq = torch.minimum(approx_anchor_dists_sq, new_dist_sq)

        return coreset_indices


class RandomSampler(BaseSampler):
    def __init__(self, percentage: float):
        super().__init__(percentage)

    def run(
        self, features: Union[torch.Tensor, np.ndarray]
    ) -> Union[torch.Tensor, np.ndarray]:
        """Randomly samples input feature collection.

        Args:
            features: [N x D]
        """
        num_random_samples = int(len(features) * self.percentage)
        subset_indices = np.random.choice(
            len(features), num_random_samples, replace=False
        )
        subset_indices = np.array(subset_indices)
        return features[subset_indices]


class BatchGreedyApproximateGreedyCoresetSampler(GreedyCoresetSampler):
    """BatchGreedy 优化版：用批量 gemm 替代逐点 gemv，减少 Python 迭代轮数。

    核心改动
    --------
    原始版每轮迭代：
        select 1 点  ->  1 次 gemv [N,D]·[D]->[N]  ->  更新 anchor_dists

    优化版每轮迭代：
        select K 候选  ->  1 次 gemm [N,D]·[D,K]->[N,K]  ->  模拟串行贪心更新

    迭代轮数从 M 降至 ceil(M/K)，而 gemm 的多线程效率（BLAS Level-3）
    远高于 K 次独立的 gemv（BLAS Level-2），整体吞吐量大幅提升。

    batch 内部模拟串行贪心
    ----------------------
    取 top-K 候选后，在 batch 内按模拟贪心顺序依次"激活"每个候选点：
    激活第 j 个候选前，先用前 j-1 个已选点的距离列更新局部 anchor_dists，
    再从剩余候选中选距离最大的点。这保证了与逐点贪心高度一致的选点顺序，
    质量损失仅来自 top-K 候选集合的截断（K<<N，影响可忽略）。

    参数
    ----
    batch_k : int | None
        每轮 gemm 处理的候选点数。
        - 过小（=1）退化为原始版。
        - 过大导致单次 gemm 矩阵过宽，内存带宽成为新瓶颈。
        - 推荐范围：32~256，内存充足时可取 128。
        - None 时根据 CPU 核心数自动推断。
    """

    def __init__(
        self,
        percentage: float,
        device: torch.device,
        number_of_starting_points: int = 1024,
        dimension_to_project_features_to: int = 128,
        layer_hint: str = "",
        batch_k: int | None = None,
    ):
        self.number_of_starting_points = number_of_starting_points
        self.layer_hint = layer_hint
        self._batch_k   = batch_k
        super().__init__(percentage, device, dimension_to_project_features_to)

    # 改动点：自动推断 batch_k
    def _resolve_batch_k(self, num_coreset_samples: int) -> int:
        if self._batch_k is not None:
            return max(1, self._batch_k)
        # 经验规则：让 gemm 的列数约等于 CPU 逻辑核心数的 4 倍，
        # 保证每个核心有足够的列并行度，同时不让单次 gemm 过宽。
        n_threads = torch.get_num_threads()
        k = max(16, n_threads * 4)
        # 不超过总样本数的 1/4，避免 batch 内模拟贪心退化
        k = min(k, max(1, num_coreset_samples // 4))
        return k

    def _compute_greedy_coreset_indices(self, features: torch.Tensor) -> np.ndarray:
        N, D = features.shape

        if not features.is_contiguous():
            features = features.contiguous()

        # 改动点：预计算全量平方范数，整个采样过程复用
        features_norm_sq = torch.einsum("nd,nd->n", features, features)  # [N]

        # 初始化 anchor distances（与原始版逻辑相同）
        number_of_starting_points = np.clip(self.number_of_starting_points, None, N)
        start_points  = np.random.choice(N, number_of_starting_points, replace=False).tolist()
        start_feats   = features[start_points]           # [K0, D]
        start_norm_sq = features_norm_sq[start_points]  # [K0]

        dot_init     = features.mm(start_feats.T)        # [N, K0]
        dist_sq_init = (
            features_norm_sq.unsqueeze(1) - 2.0 * dot_init + start_norm_sq
        ).clamp_(0)
        approx_anchor_dists_sq = dist_sq_init.mean(dim=1)  # [N]

        num_coreset_samples = int(N * self.percentage)
        # 改动点：解析实际 batch_k
        batch_k         = self._resolve_batch_k(num_coreset_samples)
        coreset_indices = np.empty(num_coreset_samples, dtype=np.int64)

        # 改动点：预分配 gemm 输出缓冲 [N, batch_k]，整个采样过程复用
        # 内存充足时一次性分配，避免循环内重复 malloc
        dot_batch_buf = torch.empty(N, batch_k, dtype=features.dtype)

        desc = f"[BatchGreedy] {self.layer_hint or 'Subsampling'}..."
        filled = 0  # 已填入 coreset_indices 的数量

        with torch.no_grad():
            pbar = tqdm.tqdm(
                total=num_coreset_samples, desc=desc,
                position=0, leave=True, miniters=50,
            )
            while filled < num_coreset_samples:
                # 本轮实际处理的候选点数（最后一批可能不足 batch_k）
                this_k = min(batch_k, num_coreset_samples - filled)

                # ── Step 1：从当前 anchor distances 取 top-K 候选 ──────────
                # 改动点：topk 替代 argmax，一次获取 K 个候选
                # largest=True 取距离最大的 K 个点（最需要被覆盖的点）
                _, top_k_indices = torch.topk(
                    approx_anchor_dists_sq, this_k, largest=True, sorted=True,
                )                                        # [this_k]
                top_k_indices_list = top_k_indices.tolist()

                # ── Step 2：批量 gemm [N,D]·[D,K]->[N,K] ─────────────────
                # 改动点：单次 gemm 替代 this_k 次 gemv
                # BLAS Level-3 gemm 多线程效率远高于 Level-2 gemv
                batch_anchors = features[top_k_indices_list]   # [this_k, D]
                if not batch_anchors.is_contiguous():
                    batch_anchors = batch_anchors.contiguous()
                torch.mm(
                    features, batch_anchors.T,
                    out=dot_batch_buf[:, :this_k],
                )                                        # [N, this_k]

                # ── Step 3：batch 内模拟串行贪心 ──────────────────────────
                # 改动点：维护局部 anchor distances，在 batch 内按贪心顺序
                # 依次激活候选点，保证每个激活点都是"当前局部最远点"
                local_anchor       = approx_anchor_dists_sq.clone()  # [N]
                activated_in_batch = []   # 记录已激活的候选在 top_k 中的下标

                for j in range(this_k):
                    # 从未激活的候选中找出局部最远点
                    # 注：候选只有 this_k 个，Python 层循环代价可忽略
                    best_j, best_dist = None, -1.0
                    for cand_j, global_idx in enumerate(top_k_indices_list):
                        if cand_j in activated_in_batch:
                            continue
                        d = local_anchor[global_idx].item()
                        if d > best_dist:
                            best_dist, best_j = d, cand_j

                    if best_j is None:
                        break

                    # 激活 best_j 对应的候选点，写入结果
                    activated_in_batch.append(best_j)
                    selected_global_idx     = top_k_indices_list[best_j]
                    coreset_indices[filled] = selected_global_idx
                    filled += 1

                    # 改动点：直接取 gemm 预计算列，无需重新计算 dot product
                    dot_col     = dot_batch_buf[:, best_j]          # [N]
                    new_dist_sq = (
                        features_norm_sq
                        - 2.0 * dot_col
                        + features_norm_sq[selected_global_idx]
                    ).clamp_(0)

                    # 更新局部 anchor，影响 batch 内后续候选的贪心选择
                    torch.minimum(local_anchor, new_dist_sq, out=local_anchor)

                # ── Step 4：批次结束，同步全局 anchor ────────────────────
                # 改动点：批次内所有点选完后统一同步，减少全局写操作次数
                torch.minimum(
                    approx_anchor_dists_sq, local_anchor,
                    out=approx_anchor_dists_sq,
                )

                pbar.update(len(activated_in_batch))

            pbar.close()

        return coreset_indices[:filled]
