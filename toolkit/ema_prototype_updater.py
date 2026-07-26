# -*- coding: utf-8 -*-
"""
toolkit/ema_prototype_updater.py
---------------------------------
测试推理阶段的 EMA 原型动态更新模块。

两种调用路径：
  Path B（批后单次，sub_batch_size=None）：
    直接调用 step(full_batch)
      └─ 阶段一：_compute_thresholds()  全 batch 计算 per-layer 距离阈值
      └─ 阶段二：内部单次 EMA 更新（无子批拆分）

  Path A（子批序贯，sub_batch_size 已设置）：
    外部子批循环由 detection 代码负责，分两步调用：
      1. thresholds = updater.compute_thresholds(full_batch)  # 全 batch 只算一次
      2. for sub_batch:
             prototypes = updater.step_with_threshold(sub_batch, thresholds)

    这样保证：
      - threshold 基于全 batch 距离分布，统计稳定
      - 每个子批的 EMA 更新使用「当前最新原型」，后续子批打分受益于前序更新

更新公式（对每层 l、每个原型 k）：
  threshold[l] = drift_ratio 分位点距离（基于全 batch valid patch 统计）
  drift_patches = {patch | dist(patch, prototype) > threshold[l]}
  P[l,k] ← (1-m) * P[l,k] + m * mean(drift_patches matched to k)
  若本子批无 drift patch 匹配到 k，则 P[l,k] 保持不变。

设计原则：
  - 低耦合：独立模块，不修改任何 DataLoader / Patching / Coreset 训练逻辑
  - 纯原地更新：self.prototypes 引用不变，外部变量自动感知最新值
  - 全向量化：scatter_add_ 实现，无 Python 层面的 K / B / N 循环
  - 兼容原始推理路径：仅在 enable_dynamic_update=True 时才实例化和调用
"""

import numpy as np
import torch
import logging
from typing import Union, Optional, List

logger = logging.getLogger(__name__)


class EMAPrototypeUpdater:
    """
    基于 EMA 的测试时原型漂移适应器（全 batch 阈值 + 子批更新）。

    Args:
        prototypes     : 初始原型张量 [n_layers, K, D]，由 Compression.compress() 生成。
                         本类持有其引用并原地更新，调用方持有的变量同步生效。
        momentum       : EMA 动量 m，取值 (0, 1)，固定值。m 越小漂移越慢（推荐 0.01~0.05）。
        device         : 运算设备，默认与 prototypes 一致。
        drift_ratio    : 漂移 patch 保留比例，取值 (0, 1]。
                         基于全 batch 距离分布，保留最远 drift_ratio 比例的 patch 参与 EMA。
                         设为 1.0 时全量 patch 参与更新（退化为原始行为）。
    """

    def __init__(
        self,
        prototypes: torch.Tensor,
        momentum: float = 0.03,
        device: Union[str, torch.device, None] = None,
        drift_ratio: float = 0.3,
    ):
        assert 0 < momentum < 1, f"momentum 必须在 (0,1) 之间，当前值: {momentum}"
        assert (
            0 < drift_ratio <= 1.0
        ), f"drift_ratio 必须在 (0,1] 之间，当前值: {drift_ratio}"

        target_device = device if device is not None else prototypes.device
        moved = prototypes.to(target_device)

        if moved.data_ptr() != prototypes.data_ptr():
            logger.warning(
                f"[EMAUpdater] prototypes 从 {prototypes.device} 迁移到 {target_device}。"
                f"外部 prototypes 变量与内部 self.prototypes 已断开引用，"
                f"请确保每 batch 后用 prototypes = ema_updater.step(...) 重新赋值。"
            )

        self.device = target_device
        self.prototypes = moved
        self.momentum = momentum
        self.drift_ratio = drift_ratio
        self._step_count = 0  # 累计子批更新次数
        self._batch_count = 0  # 累计 outer batch 次数（仅 step() 路径计入）
        self._snapshot: Optional[torch.Tensor] = None

        n_layers, K, D = self.prototypes.shape
        logger.info(
            f"[EMAUpdater] 初始化完成 | n_layers={n_layers}, K={K}, D={D}, "
            f"momentum={momentum}, drift_ratio={drift_ratio:.0%}, device={self.device}"
        )

    # ------------------------------------------------------------------ #
    #  全 batch 距离阈值计算（私有实现，公开接口见 compute_thresholds）
    # ------------------------------------------------------------------ #

    def _compute_thresholds(
        self,
        query_features: np.ndarray,  # [n_layers, B, N, D]
        matched_proto_indices: np.ndarray,  # [n_layers, B, N]  int64
        valid_mask: np.ndarray,  # [B, N]            bool
    ) -> List[Optional[float]]:
        """
        基于全 batch 的 valid patch 距离分布，计算每层的漂移阈值。

        对每层 l：
          1. 取全 batch 所有 valid patch 到其匹配原型的 L2 距离
          2. 取第 (1 - drift_ratio) 分位点：距离 > threshold[l] 的 patch 为漂移点

        注意：此方法只读，不修改 self.prototypes。

        Args:
            query_features        : [n_layers, B, N, D]  numpy float32，全 batch
            matched_proto_indices : [n_layers, B, N]      numpy int64，  全 batch 原型匹配结果
            valid_mask            : [B, N]                numpy bool

        Returns:
            thresholds : List[Optional[float]]，长度 n_layers。
                         None 表示该层全 batch 内无 valid patch，子批跳过更新。
        """
        n_layers, B, N, D = query_features.shape
        vm_flat = torch.from_numpy(valid_mask.reshape(-1).astype(np.bool_)).to(
            self.device
        )
        thresholds: List[Optional[float]] = []

        with torch.no_grad():
            for l in range(n_layers):
                qf = torch.from_numpy(
                    query_features[l].reshape(-1, D).astype(np.float32)
                ).to(
                    self.device
                )  # [B*N, D]

                mi = torch.from_numpy(
                    matched_proto_indices[l].reshape(-1).astype(np.int64)
                ).to(
                    self.device
                )  # [B*N]

                valid_qf = qf[vm_flat]
                valid_mi = mi[vm_flat]

                if valid_qf.shape[0] == 0:
                    thresholds.append(None)
                    continue

                dists = (valid_qf - self.prototypes[l][valid_mi]).norm(
                    dim=-1
                )  # [n_valid]
                q = torch.quantile(dists, 1.0 - self.drift_ratio)
                thresholds.append(q.item())

        return thresholds

    # ------------------------------------------------------------------ #
    #  公开接口：供外部子批循环（Path A）在循环前调用一次
    # ------------------------------------------------------------------ #

    def compute_thresholds(
        self,
        query_features: np.ndarray,  # [n_layers, B, N, D]  全 batch
        matched_proto_indices: np.ndarray,  # [n_layers, B, N]      全 batch 匹配结果
        valid_mask: np.ndarray,  # [B, N]
    ) -> List[Optional[float]]:
        """
        基于全 batch 距离分布计算 per-layer 漂移阈值（只读，不修改原型）。

        Path A 调用模式：
            _, mi_full    = self._match_sub_batch(query_tensor, prototypes)  # 全 batch 匹配
            thresholds    = ema_updater.compute_thresholds(query_np, mi_full, valid_mask)
            for sub_batch:
                prototypes = ema_updater.step_with_threshold(..., thresholds)
        """
        return self._compute_thresholds(
            query_features, matched_proto_indices, valid_mask
        )

    # ------------------------------------------------------------------ #
    #  内部 EMA 更新核心（被 step 和 step_with_threshold 复用）
    # ------------------------------------------------------------------ #

    def _ema_update(
        self,
        query_features: np.ndarray,  # [n_layers, B_sub, N, D]
        matched_proto_indices: np.ndarray,  # [n_layers, B_sub, N]
        valid_mask: np.ndarray,  # [B_sub, N]
        thresholds: List[Optional[float]],  # per-layer 阈值
    ):
        """
        单次子批 EMA 更新（被 step / step_with_threshold 共用的底层实现）。

        流程（每层 l）：
          1. valid_mask 过滤 padding patch
          2. 距离 > threshold[l] 的 patch 为 drift patch
          3. scatter_add_ 累计 drift patch 嵌入均值
          4. has_match 门控 EMA 原地更新

        Returns:
            delta_norms    : List[float]  每层 delta L2 norm（用于外层日志）
            updated_counts : List[int]   每层更新的原型数
            keep_ratios    : List[float] 每层 drift patch 保留率
        """
        n_layers, B_sub, N, D = query_features.shape
        K = self.prototypes.shape[1]

        vm_flat = torch.from_numpy(valid_mask.reshape(-1).astype(np.bool_)).to(
            self.device
        )  # [B_sub*N]

        delta_norms, updated_counts, keep_ratios = [], [], []

        with torch.no_grad():
            for l in range(n_layers):
                if thresholds[l] is None:
                    delta_norms.append(0.0)
                    updated_counts.append(0)
                    keep_ratios.append(0.0)
                    continue

                qf = torch.from_numpy(
                    query_features[l].reshape(-1, D).astype(np.float32)
                ).to(
                    self.device
                )  # [B_sub*N, D]

                mi = torch.from_numpy(
                    matched_proto_indices[l].reshape(-1).astype(np.int64)
                ).to(
                    self.device
                )  # [B_sub*N]

                # ---- step 1: 去除 padding patch ----
                valid_qf = qf[vm_flat]
                valid_mi = mi[vm_flat]
                n_valid = valid_qf.shape[0]

                if n_valid == 0:
                    delta_norms.append(0.0)
                    updated_counts.append(0)
                    keep_ratios.append(0.0)
                    continue

                # ---- step 2: 全 batch 阈值过滤漂移 patch ----
                dists = (valid_qf - self.prototypes[l][valid_mi]).norm(dim=-1)
                drift_mask = dists > thresholds[l]

                drift_qf = valid_qf[drift_mask]
                drift_mi = valid_mi[drift_mask]
                n_drift = drift_qf.shape[0]
                keep_ratios.append(n_drift / n_valid)

                if n_drift == 0:
                    delta_norms.append(0.0)
                    updated_counts.append(0)
                    continue

                # ---- step 3: scatter_add_ 累计漂移 patch 贡献 ----
                proto_sum = torch.zeros(K, D, device=self.device, dtype=torch.float32)
                proto_count = torch.zeros(K, device=self.device, dtype=torch.float32)

                proto_sum.scatter_add_(0, drift_mi.unsqueeze(1).expand(-1, D), drift_qf)
                proto_count.scatter_add_(
                    0, drift_mi, torch.ones(n_drift, device=self.device)
                )

                # ---- step 4: 门控 EMA 原地更新 ----
                has_match = (proto_count > 0).float().unsqueeze(1)
                proto_mean = proto_sum / proto_count.clamp(min=1).unsqueeze(1)

                delta = self.momentum * (proto_mean - self.prototypes[l]) * has_match
                self.prototypes[l].add_(delta)

                delta_norms.append(delta.norm().item())
                updated_counts.append(int(has_match.squeeze(1).sum().item()))

        return delta_norms, updated_counts, keep_ratios

    # ------------------------------------------------------------------ #
    #  Path B 接口：step()  —  全 batch 两阶段更新
    # ------------------------------------------------------------------ #

    def step(
        self,
        query_features: np.ndarray,  # [n_layers, B, N, D]
        matched_proto_indices: np.ndarray,  # [n_layers, B, N]  int64
        valid_mask: np.ndarray,  # [B, N]            bool
    ) -> torch.Tensor:
        """
        Path B 调用入口（sub_batch_size=None，批后单次更新）。

        两阶段：
          阶段一：_compute_thresholds() 基于全 batch 计算 per-layer 距离阈值
          阶段二：_ema_update() 对整个 batch 执行一次 EMA 更新

        Args:
            query_features        : [n_layers, B, N, D]  numpy float32
            matched_proto_indices : [n_layers, B, N]      numpy int64
            valid_mask            : [B, N]                numpy bool

        Returns:
            self.prototypes : 更新后的原型张量 [n_layers, K, D]
        """
        K = self.prototypes.shape[1]

        # 阶段一：全 batch 计算阈值
        thresholds = self._compute_thresholds(
            query_features, matched_proto_indices, valid_mask
        )

        # 阶段二：整 batch 单次 EMA 更新
        delta_norms, updated_counts, keep_ratios = self._ema_update(
            query_features,
            matched_proto_indices,
            valid_mask,
            thresholds,
        )

        self._step_count += 1
        self._batch_count += 1

        avg_updated = np.mean(updated_counts) if updated_counts else 0
        avg_delta = np.mean(delta_norms) if delta_norms else 0.0
        max_delta = np.max(delta_norms) if delta_norms else 0.0
        avg_keep = np.mean(keep_ratios) if keep_ratios else 0.0
        thr_str = " ".join(
            f"L{i}={v:.4f}" if v is not None else f"L{i}=N/A"
            for i, v in enumerate(thresholds)
        )
        # logger.info(
        #     f"[EMAUpdater] batch={self._batch_count:4d} cumulative_steps={self._step_count} | "
        #     f"avg_updated={avg_updated:.1f}/{K} ({100*avg_updated/K:.1f}%) | "
        #     f"drift_keep={100*avg_keep:.1f}% | "
        #     f"avg_delta={avg_delta:.6f} | max_delta={max_delta:.6f} | "
        #     f"thresholds=[{thr_str}]"
        # )

        return self.prototypes

    # ------------------------------------------------------------------ #
    #  Path A 接口：step_with_threshold()  —  子批更新，阈值外部预计算
    # ------------------------------------------------------------------ #

    def step_with_threshold(
        self,
        query_features: np.ndarray,  # [n_layers, B_sub, N, D]  子批切片
        matched_proto_indices: np.ndarray,  # [n_layers, B_sub, N]      子批切片
        valid_mask: np.ndarray,  # [B_sub, N]
        thresholds: List[
            Optional[float]
        ],  # 由 compute_thresholds() 预先算好（全 batch 粒度）
    ) -> torch.Tensor:
        """
        Path A 调用入口（子批序贯更新）。

        阈值由外部 compute_thresholds() 在子批循环前基于全 batch 计算一次后传入，
        保证 drift 判断的统计稳定性，同时每个子批的 EMA 更新使用「当前最新原型」，
        后续子批打分受益于前序子批的原型更新。

        Args:
            query_features        : [n_layers, B_sub, N, D]  numpy float32，子批切片
            matched_proto_indices : [n_layers, B_sub, N]      numpy int64，  子批切片
            valid_mask            : [B_sub, N]                numpy bool，    子批切片
            thresholds            : per-layer 距离阈值，由 compute_thresholds() 返回

        Returns:
            self.prototypes : 更新后的原型张量 [n_layers, K, D]
        """
        K = self.prototypes.shape[1]

        delta_norms, updated_counts, keep_ratios = self._ema_update(
            query_features,
            matched_proto_indices,
            valid_mask,
            thresholds,
        )

        self._step_count += 1

        avg_updated = np.mean(updated_counts) if updated_counts else 0
        avg_delta = np.mean(delta_norms) if delta_norms else 0.0
        avg_keep = np.mean(keep_ratios) if keep_ratios else 0.0
        # logger.info(
        #     f"[EMAUpdater] sub_step={self._step_count} | "
        #     f"avg_updated={avg_updated:.1f}/{K} ({100*avg_updated/K:.1f}%) | "
        #     f"drift_keep={100*avg_keep:.1f}% | avg_delta={avg_delta:.6f}"
        # )

        return self.prototypes

    # ------------------------------------------------------------------ #
    #  漂移快照接口
    # ------------------------------------------------------------------ #

    def snapshot(self):
        """保存当前原型克隆快照，推荐在每个 group 推理开始前调用。"""
        self._snapshot = self.prototypes.clone()
        logger.info(
            f"[EMAUpdater] 快照已保存 | "
            f"prototypes shape={list(self.prototypes.shape)} | "
            f"norm_mean={self.prototypes.norm(dim=-1).mean().item():.4f}"
        )

    def compare_snapshot(self) -> dict:
        """
        与上次 snapshot() 对比，返回漂移统计字典。
        推荐在每个 group 所有 batch 推理完毕后调用。
        """
        if self._snapshot is None:
            logger.warning("[EMAUpdater] 尚未调用 snapshot()，无法对比漂移。")
            return {}

        with torch.no_grad():
            proto_drift = (self.prototypes - self._snapshot).norm(
                dim=-1
            )  # [n_layers, K]
            mean_drift = proto_drift.mean().item()
            max_drift = proto_drift.max().item()
            changed_ratio = (proto_drift > 1e-6).float().mean().item()
            per_layer_drift = proto_drift.mean(dim=-1).cpu().tolist()

        stats = {
            "mean_drift": mean_drift,
            "max_drift": max_drift,
            "changed_ratio": changed_ratio,
            "total_steps": self._step_count,
            "per_layer_drift": per_layer_drift,
        }

        layer_str = ", ".join(f"L{i}={v:.4f}" for i, v in enumerate(per_layer_drift))
        updated_flag = (
            "✓ 原型已更新" if mean_drift > 1e-6 else "✗ 原型未发生变化（请检查配置）"
        )
        logger.info(
            f"[EMAUpdater] 漂移统计 [{updated_flag}] | "
            f"mean_drift={mean_drift:.6f} | max_drift={max_drift:.6f} | "
            f"changed_protos={100*changed_ratio:.1f}% | total_steps={self._step_count} | "
            f"per_layer=[{layer_str}]"
        )
        return stats

    # ------------------------------------------------------------------ #
    #  辅助接口
    # ------------------------------------------------------------------ #

    def get_prototypes(self) -> torch.Tensor:
        """返回当前最新原型张量（与 self.prototypes 为同一引用）。"""
        return self.prototypes

    def get_update_count(self) -> int:
        """返回累计 step 次数。"""
        return self._step_count

    def reset(self, prototypes: torch.Tensor):
        """重置为新的初始原型（跨 group 推理时调用）。"""
        self.prototypes = prototypes.to(self.device)
        self._step_count = 0
        self._batch_count = 0
        self._snapshot = None


class MetaEMAPrototypeUpdater:
    """
    MetaDetection 测试时原型更新器。

    更新规则：
      1. 用 recon_score 的全 batch 分位数作为每层 drift 阈值。
      2. 仅对 drift patch 做更新。
      3. update_mode="soft" 时按 attn_weights 对 query 特征做 soft assignment 聚合；
         update_mode="top1" 时仅按 top1_indices 硬分配到注意力最大的 prototype。
      4. 对每个 prototype 做门控 EMA 原地更新。
    """

    def __init__(
        self,
        prototypes: torch.Tensor,
        momentum: float = 0.03,
        device: Union[str, torch.device, None] = None,
        drift_ratio: float = 0.3,
        update_mode: str = "soft",
    ):
        assert 0 < momentum < 1, f"momentum 必须在 (0,1) 之间，当前值: {momentum}"
        assert (
            0 < drift_ratio <= 1.0
        ), f"drift_ratio 必须在 (0,1] 之间，当前值: {drift_ratio}"
        assert update_mode in {
            "soft",
            "top1",
        }, f"update_mode 必须是 'soft' 或 'top1'，当前值: {update_mode}"

        target_device = device if device is not None else prototypes.device
        moved = prototypes.to(target_device)

        if moved.data_ptr() != prototypes.data_ptr():
            logger.warning(
                f"[MetaEMAUpdater] prototypes 从 {prototypes.device} 迁移到 {target_device}。"
                f"外部 prototypes 变量与内部 self.prototypes 已断开引用，"
                f"请确保每 batch 后用 prototypes = meta_ema_updater.step(...) 重新赋值。"
            )

        self.device = target_device
        self.prototypes = moved
        self.momentum = momentum
        self.drift_ratio = drift_ratio
        self.update_mode = update_mode
        self._step_count = 0
        self._batch_count = 0
        self._snapshot: Optional[torch.Tensor] = None

        n_layers, n_prototypes, hidden_dim = self.prototypes.shape
        logger.info(
            f"[MetaEMAUpdater] 初始化完成 | n_layers={n_layers}, K={n_prototypes}, D={hidden_dim}, "
            f"momentum={momentum}, drift_ratio={drift_ratio:.0%}, "
            f"update_mode={update_mode}, device={self.device}"
        )

    @staticmethod
    def _to_valid_mask(
        valid_mask: Union[np.ndarray, torch.Tensor],
        device: Union[str, torch.device],
    ) -> torch.Tensor:
        if isinstance(valid_mask, torch.Tensor):
            mask = valid_mask.to(device=device, dtype=torch.bool)
        else:
            mask = torch.from_numpy(valid_mask.astype(np.bool_)).to(device)
        return mask

    def _compute_thresholds(
        self,
        recon_scores: torch.Tensor,
        valid_mask: Union[np.ndarray, torch.Tensor],
    ) -> List[Optional[float]]:
        """基于 recon_score 的全 batch 分布计算每层 drift 阈值。"""
        valid_mask_t = self._to_valid_mask(valid_mask, self.device)
        thresholds: List[Optional[float]] = []

        with torch.no_grad():
            for layer_idx in range(recon_scores.shape[0]):
                valid_scores = recon_scores[layer_idx][valid_mask_t]
                if valid_scores.numel() == 0:
                    thresholds.append(None)
                    continue

                threshold = torch.quantile(valid_scores, 1.0 - self.drift_ratio)
                thresholds.append(float(threshold.item()))

        return thresholds

    def compute_thresholds(
        self,
        recon_scores: torch.Tensor,
        valid_mask: Union[np.ndarray, torch.Tensor],
    ) -> List[Optional[float]]:
        return self._compute_thresholds(recon_scores, valid_mask)

    def _ema_update(
        self,
        query_features: torch.Tensor,
        attn_weights: torch.Tensor,
        recon_scores: torch.Tensor,
        valid_mask: Union[np.ndarray, torch.Tensor],
        thresholds: List[Optional[float]],
        top1_indices: Optional[torch.Tensor] = None,
    ):
        """
        基于 drift patch 聚合更新原型。

        Parameters
        ----------
        query_features : [n_layers, B, N, D]
        attn_weights   : [n_layers, B, N, K]
        recon_scores   : [n_layers, B, N]
        valid_mask     : [B, N]
        thresholds     : per-layer recon drift threshold
        top1_indices   : [n_layers, B, N]，update_mode="top1" 时使用
        """
        _, _, _, hidden_dim = query_features.shape
        n_prototypes = self.prototypes.shape[1]
        valid_mask_t = self._to_valid_mask(valid_mask, self.device).reshape(-1)
        if self.update_mode == "top1" and top1_indices is None:
            top1_indices = attn_weights.argmax(dim=-1)

        delta_norms: List[float] = []
        updated_counts: List[int] = []
        keep_ratios: List[float] = []

        with torch.no_grad():
            for layer_idx in range(query_features.shape[0]):
                threshold = thresholds[layer_idx]
                if threshold is None:
                    delta_norms.append(0.0)
                    updated_counts.append(0)
                    keep_ratios.append(0.0)
                    continue

                query_flat = query_features[layer_idx].reshape(-1, hidden_dim)
                weight_flat = attn_weights[layer_idx].reshape(-1, n_prototypes)
                top1_flat = None
                if top1_indices is not None:
                    top1_flat = top1_indices[layer_idx].reshape(-1).to(self.device)
                score_flat = recon_scores[layer_idx].reshape(-1)

                valid_query = query_flat[valid_mask_t]
                valid_weights = weight_flat[valid_mask_t]
                valid_top1 = top1_flat[valid_mask_t] if top1_flat is not None else None
                valid_scores = score_flat[valid_mask_t]
                n_valid = int(valid_scores.numel())

                if n_valid == 0:
                    delta_norms.append(0.0)
                    updated_counts.append(0)
                    keep_ratios.append(0.0)
                    continue

                drift_mask = valid_scores > threshold
                drift_query = valid_query[drift_mask]
                drift_weights = valid_weights[drift_mask]
                drift_top1 = valid_top1[drift_mask] if valid_top1 is not None else None
                n_drift = int(drift_query.shape[0])
                keep_ratios.append(float(n_drift) / float(n_valid))

                if n_drift == 0:
                    delta_norms.append(0.0)
                    updated_counts.append(0)
                    continue

                if self.update_mode == "top1":
                    proto_sum = torch.zeros(
                        n_prototypes,
                        hidden_dim,
                        device=self.device,
                        dtype=torch.float32,
                    )
                    proto_count = torch.zeros(
                        n_prototypes,
                        device=self.device,
                        dtype=torch.float32,
                    )
                    assert drift_top1 is not None
                    drift_top1 = drift_top1.to(dtype=torch.int64)
                    proto_sum.scatter_add_(
                        0,
                        drift_top1.unsqueeze(1).expand(-1, hidden_dim),
                        drift_query,
                    )
                    proto_count.scatter_add_(
                        0,
                        drift_top1,
                        torch.ones(n_drift, device=self.device),
                    )
                    has_match = proto_count > 0
                    proto_mean = proto_sum / proto_count.clamp(min=1).unsqueeze(1)
                    delta = (
                        self.momentum
                        * (proto_mean - self.prototypes[layer_idx])
                        * has_match.unsqueeze(1).to(proto_mean.dtype)
                    )
                else:
                    proto_weight = drift_weights.sum(
                        dim=0
                    )  # 每个 prototype 收到的总权重
                    proto_sum = (
                        drift_weights.transpose(0, 1) @ drift_query
                    )  # 每个 prototype，把所有 drift query 按 assignment 权重加权求和
                    has_match = (
                        proto_weight > 0
                    )  # 门控：仅更新有匹配 drift patch 的 prototype
                    proto_mean = proto_sum / proto_weight.clamp(min=1e-12).unsqueeze(1)

                    mass = proto_weight / proto_weight.max().clamp(min=1e-12)
                    effective_momentum = self.momentum * mass.clamp(max=1.0)
                    delta = (
                        effective_momentum.unsqueeze(1)
                        * (proto_mean - self.prototypes[layer_idx])
                        * has_match.unsqueeze(1).to(proto_mean.dtype)
                    )
                self.prototypes[layer_idx].add_(delta)

                delta_norms.append(float(delta.norm().item()))
                updated_counts.append(int(has_match.sum().item()))

        return delta_norms, updated_counts, keep_ratios

    def step(
        self,
        query_features: torch.Tensor,
        attn_weights: torch.Tensor,
        recon_scores: torch.Tensor,
        valid_mask: Union[np.ndarray, torch.Tensor],
        top1_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        thresholds = self._compute_thresholds(recon_scores, valid_mask)
        delta_norms, updated_counts, keep_ratios = self._ema_update(
            query_features=query_features,
            attn_weights=attn_weights,
            recon_scores=recon_scores,
            valid_mask=valid_mask,
            thresholds=thresholds,
            top1_indices=top1_indices,
        )

        self._step_count += 1
        self._batch_count += 1

        n_prototypes = self.prototypes.shape[1]
        avg_updated = np.mean(updated_counts) if updated_counts else 0
        avg_delta = np.mean(delta_norms) if delta_norms else 0.0
        max_delta = np.max(delta_norms) if delta_norms else 0.0
        avg_keep = np.mean(keep_ratios) if keep_ratios else 0.0
        thr_str = " ".join(
            f"L{i}={value:.4f}" if value is not None else f"L{i}=N/A"
            for i, value in enumerate(thresholds)
        )
        # logger.info(
        #     f"[MetaEMAUpdater] batch={self._batch_count:4d} cumulative_steps={self._step_count} | "
        #     f"avg_updated={avg_updated:.1f}/{n_prototypes} ({100*avg_updated/n_prototypes:.1f}%) | "
        #     f"drift_keep={100*avg_keep:.1f}% | avg_delta={avg_delta:.6f} | "
        #     f"max_delta={max_delta:.6f} | thresholds=[{thr_str}]"
        # )

        return self.prototypes

    def step_with_threshold(
        self,
        query_features: torch.Tensor,
        attn_weights: torch.Tensor,
        recon_scores: torch.Tensor,
        valid_mask: Union[np.ndarray, torch.Tensor],
        thresholds: List[Optional[float]],
        top1_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        delta_norms, updated_counts, keep_ratios = self._ema_update(
            query_features=query_features,
            attn_weights=attn_weights,
            recon_scores=recon_scores,
            valid_mask=valid_mask,
            thresholds=thresholds,
            top1_indices=top1_indices,
        )

        self._step_count += 1

        n_prototypes = self.prototypes.shape[1]
        avg_updated = np.mean(updated_counts) if updated_counts else 0
        avg_delta = np.mean(delta_norms) if delta_norms else 0.0
        avg_keep = np.mean(keep_ratios) if keep_ratios else 0.0
        # logger.info(
        #     f"[MetaEMAUpdater] sub_step={self._step_count} | "
        #     f"avg_updated={avg_updated:.1f}/{n_prototypes} ({100*avg_updated/n_prototypes:.1f}%) | "
        #     f"drift_keep={100*avg_keep:.1f}% | avg_delta={avg_delta:.6f}"
        # )

        return self.prototypes

    def snapshot(self):
        self._snapshot = self.prototypes.clone()
        logger.info(
            f"[MetaEMAUpdater] 快照已保存 | "
            f"prototypes shape={list(self.prototypes.shape)} | "
            f"norm_mean={self.prototypes.norm(dim=-1).mean().item():.4f}"
        )

    def compare_snapshot(self) -> dict:
        if self._snapshot is None:
            logger.warning("[MetaEMAUpdater] 尚未调用 snapshot()，无法对比漂移。")
            return {}

        with torch.no_grad():
            proto_drift = (self.prototypes - self._snapshot).norm(dim=-1)
            mean_drift = proto_drift.mean().item()
            max_drift = proto_drift.max().item()
            changed_ratio = (proto_drift > 1e-6).float().mean().item()
            per_layer_drift = proto_drift.mean(dim=-1).cpu().tolist()

        stats = {
            "mean_drift": mean_drift,
            "max_drift": max_drift,
            "changed_ratio": changed_ratio,
            "total_steps": self._step_count,
            "per_layer_drift": per_layer_drift,
        }

        layer_str = ", ".join(
            f"L{i}={value:.4f}" for i, value in enumerate(per_layer_drift)
        )
        updated_flag = (
            "✓ 原型已更新" if mean_drift > 1e-6 else "✗ 原型未发生变化（请检查配置）"
        )
        logger.info(
            f"[MetaEMAUpdater] 漂移统计 [{updated_flag}] | "
            f"mean_drift={mean_drift:.6f} | max_drift={max_drift:.6f} | "
            f"changed_protos={100*changed_ratio:.1f}% | total_steps={self._step_count} | "
            f"per_layer=[{layer_str}]"
        )
        return stats

    def get_prototypes(self) -> torch.Tensor:
        return self.prototypes

    def get_update_count(self) -> int:
        return self._step_count

    def reset(self, prototypes: torch.Tensor):
        self.prototypes = prototypes.to(self.device)
        self._step_count = 0
        self._batch_count = 0
        self._snapshot = None
