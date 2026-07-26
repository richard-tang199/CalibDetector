# -*- coding: utf-8 -*-
import math
from typing import Literal, NamedTuple, Optional, Tuple, cast, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from entmax import sparsemax
from torch import Tensor

# ═══════════════════════════════════════════════════════════════════
#  结构化输出
# ═══════════════════════════════════════════════════════════════════


class MetaOutput(NamedTuple):
    """
    所有张量均为 batch-first (N, L, *) 格式。

    Fields
    ------
    reconstruction     : (N, L, D)  原型凸组合重构，∈ conv(P)
    raw_residual       : (N, L, D)  query − reconstruction
    projected_residual : (N, L, r)  W · raw_residual；normal-only 模式下为 None
    attn_weights       : (N, L, K)  Sparsemax 权重（各头均值），∈ Δ_K
    recon_score        : (N, L)     ‖raw_residual‖₂
    bilinear_score     : (N, L)     ‖W · raw_residual‖₂；normal-only 模式下为 None
    entropy_score      : (N, L)     Sparsemax 平均熵贡献，分母为全部有效 prototype 数
    top1_indices       : (N, L)     argmax(attn_weights)，供 EMA 使用
    """

    reconstruction: torch.Tensor
    raw_residual: torch.Tensor
    projected_residual: Optional[torch.Tensor]
    attn_weights: torch.Tensor
    recon_score: torch.Tensor
    bilinear_score: Optional[torch.Tensor]
    entropy_score: torch.Tensor
    top1_indices: torch.Tensor


# ═══════════════════════════════════════════════════════════════════
#  Attention
# ═══════════════════════════════════════════════════════════════════


class SimpleMultiheadAttention(nn.Module):
    """
    信息瓶颈多头注意力：无 W_V，无 W_O。
    重构严格 ∈ conv(P)。
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        batch_first: bool = False,
        attention_type: Literal["sparsemax", "softmax"] = "sparsemax",
        value_projection: bool = False,
    ):
        super().__init__()
        assert (
            embed_dim % num_heads == 0
        ), f"embed_dim({embed_dim}) 必须能被 num_heads({num_heads}) 整除"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.batch_first = batch_first
        self.scale = math.sqrt(self.head_dim)
        self.attention_type = attention_type
        self.value_projection = value_projection

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        # 消融 (b)：加回可学 value projection；恒等初始化使 step 0 等同凸包约束。
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias) if value_projection else None
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        if self.q_proj.bias is not None:
            nn.init.constant_(self.q_proj.bias, 0.0)
        if self.k_proj.bias is not None:
            nn.init.constant_(self.k_proj.bias, 0.0)
        if self.v_proj is not None:
            nn.init.eye_(self.v_proj.weight)
            if self.v_proj.bias is not None:
                nn.init.constant_(self.v_proj.bias, 0.0)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        query            : (N, L, D) if batch_first else (L, N, D)
        key              : (N, K, D) if batch_first else (K, N, D)
        value            : (N, K, D) if batch_first else (K, N, D)  ← 原始原型，不投影
        key_padding_mask : (N, K) bool，True = prototype padding → logit -inf

        Returns  (均为 batch-first)
        -------
        reconstruction : (N, L, D)  ∈ conv(P)
        avg_weights    : (N, L, K)  Sparsemax 权重
        entropy        : (N, L)     全部有效 prototype 上的平均熵贡献
        top1_indices   : (N, L)     EMA 兼容索引
        """

        # ── Step 1：统一为 batch-first，value_bf 保留完整 D 维 ───────────────
        if self.batch_first:
            value_bf = value
            query_seq = query.transpose(0, 1)  # (L, N, D)
            key_seq = key.transpose(0, 1)  # (K, N, D)
        else:
            value_bf = value.permute(1, 0, 2)  # (N, K, D)
            query_seq = query
            key_seq = key

        tgt_len, batch_size, _ = query_seq.shape
        src_len = key_seq.shape[0]

        # ── Step 2：Q、K 投影并分头 → (N, H, L/K, d_k) ─────────────────────
        q = (
            self.q_proj(query_seq)
            .view(tgt_len, batch_size, self.num_heads, self.head_dim)
            .permute(1, 2, 0, 3)
        )  # (N, H, L, d_k)
        k = (
            self.k_proj(key_seq)
            .view(src_len, batch_size, self.num_heads, self.head_dim)
            .permute(1, 2, 0, 3)
        )  # (N, H, K, d_k)

        # ── Step 3：缩放点积 logits (N, H, L, K) ────────────────────────────
        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale

        if key_padding_mask is not None:
            scores = scores.masked_fill(
                key_padding_mask[:, None, None, :], float("-inf")
            )

        # ── Step 4：Sparsemax / Softmax → 权重 (N, H, L, K) ─────────────────
        if self.attention_type == "sparsemax":
            attn_weights = cast(torch.Tensor, sparsemax(scores, dim=-1))
        else:  # 消融 (a)：softmax，保留凸组合但去掉稀疏性
            attn_weights = F.softmax(scores, dim=-1)

        # ── Step 5：头间平均 → 单一凸权重 (N, L, K) ────────────────────────
        avg_weights = attn_weights.mean(dim=1)

        # ── Step 6：信息瓶颈重构 ───────────────────────────────────────────
        if self.value_projection:
            # 消融 (b)：经可学 W_V 后重构可离开 conv(P)
            reconstruction = torch.matmul(avg_weights, self.v_proj(value_bf))
        else:
            # 严格 ∈ conv(P)
            reconstruction = torch.matmul(avg_weights, value_bf)  # (N, L, D)

        # ── Step 7：在全部有效 prototype 上求平均熵贡献（0·log0 = 0，零项进入分母）──
        support = attn_weights > 0
        log_w = torch.zeros_like(attn_weights)
        log_w[support] = attn_weights[support].log()
        entropy_contrib = -(attn_weights * log_w)

        if key_padding_mask is not None:
            valid_count = (
                (~key_padding_mask).sum(dim=-1).clamp(min=1).to(attn_weights.dtype)
            )
        else:
            valid_count = torch.full(
                (batch_size,),
                src_len,
                dtype=attn_weights.dtype,
                device=attn_weights.device,
            )

        entropy = entropy_contrib.sum(dim=-1) / valid_count[:, None, None]
        entropy = entropy.mean(dim=1)  # (N, L)

        # ── Step 8：Top-1 原型索引 ───────────────────────────────────────────
        top1_indices = avg_weights.argmax(dim=-1)  # (N, L)

        return reconstruction, avg_weights, entropy, top1_indices


# ═══════════════════════════════════════════════════════════════════
#  低秩双线性打分器
# ═══════════════════════════════════════════════════════════════════


class LowRankBilinearScorer(nn.Module):
    """
    s = ‖W · residual‖₂，W ∈ R^{r×D}，r ≪ D

    等价于精度矩阵 M = WᵀW（秩 r 半正定）下的 Mahalanobis 距离。
    梯度 ∂‖Wr‖/∂r = Wᵀ(Wr)/‖Wr‖ 恒有界，无 gate 的坍缩风险。
    """

    def __init__(
        self,
        d_model: int,
        rank: int,
        init: Literal["orthogonal", "identity", "pca"] = "orthogonal",
        use_spectral_norm: bool = False,
    ):
        super().__init__()
        assert rank <= d_model
        self.d_model = d_model
        self.rank = rank

        proj = nn.Linear(d_model, rank, bias=False)

        if init == "orthogonal":
            nn.init.orthogonal_(proj.weight)
        elif init == "identity":
            nn.init.zeros_(proj.weight)
            r_eff = min(rank, d_model)
            proj.weight.data[:r_eff, :r_eff] = torch.eye(r_eff)
        else:  # 'pca'：占位，由 pca_init() 覆盖
            nn.init.orthogonal_(proj.weight)

        self.W = nn.utils.spectral_norm(proj) if use_spectral_norm else proj

    def forward(
        self,
        residual: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        residual : (N, L, D)
        returns  : projected (N, L, r),  score (N, L)
        """
        projected = self.W(residual)
        score = projected.norm(p=2, dim=-1)
        return projected, score

    @torch.no_grad()
    def pca_init(self, normal_residuals: torch.Tensor) -> None:
        """用正常样本残差的主成分初始化 W（仅需有效位置的展平残差 (M, D)）。"""
        assert normal_residuals.dim() == 2
        r = normal_residuals - normal_residuals.mean(0, keepdim=True)
        cov = r.T @ r / normal_residuals.shape[0]
        _, eigvecs = torch.linalg.eigh(cov)
        top_r = eigvecs[:, -self.rank :].T
        base = self.W.module if hasattr(self.W, "module") else self.W
        base.weight.data.copy_(top_r)


# ═══════════════════════════════════════════════════════════════════
# GateNet
# ═══════════════════════════════════════════════════════════════════
class GateNet(nn.Module):
    def __init__(self, d_model: int, scale_clamp=5, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.rank = d_model
        self.scale_clamp = scale_clamp
        self.gate_net = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2, bias=True),
            nn.ReLU(),
            nn.Linear(self.d_model // 2, self.d_model, bias=True),
        )
        nn.init.zeros_(self.gate_net[-1].weight)
        nn.init.zeros_(self.gate_net[-1].bias)

    def forward(self, residual: torch.Tensor) -> tuple[Tensor, Tensor]:
        """
        residual : (N, L, D)
        returns  : gated_residual (N, L, D), score (N, L)
        """
        residual_norm = (
            torch.norm(residual, p=2, dim=-1, keepdim=True) + 1e-6
        )  # (N, L, 1)
        # gate_input = residual / residual_norm  # (N, L, D)，输入归一化残差向量
        gate_input = residual
        log_scale_vec = self.gate_net(gate_input)  # (N, L, D)
        log_scale_vec = torch.clamp(
            log_scale_vec, min=-self.scale_clamp, max=self.scale_clamp
        )
        gated_residual = (
            torch.exp(log_scale_vec) * residual
        )  # (N, L, D)，逐元素缩放残差向量
        score = gated_residual.norm(p=2, dim=-1)  # (N, L)
        return gated_residual, score


# ═══════════════════════════════════════════════════════════════════
#  MetaCombination
# ═══════════════════════════════════════════════════════════════════


class MetaCombination(nn.Module):
    """
    信息瓶颈 Cross-Attention + 低秩双线性打分器。

    两种训练模式
    ------------
    full 模式（normal + abnormal）：
      · bilinear_loss 同时训练 cross_attn 和 scorer
      · 熵损失包含正常（低熵）+ 异常（高熵）

    normal-only 模式（仅 normal）：
      · recon_loss 直接训练 cross_attn，不经过 scorer
      · 熵损失仅计算正常样本（低熵）

    梯度流（full 模式）
    ------------------
    bilinear_loss → W                              （直接训练 scorer）
    bilinear_loss → raw_residual → cross_attn      （联合训练 attention）
    entropy_loss  → avg_weights  → cross_attn      （联合训练 attention）
    """

    def __init__(
        self,
        d_model: int = 1024,
        num_heads: int = 8,
        scorer_init: Literal["orthogonal", "identity", "pca"] = "orthogonal",
        use_spectral_norm: bool = False,
        attention_type: Literal["sparsemax", "softmax"] = "sparsemax",
        value_projection: bool = False,
    ):
        super().__init__()
        self.d_model = d_model

        self.cross_attn = SimpleMultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            batch_first=True,
            attention_type=attention_type,
            value_projection=value_projection,
        )

        # self.scorer = LowRankBilinearScorer(
        #     d_model=d_model,
        #     rank=d_model // 16,
        #     init=scorer_init,
        #     use_spectral_norm=use_spectral_norm,
        # )

        self.scorer = GateNet(d_model=d_model, scale_clamp=1)

    # ─────────────────────────────────────────────────────────────────
    #  forward
    # ─────────────────────────────────────────────────────────────────

    def forward(
        self,
        query: torch.Tensor,
        prototypes: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        use_scorer: bool = True,
    ) -> MetaOutput:
        """
        Parameters
        ----------
        query            : (N, L, D)  patch 嵌入
        prototypes       : (N, K, D)  原型基库
        key_padding_mask : (N, K) bool，True = prototype padding
        use_scorer       : False → 跳过 scorer，
                           projected_residual / bilinear_score 返回 None
        """
        reconstruction, avg_weights, entropy_score, top1_indices = self.cross_attn(
            query=query,
            key=prototypes,
            value=prototypes,
            key_padding_mask=key_padding_mask,
        )

        raw_residual = query - reconstruction  # (N, L, D)
        recon_score = raw_residual.norm(p=2, dim=-1) / math.sqrt(self.d_model)  # (N, L)

        if use_scorer:
            projected_residual, bilinear_score = self.scorer(
                raw_residual.detach()
            )  # detach to avoid influence cross attention training
            bilinear_score = bilinear_score / math.sqrt(self.scorer.rank)
        else:
            projected_residual = None
            bilinear_score = None

        return MetaOutput(
            reconstruction=reconstruction,
            raw_residual=raw_residual,
            projected_residual=projected_residual,
            attn_weights=avg_weights,
            recon_score=recon_score,
            bilinear_score=bilinear_score,
            entropy_score=entropy_score,
            top1_indices=top1_indices,
        )

    # ─────────────────────────────────────────────────────────────────
    #  损失计算
    # ─────────────────────────────────────────────────────────────────

    def compute_loss(
        self,
        normal_out: MetaOutput,
        abnormal_out: Optional[MetaOutput] = None,
        normal_valid: Optional[torch.Tensor] = None,  # (B, L) True = 有效
        abnormal_valid: Optional[torch.Tensor] = None,  # (B, L) True = 有效
        distorted_normal_valid: Optional[
            torch.Tensor
        ] = None,  # (B, L) True = 有效 (distorted window中的normal patch)
        margin_ratio: float = 1.5,
        lambda_bilinear: float = 1.0,
        lambda_recon: float = 1.0,
        lambda_entropy: float = 0.0,
    ) -> Tuple[torch.Tensor, dict]:
        """
        根据是否存在 abnormal_out 自动切换损失模式。

        full 模式（abnormal_out 不为 None）
        ─────────────────────────────────────────────────────
        bilinear_normal   = masked_mean( ‖W·r_n‖ )
        bilinear_abnormal = masked_mean( relu(margin − ‖W·r_a‖) )
            margin = bilinear_normal.detach() × margin_ratio
        entropy_loss = masked_mean(entropy_n)         ← 正常：鼓励低熵（集中）
                     − masked_mean(entropy_a)         ← 异常：鼓励高熵（发散）
        total = lambda_bilinear × (bilinear_n + bilinear_a)
              + lambda_entropy  × entropy_loss

        normal-only 模式（abnormal_out 为 None）
        ─────────────────────────────────────────────────────
        recon_loss   = masked_mean( ‖r_n‖₂ )
        entropy_loss = masked_mean( entropy_n )       ← 仅正常样本
        total = lambda_recon   × recon_loss
              + lambda_entropy × entropy_loss
        """

        if abnormal_out is not None:
            # ═══ full 模式 ════════════════════════════════════════
            assert (
                normal_out.bilinear_score is not None
            ), "full 模式需要 use_scorer=True"

            bs_n = normal_out.bilinear_score  # (B, L)
            bs_a = abnormal_out.bilinear_score
            ent_n = normal_out.entropy_score
            ent_a = abnormal_out.entropy_score

            # normal recon loss
            recon_normal_loss = self._masked_mean(normal_out.recon_score, normal_valid)

            # gatenet loss
            normal_recon_score = normal_out.recon_score
            abnormal_recon_score = abnormal_out.recon_score

            # normal gate loss: 允许正常样本在 margin_ratio 范围内波动，过大或过小都惩罚
            normal_margin_ratio = 5e-2
            normal_scale_ratio = bs_n / (normal_recon_score + 1e-6)  # (B, L)
            bilinear_normal_loss = F.relu(
                (normal_scale_ratio - 1.0).abs() - normal_margin_ratio
            )
            bilinear_normal_loss = self._masked_mean(bilinear_normal_loss, normal_valid)

            # abnormal gate loss: 放大异常样本的 bilinear_score，使其与 recon_score 的比例超过 margin_ratio
            abnormal_scale_ratio = bs_a / (abnormal_recon_score + 1e-6)  # (B, L)
            bilinear_abnormal_loss = F.relu(margin_ratio - abnormal_scale_ratio)
            bilinear_abnormal_loss = self._masked_mean(
                bilinear_abnormal_loss, abnormal_valid
            )

            # 双线性重构损失
            # bilinear_normal_loss = self._masked_mean(bs_n, normal_valid)
            #
            # valid_bs_n = bs_n * normal_valid.float()  # (B, L)
            # count_n = normal_valid.float().sum(dim=-1).clamp(min=1)  # (B,)
            # per_sample_normal = valid_bs_n.sum(dim=-1) / count_n  # (B,)
            # margin = per_sample_normal.detach() * margin_ratio
            #
            # bilinear_abnormal_loss = self._masked_mean(
            #     F.relu(margin[:, None] - bs_a), abnormal_valid
            # )

            # 熵损失：正常低熵 + 异常高熵（取负后最小化）
            entropy_loss = self._masked_mean(ent_n, normal_valid) - self._masked_mean(
                ent_a, abnormal_valid
            )

            total_loss = (
                recon_normal_loss
                + lambda_bilinear * (bilinear_normal_loss + bilinear_abnormal_loss)
                + lambda_entropy * entropy_loss
            )

            score_sep = (
                self._masked_mean(bs_a, abnormal_valid)
                - self._masked_mean(bs_n, normal_valid)
            ).detach()

            entropy_sep = (
                self._masked_mean(ent_a, abnormal_valid)
                - self._masked_mean(ent_n, normal_valid)
            ).detach()

            loss_dict = {
                "mode": "full",
                "total": total_loss.item(),
                "bilinear_normal": bilinear_normal_loss.item(),
                "bilinear_abnormal": bilinear_abnormal_loss.item(),
                "recon_normal_loss": recon_normal_loss.item(),
                "entropy_loss": entropy_loss.item(),
                # "margin": margin.mean().item(),
                "sep/bilinear_score": score_sep.item(),
                "sep/entropy": entropy_sep.item(),
            }

        else:
            # ═══ normal-only 模式 ════════════════════════════════
            rs_n = normal_out.recon_score
            ent_n = normal_out.entropy_score

            recon_loss = self._masked_mean(rs_n, normal_valid)
            entropy_loss = self._masked_mean(ent_n, normal_valid)

            total_loss = lambda_recon * recon_loss + lambda_entropy * entropy_loss

            loss_dict = {
                "mode": "normal_only",
                "total": total_loss.item(),
                "recon_normal": recon_loss.item(),
                "entropy_loss": entropy_loss.item(),
            }

        return total_loss, loss_dict

    # ─────────────────────────────────────────────────────────────────
    #  training_step
    # ─────────────────────────────────────────────────────────────────

    def training_step(
        self,
        normal_query: torch.Tensor,  # (B, L, D)
        prototypes: torch.Tensor,  # (B, K, D)
        abnormal_query: Optional[torch.Tensor] = None,  # (B, L, D)
        normal_valid_mask: Optional[torch.Tensor] = None,  # (B, L) True = 有效
        abnormal_valid_mask: Optional[torch.Tensor] = None,  # (B, L) True = 有效
        distorted_normal_valid_mask: Optional[
            torch.Tensor
        ] = None,  # (B, L) True = 有效（distorted window中的normal patch）
        key_padding_mask: Optional[torch.Tensor] = None,  # (B, K) True = padding
        **loss_kwargs,
    ) -> Tuple[torch.Tensor, dict]:
        """
        单次 forward 处理正负样本，自动选择训练模式。

        full 模式（abnormal_query 不为 None）
        ──────────────────────────────────────────
        · 拼接 [normal | abnormal]，单次 forward（use_scorer=True）
        · 切分后调用 compute_loss 的 full 路径

        normal-only 模式（abnormal_query 为 None）
        ──────────────────────────────────────────
        · 仅跑 normal_query，use_scorer=False
        · 调用 compute_loss 的 normal-only 路径
        """
        B = normal_query.size(0)
        normal_valid = normal_valid_mask

        if abnormal_query is not None:
            # ── full 模式 ──────────────────────────────────────────
            assert abnormal_valid_mask is not None, "full 模式需要 abnormal_valid_mask"
            abnormal_valid = abnormal_valid_mask
            distorted_normal_valid = distorted_normal_valid_mask

            all_query = torch.cat([normal_query, abnormal_query], dim=0)  # (2B, L, D)
            all_proto = torch.cat([prototypes, prototypes], dim=0)  # (2B, K, D)

            all_key_mask = (
                torch.cat([key_padding_mask, key_padding_mask], dim=0)
                if key_padding_mask is not None
                else None
            )  # (2B, K)

            all_out = self.forward(
                query=all_query,
                prototypes=all_proto,
                key_padding_mask=all_key_mask,
                use_scorer=True,
            )

            # NamedTuple 切分：None 字段直接传 None，Tensor 字段按 batch 切分
            normal_out = MetaOutput(
                *[t[:B] if t is not None else None for t in all_out]
            )
            abnormal_out = MetaOutput(
                *[t[B:] if t is not None else None for t in all_out]
            )

            return self.compute_loss(
                normal_out=normal_out,
                abnormal_out=abnormal_out,
                normal_valid=normal_valid,
                abnormal_valid=abnormal_valid,
                distorted_normal_valid=distorted_normal_valid,
                **loss_kwargs,
            )

        else:
            # ── normal-only 模式 ───────────────────────────────────
            normal_out = self.forward(
                query=normal_query,
                prototypes=prototypes,
                key_padding_mask=key_padding_mask,
                use_scorer=False,
            )

            return self.compute_loss(
                normal_out=normal_out,
                abnormal_out=None,
                normal_valid=normal_valid,
                **loss_kwargs,
            )

    # ─────────────────────────────────────────────────────────────────
    #  内部工具
    # ─────────────────────────────────────────────────────────────────

    @staticmethod
    def _masked_mean(
        score: torch.Tensor, valid: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if valid is None:
            return score.mean()
        masked = score[valid]
        return masked.mean() if masked.numel() > 0 else score.new_tensor(0.0)

    # ─────────────────────────────────────────────────────────────────
    #  PCA 初始化（可选）
    # ─────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def warmup_scorer_with_pca(
        self,
        normal_query: torch.Tensor,
        prototypes: torch.Tensor,
        query_valid_mask: Optional[torch.Tensor] = None,  # (N, L) True = 有效
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """
        用正常样本残差的主成分初始化 W。
        仅使用有效 query 位置的残差，排除 padding 零向量对 PCA 的污染。
        """
        self.eval()
        out = self.forward(
            normal_query,
            prototypes,
            key_padding_mask=key_padding_mask,
            use_scorer=False,
        )
        residuals = out.raw_residual  # (N, L, D)

        flat = (
            residuals[query_valid_mask]
            if query_valid_mask is not None
            else residuals.reshape(-1, self.d_model)
        )

        self.scorer.pca_init(flat)
        self.train()
        print(f"PCA 初始化完成 (rank={self.scorer.rank}, 有效样本={flat.shape[0]})")


# ═══════════════════════════════════════════════════════════════════
#  单元测试
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    torch.manual_seed(42)
    device = "cpu"

    D, H, B, L, K = 64, 8, 4, 6, 128
    model = MetaCombination(d_model=D, num_heads=H).to(device)

    normal_q = torch.randn(B, L, D, device=device)
    abnormal_q = torch.randn(B, L, D, device=device) * 3.0
    protos = torch.randn(B, K, D, device=device)

    qmask = torch.zeros(B, L, dtype=torch.bool, device=device)
    qmask[:, -2:] = True  # 最后 2 个 query 是 padding

    kmask = torch.zeros(B, K, dtype=torch.bool, device=device)
    kmask[:, -30:] = True  # 最后 30 个 prototype 是 padding

    # ════════════════════════════════════════════════════════════════
    #  1. full 模式
    # ════════════════════════════════════════════════════════════════
    model.zero_grad()
    loss_full, info_full = model.training_step(
        normal_query=normal_q,
        prototypes=protos,
        abnormal_query=abnormal_q,
        normal_valid_mask=~qmask,
        abnormal_valid_mask=~qmask,  # 共享 valid mask
        key_padding_mask=kmask,
    )
    loss_full.backward()

    assert info_full["mode"] == "full"
    assert loss_full.item() > 0

    # scorer 梯度存在
    W_grad = model.scorer.W.weight.grad
    assert W_grad is not None and W_grad.abs().max() > 0
    # cross_attn 梯度存在（联合训练）
    q_grad = model.cross_attn.q_proj.weight.grad
    assert q_grad is not None and q_grad.abs().max() > 0

    print(f"✓ full 模式  loss={loss_full.item():.4f}")
    print(f"  sep/bilinear_score = {info_full['sep/bilinear_score']:+.4f}")
    print(f"  sep/entropy        = {info_full['sep/entropy']:+.4f}")

    # ════════════════════════════════════════════════════════════════
    #  2. normal-only 模式
    # ════════════════════════════════════════════════════════════════
    model.zero_grad()
    loss_n, info_n = model.training_step(
        normal_query=normal_q,
        prototypes=protos,
        # abnormal_query 不传 → normal-only 模式
        normal_valid_mask=~qmask,
        key_padding_mask=kmask,
    )
    loss_n.backward()

    assert info_n["mode"] == "normal_only"
    assert loss_n.item() > 0

    # scorer 不参与 → 梯度为 None 或全零
    W_grad_n = model.scorer.W.weight.grad
    assert (
        W_grad_n is None or W_grad_n.abs().max() < 1e-8
    ), "normal-only 模式不应向 scorer 传梯度"
    # cross_attn 梯度存在（recon_loss 训练）
    q_grad_n = model.cross_attn.q_proj.weight.grad
    assert q_grad_n is not None and q_grad_n.abs().max() > 0

    print(f"✓ normal-only 模式  loss={loss_n.item():.4f}")
    print(f"  recon_normal = {info_n['recon_normal']:.4f}")
    print(f"  entropy_loss = {info_n['entropy_loss']:.4f}")

    out_full = model.forward(normal_q, protos, key_padding_mask=kmask, use_scorer=True)
    assert out_full.bilinear_score is not None
    assert out_full.projected_residual is not None

    out_only = model.forward(normal_q, protos, key_padding_mask=kmask, use_scorer=False)
    assert out_only.bilinear_score is None
    assert out_only.projected_residual is None

    # ════════════════════════════════════════════════════════════════
    #  3. reconstruction ∈ conv(P)
    # ════════════════════════════════════════════════════════════════
    expected_recon = torch.matmul(out_full.attn_weights, protos)
    assert torch.allclose(out_full.reconstruction, expected_recon, atol=1e-5)
    print("✓ reconstruction ∈ conv(P)")

    # ════════════════════════════════════════════════════════════════
    #  4. prototype padding 权重为零
    # ════════════════════════════════════════════════════════════════
    assert (out_full.attn_weights[:, :, -30:] == 0).all()
    print("✓ padding prototype 权重严格为 0")

    # ════════════════════════════════════════════════════════════════
    #  5. PCA 初始化
    # ════════════════════════════════════════════════════════════════
    model.warmup_scorer_with_pca(
        normal_q,
        protos,
        query_valid_mask=~qmask,
        key_padding_mask=kmask,
    )
    print("✓ PCA 初始化完成")

    print("\n所有测试通过")
