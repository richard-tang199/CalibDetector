# -*-coding:utf-8-*-
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, List, Dict


class PatchEmbed(nn.Module):
    def __init__(self, patch_size=16, in_chans=1, embed_dim=256):
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels=in_chans,
            out_channels=embed_dim,
            kernel_size=(patch_size, 1),
            stride=(patch_size, 1),
        )

    def forward(self, x):
        """
        :param x: [batch_size, num_channels, num_patches, patch_size]
        :return: x: [batch_size, num_patches, embed_dim]
        """
        x = x.transpose(2, 3) # x: [batch_size, num_channels, patch_size, num_patches]
        x = self.proj(x).squeeze(-2) # [batch_size, embed_dim, num_patches]
        x = x.transpose(1, 2) # [batch_size, num_patches, embed_dim]
        return x


class LengthEmbed(nn.Module):
    def __init__(self, v_min=4, v_max=64, embed_dim=256):
        super().__init__()
        self.v_min, self.v_max = v_min, v_max
        self.proj = nn.Linear(v_max - v_min, embed_dim)

    def forward(self, length):
        """
        :param length: [batch_size, num_patches, 1]
        :return: [batch_size, num_patches, embed_dim]
        """
        # thresholds: [v_max - v_min]，用有序阈值编码长度，形成软 one-hot
        thresholds = torch.arange(self.v_min, self.v_max, device=length.device).float() # thresholds: (D, )
        length_enc = (length.float() > thresholds).float() # [batch_size, num_patches, D]
        length_enc = self.proj(length_enc) # [batch_size, num_patches, embed_dim]
        return length_enc


class RotaryPositionEmbedding(nn.Module):
    """支持选择性跳过某些 token（如 CLS）的 RoPE"""

    def __init__(self, dim: int, max_seq_len: int = 8192, base: float = 10000.0):
        super().__init__()
        assert dim % 2 == 0, "RoPE dimension must be even"
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        self.max_seq_len = seq_len
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2:]
        return torch.cat([-x2, x1], dim=-1)

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        rope_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [batch, heads, seq_len, head_dim]
            position_ids: [batch, seq_len] 每个 token 的位置 ID
            rope_mask: [batch, seq_len] bool
                True = 施加 RoPE, False = 跳过（如 CLS token）
                如果为 None，则对所有 token 施加 RoPE
        Returns:
            RoPE-applied tensor, same shape as x
        """
        seq_len = x.shape[-2]
        if seq_len > self.max_seq_len:
            self._build_cache(seq_len)

        if position_ids is not None:
            cos = self.cos_cached[position_ids]  # [B, S, dim]
            sin = self.sin_cached[position_ids]
        else:
            cos = self.cos_cached[:seq_len]  # [S, dim]
            sin = self.sin_cached[:seq_len]

        # 计算旋转后的结果
        x_rotated = x * cos.unsqueeze(1) + self._rotate_half(x) * sin.unsqueeze(1)

        if rope_mask is not None:
            # rope_mask: [B, S] -> [B, 1, S, 1]
            mask = rope_mask.unsqueeze(1).unsqueeze(-1)  # [B, 1, S, 1]
            # True 的位置用旋转后的值，False 的位置保持原值
            x_rotated = torch.where(mask, x_rotated, x)

        return x_rotated

def compute_position_ids_and_rope_mask(
    src_key_padding_mask: torch.Tensor,
    num_cls_tokens: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    计算 position_ids 和 rope_mask，处理 CLS token 和 padding。

    Args:
        src_key_padding_mask: [batch, total_seq_len], True = padding（含 CLS 列）
        num_cls_tokens: CLS token 的数量（通常为 1）

    Returns:
        position_ids: [batch, total_seq_len]
        rope_mask: [batch, total_seq_len] bool, True = apply RoPE
    """
    B, S = src_key_padding_mask.shape
    device = src_key_padding_mask.device

    # CLS 不施加 RoPE ----
    rope_mask = torch.ones(B, S, dtype=torch.bool, device=device)
    rope_mask[:, :num_cls_tokens] = False   # CLS 不施加 RoPE

    # patches 部分的 padding mask（去掉 CLS）
    patch_padding_mask = src_key_padding_mask[:, num_cls_tokens:]  # [B, S-num_cls]
    patch_valid = ~patch_padding_mask  # True = valid patch

    # patches 的位置从 0 开始递增
    patch_position_ids = patch_valid.long().cumsum(dim=-1) - 1
    patch_position_ids = patch_position_ids.clamp(min=0)

    # CLS token 的 position_id 设为 0（不影响，因为不施加 RoPE）
    cls_position_ids = torch.zeros(B, num_cls_tokens, dtype=torch.long, device=device)
    position_ids = torch.cat([cls_position_ids, patch_position_ids], dim=1)

    # padding 位置也不施加 RoPE
    rope_mask = rope_mask & (~src_key_padding_mask)

    return position_ids, rope_mask


class MultiHeadAttentionWithRoPE(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.rope = RotaryPositionEmbedding(dim=self.head_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
            self,
            x: torch.Tensor,
            position_ids: torch.Tensor,
            rope_mask: torch.Tensor,
            src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, S, D]
            position_ids: [B, S]
            rope_mask: [B, S] bool, True = apply RoPE
            src_key_padding_mask: [B, S] bool, True = padding
        """
        B, S, D = x.shape

        Q = self.q_proj(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2) # [B, n_heads, S, head_dim]
        K = self.k_proj(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2) # [B, n_heads, S, head_dim]
        V = self.v_proj(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2) # [B, n_heads, S, head_dim]

        # 施加 RoPE（CLS token 根据 rope_mask 跳过）
        Q = self.rope(Q, position_ids=position_ids, rope_mask=rope_mask)
        K = self.rope(K, position_ids=position_ids, rope_mask=rope_mask)

        # 注意力计算
        attn_weights = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        # padding mask
        if src_key_padding_mask is not None:
            attn_weights = attn_weights.masked_fill(
                src_key_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf")
            )

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)

        output = torch.matmul(attn_weights, V)
        output = output.transpose(1, 2).contiguous().view(B, S, D)
        return self.out_proj(output)


class SwiGLUFFN(nn.Module):
    """SwiGLU FFN - DinoV2中使用的改进FFN"""
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        # SwiGLU需要2/3的hidden dim来保持参数量一致
        hidden_features = int(2 * hidden_features / 3)
        # 确保是8的倍数（提高效率）
        hidden_features = ((hidden_features + 7) // 8) * 8

        self.w1 = nn.Linear(in_features, hidden_features)
        self.w2 = nn.Linear(hidden_features, out_features)
        self.w3 = nn.Linear(in_features, hidden_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x1 = self.w1(x)
        x3 = self.w3(x)
        hidden = F.silu(x1) * x3  # SwiGLU
        hidden = self.drop(hidden)
        output = self.w2(hidden)
        return output

class TransformerEncoderLayerWithRoPE(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        use_swiglu: bool = True,
    ):
        super().__init__()
        self.self_attn = MultiHeadAttentionWithRoPE(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        if use_swiglu:
            self.ffn = SwiGLUFFN(in_features=d_model,
                                 hidden_features=dim_feedforward,
                                 out_features=d_model,
                                 drop=dropout)
        else:
            self.ffn = nn.Sequential(
                nn.Linear(d_model, dim_feedforward),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim_feedforward, d_model),
                nn.Dropout(dropout),
            )

    def forward(
        self,
        src: torch.Tensor,
        position_ids: torch.Tensor,
        rope_mask: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Pre-Norm
        src = src + self.self_attn(
            self.norm1(src),
            position_ids=position_ids,
            rope_mask=rope_mask,
            src_key_padding_mask=src_key_padding_mask,
        )
        src = src + self.ffn(self.norm2(src))
        return src

class DinoTS(nn.Module):
    """
    时序 Patch Transformer 骨干（DINOv2 + iBOT 风格预训练）：
      - CLS token + patch tokens
      - RoPE 位置编码（CLS 和 padding 跳过）
      - iBOT 风格 masked patch token 预训练支持
      - 变长序列 padding 处理
      """
    def __init__(
            self,
            patch_size: int,
            patch_length_range: List[int],
            in_chans: int,
            embed_dim: int,
            n_heads: int,
            n_layers: int,
            dim_feedforward: int = 2048,
            dropout: float = 0.1,
            num_cls_tokens: int = 1,
            use_swiglu: bool = True,
    ):
        """
        Args:
            patch_size: 每个 patch 的特征维度
            embed_dim: Transformer 隐藏维度
            n_heads: 注意力头数
            n_layers: 层数
            num_cls_tokens: CLS token 数量
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.num_cls_tokens = num_cls_tokens

        # Patch embedding
        self.patch_embed = PatchEmbed(patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)

        # Length embedding
        self.length_embed = LengthEmbed(v_min=patch_length_range[0], v_max=patch_length_range[1], embed_dim=embed_dim)

        # Learnable CLS token(s)
        self.cls_token = nn.Parameter(torch.randn(1, num_cls_tokens, embed_dim) * 0.02)

        # Learnable Mask token
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerEncoderLayerWithRoPE(
                d_model=embed_dim,
                n_heads=n_heads,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                use_swiglu=use_swiglu,
            )
            for _ in range(n_layers)
        ])

        self.final_norm = nn.LayerNorm(embed_dim)
        self._init_weights()

    def _init_weights(self):
        """
        初始化权重
        :return:
        """
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.apply(self._init_module_weights)

    @staticmethod
    def _init_module_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def _get_ibot_mask(
            self,
            src_key_padding_mask: torch.Tensor,
            mask_ratio_range: Tuple[float, float] = (0.1, 0.5),
    ) -> torch.Tensor:
        """
        对有效 patch 随机生成 iBOT mask，padding 位置不 mask。
        每个样本独立采样 mask ratio ∈ [mask_ratio_min, mask_ratio_max]。

        Args:
            src_key_padding_mask: [B, num_patches], True = padding
            mask_ratio_range: (min, max)

        Returns:
            ibot_mask: [B, num_patches] bool, True = masked
        """

        B, N = src_key_padding_mask.shape
        valid_mask = ~src_key_padding_mask # [B, N], True = valid

        # 每个样本独立采样一个 mask ratio
        mask_ratios = torch.empty(B, device=src_key_padding_mask.device).uniform_(
            mask_ratio_range[0], mask_ratio_range[1]
        )  # [B]

        # 在 [0, 1) 均匀随机，padding 位置设为 inf 确保不被选中
        rand = torch.rand(B, N, device=src_key_padding_mask.device)
        rand[~valid_mask] = float("inf") # padding 位置不会被选中

        # 每个样本有效 patch 数量及需要 mask 的数量
        num_valid = valid_mask.sum(dim=-1).float()           # [B]
        num_to_mask = (num_valid * mask_ratios).long().clamp(min=1)  # [B]

        sorted_indices = rand.argsort(dim=-1)  # [B, N]

        ibot_mask = torch.zeros(B, N, dtype=torch.bool, device=src_key_padding_mask.device)
        for i in range(B):
            k = num_to_mask[i].item()
            ibot_mask[i, sorted_indices[i, :k]] = True

        return ibot_mask

    def _normalize_layer_indices(self, layer_indices: Optional[List[int]]) -> List[int]:
        """将负索引转为正索引并校验范围。"""
        n_layers = len(self.layers)
        normalized: List[int] = []
        for idx in layer_indices:
            real_idx = idx if idx >= 0 else n_layers + idx
            if real_idx < 0 or real_idx >= n_layers:
                raise ValueError(
                    f"layer index out of range: {idx}, n_layers={n_layers}"
                )
            normalized.append(real_idx)
        return sorted(set(normalized))

    # ------------------------------------------------------------------
    # 共享的 embedding + position 预处理逻辑
    # ------------------------------------------------------------------
    def _prepare_tokens(
            self,
            x: torch.Tensor,
            src_key_padding_mask: torch.Tensor,
            padded_patch_lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        准备输入 Transformer 的 token 表征、padding mask、position_ids 和 rope_mask。

        Returns:
            x_full:        [B, 1+N, D]（已含 CLS）
            full_pad_mask: [B, 1+N]
            position_ids:  [B, 1+N]
            rope_mask:     [B, 1+N]
        """
        if x.ndim == 3:
            x = x.unsqueeze(1)
        B, C, N, L = x.shape

        x = self.patch_embed(x)  # [B, N, D]
        # x = x + self.length_embed(padded_patch_lengths)  # [B, N, D]

        cls = self.cls_token.expand(B, -1, -1)  # [B, num_cls, D]
        x_full = torch.cat([cls, x], dim=1)  # [B, num_cls+N, D]

        cls_pad = torch.zeros(
            B, self.num_cls_tokens, dtype=torch.bool, device=x.device
        )
        full_pad_mask = torch.cat([cls_pad, src_key_padding_mask], dim=1)

        position_ids, rope_mask = compute_position_ids_and_rope_mask(
            full_pad_mask, num_cls_tokens=self.num_cls_tokens
        )
        return x_full, full_pad_mask, position_ids, rope_mask

    def _encode_tokens(
            self,
            x: torch.Tensor,
            src_key_padding_mask: torch.Tensor,
            padded_patch_lengths: torch.Tensor,
            apply_mask: bool = True,
            mask_ratio_range: Tuple[float, float] = (0.1, 0.5),
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:

        if x.ndim == 3:
            x = x.unsqueeze(1)
        B, C, N, L = x.shape

        x = self.patch_embed(x)
        # x = x + self.length_embed(padded_patch_lengths)

        ibot_mask = None
        if apply_mask:
            ibot_mask = self._get_ibot_mask(src_key_padding_mask, mask_ratio_range)
            mask_token = self.mask_token.expand(B, N, -1)
            x = torch.where(ibot_mask.unsqueeze(-1), mask_token, x)

        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)

        cls_pad = torch.zeros(B, self.num_cls_tokens, dtype=torch.bool, device=x.device)
        full_pad_mask = torch.cat([cls_pad, src_key_padding_mask], dim=1)

        position_ids, rope_mask = compute_position_ids_and_rope_mask(
            full_pad_mask, num_cls_tokens=self.num_cls_tokens
        )

        for layer in self.layers:
            x = layer(
                src=x,
                position_ids=position_ids,
                rope_mask=rope_mask,
                src_key_padding_mask=full_pad_mask,
            )

        x = self.final_norm(x)

        cls_tokens = x[:, :self.num_cls_tokens, :]
        patch_tokens = x[:, self.num_cls_tokens:, :]
        return cls_tokens, patch_tokens, ibot_mask

    def forward(
            self,
            x: torch.Tensor,
            src_key_padding_mask: torch.Tensor,
            padded_patch_lengths: torch.Tensor,
            apply_mask: bool = False,
            mask_ratio_range: Tuple[float, float] = (0.1, 0.5),
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass for training/feature extraction.

        Args:
            x: [B, C, N, patch_len] or [B, N, patch_len]
            src_key_padding_mask: [B, N] bool, True = padding
            padded_patch_lengths: [B, N, 1]
            apply_mask: 是否应用 iBOT mask（训练时 True，特征提取时 False）
            mask_ratio_range: mask 比例范围

        Returns:
            cls_tokens: [B, num_cls_tokens, embed_dim]
            patch_tokens: [B, N, embed_dim]
            ibot_mask: [B, N] bool or None
        """
        return self._encode_tokens(
            x,
            src_key_padding_mask,
            padded_patch_lengths,
            apply_mask,
            mask_ratio_range
        )

    def extract_all_layers(
        self,
        x: torch.Tensor,
        src_key_padding_mask: torch.Tensor,
        padded_patch_lengths: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        提取所有层的 CLS 和 Patch 表征。

        Args:
            x: [B, C, N, patch_len]
            src_key_padding_mask: [B, N] bool, True = padding
            padded_patch_lengths: [B, N, 1]

        Returns:
            cls_tokens_list: list of [B, num_cls, D], length = n_layers
            patch_tokens_list: list of [B, N, D], length = n_layers
        """
        x_full, full_pad_mask, position_ids, rope_mask = self._prepare_tokens(
            x, src_key_padding_mask, padded_patch_lengths
        )

        cls_tokens_list: List[torch.Tensor] = []
        patch_tokens_list: List[torch.Tensor] = []
        n_layers = len(self.layers)

        for i, layer in enumerate(self.layers):
            x_full = layer(
                src=x_full,
                position_ids=position_ids,
                rope_mask=rope_mask,
                src_key_padding_mask=full_pad_mask,
            )
            # 只有最后一层才过 final_norm，与 forward() 语义一致
            x_out = self.final_norm(x_full) if i == n_layers - 1 else x_full
            cls_tokens_list.append(x_out[:, :self.num_cls_tokens, :])
            patch_tokens_list.append(x_out[:, self.num_cls_tokens:, :])

        return cls_tokens_list, patch_tokens_list

    def extract_features(
        self,
        x: torch.Tensor,
        src_key_padding_mask: torch.Tensor,
        padded_patch_lengths: torch.Tensor,
        layer_indices: Optional[List[int]] = None,
        normalize: bool = False,
    ) -> Dict[int, Dict[str, torch.Tensor]]:
        """
        提取指定层的特征。

        Args:
            x: [B, C, N, patch_len]
            src_key_padding_mask: [B, N] bool, True = padding
            padded_patch_lengths: [B, N, 1]
            layer_indices: 要提取的层索引，None = 所有层（包括 embedding layer）
            normalize: 是否对特征进行 L2 归一化

        Returns:
            features: dict {layer_idx: {'cls': tensor, 'patches': tensor}}
        """
        cls_list, patch_list = self.extract_all_layers(x, src_key_padding_mask, padded_patch_lengths)
        n_layers = len(cls_list)

        if layer_indices is None:
            layer_indices = list(range(n_layers))
        normalized_indices = self._normalize_layer_indices(layer_indices)

        features = {}
        for idx in normalized_indices:
            cls_out = cls_list[idx]
            patch_out = patch_list[idx]
            # 最后一层已经过 final_norm；中间层按需 normalize
            if normalize and idx < n_layers - 1:
                cls_out = F.layer_norm(cls_out, [self.embed_dim])
                patch_out = F.layer_norm(patch_out, [self.embed_dim])
            features[idx] = {"cls": cls_out, "patches": patch_out}

        return features


# ----------------------------------------------------------------------
# 快速验证
# ----------------------------------------------------------------------
if __name__ == "__main__":
    B, C, N, L = 2, 1, 128, 16
    model = DinoTS(
        patch_size=16,
        patch_length_range=[4, 64],
        in_chans=1,
        embed_dim=256,
        n_heads=8,
        n_layers=4,
        dim_feedforward=1024,
        dropout=0.1,
        num_cls_tokens=1,
    )
    x = torch.randn(B, C, N, L)
    pad_mask = torch.zeros(B, N, dtype=torch.bool)
    pad_mask[0, 100:] = True
    lengths = torch.randint(4, 16, (B, N, 1))

    # --- forward ---
    cls, patches, mask = model(x, pad_mask, lengths, apply_mask=True)
    print(f"[forward] cls={cls.shape}, patches={patches.shape}, ibot_mask={mask.shape}")
    print(f"masked per sample: {mask.sum(dim=-1)}")

    # --- extract_all_layers ---
    print("\n--- extract_all_layers ---")
    cls_list, patch_list = model.extract_all_layers(x, pad_mask, lengths)
    print(f"n_layers returned: {len(cls_list)}")
    for i, (c, p) in enumerate(zip(cls_list, patch_list)):
        print(f"  layer {i}: cls={c.shape}, patches={p.shape}")

    # 验证最后一层与 forward（无 mask）一致
    # 注意：需在 eval 模式 + no_grad 下对比，训练模式 dropout 会引入随机差异
    model.eval()
    with torch.no_grad():
        cls_fwd, patches_fwd, _ = model(x, pad_mask, lengths, apply_mask=False)
        cls_list_eval, patch_list_eval = model.extract_all_layers(x, pad_mask, lengths)
    max_diff_cls = (cls_list_eval[-1] - cls_fwd).abs().max().item()
    max_diff_patch = (patch_list_eval[-1] - patches_fwd).abs().max().item()
    print(f"\n[一致性校验] last layer vs forward (eval mode): "
          f"cls_diff={max_diff_cls:.2e}, patch_diff={max_diff_patch:.2e}  "
          f"({'PASS' if max_diff_cls < 1e-5 and max_diff_patch < 1e-5 else 'FAIL'})")
    model.train()

    # --- extract_features ---
    print("\n--- extract_features ---")
    features = model.extract_features(x, pad_mask, lengths, layer_indices=[0, 2, -1])
    for layer_idx, feat in features.items():
        print(f"  layer {layer_idx}: cls={feat['cls'].shape}, patches={feat['patches'].shape}")