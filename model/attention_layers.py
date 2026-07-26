import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SimpleMultiheadAttention(nn.Module):
    """
    简化版多头注意力：
    - Value 不经过线性投影，直接使用原始值
    - 去除最后的输出线性投影层
    """

    def __init__(self, embed_dim, num_heads, dropout=0.0, bias=True, batch_first=False):
        super().__init__()

        assert embed_dim % num_heads == 0, "embed_dim 必须能被 num_heads 整除"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout
        self.batch_first = batch_first

        # 只对 Query 和 Key 进行线性投影
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

        # Value 不需要投影，直接使用原始值
        # 最后也不需要输出投影层

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        if self.q_proj.bias is not None:
            nn.init.constant_(self.q_proj.bias, 0.)
            nn.init.constant_(self.k_proj.bias, 0.)

    def forward(self, query, key, value, attn_mask=None, key_padding_mask=None,
                need_weights=True, average_attn_weights=True):
        """
        参数:
            query: (L, N, E) 或 (N, L, E) 如果 batch_first=True
            key: (S, N, E) 或 (N, S, E)
            value: (S, N, E) 或 (N, S, E) - 将直接使用，不投影
            attn_mask: (L, S) 或 (N*num_heads, L, S)
            key_padding_mask: (N, S)
            need_weights: 是否返回注意力权重
            average_attn_weights: 是否对多头的注意力权重取平均

        返回:
            attn_output: (L, N, E) 或 (N, L, E)
            attn_weights: (N, L, S) 或 None
        """
        # 处理 batch_first
        if self.batch_first:
            query, key, value = query.transpose(0, 1), key.transpose(0, 1), value.transpose(0, 1)

        # 获取维度信息
        tgt_len, batch_size, embed_dim = query.shape
        src_len = key.shape[0]

        # 1. 线性投影 Q 和 K
        q = self.q_proj(query)  # (L, N, E)
        k = self.k_proj(key)  # (S, N, E)
        v = value  # (S, N, E) - 直接使用原始值，不投影

        # 2. 分割成多个头并调整维度
        # (L, N, E) -> (L, N, num_heads, head_dim) -> (N, num_heads, L, head_dim)
        q = q.contiguous().view(tgt_len, batch_size, self.num_heads, self.head_dim).transpose(0, 1).transpose(1, 2)
        k = k.contiguous().view(src_len, batch_size, self.num_heads, self.head_dim).transpose(0, 1).transpose(1, 2)
        v = v.contiguous().view(src_len, batch_size, self.num_heads, self.head_dim).transpose(0, 1).transpose(1, 2)

        # 现在形状为: (N, num_heads, L/S, head_dim)

        # 3. 计算缩放点积注意力
        # scores: (N, num_heads, L, S)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 4. 应用 attention mask
        if attn_mask is not None:
            if attn_mask.dim() == 2:
                # (L, S) -> (1, 1, L, S)
                attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)
            scores = scores + attn_mask

        # 5. 应用 key_padding_mask
        if key_padding_mask is not None:
            # (N, S) -> (N, 1, 1, S)
            key_padding_mask = key_padding_mask.unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(key_padding_mask, float('-inf'))

        # 6. Softmax 归一化
        attn_weights = F.softmax(scores, dim=-1)  # (N, num_heads, L, S)

        # 7. 加权求和
        attn_output = torch.matmul(attn_weights, v)  # (N, num_heads, L, head_dim)

        # 9. 拼接多头输出
        # (N, num_heads, L, head_dim) -> (N, L, num_heads, head_dim) -> (L, N, E)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, tgt_len, embed_dim).transpose(0, 1)

        # 注意：这里不再进行最后的线性投影

        # 处理 batch_first
        if self.batch_first:
            attn_output = attn_output.transpose(0, 1)

        # 处理注意力权重
        if need_weights:
            if average_attn_weights:
                # 对所有头取平均: (N, num_heads, L, S) -> (N, L, S)
                attn_weights = attn_weights.mean(dim=1)
            else:
                # 返回所有头的权重
                attn_weights = attn_weights
        else:
            attn_weights = None

        return attn_output, attn_weights


# 测试代码
if __name__ == "__main__":
    # 设置参数
    embed_dim = 512
    num_heads = 8
    seq_len = 10
    batch_size = 4

    # 创建模型（注意：dropout设为0，因为硬注意力不应该使用dropout）
    simple_attn = SimpleMultiheadAttention(embed_dim, num_heads, dropout=0.0)

    # 创建输入数据
    query = torch.rand(seq_len, batch_size, embed_dim)
    key = torch.rand(seq_len, batch_size, embed_dim)
    value = torch.rand(seq_len, batch_size, embed_dim)

    print("=" * 60)
    print("简化版多头注意力测试")
    print("=" * 60)

    # 前向传播
    output, weights = simple_attn(query, key, value)

    print(f"输入形状:")
    print(f"  Query: {query.shape}")
    print(f"  Key:   {key.shape}")
    print(f"  Value: {value.shape}")
    print(f"\n输出形状:")
    print(f"  输出:   {output.shape}")
    print(f"  注意力权重: {weights.shape}")

    print(f"\n注意力权重分析:")
    print(f"  非零元素比例: {(weights != 0).float().mean().item():.4f} (理论值: {1 / seq_len:.4f})")
    print(f"  每行非零元素数: {(weights[0, 0] != 0).sum().item()} / {weights.shape[-1]} (应该为 1)")
    print(f"\n示例 - 第一个样本，前3个位置的注意力权重:")
    for i in range(min(3, weights.shape[1])):
        attn_row = weights[0, i]
        max_idx = attn_row.argmax().item()
        print(f"  位置{i}: 最大值在索引{max_idx}, 值={attn_row[max_idx].item():.6f}")
        print(f"         前10个值: {attn_row[:10]}")

    # 验证one-hot性质
    print(f"\n验证 one-hot 性质:")
    print(f"  所有行的和都为1.0: {torch.allclose(weights.sum(dim=-1), torch.ones_like(weights.sum(dim=-1)))}")
    print(f"  每行非零元素数量: {[(weights[0, i] != 0).sum().item() for i in range(min(3, weights.shape[1]))]}")
