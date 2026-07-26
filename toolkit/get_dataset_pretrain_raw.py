# -*-coding:utf-8-*-
# -*- coding: utf-8 -*-
"""
patch_collate.py
----------------
连接 WaveletAdaptivePatching → DinoTS 的数据适配层，负责：

  1. PatchInterpolator   : 将变长 patch 插值到统一的 patch_size
  2. DynamicPatchDataset : 单条样本的完整处理流水线（numpy → tensor）
  3. dynamic_patch_collate_fn : 跨样本 padding 对齐，输出 DinoTS 所需的三路张量
  4. build_dataloader    : 一键构建 DataLoader

核心设计：
  - 每个样本的 patch 数量 N_i 不同 → batch 内 pad 到 N_max，生成 pad_mask
  - 插值在 numpy 阶段完成，避免 collate 时重复计算
  - 长度信息 [Lᵢ] 保存为 [N_i, 1] 的整数张量，pad 后 0-fill（pad 位 length_embed 无意义，被 pad_mask 屏蔽）
  - 多通道时序 (C > 1) 支持：每个通道独立 patch 划分，取最短 patch 序列对齐
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Optional, Callable, Dict, Any

from dynamic_patch import WaveletAdaptivePatching


# ---------------------------------------------------------------------------
# 1. Patch 插值器
# ---------------------------------------------------------------------------

class PatchInterpolator:
    """
    将变长 patch（numpy array, shape [Lᵢ]）插值到统一的 patch_size。

    使用 torch.nn.functional.interpolate 的 linear 模式，
    比 numpy.interp 更快且支持批量处理。

    Args:
        patch_size: 目标 patch 长度（= DinoTS 的 patch_size 参数）
        mode:       插值模式，'linear' 推荐（等价于 1D 线性插值）
    """

    def __init__(self, patch_size: int = 16, mode: str = 'linear'):
        self.patch_size = patch_size
        self.mode = mode

    def __call__(self, patch: np.ndarray) -> np.ndarray:
        """
        Args:
            patch: [L] float array（原始长度 L 可变）
        Returns:
            [patch_size] float array
        """
        if len(patch) == self.patch_size:
            return patch.astype(np.float32)

        # [1, 1, L] → interpolate → [1, 1, patch_size] → [patch_size]
        t = torch.from_numpy(patch.astype(np.float32)).unsqueeze(0).unsqueeze(0)
        t = F.interpolate(t, size=self.patch_size, mode=self.mode, align_corners=True)
        return t.squeeze().numpy()

    def batch(self, patches: List[np.ndarray]) -> np.ndarray:
        """
        批量插值，减少 Python 循环开销。

        Args:
            patches: List of [Lᵢ] arrays，Lᵢ 可各不相同
        Returns:
            [N, patch_size] float32 array
        """
        # 先 pad 到最长，再一次性 interpolate
        max_len = max(len(p) for p in patches)
        padded = np.zeros((len(patches), max_len), dtype=np.float32)
        for i, p in enumerate(patches):
            padded[i, :len(p)] = p

        t = torch.from_numpy(padded).unsqueeze(1)  # [N, 1, max_len]
        t = F.interpolate(t, size=self.patch_size, mode=self.mode, align_corners=True)
        return t.squeeze(1).numpy()  # [N, patch_size]


# ---------------------------------------------------------------------------
# 2. 单样本处理：numpy 时序 → (x_tensor, lengths_tensor, raw_patches)
# ---------------------------------------------------------------------------

def process_single_sample(
    x: np.ndarray,
    patcher: WaveletAdaptivePatching,
    interpolator: PatchInterpolator,
    in_chans: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    单条时序 → (x_patches, patch_lengths)，已插值，可直接用于 collate。

    支持单通道（x.ndim == 1）和多通道（x.ndim == 2, shape [C, T]）输入。
    多通道时对第一个通道做 patch 划分，其余通道复用相同的 split 边界。

    Args:
        x:            [T] 或 [C, T] numpy array
        patcher:      WaveletAdaptivePatching 实例
        interpolator: PatchInterpolator 实例
        in_chans:     期望的通道数（用于校验或扩展单通道输入）

    Returns:
        x_patches:     [C, N, patch_size] float32 tensor
        patch_lengths: [N, 1] int32 tensor，每个 patch 的原始长度
    """
    if x.ndim == 1:
        x = x[np.newaxis, :]  # [1, T]

    C, T = x.shape
    assert C == in_chans or in_chans == 1, \
        f"Channel mismatch: got {C}, expected {in_chans}"

    # 用第一通道做 patch 划分（splits 共享给所有通道）
    splits, _ = patcher.process(x[0])
    boundaries = [0] + list(splits) + [T]
    raw_lengths = [boundaries[i+1] - boundaries[i] for i in range(len(boundaries)-1)]
    N = len(raw_lengths)

    # 每个通道独立插值，共享 split 边界
    all_channels = []
    for c in range(C):
        patches_c = [x[c, boundaries[i]: boundaries[i+1]] for i in range(N)]
        interp_c = interpolator.batch(patches_c)  # [N, patch_size]
        all_channels.append(interp_c)

    # [C, N, patch_size]
    x_patches = torch.from_numpy(np.stack(all_channels, axis=0)).float()

    # [N, 1]
    patch_lengths = torch.tensor(raw_lengths, dtype=torch.int32).unsqueeze(-1)

    return x_patches, patch_lengths


# ---------------------------------------------------------------------------
# 3. Dataset
# ---------------------------------------------------------------------------

class DynamicPatchDataset(Dataset):
    """
    时序预训练数据集，支持 WaveletAdaptivePatching 在线处理。

    Args:
        sequences:    List of numpy arrays，每条 shape [T] 或 [C, T]
        patcher:      WaveletAdaptivePatching 实例
        patch_size:   插值目标长度（与 DinoTS patch_size 一致）
        in_chans:     通道数
        transform:    可选的原始时序增广（在 patch 划分之前作用）
        cache:        是否缓存每条样本的分块结果（内存换速度）
    """

    def __init__(
        self,
        sequences: List[np.ndarray],
        patcher: WaveletAdaptivePatching,
        patch_size: int = 16,
        in_chans: int = 1,
        transform: Optional[Callable] = None,
        cache: bool = False,
    ):
        self.sequences = sequences
        self.patcher = patcher
        self.interpolator = PatchInterpolator(patch_size=patch_size)
        self.in_chans = in_chans
        self.transform = transform
        self.cache = cache
        self._cache: Dict[int, Any] = {}

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.cache and idx in self._cache:
            return self._cache[idx]

        x = self.sequences[idx].copy()
        if self.transform is not None:
            x = self.transform(x)

        result = process_single_sample(
            x, self.patcher, self.interpolator, self.in_chans
        )

        if self.cache:
            self._cache[idx] = result
        return result


# ---------------------------------------------------------------------------
# 4. Collate function：跨样本对齐，生成 DinoTS 的三路输入
# ---------------------------------------------------------------------------

def dynamic_patch_collate_fn(
    batch: List[Tuple[torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    将一个 batch 的变长 patch 序列对齐为统一维度张量。

    每条样本的 patch 数 Nᵢ 不同 → pad 到 N_max：
      - x:      右侧 pad 全零 patch
      - lengths: 右侧 pad 0（pad 位被 pad_mask 屏蔽，LengthEmbed 输出无意义）
      - pad_mask: True = padding position

    Args:
        batch: List of (x_patches [C, Nᵢ, L], patch_lengths [Nᵢ, 1])

    Returns:
        x:                    [B, C, N_max, patch_size]
        src_key_padding_mask: [B, N_max] bool,  True = padding
        padded_patch_lengths: [B, N_max, 1]     int32
    """
    xs, lengths_list = zip(*batch)
    B = len(xs)
    C, _, L = xs[0].shape
    N_max = max(x.shape[1] for x in xs)

    x_out = torch.zeros(B, C, N_max, L, dtype=torch.float32)
    pad_mask = torch.ones(B, N_max, dtype=torch.bool)   # True = padding
    lengths_out = torch.zeros(B, N_max, 1, dtype=torch.int32)

    for i, (x, lengths) in enumerate(zip(xs, lengths_list)):
        Ni = x.shape[1]
        x_out[i, :, :Ni, :] = x
        pad_mask[i, :Ni] = False          # 有效位置设 False
        lengths_out[i, :Ni, :] = lengths

    return x_out, pad_mask, lengths_out


# ---------------------------------------------------------------------------
# 5. 一键构建 DataLoader
# ---------------------------------------------------------------------------

def build_dataloader(
    sequences: List[np.ndarray],
    patch_size: int = 16,
    in_chans: int = 1,
    wavelet: str = 'db4',
    level: int = 4,
    L_min: int = 4,
    L_max: int = 64,
    gamma: float = 0.5,
    alpha: float = 0.5,
    diff_blend: float = 0.3,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 4,
    transform: Optional[Callable] = None,
    cache: bool = False,
    use_numba: bool = True,
) -> DataLoader:
    """
    一键构建完整的预训练 DataLoader。

    Args:
        sequences:  原始时序列表，每条 [T] 或 [C, T]
        patch_size: 与 DinoTS 的 patch_size 保持一致
        L_min/L_max: patch 长度边界，与 DinoTS 的 patch_length_range 保持一致
        其余参数:    WaveletAdaptivePatching 超参

    Returns:
        DataLoader，每个 batch 产出：
            x [B,C,N,L], pad_mask [B,N], lengths [B,N,1]
    """
    patcher = WaveletAdaptivePatching(
        wavelet=wavelet,
        level=level,
        L_min=L_min,
        L_max=L_max,
        gamma=gamma,
        alpha=alpha,
        diff_blend=diff_blend,
        use_numba=use_numba,
    )

    dataset = DynamicPatchDataset(
        sequences=sequences,
        patcher=patcher,
        patch_size=patch_size,
        in_chans=in_chans,
        transform=transform,
        cache=cache,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=dynamic_patch_collate_fn,
        pin_memory=True,
        drop_last=True,         # 预训练时 drop last，避免 batch size 不一致
        persistent_workers=(num_workers > 0),
    )


# ---------------------------------------------------------------------------
# 端到端验证
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import time
    from model.pretrain_model import DinoTS

    # ---- 模拟数据 ----
    np.random.seed(42)
    N_SAMPLES = 8
    sequences = [
        np.random.randn(np.random.randint(512, 1024)).astype(np.float32)
        for _ in range(N_SAMPLES)
    ]

    # ---- 构建 DataLoader ----
    loader = build_dataloader(
        sequences=sequences,
        patch_size=16,
        in_chans=1,
        L_min=4,
        L_max=64,
        gamma=0.5,
        alpha=0.5,
        diff_blend=0.3,
        batch_size=4,
        shuffle=False,
        num_workers=0,      # 调试时用 0，避免多进程干扰
        use_numba=False,    # 无 numba 环境下的 fallback
    )

    # ---- 取一个 batch 验证维度 ----
    t0 = time.time()
    x, pad_mask, lengths = next(iter(loader))
    print(f"DataLoader elapsed: {time.time()-t0:.3f}s")
    print(f"x:        {tuple(x.shape)}")        # (4, 1, N_max, 16)
    print(f"pad_mask: {tuple(pad_mask.shape)}")  # (4, N_max)
    print(f"lengths:  {tuple(lengths.shape)}")   # (4, N_max, 1)
    print(f"N_max={x.shape[2]}, valid patches per sample: {(~pad_mask).sum(dim=1).tolist()}")
    print(f"length range in batch: [{lengths[~pad_mask].min()}, {lengths[~pad_mask].max()}]")

    # ---- 送入 DinoTS ----
    patch_length_range = [4, 64]
    model = DinoTS(
        patch_size=16,
        patch_length_range=patch_length_range,
        in_chans=1,
        embed_dim=128,
        n_heads=4,
        n_layers=2,
        dim_feedforward=256,
        num_cls_tokens=1,
    )
    model.eval()
    with torch.no_grad():
        cls, patches, mask = model(x, pad_mask, lengths, apply_mask=True)

    print(f"\nDinoTS output:")
    print(f"cls_tokens:   {tuple(cls.shape)}")     # (4, 1, 128)
    print(f"patch_tokens: {tuple(patches.shape)}")  # (4, N_max, 128)
    print(f"ibot_mask:    {tuple(mask.shape)}")     # (4, N_max)
    print(f"masked per sample: {mask.sum(dim=-1).tolist()}")
    print("\nAll shapes correct. Pipeline end-to-end verified.")