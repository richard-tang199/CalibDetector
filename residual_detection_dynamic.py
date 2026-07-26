# -*- coding: utf-8 -*-
"""
residual_detection_dynamic.py
-----------------------------
基于预训练 MOMENT 多层 patch 表征的残差异常检测（WaveletAdaptivePatching 版本）。
与 ResidualDetectionCenter (固定分块) 的区别：
  - 使用 WaveletAdaptivePatching 自适应分 patch
  - 变长 patch 经 Catmull-Rom 插值到 MOMENT 的 patch_size=8 后拼接为 512 长度输入
  - 动态计算窗口中心对应的 patch index（替代固定 feature_index=32）
  - 使用 SequenceWindowConversion.windows_to_sequence 进行分数→序列的转换
"""

import os
import json
import torch
import datetime
import numpy as np
import pandas as pd
from tqdm import tqdm
from typing import Any, Dict, List, Union, Tuple, Optional
from argparse import Namespace
import argparse
import wandb
import time
import math
from torch.utils.data import Dataset, DataLoader
import multiprocessing
from residual_detection import ResidualDetection
from moment.utils.config import Config
from moment.utils.utils import parse_config
from toolkit.dynamic_patch import WaveletAdaptivePatching, UniformPatching
from toolkit.resample import (
    batch_interp_1d_catmull,
    batch_extract_freq_features,
    batch_interp_1d_linear,
)
from toolkit.tools import SequenceWindowConversion
from toolkit.ema_prototype_updater import EMAPrototypeUpdater
import warnings

os.environ["HTTP_PROXY"] = "http://127.0.0.1:7890"
os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7890"

warnings.filterwarnings("ignore")

# Evaluation groups per dataset (UCR uses 001-250; TSB_AD uses the curated subset,
# matching meta_detection.MetaDetection.tsb_ad_eval_groups).
UCR_GROUPS = [str(i).zfill(3) for i in range(1, 251)]
TSB_AD_GROUPS = (
    [str(i).zfill(3) for i in range(29, 140)]  # WSD
    + [str(i).zfill(3) for i in range(170, 178)]  # MITDB
    + ["219", "222", "223", "224"]  # LTDB
    + [str(i).zfill(3) for i in range(234, 237)]  # SED
    + [str(i).zfill(3) for i in range(237, 257)]  # SVDB
)

# =========================================================================
# Dataset & Collate for WaveletAdaptivePatching + MOMENT backbone
# =========================================================================


class MomentWindowPatchDataset(Dataset):
    """
    对预切好的滑动窗口逐条施加 WaveletAdaptivePatching。
    输出变长 patches 及其真实长度。
    """

    def __init__(self, windows: np.ndarray, patcher: WaveletAdaptivePatching):
        self.windows = windows
        self.patcher = patcher

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        window = self.windows[idx]
        x = window[:, 0]
        patches, patch_lengths, _ = self.patcher.get_patches(x)
        return patches, patch_lengths


class MomentPatchCollateFn:
    """
    将一个 batch 的变长 patch 集合：
      1. Catmull-Rom 插值到 moment_patch_size (=8)
      2. 拼接 + Padding 到 512 长度 (max_patches=64 个 patch)
      3. 计算每个样本的 center_patch_index（窗口中心对应的 patch）

    产出 MOMENT 所需的 (x, input_mask) + 辅助信息。
    """

    def __init__(self, moment_patch_size: int = 8, max_patches: int = 64):
        self.moment_patch_size = moment_patch_size
        self.max_patches = max_patches
        self.seq_len = max_patches * moment_patch_size  # 512

    def __call__(self, batch):
        patch_list, length_list = zip(*batch)

        resampled = self._resample(list(patch_list))
        x, input_mask, n_patches_per_sample = self._concat_and_pad(resampled)
        center_indices = self._compute_center_indices(length_list)
        patch_lengths_padded = self._build_patch_lengths(length_list)

        return {
            "x": x,
            "input_mask": input_mask,
            "center_indices": center_indices,
            "n_patches": n_patches_per_sample,
            "patch_lengths": patch_lengths_padded,
        }

    def _resample(self, patch_list):
        counts = [len(w) for w in patch_list]
        total = sum(counts)
        total_pts = sum(len(p) for w in patch_list for p in w)

        data = np.empty(total_pts, dtype=np.float64)
        starts = np.empty(total, dtype=np.int64)
        lens = np.empty(total, dtype=np.int64)

        pd_ptr, pp_ptr = 0, 0
        for w in patch_list:
            for p in w:
                arr = np.asarray(p, dtype=np.float64)
                n = len(arr)
                data[pd_ptr : pd_ptr + n] = arr
                starts[pp_ptr] = pd_ptr
                lens[pp_ptr] = n
                pd_ptr += n
                pp_ptr += 1

        x_new = np.linspace(0.0, 1.0, self.moment_patch_size, dtype=np.float64)
        result = batch_interp_1d_catmull(
            data, starts, lens, self.moment_patch_size, x_new
        )

        out, idx = [], 0
        for c in counts:
            out.append(result[idx : idx + c])
            idx += c
        return out

    def _concat_and_pad(self, resampled):
        B = len(resampled)
        n_patches = torch.tensor(
            [min(a.shape[0], self.max_patches) for a in resampled],
            dtype=torch.long,
        )

        x = torch.zeros(B, 1, self.seq_len, dtype=torch.float32)
        input_mask = torch.zeros(B, self.seq_len, dtype=torch.float32)

        for i, a in enumerate(resampled):
            n = min(a.shape[0], self.max_patches)
            seq = a[:n].reshape(-1).astype(np.float32)
            valid_len = min(len(seq), self.seq_len)
            x[i, 0, :valid_len] = torch.from_numpy(seq[:valid_len])
            input_mask[i, :valid_len] = 1.0

        return x, input_mask, n_patches

    def _compute_center_indices(self, length_list):
        B = len(length_list)
        center_indices = torch.zeros(B, dtype=torch.long)

        for i, wl in enumerate(length_list):
            lengths = [l[0] for l in wl]
            total_length = sum(lengths)
            center = total_length / 2.0
            cumsum = 0
            center_idx = 0
            for j, L in enumerate(lengths):
                cumsum += L
                if cumsum > center:
                    center_idx = j
                    break
            center_indices[i] = min(center_idx, self.max_patches - 1)

        return center_indices

    def _build_patch_lengths(self, length_list):
        B = len(length_list)
        out = torch.zeros(B, self.max_patches, dtype=torch.float32)
        for i, wl in enumerate(length_list):
            n = min(len(wl), self.max_patches)
            for j in range(n):
                out[i, j] = wl[j][0]
        return out


# =========================================================================
# Fixed-mode helpers
# =========================================================================


class RawWindowDataset(Dataset):
    def __init__(self, windows_tensor: torch.Tensor):
        self.windows = windows_tensor

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        return self.windows[idx]


class RawWindowCollateFn:
    def __init__(self, feature_index: int = 32):
        self.feature_index = feature_index

    def __call__(self, batch):
        x = torch.stack(batch)
        B, C, L = x.shape
        return {
            "x": x,
            "input_mask": torch.ones(B, L, dtype=torch.float32),
            "center_indices": torch.full((B,), self.feature_index, dtype=torch.long),
            "n_patches": torch.full((B,), 64, dtype=torch.long),
            "patch_lengths": torch.full((B, 64), L / 64, dtype=torch.float32),
        }


# =========================================================================
# Main Detection Class
# =========================================================================


class ResidualDetectionCenter(ResidualDetection):

    def __init__(self, configs: Namespace, **kwargs):
        super().__init__(configs, **kwargs)

        self.use_anomaly_weight: bool = getattr(configs, "use_anomaly_weight", False)
        self.anomaly_weight_alpha: float = float(
            getattr(configs, "anomaly_weight_alpha", 0.5)
        )

        self.enable_dynamic_update: bool = getattr(
            configs, "enable_dynamic_update", False
        )
        self.ema_momentum: float = float(getattr(configs, "ema_momentum", 0.03))
        self.ema_drift_ratio: float = float(getattr(configs, "ema_drift_ratio", 0.1))
        _sbs = getattr(configs, "ema_sub_batch_size", None)
        self.ema_sub_batch_size: Optional[int] = (
            int(_sbs) if (_sbs and int(_sbs) > 0) else None
        )
        # warmup_batches：测试推理开始前，用 valid 数据预热原型的 batch 数。
        # 0=不预热（默认）。valid 数据全量参与更新，消除冷启动时异常分数整体偏高的问题。
        self.ema_warmup_batches: int = int(getattr(configs, "ema_warmup_batches", 0))

        # k 近邻残差：k=1 为最近邻（原有行为），k>1 取 k 个最近原型的 L2 距离均值作为异常分数。
        self.knn_k: int = max(int(getattr(configs, "knn_k", 1)), 1)

        self.result_dir = os.path.join(
            self.result_dir,
            self.embedding_backend,
            self.mode,  # type: ignore
            self.dataset_name,  # pyright: ignore[reportArgumentType]
            f"knn_k{self.knn_k}",
            f"{self.compress_method}_"
            f"stride_{self.stride}_"
            f"test_stride_{self.test_stride}_"
            f"compress_ratio_{int(self.compress_ratio)}_"  # pyright: ignore[reportArgumentType]
            f"weight_{self.use_anomaly_weight}_"
            f"ema_{self.enable_dynamic_update}_"
            f"ema_mom_{self.ema_momentum}_"
            f"sub_{self.ema_sub_batch_size}_"
            f"drift_{self.ema_drift_ratio}_"
            f"warm_{self.ema_warmup_batches}",
        )  # type: ignore

        self.repre_path = os.path.join(
            self.repre_dir,
            self.embedding_backend,
            self.mode,
            self.dataset_name,
            f"{self.compress_method}_"
            f"stride_{self.stride}_"
            f"ratio_{int(self.compress_ratio)}_"  # pyright: ignore[reportArgumentType]
            f"weight_{self.use_anomaly_weight}",
        )  # type: ignore

    # ================================================================ #
    #  Override: Backbone selection (MOMENT vs TiRex)
    # ================================================================ #

    def _build_model(self, **kwargs):
        embedding_backend = str(
            getattr(self.args, "embedding_backend", "moment")
        ).lower()
        self.embedding_backend = embedding_backend

        if embedding_backend == "tirex":
            from model.tirex_embedding import TiRexAnomalyDetection

            checkpoint_path = getattr(
                self.args, "tirex_checkpoint_path", "tirex_weight"
            )
            self.model = TiRexAnomalyDetection(
                checkpoint_path=checkpoint_path,
                device=str(self.device),
                backend="torch",
                choose_layers=self.choose_layers,
            )
            self.model.to(self.device)
            self.logger.info(f"Loaded TiRex pretrained model from: {checkpoint_path}")
        elif embedding_backend == "chronos":
            from model.chronos_embedding import ChronosAnomalyDetection

            checkpoint_path = getattr(
                self.args, "chronos_checkpoint_path", "./chronos-2"
            )
            self.model = ChronosAnomalyDetection(
                checkpoint_path=checkpoint_path,
                device=str(self.device),
                choose_layers=self.choose_layers,
            )
            self.model.to(self.device)
            self.logger.info(f"Loaded Chronos pretrained model from: {checkpoint_path}")
        elif embedding_backend == "patchtst_fm":
            from model.patchtst_fm_embedding import PatchTSTFMAnomalyDetection

            checkpoint_path = getattr(
                self.args,
                "patchtst_fm_checkpoint_path",
                "baselines/methods/foundation_model/patchtst-fm-r1",
            )
            self.model = PatchTSTFMAnomalyDetection(
                checkpoint_path=checkpoint_path,
                device=str(self.device),
                choose_layers=self.choose_layers,
            )
            self.model.to(self.device)
            self.logger.info(
                f"Loaded PatchTST-FM pretrained model from: {checkpoint_path}"
            )
        elif embedding_backend == "moment":
            super()._build_model(**kwargs)
        else:
            raise ValueError(
                f"Unsupported embedding_backend: {embedding_backend!r}; expected 'moment', 'tirex', 'chronos', or 'patchtst_fm'"
            )

        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()

    # ================================================================ #
    #  Override: DataLoader
    # ================================================================ #

    def _get_dataloader(self):
        self._get_dataset()

        if self.embedding_backend == "moment":
            self.moment_patch_size = 8
        elif self.embedding_backend == "tirex":
            self.moment_patch_size = 32
        elif self.embedding_backend == "chronos":
            self.moment_patch_size = 16
        elif self.embedding_backend == "patchtst_fm":
            self.moment_patch_size = 16
        else:
            raise ValueError(
                f"Unsupported embedding_backend: {self.embedding_backend!r}; expected 'moment', 'tirex', 'chronos', or 'patchtst_fm'"
            )

        self.max_patches = 64

        if self.mode != "fixed":
            # chronos / patchtst_fm use a larger patch_size (16), so use coarser
            # adaptive patches; the other backends keep the finer defaults.
            if self.embedding_backend in ("chronos", "patchtst_fm"):
                self.patcher = WaveletAdaptivePatching(L_min=4, L_avg=16, L_max=64)
            else:
                self.patcher = WaveletAdaptivePatching(L_min=4, L_avg=8, L_max=16)
        else:
            self.patcher = UniformPatching(patch_size=self.moment_patch_size)

        valid_loader_dict = {}
        test_loader_dict = {}
        valid_window_converter_dict = {}
        test_window_converter_dict = {}
        patch_len_dict = {}
        label_loader_dict = {}

        all_keys = sorted(self.valid_data_dict.keys() | self.test_data_dict.keys())

        for group_name in all_keys:
            subsequence_length = self.subsequence_dict[group_name]

            window_length = (
                math.ceil(4 * subsequence_length / self.patch_len) * self.patch_len
            )
            if window_length > 512:
                window_length = 512

            if group_name in self.valid_data_dict:
                valid_data = self.valid_data_dict[group_name]
                if valid_data.shape[0] > 5e4:
                    valid_data = valid_data[int(-5e4) :]

                data_len = valid_data.shape[0]
                estimated_windows = max(
                    1, (data_len - int(window_length)) // self.stride + 1
                )
                if estimated_windows > self.max_train_windows:
                    adaptive_stride = (
                        math.ceil(
                            (data_len - window_length) / (self.max_train_windows - 1)
                        )
                        + 4
                    )
                    adaptive_stride = max(adaptive_stride, self.stride)
                else:
                    adaptive_stride = self.stride
                _logger = getattr(self, "logger", None)
                _msg = (
                    f"[{group_name}] train data len={data_len}, "
                    f"est_windows={estimated_windows}, "
                    f"adaptive_stride={adaptive_stride}"
                )
                if _logger is not None:
                    _logger.info(_msg)
                else:
                    print(_msg)

                if self.mode == "fixed":
                    loader, converter = self._make_raw_loader(
                        data=valid_data,
                        batch_size=self.val_batch_size,
                        window_length=window_length,
                        stride=adaptive_stride,
                    )
                else:
                    loader, converter = self._make_moment_loader(
                        data=valid_data,
                        batch_size=self.val_batch_size,
                        window_length=window_length,
                        stride=adaptive_stride,
                    )

                valid_loader_dict[group_name] = loader
                valid_window_converter_dict[group_name] = converter

            if group_name in self.test_data_dict:
                test_data = self.test_data_dict[group_name]
                test_label = self.test_label_dict[group_name]
                if test_label.ndim == 1:
                    test_label = test_label[:, np.newaxis]

                if self.mode == "fixed":
                    loader, converter = self._make_raw_loader(
                        data=test_data,
                        batch_size=self.val_batch_size,
                        window_length=window_length,
                        stride=self.moment_patch_size,
                    )
                else:
                    loader, converter = self._make_moment_loader(
                        data=test_data,
                        batch_size=self.val_batch_size,
                        window_length=window_length,
                        stride=self.test_stride,
                    )

                test_loader_dict[group_name] = loader
                test_window_converter_dict[group_name] = converter

        self.valid_loader_dict = valid_loader_dict
        self.valid_window_converter_dict = valid_window_converter_dict
        self.test_loader_dict = test_loader_dict
        self.test_window_converter_dict = test_window_converter_dict
        self.patch_len_dict = patch_len_dict
        self.label_loader_dict = label_loader_dict

    def _make_moment_loader(self, data, batch_size, window_length, stride):
        converter = SequenceWindowConversion(
            window_size=window_length,
            stride_size=stride,
        )
        windows = converter.sequence_to_windows(data)

        dataset = MomentWindowPatchDataset(windows, self.patcher)
        collate = MomentPatchCollateFn(
            moment_patch_size=self.moment_patch_size,
            max_patches=self.max_patches,
        )

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=0,
            collate_fn=collate,
            pin_memory=True,
        )
        return loader, converter

    def _make_raw_loader(self, data, batch_size, window_length, stride):
        converter = SequenceWindowConversion(
            window_size=window_length,
            stride_size=stride,
        )
        windows = converter.sequence_to_windows(data)
        windows_tensor = torch.tensor(windows, dtype=torch.float32).permute(0, 2, 1)

        dataset = RawWindowDataset(windows_tensor)
        collate = RawWindowCollateFn(feature_index=self.feature_index)

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=0,
            collate_fn=collate,
            pin_memory=True,
        )
        return loader, converter

    @staticmethod
    def _iter_loader_tail_batches(
        loader,
        num_batches: Optional[int] = None,
        batch_size: Optional[int] = None,
    ):
        """按指定 batch_size 重新分批后，截取 DataLoader 末尾若干 batch，并保持原始顺序。"""
        loader_batch_size = loader.batch_size
        effective_batch_size = (
            batch_size if batch_size is not None else loader_batch_size
        )
        if effective_batch_size is None:
            raise ValueError("EMA warmup tail iteration requires a fixed batch_size.")
        effective_batch_size = int(effective_batch_size)
        if effective_batch_size <= 0:
            raise ValueError(
                "EMA warmup tail iteration requires a positive batch_size."
            )

        dataset = loader.dataset
        total = len(dataset)
        if total == 0:
            return

        if loader.drop_last:
            usable_total = (total // effective_batch_size) * effective_batch_size
        else:
            usable_total = total

        if usable_total <= 0:
            return

        if num_batches is not None and num_batches <= 0:
            return

        batch_starts = list(range(0, usable_total, effective_batch_size))
        if num_batches is not None:
            batch_starts = batch_starts[-num_batches:]

        collate_fn = loader.collate_fn
        for start in batch_starts:
            end = min(start + effective_batch_size, usable_total)
            batch_items = [dataset[idx] for idx in range(start, end)]
            yield collate_fn(batch_items)

    # ================================================================ #
    #  Override: Memory Bank
    # ================================================================ #

    def get_memory_bank(self, data_loader) -> torch.Tensor:
        self.model.eval()
        n_chosen = len(self.choose_layers)
        all_layers_patches: List[List[torch.Tensor]] = [[] for _ in range(n_chosen)]

        with torch.no_grad():
            for batch in tqdm(
                data_loader,
                total=len(data_loader),
                desc="Get memory for batches",
                position=1,
                leave=False,
            ):
                x = batch["x"].to(self.device).float()
                input_mask = batch["input_mask"].to(self.device)

                current_batch_layers = self.model.obtain_embedding(x, input_mask)
                n_layers, B, n_patches, hidden_dim = current_batch_layers.shape

                n_patches_per_sample = batch["n_patches"].to(self.device)
                patch_mask = torch.arange(n_patches, device=self.device).unsqueeze(0)
                patch_mask = patch_mask < n_patches_per_sample.unsqueeze(1)

                for l in range(n_chosen):
                    valid_patches = current_batch_layers[l][patch_mask]
                    valid_patches = valid_patches.detach().cpu()
                    all_layers_patches[l].append(valid_patches)

        memory_all_layers = torch.stack(
            [torch.cat(p, dim=0) for p in all_layers_patches], dim=0
        )

        return memory_all_layers

    # ================================================================ #
    #  Override: Activation Stats
    # ================================================================ #

    @staticmethod
    def compute_basis_activation_stats(
        memory_all_layers: torch.Tensor,
        prototypes: torch.Tensor,
        alpha: float = 0.5,
    ) -> torch.Tensor:
        n_layers, M, hidden_dim = memory_all_layers.shape
        _, K, _ = prototypes.shape
        device = memory_all_layers.device

        stats_all_layers = torch.zeros(n_layers, K, 3, device=device)

        for i in range(n_layers):
            E = memory_all_layers[i]
            P = prototypes[i]

            dist_matrix = torch.cdist(E, P, p=2)
            nearest_basis = dist_matrix.argmin(dim=-1)

            counts = torch.bincount(nearest_basis, minlength=K).float()
            freq = counts / M

            mean_dist = torch.zeros(K, device=device)
            activated = counts > 0
            for k in range(K):
                if activated[k]:
                    mask = nearest_basis == k
                    mean_dist[k] = dist_matrix[mask, k].mean()

            rarity = torch.zeros(K, device=device)
            rarity_norm = torch.zeros(K, device=device)
            looseness_norm = torch.zeros(K, device=device)

            if activated.any():
                rarity[activated] = 1.0 / (freq[activated] + 1e-8)

                r_min, r_max = rarity[activated].min(), rarity[activated].max()
                if r_max > r_min:
                    rarity_norm[activated] = (rarity[activated] - r_min) / (
                        r_max - r_min + 1e-8
                    )
                else:
                    rarity_norm[activated] = 0.5

                l_min, l_max = mean_dist[activated].min(), mean_dist[activated].max()
                if l_max > l_min:
                    looseness_norm[activated] = (mean_dist[activated] - l_min) / (
                        l_max - l_min + 1e-8
                    )
                else:
                    looseness_norm[activated] = 0.5

            raw_weight = alpha * rarity_norm + (1.0 - alpha) * looseness_norm

            if activated.any():
                raw_weight[~activated] = raw_weight[activated].max() * 2.0
            else:
                raw_weight[~activated] = 1.0

            w_min, w_max = raw_weight.min(), raw_weight.max()
            if w_max > w_min:
                anomaly_weight = 0.5 + (raw_weight - w_min) / (w_max - w_min + 1e-8)
            else:
                anomaly_weight = torch.ones(K, device=device)

            stats_all_layers[i, :, 0] = freq
            stats_all_layers[i, :, 1] = mean_dist
            stats_all_layers[i, :, 2] = anomaly_weight

        return stats_all_layers

    def obtain_prototypes(self, use_groups: List[Union[str, int]] = None):
        repre_path = self.repre_path

        if use_groups is None:
            use_groups = self.groups

        if not os.path.exists(repre_path):
            os.makedirs(repre_path, exist_ok=True)

        for current_group in tqdm(
            use_groups,
            total=len(use_groups),
            desc=f"Prototypes for groups",
            position=0,
            leave=True,
        ):
            valid_loader = self.valid_loader_dict[current_group]
            try:
                memory_all_layers = self.get_memory_bank(valid_loader)
                prototypes = self.compressor.compress(memory_all_layers)
                torch.save(
                    prototypes,
                    os.path.join(repre_path, f"{current_group}_prototypes.pt"),
                )
                self.logger.info(
                    f"Prototypes saved {current_group} num_prototypes: {prototypes.shape[1]}"
                )

                if getattr(self, "use_anomaly_weight", False):
                    activation_stats = self.compute_basis_activation_stats(
                        memory_all_layers,
                        prototypes,
                        alpha=getattr(self, "anomaly_weight_alpha", 0.5),
                    )
                    torch.save(
                        activation_stats,
                        os.path.join(
                            repre_path, f"{current_group}_activation_stats.pt"
                        ),
                    )
                    self.logger.info(f"Activation stats saved {current_group}")
            except Exception as e:
                self.logger.error(f"Prototypes for group {current_group} {e}")

    @staticmethod
    def upsample_patch_scores(
        patch_scores: np.ndarray,
        patch_lengths: torch.Tensor,
        window_length: int,
    ) -> np.ndarray:
        lengths = patch_lengths.squeeze(-1).int().numpy()
        squeeze = patch_scores.ndim == 2
        if squeeze:
            patch_scores = patch_scores[np.newaxis]

        nL, B, N = patch_scores.shape
        out = np.zeros((nL, B, window_length), dtype=np.float32)

        for b in range(B):
            ptr = 0
            for j in range(N):
                L = int(lengths[b, j])
                if L <= 0:
                    break
                end = min(ptr + L, window_length)
                out[:, b, ptr:end] = patch_scores[:, b, j : j + 1]
                ptr = end

        return out[0] if squeeze else out

    def get_matched_ref_features(
        self, memory_all_layers: torch.Tensor, batch: dict
    ) -> tuple:
        self.model.eval()
        with torch.no_grad():
            x = batch["x"].to(self.device).float()
            input_mask = batch["input_mask"].to(self.device)

            query_all = self.model(x, input_mask)
            n_layers, B, n_patches, hidden_dim = query_all.shape

            n_patches_per_sample = batch["n_patches"].to(self.device)
            patch_mask = torch.arange(n_patches, device=self.device).unsqueeze(0)
            patch_mask = patch_mask < n_patches_per_sample.unsqueeze(1)

            matched_ref_features = np.zeros(
                (n_layers, B, n_patches, hidden_dim), dtype=np.float32
            )
            matched_proto_indices = np.zeros((n_layers, B, n_patches), dtype=np.int64)
            for i in range(n_layers):
                q_flat = query_all[i].reshape(-1, hidden_dim)
                m_flat = memory_all_layers[i].to(self.device)
                dist = torch.cdist(q_flat, m_flat, p=2)
                best_idx = torch.argmin(dist, dim=1)
                matched_ref_features[i] = (
                    m_flat[best_idx].reshape(B, n_patches, hidden_dim).cpu().numpy()
                )
                matched_proto_indices[i] = best_idx.reshape(B, n_patches).cpu().numpy()

            valid_mask = patch_mask.cpu().numpy()

        return (
            query_all.detach().cpu().numpy(),
            matched_ref_features,
            valid_mask,
            matched_proto_indices,
        )

    def _extract_query_features(self, batch: dict):
        """
        只做模型前向推理，不做原型匹配。
        返回 GPU 上的 query tensor，供子批循环内多次复用，避免重复推理。
        """
        self.model.eval()
        with torch.no_grad():
            x = batch["x"].to(self.device).float()
            input_mask = batch["input_mask"].to(self.device)

            query_tensor = self.model(x, input_mask)
            n_patches = query_tensor.shape[2]

            n_patches_per_sample = batch["n_patches"].to(self.device)
            patch_mask = torch.arange(n_patches, device=self.device).unsqueeze(0)
            patch_mask = patch_mask < n_patches_per_sample.unsqueeze(1)
            valid_mask = patch_mask.cpu().numpy()

        return query_tensor, valid_mask

    def _match_sub_batch(
        self,
        query_sub: torch.Tensor,  # [n_layers, B_sub, N, D]  GPU tensor
        prototypes: torch.Tensor,  # [n_layers, K, D]         GPU tensor
    ):
        """
        只做 cdist 最近邻匹配，不做模型推理。
        每次子批循环调用，使用「当前最新原型」。
        支持全 batch（B_sub=B）和子批切片两种输入。
        """
        n_layers, B_sub, N, D = query_sub.shape
        matched_ref = np.zeros((n_layers, B_sub, N, D), dtype=np.float32)
        mi = np.zeros((n_layers, B_sub, N), dtype=np.int64)

        with torch.no_grad():
            for l in range(n_layers):
                q_flat = query_sub[l].reshape(-1, D)
                proto_l = prototypes[l].to(self.device)
                dist = torch.cdist(q_flat, proto_l, p=2)
                idx = torch.argmin(dist, dim=1)
                matched_ref[l] = proto_l[idx].reshape(B_sub, N, D).cpu().numpy()
                mi[l] = idx.reshape(B_sub, N).cpu().numpy()

        return matched_ref, mi

    def _knn_patch_distances(
        self,
        query_sub: torch.Tensor,  # [n_layers, B_sub, N, D]  GPU tensor
        prototypes: torch.Tensor,  # [n_layers, K, D]
    ):
        """
        每个 patch 到原型的 k 近邻平均 L2 距离作为异常分数。
        返回 (patch_dist [n_layers, B_sub, N] float32, top1_idx [n_layers, B_sub, N] int64)。
        k=1 时等价于最近邻残差距离；top1_idx 始终取最近的原型，供 EMA 更新与异常权重使用。
        """
        n_layers, B_sub, N, D = query_sub.shape
        k = max(int(self.knn_k), 1)
        patch_dist = np.zeros((n_layers, B_sub, N), dtype=np.float32)
        top1_idx = np.zeros((n_layers, B_sub, N), dtype=np.int64)

        with torch.no_grad():
            for l in range(n_layers):
                q_flat = query_sub[l].reshape(-1, D)
                proto_l = prototypes[l].to(self.device)
                dist = torch.cdist(q_flat, proto_l, p=2)  # [B_sub*N, K]
                k_eff = min(k, dist.shape[1])
                knn_dist, knn_idx = torch.topk(dist, k_eff, dim=1, largest=False)
                patch_dist[l] = knn_dist.mean(dim=1).reshape(B_sub, N).cpu().numpy()
                top1_idx[l] = knn_idx[:, 0].reshape(B_sub, N).cpu().numpy()

        return patch_dist, top1_idx

    # ================================================================ #
    #  Subset aggregation & result saving (参考 meta_detection.py)
    # ================================================================ #

    def _summarize_eval_results(self, metrics_list: List) -> Dict[str, float]:
        if not metrics_list:
            return {}

        return {
            "metrics/R_AUC_PR": float(
                np.mean([m.vus["R_AUC_PR"] for m in metrics_list])
            ),
            "metrics/VUS_PR": float(np.mean([m.vus["VUS_PR"] for m in metrics_list])),
            "metrics/AUC_PRC": float(
                np.mean([m.point_wise["auc_prc"] for m in metrics_list])
            ),
            "metrics/F1-score": float(
                np.mean([m.point_wise["f1_score"] for m in metrics_list])
            ),
            "metrics/ucr_01": float(
                np.mean([m.ucr["ucr_01"] for m in metrics_list if m.ucr])
            ),
            "metrics/ucr_03": float(
                np.mean([m.ucr["ucr_03"] for m in metrics_list if m.ucr])
            ),
            "metrics/ucr_05": float(
                np.mean([m.ucr["ucr_05"] for m in metrics_list if m.ucr])
            ),
            "metrics/test_duration": float(
                np.sum([m.test_duration for m in metrics_list])
            ),
            "metrics/prototype_prepare_time": float(
                np.sum(
                    [
                        m.train_duration
                        for m in metrics_list
                        if m.train_duration is not None
                    ]
                )
            ),
        }

    @staticmethod
    def _serialize_eval_summary(
        summary: Dict[str, float],
    ) -> Dict[str, Optional[float]]:
        serialized: Dict[str, Optional[float]] = {}
        for key, value in summary.items():
            numeric_value = float(value)
            serialized[key] = numeric_value if math.isfinite(numeric_value) else None
        return serialized

    @staticmethod
    def _flatten_metric_record(
        metric: Any, group: str, choose_layer: Union[int, str]
    ) -> Dict[str, Any]:
        record: Dict[str, Any] = {"group": group, "choose_layer": choose_layer}
        for section in ("point_wise", "ucr", "seAD", "range_based", "vus", "pate"):
            section_value = getattr(metric, section, None)
            if isinstance(section_value, dict):
                for key, value in section_value.items():
                    record[f"{section}/{key}"] = value
        record["test_duration"] = getattr(metric, "test_duration", None)
        record["prototype_prepare_time"] = getattr(metric, "train_duration", None)
        return record

    def _save_eval_summary(
        self,
        summary: Dict[str, float],
        summary_prefix: str,
        current_step: Optional[int] = None,
        metric_records: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        os.makedirs(self.result_dir, exist_ok=True)
        step_suffix = f"_step_{current_step}" if current_step is not None else "_latest"
        summary_path = os.path.join(
            self.result_dir,
            f"{summary_prefix}{step_suffix}.json",
        )
        with open(summary_path, "w", encoding="utf-8") as file:
            json.dump(
                self._serialize_eval_summary(summary),
                file,
                indent=4,
                ensure_ascii=False,
            )
        self.logger.info(f"Saved {summary_prefix} to {summary_path}")

        if metric_records:
            details_path = os.path.join(
                self.result_dir,
                f"{summary_prefix}{step_suffix}.csv",
            )
            pd.DataFrame(metric_records).to_csv(details_path, index=False)
            self.logger.info(
                f"Saved {summary_prefix} per-group details to {details_path}"
            )

    # ================================================================ #
    #  Override: Main Detection Pipeline
    # ================================================================ #

    def obtain_results(
        self,
        use_groups: List[int] = None,
        load_prototype: bool = False,
        embed_layer_list: Tuple[Union[int, str]] = (4, 8, 12, 16, 20, 24),
        agg_method: Union[str, None] = None,
        summary_prefix: Optional[str] = "eval_summary",
    ):
        embed_layer_list = [int(embed_layer) for embed_layer in embed_layer_list]
        assert set(embed_layer_list) <= set(
            self.choose_layers
        ), "embed_layer_list must be a subset of choose_layers"
        assert agg_method in ["mean", "max", None]

        embed_layer_index = [self.choose_layers.index(l) for l in embed_layer_list]

        if use_groups is None:
            use_groups = self.groups

        self.logger.info(f"Testing groups: {use_groups}")

        results_table = wandb.Table(
            columns=["group", "layer", "ucr_01", "auc_prc", "f1_score"],
            log_mode="INCREMENTAL",
            allow_mixed_types=True,
        )

        metrics_list: List = []
        metric_records: List[Dict[str, Any]] = []

        for current_group in tqdm(
            use_groups,
            total=len(use_groups),
            desc="Processing groups",
            position=0,
            leave=True,
        ):
            try:
                test_loader = self.test_loader_dict[current_group]
                test_window_converter = self.test_window_converter_dict[current_group]
                window_length = test_window_converter.window_size

                test_start = time.time()
                if load_prototype:
                    repre_path = self.repre_path
                    prototypes = torch.load(
                        os.path.join(repre_path, f"{current_group}_prototypes.pt"),
                        map_location=self.device,
                    )
                    if getattr(self, "use_anomaly_weight", False):
                        stats_path = os.path.join(
                            repre_path, f"{current_group}_activation_stats.pt"
                        )
                        activation_stats = (
                            torch.load(stats_path, map_location="cpu")
                            if os.path.exists(stats_path)
                            else None
                        )
                        if activation_stats is None:
                            self.logger.warning(
                                f"[{current_group}] use_anomaly_weight=True 但未找到 activation_stats。"
                            )
                    else:
                        activation_stats = None
                else:
                    repre_path = self.repre_path
                    valid_loader = self.valid_loader_dict[current_group]
                    memory_all_layers = self.get_memory_bank(valid_loader)
                    prototypes = self.compressor.compress(memory_all_layers)
                    if getattr(self, "use_anomaly_weight", False):
                        activation_stats = self.compute_basis_activation_stats(
                            memory_all_layers,
                            prototypes,
                            alpha=getattr(self, "anomaly_weight_alpha", 0.5),
                        )
                    else:
                        activation_stats = None

                    os.makedirs(repre_path, exist_ok=True)
                    prototype_path = os.path.join(
                        repre_path, f"{current_group}_prototypes.pt"
                    )
                    torch.save(prototypes.detach().cpu(), prototype_path)
                    self.logger.info(
                        f"Computed & saved prototypes for {current_group} num_prototypes: {prototypes.shape[1]} -> {prototype_path}"
                    )

                if activation_stats is not None:
                    freq_weights_per_layer = activation_stats[:, :, 2].numpy()
                else:
                    freq_weights_per_layer = None

                # ---- 初始化 EMA 原型更新器（每个 group 独立实例）----
                if self.enable_dynamic_update:
                    ema_updater = EMAPrototypeUpdater(
                        prototypes=prototypes,
                        momentum=self.ema_momentum,
                        device=self.device,
                        drift_ratio=self.ema_drift_ratio,
                    )
                    update_mode = (
                        f"子批序贯模式 sub_batch_size={self.ema_sub_batch_size}"
                        if self.ema_sub_batch_size
                        else "批后单次模式"
                    )
                    self.logger.info(
                        f"[{current_group}] EMA 已启用 | momentum={self.ema_momentum} | {update_mode}"
                    )

                    # ---- Warmup：用 valid 数据预热原型，消除冷启动效应 ----
                    if self.ema_warmup_batches > 0:
                        valid_loader_wu = self.valid_loader_dict[current_group]
                        warmup_total = min(
                            self.ema_warmup_batches, len(valid_loader_wu)
                        )
                        warmup_done = 0
                        for wu_batch in tqdm(
                            self._iter_loader_tail_batches(
                                valid_loader_wu,
                                num_batches=warmup_total,
                            ),
                            total=warmup_total,
                            desc="EMA warmup",
                            position=1,
                            leave=False,
                        ):
                            if self.ema_sub_batch_size:
                                wu_query_tensor, wu_valid_mask = (
                                    self._extract_query_features(wu_batch)
                                )
                                wu_query_np = wu_query_tensor.detach().cpu().numpy()
                                _, wu_B, _, _ = wu_query_np.shape
                                wu_sub_size = self.ema_sub_batch_size

                                _, wu_mi_full = self._match_sub_batch(
                                    wu_query_tensor, prototypes
                                )
                                wu_thresholds = ema_updater.compute_thresholds(
                                    wu_query_np,
                                    wu_mi_full,
                                    wu_valid_mask,
                                )

                                for b_start in range(0, wu_B, wu_sub_size):
                                    b_end = min(b_start + wu_sub_size, wu_B)
                                    _, wu_mi_sub = self._match_sub_batch(
                                        wu_query_tensor[:, b_start:b_end],
                                        prototypes,
                                    )
                                    prototypes = ema_updater.step_with_threshold(
                                        query_features=wu_query_np[:, b_start:b_end],
                                        matched_proto_indices=wu_mi_sub,
                                        valid_mask=wu_valid_mask[b_start:b_end],
                                        thresholds=wu_thresholds,
                                    )
                            else:
                                wu_qf, _, wu_valid_mask, wu_mi = (
                                    self.get_matched_ref_features(
                                        memory_all_layers=prototypes,
                                        batch=wu_batch,
                                    )
                                )
                                prototypes = ema_updater.step(
                                    query_features=wu_qf,
                                    matched_proto_indices=wu_mi,
                                    valid_mask=wu_valid_mask,
                                )
                            warmup_done += 1
                        self.logger.info(
                            f"[{current_group}] EMA warmup 完成 | "
                            f"已用 {warmup_done} 个 valid batch 预热原型"
                        )

                    # snapshot 在 warmup 之后：compare_snapshot 仅反映测试阶段漂移
                    ema_updater.snapshot()

                test_all_window_scores = None

                for batch in tqdm(
                    test_loader,
                    total=len(test_loader),
                    desc="Get Test batches",
                    position=1,
                    leave=False,
                ):

                    # ============================================================
                    # 路径 A：子批序贯更新
                    #   条件：enable_dynamic_update=True AND sub_batch_size 已设置
                    #
                    #   两阶段设计：
                    #     阶段一：模型推理（只跑一次）+ 全 batch 匹配 → 计算全局距离阈值
                    #     阶段二：子批循环 → 「用最新原型匹配 → 打分 → 用全 batch 阈值过滤
                    #                        → EMA 更新原型」串行执行
                    #
                    #   保证：
                    #     - threshold 基于全 batch 距离分布，统计稳定，不受子批大小影响
                    #     - 每个子批的 EMA 使用「当前最新原型」，后续子批打分受益于前序更新
                    # ============================================================
                    if self.enable_dynamic_update and self.ema_sub_batch_size:

                        # ① 模型推理（只跑一次，慢）
                        query_tensor, valid_mask = self._extract_query_features(batch)
                        query_np = query_tensor.detach().cpu().numpy()  # [nL, B, N, D]
                        n_layers_b, B, N, D = query_np.shape
                        sub_size = self.ema_sub_batch_size

                        # ② 全 batch 匹配 → 计算 per-layer 全局距离阈值（只读，不更新原型）
                        _, mi_full = self._match_sub_batch(query_tensor, prototypes)
                        thresholds = ema_updater.compute_thresholds(
                            query_np,
                            mi_full,
                            valid_mask,
                        )

                        # 拼接容器
                        patch_distances_full = np.zeros(
                            (n_layers_b, B, N), dtype=np.float32
                        )
                        matched_proto_idx_full = np.zeros(
                            (n_layers_b, B, N), dtype=np.int64
                        )

                        # ③ 子批循环：用最新原型匹配 → 打分 → 用全 batch 阈值过滤 → EMA 更新
                        for b_start in range(0, B, sub_size):
                            b_end = min(b_start + sub_size, B)

                            # 用当前最新原型做子批 k 近邻打分（后序子批受益于前序 EMA 更新）
                            knn_dist_sub, mi_sub = self._knn_patch_distances(
                                query_tensor[:, b_start:b_end],
                                prototypes,
                            )

                            # k 近邻 L2 距离均值打分（基于最新原型）；top1 索引供 EMA 更新
                            patch_distances_full[:, b_start:b_end] = knn_dist_sub
                            matched_proto_idx_full[:, b_start:b_end] = mi_sub

                            # EMA 更新（使用全 batch 阈值过滤，供下一子批使用最新原型）
                            prototypes = ema_updater.step_with_threshold(
                                query_features=query_np[:, b_start:b_end],
                                matched_proto_indices=mi_sub,
                                valid_mask=valid_mask[b_start:b_end],
                                thresholds=thresholds,
                            )

                        patch_distances = patch_distances_full
                        matched_proto_indices = matched_proto_idx_full

                    # ============================================================
                    # 路径 B：批后单次 EMA（sub_batch_size=None）或不启用 EMA
                    # ============================================================
                    else:
                        query_tensor, valid_mask = self._extract_query_features(batch)
                        query_features = query_tensor.detach().cpu().numpy()

                        # k 近邻 L2 距离均值打分；top1 索引供 EMA 更新与异常权重使用
                        patch_distances, matched_proto_indices = (
                            self._knn_patch_distances(query_tensor, prototypes)
                        )

                        # 批后单次 EMA（sub_batch_size=None 时的原有行为）
                        if self.enable_dynamic_update:
                            prototypes = ema_updater.step(
                                query_features=query_features,
                                matched_proto_indices=matched_proto_indices,
                                valid_mask=valid_mask,
                            )

                    # ---- 异常分数加权 ----
                    if freq_weights_per_layer is not None:
                        n_layers_batch = patch_distances.shape[0]
                        layer_idx = np.arange(n_layers_batch)[:, None, None]
                        freq_w = freq_weights_per_layer[
                            layer_idx, matched_proto_indices
                        ]
                        patch_distances = patch_distances * freq_w

                    if self.mode == "fixed":
                        patch_len = self.moment_patch_size
                        window_scores = np.repeat(
                            patch_distances, repeats=patch_len, axis=-1
                        )
                    else:
                        patch_distances_for_up = patch_distances.copy()
                        valid_mask_3d = valid_mask[np.newaxis, :, :]
                        patch_distances_for_up = patch_distances_for_up * valid_mask_3d

                        window_scores = self.upsample_patch_scores(
                            patch_distances_for_up,
                            batch["patch_lengths"],
                            window_length,
                        )

                    if agg_method == "mean":
                        window_scores = window_scores.mean(axis=0)
                    elif agg_method == "max":
                        window_scores = window_scores.max(axis=0)
                    elif agg_method is None:
                        window_scores = window_scores[embed_layer_index]

                    window_scores = np.expand_dims(window_scores, axis=-1)

                    if test_all_window_scores is None:
                        test_all_window_scores = window_scores
                    else:
                        cat_axis = 1 if agg_method is None else 0
                        test_all_window_scores = np.concatenate(
                            [test_all_window_scores, window_scores],
                            axis=cat_axis,
                        )

                # EMA 漂移统计（每个 group 推理完毕后打印）
                if self.enable_dynamic_update:
                    ema_updater.compare_snapshot()

                # ---- 窗口 → 序列 → 评估 ----
                if self.mode == "fixed":
                    for index, choose_layer in tqdm(
                        enumerate(embed_layer_list),
                        total=len(embed_layer_list),
                        desc="Processing layers",
                        position=1,
                        leave=False,
                    ):
                        layer_scores = test_all_window_scores[index, :, :, :]
                        scores = test_window_converter.windows_to_sequence(layer_scores)
                        if self.eval_dataset == "UCR":
                            scores[: test_window_converter.window_size] = 0
                        else:
                            scores[: test_window_converter.pad_length] = 0
                        inference_time = time.time() - test_start
                        metrics = self.evaluate(
                            group=current_group,
                            choose_layer=choose_layer,
                            anomaly_scores=scores,
                            save_score=True,
                            save_figure=False,
                            inference_time=inference_time,
                        )
                        metrics_list.append(metrics)
                        metric_records.append(
                            self._flatten_metric_record(
                                metrics, current_group, choose_layer
                            )
                        )
                        results_table.add_data(
                            current_group,
                            choose_layer,
                            (
                                metrics.ucr["ucr_01"]
                                if metrics.ucr is not None
                                else None
                            ),
                            metrics.point_wise["auc_prc"],
                            metrics.point_wise["f1_score"],
                        )
                        wandb.log({"results_table": results_table})

                else:
                    for index, choose_layer in tqdm(
                        enumerate(embed_layer_list),
                        total=len(embed_layer_list),
                        desc="Processing layers",
                        position=1,
                        leave=False,
                    ):
                        layer_scores = test_all_window_scores[index, :, :, :]
                        scores = test_window_converter.windows_to_sequence(layer_scores)
                        if self.eval_dataset == "UCR":
                            scores[: test_window_converter.window_size] = 0
                        else:
                            scores[: test_window_converter.pad_length] = 0
                        inference_time = time.time() - test_start
                        metrics = self.evaluate(
                            group=current_group,
                            choose_layer=choose_layer,
                            anomaly_scores=scores,
                            save_score=True,
                            save_figure=False,
                            inference_time=inference_time,
                        )
                        metrics_list.append(metrics)
                        metric_records.append(
                            self._flatten_metric_record(
                                metrics, current_group, choose_layer
                            )
                        )
                        results_table.add_data(
                            current_group,
                            choose_layer,
                            (
                                metrics.ucr["ucr_01"]
                                if metrics.ucr is not None
                                else None
                            ),
                            metrics.point_wise["auc_prc"],
                            metrics.point_wise["f1_score"],
                        )
                        wandb.log({"results_table": results_table})

                self.logger.info("Finished processing group: {}".format(current_group))
            except Exception as e:
                self.logger.error(f"group: {current_group} error: {e}")
                import traceback

                traceback.print_exc()

        if summary_prefix is not None:
            summary = self._summarize_eval_results(metrics_list)
            self._save_eval_summary(
                summary=summary,
                summary_prefix=summary_prefix,
                metric_records=metric_records,
            )
            if summary and wandb.run is not None:
                wandb.log(summary)

        return metrics_list


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn")
    parser = argparse.ArgumentParser(
        description="MOMENT Residual Detection with WaveletAdaptivePatching"
    )
    parser.add_argument(
        "--config_path", type=str, default="configs/pretraining/pretrain_anomaly.yaml"
    )
    parser.add_argument("--device", type=str, default=0)
    parser.add_argument("--dataset_name", type=str, default="UCR")
    parser.add_argument(
        "--eval_dataset",
        type=str,
        default="UCR",
        help="UCR or TSB_AD",
    )
    parser.add_argument(
        "--groups",
        type=str,
        nargs="+",
        default=["001", "004", "005", "011", "013", "015"],
    )
    parser.add_argument("--window_multiple", type=int, default=4)
    parser.add_argument("--choose_layers", type=int, nargs="+", default=[12])
    parser.add_argument("--embedding_layers", type=int, nargs="+", default=[12])
    parser.add_argument("--feature_index", type=int, default=32)
    parser.add_argument("--agg_method", type=str, default=None)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--process_all_groups", action="store_true", default=True)
    parser.add_argument("--val_batch_size", type=int, default=512)
    parser.add_argument(
        "--mode", type=str, default="dynamic", choices=["fixed", "dynamic"]
    )

    parser.add_argument("--compress_method", type=str, default="ApproximateGreedy")
    parser.add_argument("--compress_ratio", type=int, default=5)
    parser.add_argument("--use_pca", type=bool, default=False)
    parser.add_argument("--repre_dir", type=str, default="repre_center_moment")
    parser.add_argument("--result_dir", type=str, default="result_center_moment")
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--test_stride", type=int, default=32)
    parser.add_argument("--max_train_windows", type=int, default=10000)

    parser.add_argument("--use_anomaly_weight", action="store_true")
    parser.add_argument("--anomaly_weight_alpha", type=float, default=0.5)
    parser.add_argument(
        "--knn_k",
        type=int,
        default=1,
        help="残差打分使用的近邻数 k：k=1 为最近邻原型（默认），"
        "k>1 取 k 个最近原型的 L2 距离均值作为异常分数。",
    )

    parser.add_argument("--enable_dynamic_update", action="store_true")
    parser.add_argument("--ema_momentum", type=float, default=0.5)
    parser.add_argument("--ema_sub_batch_size", type=int, default=16)
    parser.add_argument("--ema_drift_ratio", type=float, default=0.03)
    parser.add_argument(
        "--ema_warmup_batches",
        type=int,
        default=1,
        help="测试推理前用 valid 数据预热原型的 batch 数，0=不预热",
    )
    parser.add_argument(
        "--embedding_backend",
        type=str,
        choices=["moment", "tirex", "chronos", "patchtst_fm"],
        default="moment",
        help="Embedding backbone used for prototypes and inference."
        " 'moment' loads UniformAnomalyDetection; 'tirex' loads the local TiRex checkpoint;"
        " 'chronos' loads a Chronos-Bolt / Chronos-2 checkpoint;"
        " 'patchtst_fm' loads the PatchTST-FM checkpoint (middle-layer features).",
    )
    parser.add_argument(
        "--tirex_checkpoint_path",
        type=str,
        default="tirex_weight",
        help="Path to the local TiRex checkpoint directory or .ckpt file (used when --embedding_backend tirex).",
    )
    parser.add_argument(
        "--chronos_checkpoint_path",
        type=str,
        default="./chronos-2",
        help="Path or HF id of the Chronos-Bolt / Chronos-2 checkpoint (used when --embedding_backend chronos).",
    )
    parser.add_argument(
        "--patchtst_fm_checkpoint_path",
        type=str,
        default="baselines/methods/foundation_model/patchtst-fm-r1",
        help="Path to the PatchTST-FM checkpoint directory (used when --embedding_backend patchtst_fm).",
    )

    parser.add_argument("--load_prototype", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="residual-detection")
    parser.add_argument("--run", action="store_true")

    args = parser.parse_args()
    # Select the evaluation groups for the chosen dataset. TSB_AD uses a curated
    # subset; everything else (UCR) uses the 250 UCR groups.
    args.groups = TSB_AD_GROUPS if args.dataset_name == "TSB_AD" else UCR_GROUPS

    if args.embedding_backend in ("tirex", "chronos"):
        args.choose_layers = [5]
        args.embedding_layers = [5]
    elif args.embedding_backend == "patchtst_fm":
        # PatchTST-FM has 20 transformer layers; use the middle one.
        args.choose_layers = [10]
        args.embedding_layers = [10]

    args_dict = vars(args)

    wandb.init(
        project=args.wandb_project,
        name=datetime.datetime.now().strftime("%m-%d_%H-%M"),
        mode="offline" if args.run else "disabled",
        config=args_dict,
        save_code=True,
    )

    configs = Config(args.config_path).parse()
    configs.update(args_dict)
    configs = parse_config(configs)

    trainer = ResidualDetectionCenter(configs)

    start = time.time()
    if args.prepare:
        trainer.obtain_prototypes(args.groups)
    duration = time.time() - start
    trainer.logger.info(f"Prototype preparation time: {duration:.2f} seconds")

    trainer.obtain_results(
        use_groups=args.groups,  # type: ignore
        load_prototype=args.load_prototype,
        embed_layer_list=list(args.embedding_layers),
        agg_method=None,
        summary_prefix="eval_summary",
    )

    wandb.finish()
