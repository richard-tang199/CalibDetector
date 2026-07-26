# -*- coding: utf-8 -*-
import argparse
import datetime
import json
import math
import os
import random
import time
import warnings
from argparse import Namespace
from collections import OrderedDict
from typing import (
    Any,
    Dict,
    List,
    Literal,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)
import multiprocessing

import numpy as np
import pandas as pd
import torch
import wandb
from torch import nn
from torch.nn.utils.clip_grad import clip_grad_norm_
from torch.utils.data import ConcatDataset, DataLoader, Subset
from tqdm import tqdm

from model.meta_training import MetaCombination
from moment.utils.config import Config
from moment.utils.utils import parse_config
from residual_detection_dynamic import (
    MomentPatchCollateFn,
    ResidualDetectionCenter as DynamicResidualDetection,
)
from toolkit.anomaly_injection_numpy import *
from toolkit.dynamic_patch import UniformPatching, WaveletAdaptivePatching
from toolkit.ema_prototype_updater import MetaEMAPrototypeUpdater
from toolkit.get_dataset import load_dataset
from toolkit.get_dataset_proto import SingleDataset

warnings.filterwarnings("ignore")


class LayerwiseMetaBatchOutput(NamedTuple):
    scores: torch.Tensor
    recon_scores: torch.Tensor
    entropy_scores: torch.Tensor
    attn_weights: torch.Tensor
    top1_indices: torch.Tensor


class LayerwiseMetaModel(nn.Module):
    """为每个选中层维护独立的 MetaCombination。"""

    def __init__(
        self,
        choose_layers: Sequence[int],
        d_model: int,
        num_heads: int,
        scorer_init: Literal["orthogonal", "identity", "pca"] = "orthogonal",
        use_spectral_norm: bool = False,
        attention_type: Literal["sparsemax", "softmax"] = "sparsemax",
        value_projection: bool = False,
    ):
        super().__init__()
        self.choose_layers = list(choose_layers)
        self.heads = nn.ModuleList(
            [
                MetaCombination(
                    d_model=d_model,
                    num_heads=num_heads,
                    scorer_init=scorer_init,
                    use_spectral_norm=use_spectral_norm,
                    attention_type=attention_type,
                    value_projection=value_projection,
                )
                for _ in self.choose_layers
            ]
        )

    def training_step(
        self,
        normal_query_layers: torch.Tensor,
        prototype_layers: torch.Tensor,
        abnormal_query_layers: Optional[torch.Tensor] = None,
        normal_valid_mask: Optional[torch.Tensor] = None,
        abnormal_valid_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        distorted_normal_valid_mask: Optional[torch.Tensor] = None,
        **loss_kwargs,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Parameters
        ----------
        normal_query_layers   : [n_layers, B, N, D]  原始窗口的 patch 嵌入
        prototype_layers      : [B, n_layers, K, D]
        abnormal_query_layers : [n_layers, B, N, D]  异常注入窗口的 patch 嵌入，
                                None → 每个 head 退化为 normal-only 模式
        normal_valid_mask     : [B, N] True=有效 normal patch
        abnormal_valid_mask   : [B, N] True=有效 abnormal patch
        distorted_normal_valid_mask : [B, N] True=异常窗口中有效的 normal patch，
        key_padding_mask      : [B, K] True=prototype padding
        """
        total_loss = normal_query_layers.new_tensor(0.0)
        numeric_stats: Dict[str, List[float]] = {}
        last_mode = "full"

        for layer_idx, choose_layer in enumerate(self.choose_layers):
            head = cast(MetaCombination, self.heads[layer_idx])
            layer_loss, layer_info = head.training_step(
                normal_query=normal_query_layers[layer_idx],
                prototypes=prototype_layers[:, layer_idx],
                abnormal_query=(
                    abnormal_query_layers[layer_idx]
                    if abnormal_query_layers is not None
                    else None
                ),
                normal_valid_mask=normal_valid_mask,
                abnormal_valid_mask=abnormal_valid_mask,
                distorted_normal_valid_mask=distorted_normal_valid_mask,
                key_padding_mask=key_padding_mask,
                **loss_kwargs,
            )
            total_loss = total_loss + layer_loss
            last_mode = layer_info.get("mode", last_mode)

            for key, value in layer_info.items():
                if isinstance(value, (int, float)):
                    numeric_stats.setdefault(key, []).append(float(value))
                    numeric_stats.setdefault(f"layer_{choose_layer}/{key}", []).append(
                        float(value)
                    )

        total_loss = total_loss / max(len(self.choose_layers), 1)

        merged_info: Dict[str, Any] = {"mode": last_mode}
        for key, values in numeric_stats.items():
            if key.startswith("layer_"):
                merged_info[key] = values[0]
            else:
                merged_info[f"mean/{key}"] = sum(values) / len(values)
        merged_info["mean/total_loss"] = float(total_loss.detach().item())
        return total_loss, merged_info

    @torch.no_grad()
    def warmup_scorer_with_pca(
        self,
        normal_query_layers: torch.Tensor,
        prototype_layers: torch.Tensor,
        query_valid_mask: Optional[torch.Tensor],
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> None:
        for layer_idx, head in enumerate(self.heads):
            meta_head = cast(MetaCombination, head)
            meta_head.warmup_scorer_with_pca(
                normal_query=normal_query_layers[layer_idx],
                prototypes=prototype_layers[:, layer_idx],
                query_valid_mask=query_valid_mask,
                key_padding_mask=key_padding_mask,
            )

    @torch.no_grad()
    def score_layers(
        self,
        query_layers: torch.Tensor,
        prototype_layers: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        score_mode: Literal["bilinear", "recon"] = "recon",
        entropy_weight: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        output = self.score_layers_detailed(
            query_layers=query_layers,
            prototype_layers=prototype_layers,
            key_padding_mask=key_padding_mask,
            score_mode=score_mode,
            entropy_weight=entropy_weight,
        )
        return output.scores, output.top1_indices

    @torch.no_grad()
    def score_layers_detailed(
        self,
        query_layers: torch.Tensor,
        prototype_layers: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        score_mode: Literal["bilinear", "recon"] = "recon",
        entropy_weight: float = 0.0,
    ) -> LayerwiseMetaBatchOutput:
        if score_mode not in {"bilinear", "recon"}:
            raise ValueError(f"Unsupported score_mode: {score_mode}")

        use_scorer = score_mode == "bilinear"
        score_list = []
        recon_score_list = []
        entropy_score_list = []
        top1_list = []
        attn_weight_list = []

        for layer_idx, head in enumerate(self.heads):
            meta_head = cast(MetaCombination, head)
            output = meta_head(
                query=query_layers[layer_idx],
                prototypes=prototype_layers[:, layer_idx],
                key_padding_mask=key_padding_mask,
                use_scorer=use_scorer,
            )

            if score_mode == "bilinear":
                score = output.bilinear_score
                if score is None:
                    score = output.recon_score
            else:
                score = output.recon_score

            if entropy_weight != 0.0:
                score = score + entropy_weight * output.entropy_score

            score_list.append(score.unsqueeze(0))
            recon_score_list.append(output.recon_score.unsqueeze(0))
            entropy_score_list.append(output.entropy_score.unsqueeze(0))
            top1_list.append(output.top1_indices.unsqueeze(0))
            attn_weight_list.append(output.attn_weights.unsqueeze(0))

        return LayerwiseMetaBatchOutput(
            scores=torch.cat(score_list, dim=0),
            recon_scores=torch.cat(recon_score_list, dim=0),
            entropy_scores=torch.cat(entropy_score_list, dim=0),
            attn_weights=torch.cat(attn_weight_list, dim=0),
            top1_indices=torch.cat(top1_list, dim=0),
        )


class MetaTrainCollateFn:
    """将 anomaly injection + 动态 patch + prototype 加载整合到训练 batch。"""

    def __init__(
        self,
        patcher,
        subsequence_dict: Dict[str, int],
        prototype_dir: str,
        moment_patch_size: int = 8,
        max_patches: int = 64,
        max_cache_size: int = 256,
    ):
        self.patcher = patcher
        self.subsequence_dict = subsequence_dict
        self.prototype_dir = prototype_dir
        self.prototype_cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self.max_cache_size = max_cache_size
        self.max_patches = max_patches
        self.helper = MomentPatchCollateFn(
            moment_patch_size=moment_patch_size,
            max_patches=max_patches,
        )
        self.anomaly_methods = [
            uniform_distort,
            stretch,
            compress,
            jitering_distort,
            mirror_vertical,
            mirror_horizontal,
            local_point_outlier,
            scale_transform,
            trend_injection,
            smoothing,
            cut_paste,
        ]

    @staticmethod
    def _normalize_group_id(data_id: Union[str, int]) -> str:
        return str(data_id).zfill(3)

    def _load_prototype(self, data_id: str) -> torch.Tensor:
        group_id = self._normalize_group_id(data_id)
        if group_id not in self.prototype_cache:
            path = os.path.join(self.prototype_dir, f"{group_id}_prototypes.pt")
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Prototype file not found for group {group_id}: {path}"
                )

            self.prototype_cache[group_id] = torch.load(
                path, map_location="cpu"
            ).float()
            if len(self.prototype_cache) > self.max_cache_size:
                self.prototype_cache.popitem(last=False)
        return self.prototype_cache[group_id]

    def _pad_prototypes(
        self,
        data_ids: List[str],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        prototypes = [self._load_prototype(data_id) for data_id in data_ids]
        lengths = torch.tensor(
            [proto.shape[1] for proto in prototypes], dtype=torch.long
        )
        max_k = int(lengths.max().item())
        n_layers = prototypes[0].shape[0]
        hidden_dim = prototypes[0].shape[-1]

        padded = torch.zeros(
            len(prototypes), n_layers, max_k, hidden_dim, dtype=torch.float32
        )
        for i, proto in enumerate(prototypes):
            k = proto.shape[1]
            padded[i, :, :k].copy_(proto)

        key_padding_mask = torch.arange(max_k)[None, :] >= lengths[:, None]
        return padded, key_padding_mask

    @staticmethod
    def _map_point_labels_to_patches(
        point_labels: np.ndarray,
        boundaries: List[int],
    ) -> np.ndarray:
        patch_flags = []
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            patch_flags.append(bool(point_labels[start:end].any()))
        return np.array(patch_flags, dtype=np.bool_)

    def _build_patch_batch(
        self,
        patch_list: List[List[np.ndarray]],
        length_list: List[List[List[int]]],
    ) -> Dict[str, torch.Tensor]:
        resampled = self.helper._resample(patch_list)
        x, input_mask, n_patches = self.helper._concat_and_pad(resampled)
        patch_lengths = self.helper._build_patch_lengths(length_list)
        return {
            "x": x,
            "input_mask": input_mask,
            "n_patches": n_patches,
            "patch_lengths": patch_lengths,
        }

    def _pad_patch_mask(self, patch_masks: List[np.ndarray]) -> torch.Tensor:
        out = torch.zeros(len(patch_masks), self.max_patches, dtype=torch.bool)
        for i, mask in enumerate(patch_masks):
            valid_len = min(len(mask), self.max_patches)
            out[i, :valid_len] = torch.from_numpy(mask[:valid_len])
        return out

    def _build_valid_patch_mask(self, n_patches: torch.Tensor) -> torch.Tensor:
        return torch.arange(self.max_patches)[None, :] < n_patches[:, None]

    def __call__(self, batch):
        data_ids: List[str] = []
        normal_patch_list: List[List[np.ndarray]] = []
        normal_length_list: List[List[List[int]]] = []
        distorted_patch_list: List[List[np.ndarray]] = []
        distorted_length_list: List[List[List[int]]] = []
        abnormal_patch_masks: List[np.ndarray] = []

        for window, raw_data_id in batch:
            # window: [T, C]
            group_id = self._normalize_group_id(raw_data_id)
            data_ids.append(group_id)

            if window.ndim == 1:
                window = window[:, np.newaxis]

            window = window[np.newaxis, :, :]  # [1, T, C]

            # --- 原始窗口动态分块（注入前）---
            normal_np = window.squeeze(0).squeeze(-1)  # [T, ]
            normal_patches, normal_patch_lengths, _ = self.patcher.get_patches(
                normal_np
            )
            normal_patch_list.append(normal_patches)
            normal_length_list.append(normal_patch_lengths)

            # --- 异常注入 ---
            subsequence = self.subsequence_dict.get(group_id, None)
            injection_method = random.choice(self.anomaly_methods)
            distorted_window, point_labels = injection_method(
                window,
                subsequence_length=(
                    int(subsequence) if subsequence is not None else None
                ),
                inject_rate=None,
            )

            # --- 注入后窗口动态分块 ---
            distorted_np = distorted_window.squeeze(0).squeeze(-1)
            point_labels_np = point_labels.squeeze(0) > 0
            patches, patch_lengths, boundaries = self.patcher.get_patches(distorted_np)
            abnormal_patch_mask = self._map_point_labels_to_patches(
                point_labels_np,
                boundaries,
            )

            distorted_patch_list.append(patches)
            distorted_length_list.append(patch_lengths)
            abnormal_patch_masks.append(abnormal_patch_mask)

        # 原始窗口 batch：全部有效 patch 均为 normal
        normal_batch = self._build_patch_batch(normal_patch_list, normal_length_list)
        normal_valid_mask = self._build_valid_patch_mask(normal_batch["n_patches"])

        # 注入窗口 batch：仅含异常的 patch 为 abnormal
        distorted_batch = self._build_patch_batch(
            distorted_patch_list, distorted_length_list
        )
        distorted_valid_mask = self._build_valid_patch_mask(
            distorted_batch["n_patches"]
        )  # mask the padded positions
        abnormal_patch_mask_t = self._pad_patch_mask(abnormal_patch_masks)
        abnormal_valid_mask = distorted_valid_mask & abnormal_patch_mask_t
        distorted_normal_valid_mask = distorted_valid_mask & ~abnormal_patch_mask_t

        prototypes, key_padding_mask = self._pad_prototypes(data_ids)

        return {
            # 原始 (normal) 窗口
            "normal_x": normal_batch["x"],
            "normal_input_mask": normal_batch["input_mask"],
            "normal_n_patches": normal_batch["n_patches"],
            "normal_patch_lengths": normal_batch["patch_lengths"],
            "normal_valid_mask": normal_valid_mask,
            # 注入异常 (distorted) 窗口
            "distorted_x": distorted_batch["x"],
            "distorted_input_mask": distorted_batch["input_mask"],
            "distorted_n_patches": distorted_batch["n_patches"],
            "distorted_patch_lengths": distorted_batch["patch_lengths"],
            "distorted_normal_valid_mask": distorted_normal_valid_mask,
            "distorted_abnormal_valid_mask": abnormal_valid_mask,
            "distorted_valid_patch_mask": distorted_valid_mask,
            # 共享
            "prototypes": prototypes,
            "key_padding_mask": key_padding_mask,
            "data_ids": data_ids,
        }


class MetaDetection(DynamicResidualDetection):
    """
    基于 residual_detection_dynamic 的全 patch 流程，
    将最近邻残差打分替换为按层独立的 Cross-Attention + LowRankBilinearScorer。
    """

    choose_layers: List[int]
    train_groups: List[str]
    eval_groups: List[str]
    max_train_windows: int
    train_batch_size: int
    val_batch_size: int
    max_train_step: int
    eval_interval: int
    log_interval: int
    max_norm: float
    dataset_name: str
    stride: int
    test_stride: int
    result_dir: str
    repre_path: str
    train_dataset_name: str
    eval_dataset: str
    train_prototype_dir: str
    eval_prototype_dir: str
    ucr_eval_groups: List[str] = [str(i).zfill(3) for i in range(1, 251)]
    tsb_ad_eval_groups: List[str] = (
        [str(i).zfill(3) for i in range(29, 140)]   
        + [str(i).zfill(3) for i in range(170, 178)] 
        + ["219", "222", "223", "224"]  
        + [str(i).zfill(3) for i in range(234, 237)]  
        + [str(i).zfill(3) for i in range(237, 257)]  
    )

    def __init__(self, configs: Namespace, **kwargs):
        super().__init__(configs, **kwargs)

        self.choose_layers = [
            int(layer)
            for layer in getattr(configs, "choose_layers", self.choose_layers)
        ]
        self.train_groups = self._normalize_groups(
            getattr(configs, "train_groups", self.train_groups)
        )
        self.eval_groups = self.normalize_eval_groups(
            getattr(configs, "eval_groups", self.eval_groups)
        )
        self.max_train_windows = int(
            getattr(configs, "max_train_windows", self.max_train_windows)
        )
        self.train_batch_size = int(
            getattr(configs, "train_batch_size", self.train_batch_size)
        )
        self.val_batch_size = int(
            getattr(configs, "val_batch_size", self.val_batch_size)
        )
        self.max_train_step = int(
            getattr(configs, "max_train_step", self.max_train_step)
        )
        self.eval_interval = int(getattr(configs, "eval_interval", self.eval_interval))
        self.log_interval = int(getattr(configs, "log_interval", self.log_interval))
        self.max_norm = float(getattr(configs, "max_norm", self.max_norm))
        self.dataset_name = str(getattr(configs, "dataset_name", self.dataset_name))
        self.stride = int(getattr(configs, "stride", self.stride))
        self.test_stride = int(getattr(configs, "test_stride", self.test_stride))

        self.meta_target_length = int(getattr(configs, "meta_target_length", 1000))
        self.meta_num_heads = int(getattr(configs, "meta_num_heads", 8))
        self.meta_scorer_init = getattr(configs, "meta_scorer_init", "orthogonal")
        self.meta_use_spectral_norm = bool(
            getattr(configs, "meta_use_spectral_norm", False)
        )
        self.meta_attention_type = getattr(configs, "meta_attention_type", "sparsemax")
        self.meta_value_projection = bool(
            getattr(configs, "meta_value_projection", False)
        )
        self.meta_checkpoint_path = getattr(configs, "meta_checkpoint_path", None)
        self.max_center_num = int(getattr(configs, "max_center_num", 1024))
        self.fixed_patch_size = int(getattr(configs, "fixed_patch_size", 8))
        self.prototype_data_fraction = float(
            getattr(configs, "prototype_data_fraction", 1.0)
        )
        self.prototype_fraction_seed = int(
            getattr(configs, "prototype_fraction_seed", 42)
        )
        self.meta_lr = float(getattr(configs, "meta_lr", 1e-3))
        self.meta_weight_decay = float(getattr(configs, "meta_weight_decay", 1e-3))
        self.meta_warmup_steps = int(
            getattr(configs, "meta_warmup_steps", getattr(configs, "meta_t0", 200))
        )
        self.meta_eta_min = float(getattr(configs, "meta_eta_min", 1e-6))
        self.meta_margin_ratio = float(getattr(configs, "meta_margin_ratio", 1.5))
        self.meta_lambda_bilinear_max = float(
            getattr(
                configs,
                "meta_lambda_bilinear_max",
                getattr(configs, "meta_lambda_bilinear", 0.5),
            )
        )
        self.meta_lambda_recon = float(getattr(configs, "meta_lambda_recon", 1.0))
        self.meta_lambda_entropy = float(getattr(configs, "meta_lambda_entropy", 0.1))
        self.meta_detect_entropy_weight = float(
            getattr(configs, "meta_detect_entropy_weight", 0.0)
        )
        self.meta_prototype_cache_size = int(
            getattr(configs, "meta_prototype_cache_size", 256)
        )
        self.meta_use_abnormal = bool(getattr(configs, "meta_use_abnormal", True))
        self.meta_base_score_mode: Literal["bilinear", "recon"] = (
            "bilinear" if self.meta_use_abnormal else "recon"
        )
        self.ema_update_mode = str(getattr(configs, "ema_update_mode", "soft"))
        if self.ema_update_mode not in {"soft", "top1"}:
            raise ValueError(
                f"ema_update_mode must be 'soft' or 'top1', got {self.ema_update_mode}"
            )

        # center_num 上限消融：默认 1024 时不改路径，偏离时追加后缀以隔离结果。
        center_suffix = (
            f"_maxc{self.max_center_num}" if self.max_center_num != 1024 else ""
        )
        # 分块消融：fixed 模式追加 patch_size 后缀以区分各档（mode 本身已是路径层级）。
        ps_suffix = (
            f"_ps{self.fixed_patch_size}" if str(self.mode) == "fixed" else ""
        )
        # 原型数据量消融：降采样比例 ≠1.0 时追加后缀以隔离原型/结果。
        protofrac_suffix = (
            f"_protofrac{self.prototype_data_fraction:g}"
            if self.prototype_data_fraction != 1.0
            else ""
        )
        center_suffix = center_suffix + ps_suffix + protofrac_suffix

        # 路径标签：moment 的 base/small 隔离到 moment_base/moment_small；其余 backend（含 large）原样。
        self.moment_size = str(getattr(configs, "moment_size", "large"))
        self.backend_path_label = (
            f"moment_{self.moment_size}"
            if self.embedding_backend == "moment" and self.moment_size != "large"
            else self.embedding_backend
        )

        result_dir = os.path.join(
            configs.result_dir,
            self.backend_path_label,
            self.mode,
            self.dataset_name,
            f"eval_{self.eval_dataset}",
            f"{self.compress_method}_"
            f"stride_{self.stride}_"
            f"test_stride_{self.test_stride}_"
            f"compress_ratio_{int(self.compress_ratio)}_"  # pyright: ignore[reportArgumentType]
            f"weight_{self.use_anomaly_weight}_"
            f"ema_{self.enable_dynamic_update}_"
            f"ema_mom_{self.ema_momentum}_"
            f"sub_{self.ema_sub_batch_size}_"
            f"drift_{self.ema_drift_ratio}_"
            f"warm_{self.ema_warmup_batches}{center_suffix}",
        )

        ablation_tags = []
        if self.meta_attention_type != "sparsemax":
            ablation_tags.append(f"attn_{self.meta_attention_type}")
        if self.meta_value_projection:
            ablation_tags.append("valueproj")
        ablation_suffix = ("_" + "_".join(ablation_tags)) if ablation_tags else ""

        self.result_dir = os.path.join(
            result_dir,
            f"meta_heads_{self.meta_num_heads}_base_{self.meta_base_score_mode}"
            f"_entropy_{self.meta_detect_entropy_weight:g}{ablation_suffix}",
        )
        self.meta_checkpoint_dir = os.path.join(self.result_dir, "checkpoints")
        os.makedirs(self.meta_checkpoint_dir, exist_ok=True)

        self.train_dataset_name = self.dataset_name
        self.train_prototype_dir = self._build_prototype_dir(self.train_dataset_name)
        self.eval_prototype_dir = self._build_prototype_dir(self.eval_dataset)
        self.repre_path = self.train_prototype_dir
        self.prototype_dir = self.train_prototype_dir
        self._pca_warmup_done = self.meta_scorer_init != "pca"
        self._build_train_loader()

        self.logger.info(f"result_dir: {self.result_dir}")

    @staticmethod
    def _normalize_groups(groups: Sequence[Union[str, int]]) -> List[str]:
        return sorted({str(group).zfill(3) for group in groups})

    @classmethod
    def normalize_eval_groups(cls, groups: Sequence[Union[str, int]]) -> List[str]:
        normalized = cls._normalize_groups(groups)
        return normalized

    def _build_prototype_dir(self, dataset_name: str) -> str:
        # center_num 上限消融：默认 1024 时不改路径，偏离时追加后缀以隔离原型。
        center_suffix = (
            f"_maxc{self.max_center_num}" if self.max_center_num != 1024 else ""
        )
        # 分块消融：fixed 模式追加 patch_size 后缀。
        if str(self.mode) == "fixed":
            center_suffix = center_suffix + f"_ps{self.fixed_patch_size}"
        # 原型数据量消融：降采样比例 ≠1.0 时追加后缀。
        if self.prototype_data_fraction != 1.0:
            center_suffix = center_suffix + f"_protofrac{self.prototype_data_fraction:g}"
        return os.path.join(
            self.repre_dir,
            self.backend_path_label,
            self.mode,
            dataset_name,
            f"{self.compress_method}_"
            f"stride_{self.stride}_"
            f"ratio_{self.compress_ratio}_"
            f"weight_{self.use_anomaly_weight}{center_suffix}",
        )

    def _resolve_window_length(self, subsequence_length: int) -> int:
        patch_len = int(cast(int, self.patch_len))
        window_length = math.ceil(4 * subsequence_length / patch_len) * patch_len
        max_window = 512
        if str(self.mode) == "fixed":
            # 均匀分块下每窗 patch 数 = ceil(window/patch_size)，受 max_patches 截断；
            # 收窄窗口至 max_patches×patch_size 以保证全窗口覆盖（K<8 时生效，如 K=4→256）。
            max_window = min(
                512,
                int(self.max_patches) * int(getattr(self, "fixed_patch_size", 8)),
            )
        return min(window_length, max_window)

    def _make_valid_domain_loader(
        self, group_name: str, data: np.ndarray, window_length: int
    ):
        stride = int(self.stride)
        max_train_windows = int(self.max_train_windows)
        val_batch_size = int(self.val_batch_size)
        mode = str(self.mode)

        if data.shape[0] > 5e4:
            data = data[int(-5e4) :]

        data_len = data.shape[0]
        estimated_windows = max(1, (data_len - int(window_length)) // stride + 1)
        if estimated_windows > max_train_windows:
            adaptive_stride = (
                math.ceil((data_len - window_length) / (max_train_windows - 1)) + 4
            )
            adaptive_stride = max(adaptive_stride, stride)
        else:
            adaptive_stride = stride

        # fixed 与 dynamic 都走 moment-loader，差异仅在 self.patcher
        # （fixed=UniformPatching, dynamic=WaveletAdaptivePatching）。
        _ = mode
        loader, converter = self._make_moment_loader(
            data=data,
            batch_size=val_batch_size,
            window_length=window_length,
            stride=adaptive_stride,
        )

        # 原型数据量消融：窗口化后对窗口数据集取比例（不截断原始序列）。
        # 只作用于原型来源 loader（valid / eval_valid），测试 loader 单独构建、不受影响。
        frac = float(getattr(self, "prototype_data_fraction", 1.0))
        if 0.0 < frac < 1.0:
            n_windows = len(loader.dataset)
            k = max(1, int(round(n_windows * frac)))
            if k < n_windows:
                seed = int(getattr(self, "prototype_fraction_seed", 42)) + int(
                    group_name
                )
                rng = np.random.default_rng(seed)
                indices = sorted(
                    rng.choice(n_windows, size=k, replace=False).tolist()
                )
                subset = Subset(loader.dataset, indices)
                loader = DataLoader(
                    subset,
                    batch_size=loader.batch_size,
                    shuffle=False,
                    drop_last=False,
                    num_workers=0,
                    collate_fn=loader.collate_fn,
                    pin_memory=True,
                )
        return loader, converter

    def _get_dataset(self):
        raw_train_groups = cast(
            Optional[Sequence[Union[str, int]]],
            getattr(self.args, "train_groups", None),
        )
        raw_eval_groups = cast(
            Optional[Sequence[Union[str, int]]],
            getattr(self.args, "eval_groups", None),
        )
        dataset_name = str(getattr(self.args, "dataset_name", "UCR"))

        if raw_train_groups is None:
            raise ValueError("train_groups must be provided.")

        train_groups = self._normalize_groups(raw_train_groups)
        if not train_groups:
            raise ValueError("train_groups must not be empty.")

        if self.eval_dataset == "UCR":
            eval_groups = self.normalize_eval_groups(
                raw_eval_groups if raw_eval_groups is not None else self.ucr_eval_groups
            )
        elif self.eval_dataset == "TSB_AD":
            eval_groups = self.normalize_eval_groups(
                raw_eval_groups
                if raw_eval_groups is not None
                else self.tsb_ad_eval_groups
            )
        else:
            raise ValueError("eval_dataset must be either UCR or TSB_AD.")

        train_domain_groups = list(train_groups)
        eval_domain_groups = list(eval_groups)

        if dataset_name not in {"UCR", "synthetic", "synthetic_large", "TSB_AD"}:
            raise ValueError("Invalid dataset name")

        train_data, _, _, train_subsequence_dict = load_dataset(
            data_name=dataset_name,
            group_name_list=train_domain_groups,
        )

        eval_train_data, test_data, test_label, eval_subsequence_dict = load_dataset(
            data_name=self.eval_dataset,
            group_name_list=eval_domain_groups,
        )

        self.train_groups = train_groups
        self.eval_groups = eval_groups
        self.train_data_dict = train_data
        self.valid_data_dict = train_data
        self.eval_valid_data_dict = eval_train_data
        self.test_data_dict = test_data
        self.test_label_dict = test_label
        self.subsequence_dict = train_subsequence_dict
        self.train_subsequence_dict = train_subsequence_dict
        self.eval_subsequence_dict = eval_subsequence_dict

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
                self.patcher = WaveletAdaptivePatching(
                    L_min=4, L_avg=16, L_max=64, use_numba=True
                )
            else:
                self.patcher = WaveletAdaptivePatching(
                    L_min=4, L_avg=8, L_max=16, use_numba=True
                )
        else:
            # 分块消融：fixed 模式用可配置 patch_size 的均匀分块（重采样目标仍为 moment_patch_size）。
            self.patcher = UniformPatching(
                patch_size=int(getattr(self, "fixed_patch_size", 8))
            )

        valid_loader_dict = {}
        valid_window_converter_dict = {}
        eval_valid_loader_dict = {}
        test_loader_dict = {}
        test_window_converter_dict = {}
        patch_len_dict = {}
        label_loader_dict = {}

        for group_name in sorted(self.valid_data_dict.keys()):
            valid_data = self.valid_data_dict[group_name]
            window_length = self._resolve_window_length(
                self.train_subsequence_dict[group_name]
            )
            loader, converter = self._make_valid_domain_loader(
                group_name=group_name,
                data=valid_data,
                window_length=window_length,
            )
            valid_loader_dict[group_name] = loader
            valid_window_converter_dict[group_name] = converter

        for group_name in sorted(self.test_data_dict.keys()):
            window_length = self._resolve_window_length(
                self.eval_subsequence_dict[group_name]
            )

            if group_name in self.eval_valid_data_dict:
                eval_valid_data = self.eval_valid_data_dict[group_name]
                loader, _ = self._make_valid_domain_loader(
                    group_name=group_name,
                    data=eval_valid_data,
                    window_length=window_length,
                )
                eval_valid_loader_dict[group_name] = loader

            test_data = self.test_data_dict[group_name]
            test_label = self.test_label_dict[group_name]
            if test_label.ndim == 1:
                test_label = test_label[:, np.newaxis]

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
        self.eval_valid_loader_dict = eval_valid_loader_dict
        self.test_loader_dict = test_loader_dict
        self.test_window_converter_dict = test_window_converter_dict
        self.patch_len_dict = patch_len_dict
        self.label_loader_dict = label_loader_dict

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
            # base/small：切换权重、T5 结构来源与 backbone，再让 MOMENT 按 t5_config_<size>
            # 重新推导 d_model。large 不改，沿用 yaml 默认（repre_meta/moment、result_meta/moment）。
            moment_size = str(getattr(self.args, "moment_size", "large"))
            if moment_size != "large":
                ckpt_dir = getattr(self.args, "moment_checkpoint_path", None) or os.path.join(
                    "baselines/methods/foundation_model", f"moment_{moment_size}"
                )
                self.args.pretrained_weights_path = os.path.join(
                    ckpt_dir, "pytorch_model.bin"
                )
                self.args.t5_config_path = f"t5_config_{moment_size}"
                self.args.transformer_backbone = f"google/flan-t5-{moment_size}"
                self.args.d_model = None
            super()._build_model(**kwargs)
        else:
            raise ValueError(
                f"Unsupported embedding_backend: {embedding_backend!r}; expected 'moment', 'tirex', 'chronos', or 'patchtst_fm'"
            )

        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()

        choose_layers = [
            int(layer) for layer in getattr(self.args, "choose_layers", [12])
        ]
        d_model = int(
            cast(
                int, getattr(self.model, "d_model", getattr(self.args, "d_model", 1024))
            )
        )

        self.meta_model = LayerwiseMetaModel(
            choose_layers=choose_layers,
            d_model=d_model,
            num_heads=int(getattr(self, "meta_num_heads", 8)),
            scorer_init=getattr(self, "meta_scorer_init", "orthogonal"),
            use_spectral_norm=bool(getattr(self, "meta_use_spectral_norm", False)),
            attention_type=getattr(self, "meta_attention_type", "sparsemax"),
            value_projection=bool(getattr(self, "meta_value_projection", False)),
        )
        self.meta_model.to(self.device)

    def _build_train_loader(self):
        train_dataset_list = []
        max_train_windows = int(self.max_train_windows)
        stride = int(self.stride)
        train_batch_size = int(self.train_batch_size)

        for group_name in self.train_groups:
            train_data = self.train_data_dict[group_name]
            subsequence_length = self.train_subsequence_dict[group_name]
            window_length = (
                math.ceil(4 * subsequence_length / self.patch_len) * self.patch_len
            )
            if window_length > 512:
                window_length = 512

            data_len = train_data.shape[0]
            estimated_windows = max(1, (data_len - int(window_length)) // stride + 1)
            if estimated_windows > max_train_windows:
                adaptive_stride = (
                    math.ceil((data_len - window_length) / (max_train_windows - 1)) + 4
                )
                adaptive_stride = max(adaptive_stride, stride)
            else:
                adaptive_stride = stride

            train_dataset_list.append(
                SingleDataset(
                    dataset=train_data,
                    data_id=int(group_name),
                    window_size=window_length,
                    target_length=(
                        self.meta_target_length if self.meta_target_length > 0 else None
                    ),
                    stride_size=adaptive_stride,
                )
            )

        train_dataset = ConcatDataset(train_dataset_list)
        train_collate = MetaTrainCollateFn(
            patcher=self.patcher,
            subsequence_dict=self.train_subsequence_dict,
            prototype_dir=self.prototype_dir,
            moment_patch_size=self.moment_patch_size,
            max_patches=self.max_patches,
            max_cache_size=self.meta_prototype_cache_size,
        )

        self.train_loader = DataLoader(
            dataset=train_dataset,
            batch_size=train_batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=4 if self.run else 0,
            pin_memory=True,
            prefetch_factor=4 if self.run else None,
            persistent_workers=True if self.run else False,
            collate_fn=train_collate,
        )

        self.logger.info(
            f"Meta train loader ready | groups={len(self.train_groups)} | batches={len(self.train_loader)}"
        )

    def obtain_prototypes(
        self,
        use_groups: Optional[Sequence[Union[str, int]]] = None,
    ):
        train_groups = (
            self.train_groups
            if use_groups is None
            else self._normalize_groups(use_groups)
        )
        return DynamicResidualDetection.obtain_prototypes(self, list(train_groups))

    def _find_latest_meta_checkpoint(self) -> Optional[str]:
        explicit_path = getattr(self, "meta_checkpoint_path", None)
        if explicit_path:
            if os.path.exists(explicit_path):
                return explicit_path
            self.logger.warning(
                f"meta_checkpoint_path 不存在，回退到目录扫描: {explicit_path}"
            )

        if not os.path.exists(self.meta_checkpoint_dir):
            return None

        candidates = []
        for file_name in os.listdir(self.meta_checkpoint_dir):
            if file_name.startswith("meta_step_") and file_name.endswith(".pth"):
                try:
                    step = int(file_name.replace("meta_step_", "").replace(".pth", ""))
                except ValueError:
                    continue
                candidates.append(
                    (step, os.path.join(self.meta_checkpoint_dir, file_name))
                )

        if not candidates:
            return None
        candidates.sort(key=lambda x: x[0])
        return candidates[-1][1]

    def save_meta_checkpoint(
        self,
        opt_steps: int,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
    ):
        path = os.path.join(self.meta_checkpoint_dir, f"meta_step_{opt_steps}.pth")
        torch.save(
            {
                "opt_steps": opt_steps,
                "meta_model_state_dict": self.meta_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "pca_warmup_done": self._pca_warmup_done,
            },
            path,
        )
        self.logger.info(f"Meta checkpoint saved: {path}")

    def load_meta_checkpoint_if_exists(
        self,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
    ) -> int:
        checkpoint_path = self._find_latest_meta_checkpoint()
        if checkpoint_path is None:
            self.logger.info("No meta checkpoint found, start from scratch.")
            return 0

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.meta_model.load_state_dict(checkpoint["meta_model_state_dict"])
        self._pca_warmup_done = bool(checkpoint.get("pca_warmup_done", True))

        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if (
            scheduler is not None
            and hasattr(scheduler, "load_state_dict")
            and "scheduler_state_dict" in checkpoint
        ):
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        current_step = int(checkpoint.get("opt_steps", 0))
        self.logger.info(
            f"Loaded meta checkpoint from step {current_step}: {checkpoint_path}"
        )
        return current_step

    @torch.no_grad()
    def _extract_embeddings(
        self, x: torch.Tensor, input_mask: torch.Tensor
    ) -> torch.Tensor:
        return self.model.obtain_embedding(
            x.to(self.device).float(), input_mask.to(self.device)
        )

    @torch.no_grad()
    def _extract_training_embeddings(self, batch: dict) -> torch.Tensor:
        """异常注入窗口的 patch 嵌入 → [n_layers, B, N, D]"""
        return self._extract_embeddings(
            batch["distorted_x"], batch["distorted_input_mask"]
        )

    @torch.no_grad()
    def _extract_normal_embeddings(self, batch: dict) -> torch.Tensor:
        """原始（未注入）窗口的 patch 嵌入 → [n_layers, B, N, D]"""
        return self._extract_embeddings(batch["normal_x"], batch["normal_input_mask"])

    @torch.no_grad()
    def _score_meta_query_batch(
        self,
        query_tensor: torch.Tensor,
        prototypes: torch.Tensor,
    ) -> LayerwiseMetaBatchOutput:
        batch_size = int(query_tensor.shape[1])
        prototype_batch = prototypes.unsqueeze(0).expand(batch_size, -1, -1, -1)
        return self.meta_model.score_layers_detailed(
            query_layers=query_tensor,
            prototype_layers=prototype_batch,
            key_padding_mask=None,
            score_mode=self.meta_base_score_mode,
            entropy_weight=self.meta_detect_entropy_weight,
        )

    @torch.no_grad()
    def _warmup_group_prototypes(
        self,
        current_group: str,
        prototypes: torch.Tensor,
        updater: MetaEMAPrototypeUpdater,
    ) -> torch.Tensor:
        if int(self.ema_warmup_batches) <= 0:
            return prototypes

        warmup_loader = self.eval_valid_loader_dict.get(current_group)
        if warmup_loader is None:
            self.logger.warning(
                f"[{current_group}] EMA warmup skipped: eval_train_data loader not found."
            )
            return prototypes

        warmup_total = min(int(self.ema_warmup_batches), len(warmup_loader))
        if warmup_total <= 0:
            return prototypes

        warmup_done = 0
        for warmup_batch in tqdm(
            self._iter_loader_tail_batches(
                warmup_loader,
                num_batches=warmup_total,
            ),
            total=warmup_total,
            desc="Meta EMA warmup",
            position=1,
            leave=False,
        ):
            warmup_query, warmup_valid_mask = self._extract_query_features(warmup_batch)

            if self.ema_sub_batch_size:
                full_output = self._score_meta_query_batch(warmup_query, prototypes)
                thresholds = updater.compute_thresholds(
                    recon_scores=full_output.recon_scores,
                    valid_mask=warmup_valid_mask,
                )
                warmup_batch_size = int(warmup_query.shape[1])
                sub_size = int(cast(int, self.ema_sub_batch_size))

                for b_start in range(0, warmup_batch_size, sub_size):
                    b_end = min(b_start + sub_size, warmup_batch_size)
                    sub_query = warmup_query[:, b_start:b_end]
                    sub_output = self._score_meta_query_batch(sub_query, prototypes)
                    prototypes = updater.step_with_threshold(
                        query_features=sub_query,
                        attn_weights=sub_output.attn_weights,
                        top1_indices=sub_output.top1_indices,
                        recon_scores=sub_output.recon_scores,
                        valid_mask=warmup_valid_mask[b_start:b_end],
                        thresholds=thresholds,
                    )
            else:
                full_output = self._score_meta_query_batch(warmup_query, prototypes)
                prototypes = updater.step(
                    query_features=warmup_query,
                    attn_weights=full_output.attn_weights,
                    top1_indices=full_output.top1_indices,
                    recon_scores=full_output.recon_scores,
                    valid_mask=warmup_valid_mask,
                )

            warmup_done += 1

        self.logger.info(
            f"[{current_group}] Meta EMA warmup 完成 | 已用 eval_train_data 末尾 {warmup_done} 个 batch 预热原型"
        )
        return prototypes

    @torch.no_grad()
    def _get_group_prototypes(
        self,
        current_group: str,
        load_prototype: bool = True,
        prototype_dir: Optional[str] = None,
        valid_loader_dict: Optional[Dict[str, DataLoader]] = None,
    ) -> Tuple[torch.Tensor, Optional[np.ndarray]]:
        prototype_dir = prototype_dir or self.prototype_dir
        valid_loader_dict = valid_loader_dict or self.valid_loader_dict

        if load_prototype:
            prototypes = torch.load(
                os.path.join(prototype_dir, f"{current_group}_prototypes.pt"),
                map_location=self.device,
            )
            if getattr(self, "use_anomaly_weight", False):
                stats_path = os.path.join(
                    prototype_dir, f"{current_group}_activation_stats.pt"
                )
                activation_stats = (
                    torch.load(stats_path, map_location="cpu")
                    if os.path.exists(stats_path)
                    else None
                )
            else:
                activation_stats = None
        else:
            valid_loader = valid_loader_dict[current_group]
            memory_all_layers = self.get_memory_bank(valid_loader)
            prototypes = self.compressor.compress(memory_all_layers).to(self.device)
            if getattr(self, "use_anomaly_weight", False):
                activation_stats = self.compute_basis_activation_stats(
                    memory_all_layers,
                    prototypes,
                    alpha=getattr(self, "anomaly_weight_alpha", 0.5),
                )
            else:
                activation_stats = None

            os.makedirs(prototype_dir, exist_ok=True)
            prototype_path = os.path.join(
                prototype_dir, f"{current_group}_prototypes.pt"
            )
            torch.save(prototypes.detach().cpu(), prototype_path)
            self.logger.info(
                f"Computed & saved prototypes for {current_group} num_prototypes: {prototypes.shape[1]} -> {prototype_path}"
            )

        freq_weights_per_layer = None
        if activation_stats is not None:
            freq_weights_per_layer = activation_stats[:, :, 2].numpy()
        return prototypes, freq_weights_per_layer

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

    def _get_meta_lambda_bilinear(self, current_step: int) -> float:
        max_lambda = max(float(self.meta_lambda_bilinear_max), 0.0)
        total_steps = int(self.max_train_step)
        if total_steps <= 1:
            return max_lambda

        progress = min(max(float(current_step), 0.0) / float(total_steps - 1), 1.0)
        return max_lambda * progress

    def fit(self, eval_load_prototype: bool = True):
        optimizer = torch.optim.AdamW(
            self.meta_model.parameters(),
            lr=self.meta_lr,
            weight_decay=self.meta_weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                torch.optim.lr_scheduler.LinearLR(
                    optimizer,
                    start_factor=1e-2,
                    end_factor=1.0,
                    total_iters=self.meta_warmup_steps,
                ),
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=self.max_train_step - self.meta_warmup_steps,
                    eta_min=self.meta_eta_min,
                ),
            ],
            milestones=[self.meta_warmup_steps],
        )

        current_step = self.load_meta_checkpoint_if_exists(optimizer, scheduler)
        self.meta_model.train()
        self.model.eval()

        progressbar = tqdm(
            total=float(self.max_train_step),
            initial=current_step,
            desc="Meta Training",
            dynamic_ncols=True,
        )
        train_loader = iter(self.train_loader)
        optimizer.zero_grad()

        running_stats: Dict[str, float] = {}
        running_count = 0
        eval_load_prototype = eval_load_prototype

        while current_step < int(self.max_train_step):
            try:
                batch = next(train_loader)
            except StopIteration:
                train_loader = iter(self.train_loader)
                batch = next(train_loader)

            normal_query_layers = self._extract_normal_embeddings(batch)
            abnormal_query_layers = (
                self._extract_training_embeddings(batch)
                if self.meta_use_abnormal
                else None
            )
            prototypes = batch["prototypes"].to(self.device)
            key_padding_mask = batch["key_padding_mask"].to(self.device)
            normal_valid_mask = batch["normal_valid_mask"].to(self.device)
            abnormal_valid_mask = batch["distorted_abnormal_valid_mask"].to(self.device)
            distorted_normal_valid_mask = batch["distorted_normal_valid_mask"].to(
                self.device
            )

            if not self._pca_warmup_done:
                self.meta_model.warmup_scorer_with_pca(
                    normal_query_layers=normal_query_layers,
                    prototype_layers=prototypes,
                    query_valid_mask=normal_valid_mask,
                    key_padding_mask=key_padding_mask,
                )
                self._pca_warmup_done = True

            lambda_bilinear = self._get_meta_lambda_bilinear(current_step)
            loss, loss_dict = self.meta_model.training_step(
                normal_query_layers=normal_query_layers,
                prototype_layers=prototypes,
                abnormal_query_layers=abnormal_query_layers,
                normal_valid_mask=normal_valid_mask,
                abnormal_valid_mask=abnormal_valid_mask,
                distorted_normal_valid_mask=distorted_normal_valid_mask,
                key_padding_mask=key_padding_mask,
                margin_ratio=self.meta_margin_ratio,
                lambda_bilinear=lambda_bilinear,
                lambda_recon=self.meta_lambda_recon,
                lambda_entropy=self.meta_lambda_entropy,
            )
            loss_dict["lambda_bilinear"] = lambda_bilinear

            loss.backward()
            clip_grad_norm_(self.meta_model.parameters(), float(self.max_norm))
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

            current_step += 1
            progressbar.update(1)
            progressbar.set_postfix({"loss": f"{loss.item():.4f}"})

            for key, value in loss_dict.items():
                if isinstance(value, (int, float)):
                    running_stats[key] = running_stats.get(key, 0.0) + float(value)
            running_count += 1

            if current_step % max(1, int(self.log_interval)) == 0:
                log_payload = {
                    f"train/{key}": value / running_count
                    for key, value in running_stats.items()
                }
                log_payload["train/lr"] = scheduler.get_last_lr()[0]
                if wandb.run is not None:
                    wandb.log(log_payload, step=current_step)
                running_stats = {}
                running_count = 0

            if (
                int(self.eval_interval) > 0
                and current_step % int(self.eval_interval) == 0
            ):
                self.save_meta_checkpoint(current_step, optimizer, scheduler)
                if self.eval_groups:
                    metrics_list = self.obtain_results(
                        use_groups=self.eval_groups,
                        load_prototype=eval_load_prototype,
                        embed_layer_list=list(self.choose_layers),
                        agg_method=None,
                        load_meta_checkpoint=False,
                        current_step=current_step,
                        summary_prefix="eval_summary",
                    )
                    eval_load_prototype = True
                    summary = self._summarize_eval_results(metrics_list)
                    if summary and wandb.run is not None:
                        wandb.log(summary, step=current_step)
                    self.meta_model.train()

        progressbar.close()
        self.save_meta_checkpoint(current_step, optimizer, scheduler)

    def obtain_results(
        self,
        use_groups: Optional[List[str]] = None,
        load_prototype: bool = True,
        embed_layer_list: Sequence[Union[int, str]] = (4, 8, 12, 16, 20, 24),
        agg_method: Union[str, None] = None,
        load_meta_checkpoint: bool = False,
        current_step: Optional[int] = None,
        summary_prefix: Optional[str] = None,
    ):
        original_result_dir = self.result_dir
        if current_step is not None:
            self.result_dir = os.path.join(
                original_result_dir, f"eval_step_{current_step}"
            )

        selected_layers = [int(embed_layer) for embed_layer in embed_layer_list]
        assert set(selected_layers) <= set(
            self.choose_layers
        ), "embed_layer_list must be a subset of choose_layers"
        assert agg_method in ["mean", "max", None]

        if load_meta_checkpoint:
            current_step = self.load_meta_checkpoint_if_exists()
            self.result_dir = os.path.join(
                original_result_dir, f"eval_step_{current_step}"
            )

        if use_groups is None:
            use_groups = self.eval_groups
        else:
            use_groups = self.normalize_eval_groups(use_groups)

        embed_layer_index = [
            self.choose_layers.index(layer) for layer in selected_layers
        ]
        self.meta_model.eval()
        self.model.eval()
        metrics_list = []
        metric_records: List[Dict[str, Any]] = []

        for current_group in tqdm(
            use_groups, total=len(use_groups), desc="Meta Detect"
        ):
            try:
                test_loader = self.test_loader_dict[current_group]
                test_window_converter = self.test_window_converter_dict[current_group]
                window_length = test_window_converter.window_size
                test_start = time.time()

                prototypes, freq_weights_per_layer = self._get_group_prototypes(
                    current_group=current_group,
                    load_prototype=load_prototype,
                    prototype_dir=self.eval_prototype_dir,
                    valid_loader_dict=self.eval_valid_loader_dict,
                )
                prototype_prepare_time = time.time() - test_start

                if self.enable_dynamic_update:
                    ema_updater = MetaEMAPrototypeUpdater(
                        prototypes=prototypes,
                        momentum=self.ema_momentum,
                        device=self.device,
                        drift_ratio=self.ema_drift_ratio,
                        update_mode=self.ema_update_mode,
                    )
                    update_mode = (
                        f"子批序贯模式 sub_batch_size={self.ema_sub_batch_size}"
                        if self.ema_sub_batch_size
                        else "批后单次模式"
                    )
                    self.logger.info(
                        f"[{current_group}] Meta EMA 已启用 | momentum={self.ema_momentum} | "
                        f"update_mode={self.ema_update_mode} | {update_mode}"
                    )
                    prototypes = self._warmup_group_prototypes(
                        current_group=current_group,
                        prototypes=prototypes,
                        updater=ema_updater,
                    )
                    ema_updater.snapshot()

                test_all_window_scores = None

                for batch in tqdm(
                    test_loader,
                    total=len(test_loader),
                    desc="Score Test Batches",
                    position=1,
                    leave=False,
                ):
                    query_tensor, valid_mask = self._extract_query_features(batch)
                    n_layers, batch_size, n_patches, _ = query_tensor.shape

                    if self.enable_dynamic_update and self.ema_sub_batch_size:
                        full_output = self._score_meta_query_batch(
                            query_tensor, prototypes
                        )
                        thresholds = ema_updater.compute_thresholds(
                            recon_scores=full_output.recon_scores,
                            valid_mask=valid_mask,
                        )

                        patch_scores = np.zeros(
                            (n_layers, batch_size, n_patches), dtype=np.float32
                        )
                        top1_indices = np.zeros(
                            (n_layers, batch_size, n_patches), dtype=np.int64
                        )
                        sub_size = int(cast(int, self.ema_sub_batch_size))

                        for b_start in range(0, batch_size, sub_size):
                            b_end = min(b_start + sub_size, batch_size)
                            sub_query = query_tensor[:, b_start:b_end]
                            sub_output = self._score_meta_query_batch(
                                sub_query, prototypes
                            )
                            patch_scores[:, b_start:b_end] = (
                                sub_output.scores.detach().cpu().numpy()
                            )
                            top1_indices[:, b_start:b_end] = (
                                sub_output.top1_indices.detach().cpu().numpy()
                            )
                            prototypes = ema_updater.step_with_threshold(
                                query_features=sub_query,
                                attn_weights=sub_output.attn_weights,
                                top1_indices=sub_output.top1_indices,
                                recon_scores=sub_output.recon_scores,
                                valid_mask=valid_mask[b_start:b_end],
                                thresholds=thresholds,
                            )
                    else:
                        batch_output = self._score_meta_query_batch(
                            query_tensor, prototypes
                        )
                        patch_scores = batch_output.scores.detach().cpu().numpy()
                        top1_indices = batch_output.top1_indices.detach().cpu().numpy()

                        if self.enable_dynamic_update:
                            prototypes = ema_updater.step(
                                query_features=query_tensor,
                                attn_weights=batch_output.attn_weights,
                                top1_indices=batch_output.top1_indices,
                                recon_scores=batch_output.recon_scores,
                                valid_mask=valid_mask,
                            )

                    if freq_weights_per_layer is not None:
                        layer_idx = np.arange(n_layers)[:, None, None]
                        freq_w = freq_weights_per_layer[layer_idx, top1_indices]
                        patch_scores = patch_scores * freq_w

                    patch_scores = patch_scores * valid_mask[np.newaxis, :, :]
                    window_scores = self.upsample_patch_scores(
                        patch_scores,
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

                if self.enable_dynamic_update:
                    ema_updater.compare_snapshot()

                if test_all_window_scores is None:
                    self.logger.warning(
                        f"No test windows were produced for group {current_group}"
                    )
                    continue

                if agg_method is None:
                    for index, choose_layer in tqdm(
                        enumerate(selected_layers),
                        total=len(selected_layers),
                        desc="Evaluate Layers",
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
                            save_figure=True if self.save_figure else False,
                            inference_time=inference_time,
                            prototype_prepare_time=prototype_prepare_time,
                            eval_subsequence_dict=self.eval_subsequence_dict,
                        )
                        metrics_list.append(metrics)
                        metric_records.append(
                            self._flatten_metric_record(
                                metrics, current_group, choose_layer
                            )
                        )
                else:
                    scores = test_window_converter.windows_to_sequence(
                        test_all_window_scores
                    )
                    scores[: test_window_converter.window_size] = 0
                    inference_time = time.time() - test_start
                    metrics = self.evaluate(
                        group=current_group,
                        choose_layer=agg_method,
                        anomaly_scores=scores,
                        save_score=True,
                        save_figure=True if self.save_figure else False,
                        inference_time=inference_time,
                        prototype_prepare_time=prototype_prepare_time,
                        eval_subsequence_dict=self.eval_subsequence_dict,
                    )
                    metrics_list.append(metrics)
                    metric_records.append(
                        self._flatten_metric_record(metrics, current_group, agg_method)
                    )

                self.logger.info(f"Finished meta detection for group: {current_group}")
            except Exception as exc:
                self.logger.error(f"group: {current_group} error: {exc}")
                import traceback

                traceback.print_exc()

        if summary_prefix is not None:
            summary = self._summarize_eval_results(metrics_list)
            self._save_eval_summary(
                summary=summary,
                summary_prefix=summary_prefix,
                current_step=current_step,
                metric_records=metric_records,
            )

        self.result_dir = original_result_dir

        return metrics_list

    def predict(
        self, use_groups: Optional[List[str]] = None, current_step: Optional[int] = None
    ):
        _ = current_step
        return self.obtain_results(
            use_groups=use_groups,
            load_prototype=True,
            embed_layer_list=list(self.choose_layers),
            agg_method="mean",
            load_meta_checkpoint=True,
            summary_prefix="detect_summary",
        )


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn")
    parser = argparse.ArgumentParser(
        description="Meta detection with dynamic patching and layer-wise MetaCombination"
    )
    parser.add_argument(
        "--config_path", type=str, default="configs/pretraining/pretrain_anomaly.yaml"
    )
    parser.add_argument("--device", type=str, default=0)
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="synthetic_large",
        help="Dataset name, e.g., UCR, synthetic, synthetic_large, TSB_AD",
    )
    parser.add_argument(
        "--eval_dataset",
        type=str,
        default="UCR",
        help="UCR or TSB_AD",
    )
    parser.add_argument(
        "--train_groups", type=str, nargs="+", default=list(range(1, 6000))
    )
    parser.add_argument("--eval_groups", type=str, nargs="+", default=None)
    parser.add_argument("--window_multiple", type=int, default=4)
    parser.add_argument("--choose_layers", type=int, nargs="+", default=None)
    parser.add_argument("--embedding_layers", type=int, nargs="+", default=None)
    parser.add_argument("--feature_index", type=int, default=32)
    parser.add_argument("--agg_method", type=str, default=None)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--detect", action="store_true")
    parser.add_argument("--process_all_groups", type=bool, default=True)
    parser.add_argument("--val_batch_size", type=int, default=512)
    parser.add_argument("--train_batch_size", type=int, default=256)
    parser.add_argument("--mode", type=str, default="dynamic")

    parser.add_argument("--compress_method", type=str, default="ApproximateGreedy")
    parser.add_argument("--compress_ratio", type=int, default=5)
    parser.add_argument(
        "--max_center_num",
        type=int,
        default=1024,
        help="原型数上限（center_num 的 clamp 上界）；消融用 256/512/2048/4096，默认 1024",
    )
    parser.add_argument(
        "--fixed_patch_size",
        type=int,
        default=8,
        help="fixed 模式下 UniformPatching 的 patch_size（分块粒度）；消融用 4/8/16/32/64，默认 8",
    )
    parser.add_argument(
        "--prototype_data_fraction",
        type=float,
        default=1.0,
        help="测试时构建 prototype 的窗口数据集取该比例（窗口化后再抽样）；消融用 0.1/0.2/0.4/0.6/0.8，默认 1.0 全量",
    )
    parser.add_argument(
        "--prototype_fraction_seed",
        type=int,
        default=42,
        help="prototype 窗口降采样的随机种子（可复现）",
    )
    parser.add_argument("--use_pca", type=bool, default=False)
    parser.add_argument("--repre_dir", type=str, default="repre_meta")
    parser.add_argument("--result_dir", type=str, default="result_meta")
    parser.add_argument("--prototype_dir", type=str, default=None)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--test_stride", type=int, default=32)
    parser.add_argument("--max_train_windows", type=int, default=10000)

    parser.add_argument("--use_anomaly_weight", action="store_true")
    parser.add_argument("--anomaly_weight_alpha", type=float, default=0.5)
    parser.add_argument("--enable_dynamic_update", action="store_true")
    parser.add_argument("--ema_momentum", type=float, default=0.5)
    parser.add_argument("--ema_sub_batch_size", type=int, default=16)
    parser.add_argument("--ema_drift_ratio", type=float, default=0.03)
    parser.add_argument("--ema_warmup_batches", type=int, default=2)
    parser.add_argument(
        "--ema_update_mode",
        type=str,
        choices=["soft", "top1"],
        default="soft",
    )

    parser.add_argument("--max_train_step", type=int, default=4000)
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--eval_interval", type=int, default=4000)

    parser.add_argument("--meta_target_length", type=int, default=1000)
    parser.add_argument("--meta_num_heads", type=int, default=8)
    parser.add_argument("--meta_scorer_init", type=str, default="orthogonal")
    parser.add_argument(
        "--meta_use_spectral_norm", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--meta_attention_type",
        type=str,
        choices=["sparsemax", "softmax"],
        default="sparsemax",
        help="Composer 注意力权重函数；消融 (a) 用 softmax 去掉稀疏性",
    )
    parser.add_argument(
        "--meta_value_projection",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="消融 (b)：加回可学 value projection W_V，使重构离开原型凸包 conv(P)",
    )
    parser.add_argument(
        "--meta_checkpoint_path",
        type=str,
        default=None,
        help="显式指定要加载的 meta checkpoint(.pth)；采样消融时固定加载 baseline(ApproximateGreedy) 模型，"
        "而 prototype/结果目录仍按 --compress_method 切换",
    )
    parser.add_argument(
        "--detect_load_prototype",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="detect 时是否直接加载已存在的 prototype；首次为新采样方式生成原型时用 "
        "--no-detect_load_prototype 现算并保存",
    )
    parser.add_argument(
        "--meta_use_abnormal",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="是否在训练中使用异常注入分支（full 模式）；"
        "--no-meta-use-abnormal 退化为 normal-only 模式",
    )
    parser.add_argument("--meta_lr", type=float, default=1e-3)
    parser.add_argument("--meta_weight_decay", type=float, default=1e-3)
    parser.add_argument("--meta_warmup_steps", type=int, default=200)
    parser.add_argument("--meta_eta_min", type=float, default=1e-4)
    parser.add_argument("--meta_margin_ratio", type=float, default=1.5)
    parser.add_argument(
        "--meta_lambda_bilinear_max",
        # "--meta_lambda_bilinear",
        dest="meta_lambda_bilinear_max",
        type=float,
        default=0.1,
        help="训练时 bilinear loss 系数的最大值；实际系数会随 step 从 0 线性增加到该值",
    )
    parser.add_argument("--meta_lambda_recon", type=float, default=1.0)
    parser.add_argument(
        "--meta_lambda_entropy", type=float, default=0.0, help="训练时entropy损失的权重"
    )
    parser.add_argument(
        "--meta_detect_entropy_weight",
        type=float,
        default=0.0,
        help="最终检测时加入熵项的权重；0 表示不把熵加入异常分数，非 0 表示 anomaly_score += weight * entropy",
    )
    parser.add_argument("--meta_prototype_cache_size", type=int, default=256)

    parser.add_argument(
        "--embedding_backend",
        type=str,
        choices=["moment", "tirex", "chronos", "patchtst_fm"],
        default="chronos",
        help="Embedding backbone used for obtaining prototypes and inference."
        " 'moment' loads UniformAnomalyDetection; 'tirex' loads the local TiRex checkpoint;"
        " 'chronos' loads a Chronos-Bolt / Chronos-2 checkpoint;"
        " 'patchtst_fm' loads the PatchTST-FM checkpoint (middle-layer features).",
    )
    parser.add_argument(
        "--moment_size",
        type=str,
        choices=["large", "base", "small"],
        default="large",
        help="MOMENT 模型尺寸（仅 --embedding_backend moment 生效）。large 用默认权重与"
        " repre_meta/moment、result_meta/moment 路径；base/small 加载 moment_<size> 权重，"
        " 并把原型/结果目录隔离到 moment_base/moment_small。",
    )
    parser.add_argument(
        "--moment_checkpoint_path",
        type=str,
        default=None,
        help="覆盖 MOMENT 权重目录；默认 baselines/methods/foundation_model/moment_<moment_size>"
        "（base/small 时生效，large 仍沿用 yaml 默认权重）。",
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

    parser.add_argument("--wandb_project", type=str, default="meta-detection")
    parser.add_argument("--save_figure", action="store_true", help="Plot results.")
    parser.add_argument("--run", action="store_true")

    args = parser.parse_args()
    args.train_groups = [str(group).zfill(3) for group in args.train_groups]
    if args.eval_dataset == "TSB_AD":
        args.train_groups = MetaDetection.tsb_ad_eval_groups

    if args.eval_groups is None:
        if args.eval_dataset == "UCR":
            args.eval_groups = list(MetaDetection.ucr_eval_groups)
        elif args.eval_dataset == "TSB_AD":
            args.eval_groups = list(MetaDetection.tsb_ad_eval_groups)
    else:
        args.eval_groups = [str(group).zfill(3) for group in args.eval_groups]
        args.eval_groups = MetaDetection.normalize_eval_groups(args.eval_groups)

    if args.embedding_backend in ("tirex", "chronos"):
        args.choose_layers = [5]
        args.embedding_layers = [5]
    elif args.embedding_backend == "patchtst_fm":
        # PatchTST-FM has 20 transformer layers; use the middle one.
        args.choose_layers = [10]
        args.embedding_layers = [10]
    elif args.embedding_backend == "moment":
        # MOMENT 层数随尺寸不同；未显式指定时取各自中间层（large=24→12, base=12→6, small=8→4）。
        default_layer = {"large": 12, "base": 6, "small": 4}[args.moment_size]
        if args.choose_layers is None:
            args.choose_layers = [default_layer]
        if args.embedding_layers is None:
            args.embedding_layers = [default_layer]

    args_dict = vars(args)

    ablation_name_tags = []
    if args.meta_attention_type != "sparsemax":
        ablation_name_tags.append(f"attn_{args.meta_attention_type}")
    if args.meta_value_projection:
        ablation_name_tags.append("valueproj")
    ablation_name = ("_" + "_".join(ablation_name_tags)) if ablation_name_tags else ""

    if args.run:
        os.environ["WANDB_MODE"] = "online"
        os.environ["HTTP_PROXY"] = "http://127.0.0.1:7897"
        os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7897"

    wandb.init(
        project=args.wandb_project,
        name=f"{args.dataset_name}_{args.embedding_backend}{ablation_name}_{datetime.datetime.now().strftime('%m-%d_%H-%M')}",
        mode="online" if args.run else "disabled",
        config=args_dict,
        save_code=True,
    )

    configs = Config(args.config_path).parse()
    configs.update(args_dict)
    configs = parse_config(configs)

    trainer = MetaDetection(configs)

    if args.prepare:
        trainer.obtain_prototypes(list(args.train_groups))

    if args.train:
        trainer.fit(eval_load_prototype=False)

    if args.detect:
        trainer.obtain_results(
            use_groups=args.eval_groups,
            load_prototype=args.detect_load_prototype,
            embed_layer_list=tuple(args.choose_layers),
            agg_method=args.agg_method,
            load_meta_checkpoint=not args.train,
            summary_prefix="detect_summary",
        )

    wandb.finish()
