# -*- coding: utf-8 -*-
import argparse
import json
import math
import os
import sys
import time
import traceback
from argparse import Namespace
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

# The MOMENT / TiRex / Chronos model packages and their pretrained weights now
# live under baselines/methods/foundation_model. Put that directory at the front
# of sys.path so ``import moment`` / ``import tirex`` / ``import chronos`` resolve
# to the copies there instead of any same-named directory in the project root.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
FOUNDATION_MODEL_DIR = os.path.join(
    PROJECT_ROOT, "baselines", "methods", "foundation_model"
)
RESULTS_DIR = os.path.join(PROJECT_ROOT, "baselines", "results")
if FOUNDATION_MODEL_DIR not in sys.path:
    sys.path.insert(0, FOUNDATION_MODEL_DIR)

from evaluation.evaluator import evaluate as evaluate_scores
from moment.common import TASKS
from moment.models.moment import MOMENT
from moment.utils.masking import Masking
from moment.utils.utils import NamespaceWithDefaults
from toolkit.get_anomaly_score import AnomalyScoreCalculator
from toolkit.get_dataset import load_dataset
from toolkit.result_plot import recon_plot
from toolkit.tools import SequenceWindowConversion

UCR_EVAL_GROUPS = [str(i).zfill(3) for i in range(1, 251)]
TSB_AD_EVAL_GROUPS = (
    [str(i).zfill(3) for i in range(29, 140)]
    + [str(i).zfill(3) for i in range(170, 178)]
    + ["219", "222", "223", "224"]
    + [str(i).zfill(3) for i in range(234, 237)]
    + [str(i).zfill(3) for i in range(237, 257)]
)


def normalize_groups(groups: Sequence[Union[str, int]]) -> List[str]:
    return sorted({str(group).zfill(3) for group in groups})


def resolve_eval_groups(
    eval_dataset: str, groups: Optional[Sequence[Union[str, int]]]
) -> List[str]:
    if groups is not None:
        return normalize_groups(groups)
    if eval_dataset == "UCR":
        return list(UCR_EVAL_GROUPS)
    if eval_dataset == "TSB_AD":
        return list(TSB_AD_EVAL_GROUPS)
    raise ValueError("eval_dataset must be either UCR or TSB_AD.")


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device_arg.isdigit():
        return torch.device(
            f"cuda:{device_arg}" if torch.cuda.is_available() else "cpu"
        )
    return torch.device(device_arg)


def ensure_2d(data: np.ndarray) -> np.ndarray:
    return data[:, np.newaxis] if data.ndim == 1 else data


def flatten_score(score: np.ndarray) -> np.ndarray:
    score = np.asarray(score, dtype=np.float64)
    if score.ndim > 1:
        score = np.squeeze(score)
    return score.astype(np.float64, copy=False)


def compute_score_label_stats(
    scores: np.ndarray, labels: np.ndarray
) -> Dict[str, Optional[float]]:
    """开方后的原始 scores 在 normal(label==0) / anomaly(label==1) 点上的均值与中位数。

    原始 scores 为平方误差（mse），先开方还原到与序列同量纲再统计。
    某一类不存在时对应统计量为 None（绘图时跳过）。
    """
    scores = np.sqrt(np.maximum(flatten_score(scores), 0.0))
    labels = flatten_score(labels)
    normal_mask = labels == 0
    anomaly_mask = labels == 1
    return {
        "normal_mean": (
            float(scores[normal_mask].mean()) if normal_mask.any() else None
        ),
        "anomaly_mean": (
            float(scores[anomaly_mask].mean()) if anomaly_mask.any() else None
        ),
        "normal_median": (
            float(np.median(scores[normal_mask])) if normal_mask.any() else None
        ),
        "anomaly_median": (
            float(np.median(scores[anomaly_mask])) if anomaly_mask.any() else None
        ),
        "n_normal": int(normal_mask.sum()),
        "n_anomaly": int(anomaly_mask.sum()),
    }


def _scatter_score_stat(
    records: List[Dict[str, Any]],
    backend_dir: str,
    backend: str,
    eval_dataset: str,
    stat: str,
) -> None:
    """针对单个统计量（mean / median）画一张散点图：x=normal, y=anomaly（线性坐标）。"""
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    normal_key = f"normal_{stat}"
    anomaly_key = f"anomaly_{stat}"
    valid = [
        record
        for record in records
        if record.get(normal_key) is not None and record.get(anomaly_key) is not None
    ]
    if not valid:
        print(f"{backend} {eval_dataset}: no valid score-{stat} records to plot")
        return

    normal_values = [record[normal_key] for record in valid]
    anomaly_values = [record[anomaly_key] for record in valid]

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(normal_values, anomaly_values, s=30, alpha=0.7, color="#2E86AB")

    lo = min(min(normal_values), min(anomaly_values))
    hi = max(max(normal_values), max(anomaly_values))
    ax.plot([lo, hi], [lo, hi], color="red", linestyle="--", linewidth=1, label="y = x")

    label_word = stat.capitalize()
    ax.set_xlabel(f"{label_word} score on normal points")
    ax.set_ylabel(f"{label_word} score on anomaly points")
    ax.set_title(f"{backend} - {eval_dataset}")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(loc="upper left")

    fig_path = os.path.join(backend_dir, f"score_{stat}_scatter.png")
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"{backend} {eval_dataset}: saved score-{stat} scatter to {fig_path}")


def plot_score_stats_scatter(
    records: List[Dict[str, Any]],
    backend_dir: str,
    backend: str,
    eval_dataset: str,
) -> None:
    """逐 backend：把每个子集的开方 score 均值/中位数存成 CSV，并分别画散点图。"""
    os.makedirs(backend_dir, exist_ok=True)

    columns = [
        "backend",
        "group",
        "normal_mean",
        "anomaly_mean",
        "normal_median",
        "anomaly_median",
        "n_normal",
        "n_anomaly",
    ]
    csv_path = os.path.join(backend_dir, "score_stats_by_group.csv")
    pd.DataFrame(records, columns=columns).to_csv(csv_path, index=False)

    for stat in ("mean", "median"):
        _scatter_score_stat(records, backend_dir, backend, eval_dataset, stat)


def serialize_summary(summary: Dict[str, float]) -> Dict[str, Optional[float]]:
    serialized: Dict[str, Optional[float]] = {}
    for key, value in summary.items():
        numeric_value = float(value)
        serialized[key] = numeric_value if math.isfinite(numeric_value) else None
    return serialized


def json_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")


def build_group_error_record(
    stage: str,
    dataset: str,
    backend: str,
    group: str,
    exc: Exception,
    mode: Optional[str] = None,
) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stage": stage,
        "dataset": dataset,
        "backend": backend,
        "group": group,
        "error_type": type(exc).__name__,
        "error": str(exc),
        "traceback": traceback.format_exc(),
    }
    if mode is not None:
        record["mode"] = mode
    return record


def init_error_log(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8"):
        pass


def append_error_log(path: str, record: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as file:
        json.dump(record, file, ensure_ascii=False, default=json_default)
        file.write("\n")


def write_error_summary_csv(path: str, error_records: List[Dict[str, Any]]) -> None:
    columns = [
        "timestamp",
        "stage",
        "dataset",
        "backend",
        "mode",
        "group",
        "error_type",
        "error",
    ]
    summary_records = [
        {column: record.get(column) for column in columns} for record in error_records
    ]
    pd.DataFrame(summary_records, columns=columns).to_csv(path, index=False)


def backend_output_name(backend: str, args: Namespace) -> str:
    """Result-folder label: split MOMENT by size so its outputs don't collide.

    ``large`` keeps the plain "moment" folder (unchanged from before); ``base`` /
    ``small`` go to "moment_base" / "moment_small". Other backends are untouched.
    """
    if backend == "moment":
        return "moment" if args.moment_size == "large" else f"moment_{args.moment_size}"
    return backend


def flatten_metric_record(metric: Any, group: str, backend: str) -> Dict[str, Any]:
    record: Dict[str, Any] = {"group": group, "backend": backend}
    for section in ("point_wise", "ucr", "seAD", "range_based", "vus", "pate"):
        section_value = getattr(metric, section, None)
        if isinstance(section_value, dict):
            for key, value in section_value.items():
                record[f"{section}/{key}"] = value
    record["test_duration"] = getattr(metric, "test_duration", None)
    record["prototype_prepare_time"] = getattr(metric, "train_duration", None)
    return record


def _summarize_eval_results(metrics_list: List[Any]) -> Dict[str, float]:
    if not metrics_list:
        return {}

    metric_values: Dict[str, List[float]] = {}

    def collect_numeric_values(prefix: str, value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                collect_numeric_values(f"{prefix}/{key}", item)
            return

        if isinstance(value, np.ndarray) and value.ndim == 0:
            value = value.item()
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            metric_values.setdefault(prefix, []).append(float(value))

    for metric in metrics_list:
        for section in ("point_wise", "ucr", "seAD", "range_based", "vus", "pate"):
            section_value = getattr(metric, section, None)
            if isinstance(section_value, dict):
                collect_numeric_values(f"metrics/{section}", section_value)

    summary = {
        key: float(np.mean(values)) for key, values in metric_values.items() if values
    }

    legacy_metric_names = {
        "metrics/vus/R_AUC_PR": "metrics/R_AUC_PR",
        "metrics/vus/VUS_PR": "metrics/VUS_PR",
        "metrics/point_wise/auc_prc": "metrics/AUC_PRC",
        "metrics/point_wise/f1_score": "metrics/F1-score",
        "metrics/ucr/ucr_01": "metrics/ucr_01",
        "metrics/ucr/ucr_03": "metrics/ucr_03",
        "metrics/ucr/ucr_05": "metrics/ucr_05",
    }
    for source_key, legacy_key in legacy_metric_names.items():
        if source_key in summary:
            summary[legacy_key] = summary[source_key]

    train_durations = [
        float(metric.train_duration)
        for metric in metrics_list
        if getattr(metric, "train_duration", None) is not None
        and math.isfinite(float(metric.train_duration))
    ]
    test_durations = [
        float(metric.test_duration)
        for metric in metrics_list
        if getattr(metric, "test_duration", None) is not None
        and math.isfinite(float(metric.test_duration))
    ]
    summary["metrics/train_duration"] = float(np.sum(train_durations))
    summary["metrics/test_duration"] = float(np.sum(test_durations))
    return summary


def summarize_eval_results(metrics_list: List[Any]) -> Dict[str, float]:
    return _summarize_eval_results(metrics_list)


class ZeroShotEvaluator:
    def __init__(
        self,
        train_data_dict: Dict[str, np.ndarray],
        test_data_dict: Dict[str, np.ndarray],
        test_label_dict: Dict[str, np.ndarray],
        subsequence_dict: Dict[str, int],
        eval_dataset: str,
        result_dir: str,
        save_score: bool = True,
        save_figure: bool = False,
    ) -> None:
        self.eval_valid_data_dict = train_data_dict
        self.test_data_dict = test_data_dict
        self.test_label_dict = test_label_dict
        self.subsequence_dict = subsequence_dict
        self.eval_dataset = eval_dataset
        self.result_dir = result_dir
        self.save_score = save_score
        self.save_figure = save_figure

    def evaluate(
        self,
        group: str,
        backend: str,
        anomaly_scores: np.ndarray,
        recon_test_data: Optional[np.ndarray] = None,
        inference_time: Optional[float] = None,
    ):
        train_data = self.eval_valid_data_dict[group]
        test_data = self.test_data_dict[group]
        test_label = flatten_score(self.test_label_dict[group])
        subsequence = int(self.subsequence_dict[group])

        anomaly_scores = flatten_score(anomaly_scores)
        if len(anomaly_scores) != len(test_label):
            raise ValueError(
                f"{group}: score length {len(anomaly_scores)} != label length {len(test_label)}"
            )

        anomaly_score_calculator = AnomalyScoreCalculator(
            mode="error",
            if_normalize=False,
            average_window=subsequence if self.eval_dataset == "UCR" else None,
            add_average=True,
        )
        anomaly_score_smoothed = anomaly_score_calculator.calculate_anomaly_score(
            raw_train_data=np.zeros_like(anomaly_scores),
            raw_test_data=np.zeros_like(anomaly_scores),
            recon_train_data=np.zeros_like(anomaly_scores),
            recon_test_data=anomaly_scores,
        ).test_score_all

        eval_result = evaluate_scores(
            ground_truth=test_label,
            anomaly_scores=anomaly_score_smoothed,
            subsequence=subsequence,
            use_ucr=True if self.eval_dataset == "UCR" else False,
            mode="test",
        )
        if inference_time is not None:
            eval_result.test_duration = inference_time

        backend_dir = os.path.join(
            self.result_dir, backend, self.eval_dataset, "embed_or_epoch_zero_shot"
        )
        eval_dir = os.path.join(backend_dir, "result")
        os.makedirs(eval_dir, exist_ok=True)
        with open(
            os.path.join(eval_dir, f"{group}_result.json"), "w", encoding="utf-8"
        ) as file:
            json.dump(asdict(eval_result), file, indent=4, default=json_default)

        if self.save_score:
            score_dir = os.path.join(backend_dir, "score")
            os.makedirs(score_dir, exist_ok=True)
            np.save(
                os.path.join(score_dir, f"{group}_score.npy"), anomaly_score_smoothed
            )

        if self.save_figure:
            figure_dir = os.path.join(backend_dir, "figure")
            os.makedirs(figure_dir, exist_ok=True)
            recon_plot(
                save_path=os.path.join(figure_dir, f"{group}_score.png"),
                gap=512,
                figure_width=10,
                figure_length=120,
                train_data=train_data,
                test_data=test_data,
                test_label=test_label,
                recon_test_data=recon_test_data,
                test_anomaly_score=anomaly_score_smoothed,
            )

        return eval_result


def load_state_dict(path: Path, device: torch.device) -> Dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path), device=str(device))

    checkpoint = torch.load(path, map_location=device)
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
    return checkpoint


def resolve_moment_weights(checkpoint_path: str) -> Path:
    path = Path(checkpoint_path)
    if path.is_dir():
        for name in ("model.safetensors", "pytorch_model.bin"):
            candidate = path / name
            if candidate.exists():
                return candidate
    if not path.exists():
        raise FileNotFoundError(f"MOMENT checkpoint not found: {path}")
    return path


def load_moment_model(checkpoint_path: str, device: torch.device) -> MOMENT:
    checkpoint_dir = Path(checkpoint_path)
    config_path = checkpoint_dir / "config.json" if checkpoint_dir.is_dir() else None
    if config_path is not None and config_path.exists():
        with open(config_path, "r", encoding="utf-8") as file:
            config = json.load(file)
    else:
        config = {}

    config.update(
        {
            "device": str(device),
            "task_name": TASKS.ANOMALY_DETECTION,
            "seq_len": int(config.get("seq_len", 512)),
            "patch_len": int(config.get("patch_len", 8)),
            "patch_stride_len": int(
                config.get("patch_stride_len", config.get("patch_len", 8))
            ),
            "transformer_backbone": config.get(
                "transformer_backbone", "google/flan-t5-large"
            ),
            "transformer_type": config.get("transformer_type", "encoder_only"),
            "randomly_initialize_backbone": True,
        }
    )

    # 按 backbone 尺寸选择 T5 结构来源；large 用默认 t5_config，base/small 用 t5_config_<size>，
    # 否则 base/small 会被构建成 large 结构导致权重加载失配。
    size = config["transformer_backbone"].rsplit("-", 1)[-1]
    config["t5_config_path"] = "t5_config" if size == "large" else f"t5_config_{size}"

    model = MOMENT(NamespaceWithDefaults(**config))
    model.head = model._get_head(TASKS.ANOMALY_DETECTION)

    weights_path = resolve_moment_weights(checkpoint_path)
    state_dict = load_state_dict(weights_path, device)
    load_result = model.load_state_dict(state_dict, strict=False)
    if load_result.missing_keys:
        print(f"MOMENT missing keys: {len(load_result.missing_keys)}")
    if load_result.unexpected_keys:
        print(f"MOMENT unexpected keys: {len(load_result.unexpected_keys)}")

    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model


@torch.no_grad()
def moment_reconstruct(
    model: MOMENT, x_enc: torch.Tensor, input_mask: torch.Tensor
) -> torch.Tensor:
    mask = torch.ones_like(input_mask)
    batch_size, n_channels, seq_len = x_enc.shape

    x_norm = model.normalizer(x=x_enc, mask=mask * input_mask, mode="norm")
    x_patch = model.tokenizer(x=x_norm)
    enc_in = model.patch_embedding(x_patch, mask=mask)

    n_patches = enc_in.shape[2]
    enc_in = enc_in.reshape((batch_size * n_channels, n_patches, model.configs.d_model))
    attention_mask = (
        Masking.convert_seq_to_patch_view(input_mask, model.patch_len)
        .repeat_interleave(n_channels, dim=0)
        .to(x_enc.device)
    )

    if model.configs.transformer_type == "encoder_decoder":
        outputs = model.encoder(
            inputs_embeds=enc_in,
            decoder_inputs_embeds=enc_in,
            attention_mask=attention_mask,
        )
    else:
        outputs = model.encoder(inputs_embeds=enc_in, attention_mask=attention_mask)

    enc_out = outputs.last_hidden_state.reshape(
        (-1, n_channels, n_patches, model.configs.d_model)
    )
    dec_out = model.head(enc_out)
    if dec_out.ndim == 4:
        dec_out = dec_out.reshape(batch_size, n_channels, -1)
    dec_out = dec_out[..., :seq_len]
    return model.normalizer(x=dec_out, mode="denorm")


@torch.no_grad()
def score_moment_reconstruction(
    model: MOMENT,
    series: np.ndarray,
    batch_size: int,
    test_stride: int,
    score_mode: str,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    window_length = int(model.configs.seq_len)
    converter = SequenceWindowConversion(
        window_size=window_length, stride_size=test_stride
    )
    windows = converter.sequence_to_windows(ensure_2d(series))

    window_scores: List[np.ndarray] = []
    window_recons: List[np.ndarray] = []
    for start in tqdm(
        range(0, len(windows), batch_size),
        total=math.ceil(len(windows) / batch_size),
        desc="MOMENT batches",
        leave=False,
    ):
        batch = windows[start : start + batch_size]
        x = torch.tensor(batch, dtype=torch.float32, device=device).permute(0, 2, 1)
        input_mask = torch.ones(
            (x.shape[0], x.shape[-1]), dtype=torch.float32, device=device
        )
        recon = moment_reconstruct(model, x, input_mask)
        if score_mode == "mae":
            error = torch.abs(x - recon)
        else:
            error = (x - recon).pow(2)
        score = error.mean(dim=1).detach().cpu().numpy()[..., np.newaxis]
        window_scores.append(score)
        # recon is (batch, channels, window); convert back to (batch, window, channels)
        window_recons.append(recon.permute(0, 2, 1).detach().cpu().numpy())

    all_window_scores = np.concatenate(window_scores, axis=0)
    sequence_scores = converter.windows_to_sequence(all_window_scores)
    sequence_scores[: converter.window_size] = 0

    all_window_recons = np.concatenate(window_recons, axis=0)
    recon_sequence = converter.windows_to_sequence(all_window_recons)
    return flatten_score(sequence_scores), recon_sequence


def resolve_dada_checkpoint(checkpoint_path: str) -> str:
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"DADA checkpoint not found: {path}")
    return str(path)


def load_dada_model(checkpoint_path: str, device: torch.device):
    from transformers import AutoModel

    model = AutoModel.from_pretrained(
        resolve_dada_checkpoint(checkpoint_path), trust_remote_code=True
    )
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model


def _dada_config_int(value: Any, fallback: int) -> int:
    # DADAConfig stores its scalars as single-element tuples (e.g. seq_len == (100,)).
    if isinstance(value, (list, tuple)):
        value = value[0] if value else fallback
    return int(value)


def get_dada_window_length(model: Any, fallback: int = 100) -> int:
    return _dada_config_int(getattr(model.config, "seq_len", fallback), fallback)


def get_dada_patch_len(model: Any, fallback: int = 5) -> int:
    return _dada_config_int(getattr(model.config, "patch_len", fallback), fallback)


@torch.no_grad()
def score_dada_reconstruction(
    model: Any,
    series: np.ndarray,
    batch_size: int,
    window_length: int,
    test_stride: int,
    norm: int,
    device: torch.device,
) -> Tuple[np.ndarray, None]:
    converter = SequenceWindowConversion(
        window_size=window_length, stride_size=test_stride
    )
    windows = converter.sequence_to_windows(ensure_2d(series))

    window_scores: List[np.ndarray] = []
    for start in tqdm(
        range(0, len(windows), batch_size),
        total=math.ceil(len(windows) / batch_size),
        desc="DADA batches",
        leave=False,
    ):
        batch = windows[start : start + batch_size]
        # DADA.infer expects (batch, seq_len, channels) and returns a per-timestep
        # anomaly score of shape (batch, seq_len).
        x = torch.tensor(batch, dtype=torch.float32, device=device)
        score = model.infer(x, norm=norm)
        score = score.detach().cpu().numpy()[..., np.newaxis]
        window_scores.append(score)

    all_window_scores = np.concatenate(window_scores, axis=0)
    sequence_scores = converter.windows_to_sequence(all_window_scores)
    # DADA does not produce a reconstruction of the input series, so there is no
    # curve to overlay in the diagnostic plot.
    return flatten_score(sequence_scores), None


def resolve_tirex_checkpoint(checkpoint_path: str) -> Path:
    path = Path(checkpoint_path)
    if path.is_dir():
        path = path / "model.ckpt"
    if not path.exists():
        raise FileNotFoundError(f"TiRex checkpoint not found: {path}")
    return path


def load_tirex_model(checkpoint_path: str, device: torch.device):
    from tirex.models.tirex import TiRexZero

    model = TiRexZero.from_pretrained(
        str(resolve_tirex_checkpoint(checkpoint_path)),
        backend="torch",
        device=str(device),
    )
    model.eval()
    return model


def load_patchtst_fm_model(checkpoint_path: str, device: torch.device):
    # PatchTST-FM is a forecasting foundation model; it is not registered with
    # transformers' AutoModel, so we import the concrete class and let
    # ``from_pretrained`` read config.json + model.safetensors from the directory.
    from tsfm_public.models.patchtst_fm.modeling_patchtst_fm import (
        PatchTSTFMForPrediction,
    )

    model = PatchTSTFMForPrediction.from_pretrained(checkpoint_path)
    model.to(device)
    model.eval()
    return model


def load_chronos_pipeline(checkpoint_path: str, device: torch.device, torch_dtype: str):
    from chronos import BaseChronosPipeline
    from model.chronos_embedding import ChronosPatchHiddenStateExtractor

    dtype = getattr(torch, torch_dtype) if torch_dtype != "auto" else "auto"
    pipeline = BaseChronosPipeline.from_pretrained(
        checkpoint_path,
        device_map=str(device),
        torch_dtype=dtype,
    )
    pipeline.model.eval()
    ChronosPatchHiddenStateExtractor._patch_attn_implementation(pipeline.model)
    return pipeline


def load_tspulse_pipeline(
    checkpoint_path: str,
    batch_size: int,
    aggr_win_size: int,
    num_input_channels: int,
    smoothing_window: int,
    prediction_mode: str,
    device: Optional[torch.device] = None,
    finetune_epochs: int = 20,
    finetune_validation: float = 0.2,
    finetune_lr: float = 1e-4,
    finetune_seed: int = 42,
    finetune_freeze_backbone: bool = False,
    finetune_decoder_mode: str = "common_channel",
    finetune_stride: int = 16,
):
    from baselines.methods.foundation_model.TSPulse import TSPulsePipeline

    return TSPulsePipeline(
        model_path=checkpoint_path,
        batch_size=batch_size,
        aggr_win_size=aggr_win_size,
        num_input_channels=num_input_channels,
        smoothing_window=smoothing_window,
        prediction_mode=prediction_mode,
        finetune_epochs=finetune_epochs,
        finetune_validation=finetune_validation,
        finetune_lr=finetune_lr,
        finetune_seed=finetune_seed,
        finetune_freeze_backbone=finetune_freeze_backbone,
        finetune_decoder_mode=finetune_decoder_mode,
        finetune_stride=finetune_stride,
        device=str(device) if device is not None else None,
    )


def score_tspulse_pipeline(model: Any, series: np.ndarray) -> np.ndarray:
    return flatten_score(model.decision_function(ensure_2d(series)))


def load_time_rcd_model(
    checkpoint_path: str,
    win_size: int,
    input_c: int,
    batch_size: int,
    device: torch.device,
):
    from baselines.methods.foundation_model.Time_RCD import Time_RCD

    # ``checkpoint`` accepts the weight directory; Time_RCD picks the uni/multi
    # checkpoint file inside it based on ``input_c``.
    return Time_RCD(
        win_size=win_size,
        input_c=input_c,
        batch_size=batch_size,
        device=str(device),
        checkpoint=checkpoint_path,
    )


def score_time_rcd_pipeline(model: Any, series: np.ndarray) -> np.ndarray:
    # Time_RCD.decision_function returns a per-timestep anomaly probability of the
    # same length as the input series.
    return flatten_score(model.decision_function(ensure_2d(series)))


def iter_forecast_batches(
    series: np.ndarray,
    context_length: int,
    prediction_length: int,
    stride: int,
    batch_size: int,
) -> Iterable[Tuple[List[int], np.ndarray, np.ndarray]]:
    values = ensure_2d(series)[:, 0].astype(np.float32)
    total_len = len(values)
    window_len = context_length + prediction_length
    if total_len < window_len:
        return

    max_start = total_len - window_len
    starts = list(range(0, max_start + 1, stride))
    if not starts or starts[-1] != max_start:
        starts.append(max_start)

    for batch_start in range(0, len(starts), batch_size):
        batch_starts = starts[batch_start : batch_start + batch_size]
        contexts = np.stack(
            [values[start : start + context_length] for start in batch_starts], axis=0
        )
        targets = np.stack(
            [
                values[
                    start + context_length : start + context_length + prediction_length
                ]
                for start in batch_starts
            ],
            axis=0,
        )
        yield batch_starts, contexts, targets


def aggregate_forecast_errors(
    context_length: int,
    prediction_length: int,
    starts: List[int],
    errors: np.ndarray,
    score_sum: np.ndarray,
    counts: np.ndarray,
) -> None:
    for start, error in zip(starts, errors):
        begin = start + context_length
        end = begin + prediction_length
        score_sum[begin:end] += error[: end - begin]
        counts[begin:end] += 1


def finalize_forecast_scores(score_sum: np.ndarray, counts: np.ndarray) -> np.ndarray:
    scores = np.divide(
        score_sum,
        counts,
        out=np.zeros_like(score_sum, dtype=np.float64),
        where=counts > 0,
    )
    return flatten_score(scores)


def tirex_predict_mean(
    model, contexts: np.ndarray, prediction_length: int
) -> np.ndarray:
    context_tensor = torch.tensor(contexts, dtype=torch.float32)
    _, mean = model.forecast(
        context_tensor,
        output_type="torch",
        batch_size=len(contexts),
        prediction_length=prediction_length,
    )
    return mean.detach().cpu().numpy()


def patchtst_fm_full_context(model, contexts) -> torch.Tensor:
    # PatchTST-FM must receive a context that fills its full ``context_length`` (8192).
    # When a shorter window is provided the model left-pads it internally with a *masked*
    # pad region, which makes whole attention rows fully -inf -> softmax(-inf) = NaN that
    # then propagates to every output. Its *missing-value* path (NaN inputs flagged via
    # ``past_observed_mask``) is masked only in the value channel, not in attention, so it
    # is NaN-safe. We therefore expand each window to the full context with a NaN prefix
    # and let the model treat the prefix as missing observations.
    device = next(model.parameters()).device
    full_len = int(model.config.context_length)
    if not torch.is_tensor(contexts):
        contexts = torch.tensor(contexts, dtype=torch.float32)
    contexts = contexts.to(device=device, dtype=torch.float32)
    length = contexts.shape[1]
    if length >= full_len:
        return contexts[:, -full_len:]
    prefix = contexts.new_full((contexts.shape[0], full_len - length), float("nan"))
    return torch.cat([prefix, contexts], dim=1)


def patchtst_fm_predict_mean(
    model, contexts: np.ndarray, prediction_length: int
) -> np.ndarray:
    # PatchTST-FM forecasts from ``past_values`` of shape (batch, context). The point
    # forecast is returned as (batch, horizon, num_features); univariate series give
    # num_features == 1 which we squeeze away to match the (batch, horizon) target shape.
    context_tensor = patchtst_fm_full_context(model, contexts)
    output = model(
        past_values=context_tensor,
        prediction_length=prediction_length,
        return_dict=True,
    )
    prediction = output.prediction_outputs
    if prediction.ndim == 3:
        prediction = prediction.squeeze(-1)
    return prediction.detach().cpu().float().numpy()


def chronos_predict_median_quantile(
    pipeline,
    contexts: np.ndarray,
    prediction_length: int,
    batch_size: int,
) -> np.ndarray:
    inputs = [torch.tensor(context, dtype=torch.float32) for context in contexts]
    try:
        quantiles, _ = pipeline.predict_quantiles(
            inputs,
            prediction_length=prediction_length,
            quantile_levels=[0.5],
            batch_size=batch_size,
            context_length=contexts.shape[1],
        )
    except TypeError:
        quantiles, _ = pipeline.predict_quantiles(
            inputs,
            prediction_length=prediction_length,
            quantile_levels=[0.5],
        )

    if isinstance(quantiles, list):
        prediction = torch.stack([item.squeeze(0)[..., 0] for item in quantiles], dim=0)
    else:
        prediction = quantiles[..., 0]
    return prediction.detach().cpu().numpy()


@torch.no_grad()
def score_forecast_backend(
    model: Any,
    backend: str,
    series: np.ndarray,
    batch_size: int,
    stride: int,
    prediction_length: int,
    context_length: int,
    score_mode: str,
) -> Tuple[np.ndarray, np.ndarray]:
    resolved_context_length = int(context_length)
    values = ensure_2d(series)[:, 0]
    score_sum = np.zeros(len(values), dtype=np.float64)
    counts = np.zeros(len(values), dtype=np.float64)
    # Accumulate the forecast itself (averaged over overlapping windows) so callers can
    # plot the predicted curve. Positions without any prediction (the leading context)
    # fall back to the raw values so the overlaid curve has no spurious gaps.
    pred_sum = np.zeros(len(values), dtype=np.float64)
    pred_counts = np.zeros(len(values), dtype=np.float64)

    total_windows = max(
        0,
        math.ceil(
            max(0, len(values) - resolved_context_length - prediction_length + 1)
            / max(stride, 1)
        ),
    )
    iterator = iter_forecast_batches(
        series=series,
        context_length=resolved_context_length,
        prediction_length=prediction_length,
        stride=stride,
        batch_size=batch_size,
    )
    if iterator is None:
        return flatten_score(score_sum), np.array(values, dtype=np.float64)

    for starts, contexts, targets in tqdm(
        iterator,
        total=math.ceil(total_windows / batch_size) if total_windows else None,
        desc=f"{backend} batches",
        leave=False,
    ):
        if backend == "tirex":
            prediction = tirex_predict_mean(model, contexts, prediction_length)
        elif backend == "chronos":
            prediction = chronos_predict_median_quantile(
                model, contexts, prediction_length, batch_size
            )
        elif backend == "patchtst_fm":
            prediction = patchtst_fm_predict_mean(model, contexts, prediction_length)
        else:
            raise ValueError(f"Unsupported forecast backend: {backend}")

        if score_mode == "mae":
            errors = np.abs(targets - prediction)
        else:
            errors = np.square(targets - prediction)
        aggregate_forecast_errors(
            context_length=resolved_context_length,
            prediction_length=prediction_length,
            starts=starts,
            errors=errors,
            score_sum=score_sum,
            counts=counts,
        )
        aggregate_forecast_errors(
            context_length=resolved_context_length,
            prediction_length=prediction_length,
            starts=starts,
            errors=prediction,
            score_sum=pred_sum,
            counts=pred_counts,
        )

    recon = np.array(values, dtype=np.float64)
    np.divide(pred_sum, pred_counts, out=recon, where=pred_counts > 0)
    return finalize_forecast_scores(score_sum, counts), recon


def get_backend_input_patch_len(backend: str, model: Any, fallback: int) -> int:
    if backend == "moment":
        return int(model.configs.patch_len)
    if backend == "tirex":
        return int(model.config.input_patch_size)
    if backend == "patchtst_fm":
        return int(model.config.d_patch)
    if backend == "chronos":
        chronos_config = getattr(model.model, "chronos_config", None)
        if chronos_config is not None:
            return int(getattr(chronos_config, "input_patch_size", fallback))
        config = getattr(model.model, "config", None)
        chronos_dict = (
            getattr(config, "chronos_config", {}) if config is not None else {}
        )
        return int(chronos_dict.get("input_patch_size", fallback))
    return fallback


def get_backend_context_length(backend: str, model: Any) -> int:
    if backend in ("tirex", "chronos", "patchtst_fm"):
        return 512
    raise ValueError(f"{backend} does not use forecast context length")


def get_backend_output_patch_len(backend: str, model: Any, fallback: int) -> int:
    if backend == "moment":
        return int(model.configs.patch_len)
    if backend == "tirex":
        return int(model.config.output_patch_size)
    if backend == "patchtst_fm":
        return int(model.config.d_patch)
    if backend == "chronos":
        model_output_patch_size = getattr(model, "model_output_patch_size", None)
        if model_output_patch_size is not None:
            return int(model_output_patch_size)
        chronos_config = getattr(model.model, "chronos_config", None)
        if chronos_config is not None:
            return int(getattr(chronos_config, "output_patch_size", fallback))
        config = getattr(model.model, "config", None)
        chronos_dict = (
            getattr(config, "chronos_config", {}) if config is not None else {}
        )
        return int(chronos_dict.get("output_patch_size", fallback))
    return fallback


def run_backend(
    backend: str,
    args: Namespace,
    evaluator: ZeroShotEvaluator,
    test_data_dict: Dict[str, np.ndarray],
    eval_groups: List[str],
    device: torch.device,
) -> Tuple[List[Any], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    if backend == "moment":
        model = load_moment_model(args.moment_checkpoint_path, device)
    elif backend == "tirex":
        model = load_tirex_model(args.tirex_checkpoint_path, device)
    elif backend == "chronos":
        model = load_chronos_pipeline(
            args.chronos_checkpoint_path, device, args.chronos_dtype
        )
    elif backend == "patchtst_fm":
        model = load_patchtst_fm_model(args.patchtst_fm_checkpoint_path, device)
    elif backend == "dada":
        model = load_dada_model(args.dada_checkpoint_path, device)
    elif backend in ("tspulse", "time_rcd"):
        model = None
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    input_patch_len = None
    output_patch_len = None
    if backend not in ("tspulse", "dada", "time_rcd"):
        input_patch_len = get_backend_input_patch_len(
            backend, model, args.forecast_patch_len
        )
        output_patch_len = get_backend_output_patch_len(backend, model, input_patch_len)
    output_name = backend_output_name(backend, args)
    metrics_list: List[Any] = []
    metric_records: List[Dict[str, Any]] = []
    score_stat_records: List[Dict[str, Any]] = []
    error_records: List[Dict[str, Any]] = []
    error_log_path = os.path.join(
        args.result_dir,
        output_name,
        args.eval_dataset,
        "zero_shot_errors_latest.jsonl",
    )
    init_error_log(error_log_path)
    tspulse_models: Dict[int, Any] = {}
    time_rcd_models: Dict[int, Any] = {}

    for group in tqdm(eval_groups, desc=f"{backend} detect"):
        try:
            test_start = time.time()
            if backend == "moment":
                scores, recon = score_moment_reconstruction(
                    model=model,
                    series=test_data_dict[group],
                    batch_size=args.batch_size,
                    test_stride=args.test_stride or output_patch_len,
                    score_mode=args.score_mode,
                    device=device,
                )
            elif backend == "dada":
                window_length = get_dada_window_length(model)
                dada_stride = args.test_stride or get_dada_patch_len(model)
                scores, recon = score_dada_reconstruction(
                    model=model,
                    series=test_data_dict[group],
                    batch_size=args.batch_size,
                    window_length=window_length,
                    test_stride=dada_stride,
                    norm=args.dada_norm,
                    device=device,
                )
            elif backend == "tspulse":
                test_series = ensure_2d(test_data_dict[group])
                num_input_channels = int(test_series.shape[1])
                if num_input_channels not in tspulse_models:
                    tspulse_models[num_input_channels] = load_tspulse_pipeline(
                        checkpoint_path=args.tspulse_checkpoint_path,
                        batch_size=args.batch_size,
                        aggr_win_size=args.tspulse_aggr_win_size,
                        num_input_channels=num_input_channels,
                        smoothing_window=args.tspulse_smoothing_window,
                        prediction_mode=args.tspulse_prediction_mode,
                        device=device,
                    )
                scores = score_tspulse_pipeline(
                    tspulse_models[num_input_channels], test_series
                )
                recon = None
            elif backend == "time_rcd":
                test_series = ensure_2d(test_data_dict[group])
                num_input_channels = int(test_series.shape[1])
                if num_input_channels not in time_rcd_models:
                    time_rcd_models[num_input_channels] = load_time_rcd_model(
                        checkpoint_path=args.time_rcd_checkpoint_path,
                        win_size=args.time_rcd_win_size,
                        input_c=num_input_channels,
                        batch_size=args.batch_size,
                        device=device,
                    )
                scores = score_time_rcd_pipeline(
                    time_rcd_models[num_input_channels], test_series
                )
                recon = None
            else:
                context_length = args.context_length or get_backend_context_length(
                    backend, model
                )
                prediction_length = args.prediction_length or output_patch_len
                forecast_stride = args.forecast_stride or output_patch_len
                scores, recon = score_forecast_backend(
                    model=model,
                    backend=backend,
                    series=test_data_dict[group],
                    batch_size=args.batch_size,
                    stride=forecast_stride,
                    prediction_length=prediction_length,
                    context_length=context_length,
                    score_mode=args.score_mode,
                )
            inference_time = time.time() - test_start
            metrics = evaluator.evaluate(
                group=group,
                backend=output_name,
                anomaly_scores=scores,
                recon_test_data=recon,
                inference_time=inference_time,
            )
            metrics_list.append(metrics)
            metric_records.append(flatten_metric_record(metrics, group, output_name))
            stats = compute_score_label_stats(
                scores, evaluator.test_label_dict[group]
            )
            score_stat_records.append(
                {"backend": output_name, "group": group, **stats}
            )
        except Exception as exc:
            error_record = build_group_error_record(
                stage="zero_shot",
                dataset=args.eval_dataset,
                backend=backend,
                group=group,
                exc=exc,
            )
            error_records.append(error_record)
            append_error_log(error_log_path, error_record)
            print(
                f"{args.eval_dataset} {backend} group {group} error: {exc} "
                f"(logged to {error_log_path})"
            )

    return metrics_list, metric_records, error_records, score_stat_records


def save_backend_summary(
    result_dir: str,
    backend: str,
    metrics_list: List[Any],
    metric_records: List[Dict[str, Any]],
    error_records: List[Dict[str, Any]],
    eval_dataset: str,
    score_stat_records: List[Dict[str, Any]],
) -> None:
    summary = summarize_eval_results(metrics_list)
    backend_dir = os.path.join(result_dir, backend, eval_dataset)
    os.makedirs(backend_dir, exist_ok=True)

    summary_path = os.path.join(backend_dir, "zero_shot_summary_latest.json")
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(serialize_summary(summary), file, indent=4, ensure_ascii=False)

    if metric_records:
        details_path = os.path.join(backend_dir, "zero_shot_summary_latest.csv")
        pd.DataFrame(metric_records).to_csv(details_path, index=False)

    error_csv_path = os.path.join(backend_dir, "zero_shot_errors_latest.csv")
    write_error_summary_csv(error_csv_path, error_records)

    plot_score_stats_scatter(score_stat_records, backend_dir, backend, eval_dataset)

    print(f"{backend} summary: {summary}")


def parse_args() -> Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-shot anomaly detection with pretrained MOMENT, TiRex, Chronos and TSPulse."
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=[
            "moment",
            "tirex",
            "chronos",
            "tspulse",
            "dada",
            "time_rcd",
            "patchtst_fm",
        ],
        default=["moment", "tirex", "chronos", "tspulse", "dada", "time_rcd"],
    )
    parser.add_argument("--eval_dataset", choices=["UCR", "TSB_AD"], default="UCR")
    parser.add_argument("--eval_groups", nargs="+", default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--test_stride", type=int, default=None)
    parser.add_argument("--prediction_length", type=int, default=None)
    parser.add_argument("--forecast_stride", type=int, default=None)
    parser.add_argument("--context_length", type=int, default=None)
    parser.add_argument("--forecast_patch_len", type=int, default=16)
    parser.add_argument("--score_mode", choices=["mse", "mae"], default="mse")
    parser.add_argument("--result_dir", type=str, default=RESULTS_DIR)
    parser.add_argument(
        "--moment_size",
        choices=["large", "base", "small"],
        default="large",
        help="MOMENT model size. Selects the moment_<size> weights and the "
        "result sub-folder (large -> 'moment', base/small -> 'moment_base'/'moment_small').",
    )
    parser.add_argument(
        "--moment_checkpoint_path",
        type=str,
        default=None,
        help="Override the MOMENT weights directory. Defaults to "
        "moment_<moment_size> under the foundation_model directory.",
    )
    parser.add_argument(
        "--tirex_checkpoint_path",
        type=str,
        default=os.path.join(FOUNDATION_MODEL_DIR, "tirex_weight"),
    )
    parser.add_argument(
        "--chronos_checkpoint_path",
        type=str,
        default=os.path.join(FOUNDATION_MODEL_DIR, "chronos-2"),
    )
    parser.add_argument("--chronos_dtype", type=str, default="float32")
    parser.add_argument(
        "--patchtst_fm_checkpoint_path",
        type=str,
        default=os.path.join(FOUNDATION_MODEL_DIR, "patchtst-fm-r1"),
    )
    parser.add_argument(
        "--tspulse_checkpoint_path",
        type=str,
        default=os.path.join(FOUNDATION_MODEL_DIR, "tspulse_weight"),
    )
    parser.add_argument(
        "--dada_checkpoint_path",
        type=str,
        default=os.path.join(FOUNDATION_MODEL_DIR, "DADA_weight"),
    )
    parser.add_argument(
        "--dada_norm",
        type=int,
        choices=[0, 1],
        default=1,
        help="DADA per-window instance normalization (0: off, 1: on).",
    )
    parser.add_argument(
        "--time_rcd_checkpoint_path",
        type=str,
        default=os.path.join(FOUNDATION_MODEL_DIR, "Time_RCD_weight"),
    )
    parser.add_argument(
        "--time_rcd_win_size",
        type=int,
        default=5000,
        help="Time_RCD non-overlapping window length used during inference.",
    )
    parser.add_argument("--tspulse_aggr_win_size", type=int, default=96)
    parser.add_argument("--tspulse_smoothing_window", type=int, default=8)
    parser.add_argument("--tspulse_prediction_mode", type=str, default="time")
    parser.add_argument(
        "--save_score", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--save_figure", action="store_true")
    args = parser.parse_args()
    if args.moment_checkpoint_path is None:
        args.moment_checkpoint_path = os.path.join(
            FOUNDATION_MODEL_DIR, f"moment_{args.moment_size}"
        )
    return args


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    eval_groups = resolve_eval_groups(args.eval_dataset, args.eval_groups)

    train_data_dict, test_data_dict, test_label_dict, subsequence_dict = load_dataset(
        data_name=args.eval_dataset,
        group_name_list=eval_groups,
    )
    evaluator = ZeroShotEvaluator(
        train_data_dict=train_data_dict,
        test_data_dict=test_data_dict,
        test_label_dict=test_label_dict,
        subsequence_dict=subsequence_dict,
        eval_dataset=args.eval_dataset,
        result_dir=args.result_dir,
        save_score=args.save_score,
        save_figure=args.save_figure,
    )

    total_errors = 0
    for backend in args.backends:
        metrics_list, metric_records, error_records, score_stat_records = run_backend(
            backend=backend,
            args=args,
            evaluator=evaluator,
            test_data_dict=test_data_dict,
            eval_groups=eval_groups,
            device=device,
        )
        save_backend_summary(
            args.result_dir,
            backend_output_name(backend, args),
            metrics_list,
            metric_records,
            error_records,
            args.eval_dataset,
            score_stat_records,
        )
        total_errors += len(error_records)

    if total_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
