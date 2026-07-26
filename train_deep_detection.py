# -*- coding: utf-8 -*-
"""Train-from-scratch deep-learning anomaly detection baselines.

This runner trains AnomalyTransformer, xLSTMAD, CutAddPaste, RedLamp, CrossAD,
HHAD and PaAno from scratch on each evaluation group's training series, scores
the test series and reuses the
exact data-loading / smoothing / evaluation / summary / error-logging pipeline
shared by ``baseline_detection.py`` and ``finetune_pretrained_detection.py``.

Unlike the foundation-model drivers there are no pretrained weights: every group
gets a freshly initialised model. The three model implementations live under
``baselines/methods/deep_learning`` and resolve their internal ``from utils...``
imports relative to that directory, so we put it on ``sys.path`` (mirroring how
``finetune_pretrained_detection.py`` adds ``FOUNDATION_MODEL_DIR``).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from argparse import Namespace
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

# The AnomalyTransformer / xLSTMAD / CutAddPaste model packages live under
# baselines/methods/deep_learning and use ``from utils.dataset import ...`` style
# imports relative to that directory. Put it at the front of sys.path so those
# imports resolve to the copies there.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEEP_LEARNING_DIR = os.path.join(PROJECT_ROOT, "baselines", "methods", "deep_learning")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "baselines", "results")
REDLAMP_DIR = os.path.join(DEEP_LEARNING_DIR, "RedLamp")
CROSSAD_DIR = os.path.join(DEEP_LEARNING_DIR, "CrossAD")
HHAD_DIR = os.path.join(DEEP_LEARNING_DIR, "HHAD")
PAANO_DIR = os.path.join(DEEP_LEARNING_DIR, "PaAno")
if DEEP_LEARNING_DIR not in sys.path:
    sys.path.insert(0, DEEP_LEARNING_DIR)

from dm_baseline_detection import (
    fit_score_length,
    flatten_series,
    minmax_normalize,
    resolve_eval_groups,
)
from evaluation.evaluator import evaluate as evaluate_scores
from toolkit.get_anomaly_score import AnomalyScoreCalculator
from toolkit.get_dataset import load_dataset
from toolkit.result_plot import recon_plot
from zero_shot_pretrained_detection import (
    append_error_log,
    build_group_error_record,
    flatten_metric_record,
    flatten_score,
    init_error_log,
    json_default,
    resolve_device,
    serialize_summary,
    summarize_eval_results,
    write_error_summary_csv,
)

MODELS = [
    "AnomalyTransformer",
    "xLSTMAD",
    "CutAddPaste",
    "RedLamp",
    "CrossAD",
    "HHAD",
    "PaAno",
]
MODEL_ALIASES = {
    "AnomalyTransformer": "AnomalyTransformer",
    "AnomalyTransformers": "AnomalyTransformer",
    "AT": "AnomalyTransformer",
    "at": "AnomalyTransformer",
    "xLSTMAD": "xLSTMAD",
    "xlstmad": "xLSTMAD",
    "xLSTM": "xLSTMAD",
    "xlstm": "xLSTMAD",
    "CutAddPaste": "CutAddPaste",
    "cutaddpaste": "CutAddPaste",
    "CAP": "CutAddPaste",
    "cap": "CutAddPaste",
    "RedLamp": "RedLamp",
    "redlamp": "RedLamp",
    "REDLAMP": "RedLamp",
    "RedLAMP": "RedLamp",
    "RLP": "RedLamp",
    "CrossAD": "CrossAD",
    "crossad": "CrossAD",
    "CROSSAD": "CrossAD",
    "CAD": "CrossAD",
    "HHAD": "HHAD",
    "hhad": "HHAD",
    "PaAno": "PaAno",
    "paano": "PaAno",
    "PAANO": "PaAno",
    "PA": "PaAno",
    "pa": "PaAno",
}


def normalize_models(models: Sequence[str]) -> List[str]:
    normalized: List[str] = []
    for model in models:
        if model not in MODEL_ALIASES:
            raise ValueError(f"Unsupported model: {model}")
        resolved = MODEL_ALIASES[model]
        if resolved not in normalized:
            normalized.append(resolved)
    return normalized


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


class TrainEvaluator:
    """Evaluate point-level anomaly scores produced by a from-scratch model.

    Mirrors ``BaselineEvaluator`` / ``FineTuneEvaluator``: it applies the same
    UCR smoothing, runs the shared evaluator, records train/inference durations
    and writes per-group JSON / score / figure under a ``trained_latest`` dir.
    """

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
        run_suffix: str = "",
    ) -> None:
        self.train_data_dict = train_data_dict
        self.test_data_dict = test_data_dict
        self.test_label_dict = test_label_dict
        self.subsequence_dict = subsequence_dict
        self.eval_dataset = eval_dataset
        self.result_dir = result_dir
        self.save_score = save_score
        self.save_figure = save_figure
        self.run_suffix = run_suffix

    def evaluate(
        self,
        group: str,
        model_name: str,
        anomaly_scores: np.ndarray,
        train_duration: Optional[float] = None,
        inference_time: Optional[float] = None,
    ):
        train_data = self.train_data_dict[group]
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
            use_ucr=self.eval_dataset == "UCR",
            mode="test",
        )
        if train_duration is not None:
            eval_result.train_duration = train_duration
        if inference_time is not None:
            eval_result.test_duration = inference_time

        model_dir = os.path.join(
            self.result_dir,
            model_name,
            self.eval_dataset,
            f"trained_latest{self.run_suffix}",
        )
        eval_dir = os.path.join(model_dir, "result")
        os.makedirs(eval_dir, exist_ok=True)
        with open(
            os.path.join(eval_dir, f"{group}_result.json"), "w", encoding="utf-8"
        ) as file:
            json.dump(asdict(eval_result), file, indent=4, default=json_default)

        if self.save_score:
            score_dir = os.path.join(model_dir, "score")
            os.makedirs(score_dir, exist_ok=True)
            np.save(
                os.path.join(score_dir, f"{group}_score.npy"), anomaly_score_smoothed
            )

        if self.save_figure:
            figure_dir = os.path.join(model_dir, "figure")
            os.makedirs(figure_dir, exist_ok=True)
            recon_plot(
                save_path=os.path.join(figure_dir, f"{group}_score.png"),
                gap=subsequence,
                figure_width=10,
                figure_length=120,
                train_data=train_data,
                test_data=test_data,
                test_label=test_label,
                test_anomaly_score=anomaly_score_smoothed,
            )

        return eval_result


def _ensure_2d(series: np.ndarray) -> np.ndarray:
    series = np.asarray(series, dtype=np.float32)
    return series[:, np.newaxis] if series.ndim == 1 else series


def _fraction_suffix(fraction: float) -> str:
    # 偏离默认(1.0)时才加后缀，使全量运行的输出路径与改动前逐字节一致。
    return f"_fs{fraction:g}" if fraction != 1.0 else ""


def apply_train_fraction(
    train_data: np.ndarray, fraction: float, floor: int
) -> np.ndarray:
    # 少样本训练：保留尾部 round(frac*N) 个点（最靠近测试集），且不低于 floor、不超过 N。
    if fraction >= 1.0:
        return train_data
    n = len(train_data)
    n_keep = min(n, max(int(round(n * fraction)), int(floor)))
    return train_data[-n_keep:]


def run_anomaly_transformer(
    train_data: np.ndarray, test_data: np.ndarray, args: Namespace
) -> Tuple[np.ndarray, float, float]:
    from AnomalyTransformer import AnomalyTransformer

    train_data = _ensure_2d(train_data)
    test_data = _ensure_2d(test_data)

    model = AnomalyTransformer(
        win_size=args.window_size,
        input_c=int(test_data.shape[1]),
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        step=args.train_stride,
        lr=args.lr,
        patience=args.patience,
        validation_size=args.validation_size,
    )

    train_start = time.time()
    model.fit(train_data)
    train_duration = time.time() - train_start

    test_start = time.time()
    scores = model.decision_function(test_data)
    inference_time = time.time() - test_start
    return np.asarray(scores).reshape(-1), train_duration, inference_time


def run_xlstmad(
    train_data: np.ndarray, test_data: np.ndarray, args: Namespace
) -> Tuple[np.ndarray, float, float]:
    from xLSTMAD import xLSTMAD, xLSTMADModule

    train_data = _ensure_2d(train_data)
    test_data = _ensure_2d(test_data)

    module = xLSTMADModule(
        embedding_dim=args.xlstm_embedding_dim,
        features_no=int(test_data.shape[1]),
        window_size=args.window_size,
        lr=args.lr,
    )
    model = xLSTMAD(
        model=module,
        window_size=args.window_size,
        validation_size=args.validation_size,
        batch_size=args.batch_size,
        train_stride=args.train_stride,
    )

    train_start = time.time()
    model.fit(train_data)
    train_duration = time.time() - train_start

    test_start = time.time()
    scores = model.decision_function(test_data)
    inference_time = time.time() - test_start
    return np.asarray(scores).reshape(-1), train_duration, inference_time


def run_cutaddpaste(
    train_data: np.ndarray,
    test_data: np.ndarray,
    args: Namespace,
    device: torch.device,
) -> Tuple[np.ndarray, float, float]:
    from CutAddPaste import Config, CutAddPaste, subsequences

    config = Config()
    window_size = int(config.window_size)
    time_step = int(config.time_step)

    train_data = _ensure_2d(train_data)
    test_data = _ensure_2d(test_data)

    model = CutAddPaste(device)
    model.to(device)

    train_start = time.time()
    model.fit(train_data)
    train_duration = time.time() - train_start

    # CutAddPaste scores fixed-size windows; build the strided test windows it
    # expects and map the per-window scores back to point level afterwards.
    test_start = time.time()
    scoring_series = test_data
    if len(scoring_series) < window_size:
        pad = np.repeat(scoring_series[:1], window_size - len(scoring_series), axis=0)
        scoring_series = np.concatenate([pad, scoring_series], axis=0)

    windows = subsequences(scoring_series, window_size, time_step)
    windows = np.ascontiguousarray(windows, dtype=np.float32)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(windows)),
        batch_size=args.batch_size,
        shuffle=False,
    )
    window_scores = np.asarray(model.predict(loader)).reshape(-1)
    inference_time = time.time() - test_start

    num_windows = len(window_scores)
    if num_windows == 0:
        return (
            np.zeros(len(test_data), dtype=np.float64),
            train_duration,
            inference_time,
        )

    centers = np.arange(num_windows) * time_step + window_size // 2
    point_scores = np.interp(
        np.arange(len(test_data)),
        centers,
        window_scores,
        left=window_scores[0],
        right=window_scores[-1],
    )
    return point_scores, train_duration, inference_time


def run_redlamp(
    train_data: np.ndarray,
    test_data: np.ndarray,
    args: Namespace,
    device: torch.device,
) -> Tuple[np.ndarray, float, float]:
    # RedLamp is a self-contained project whose generic top-level modules (utils,
    # models, loaders, datautils) collide with this process's `utils` package, and
    # whose init_dl_program mutates torch globally. Run it as an isolated subprocess
    # with cwd=RedLamp so its imports resolve to its own copies. Data is exchanged
    # through temporary .npy files; the adapter writes back point-level scores.
    train_data = _ensure_2d(train_data)
    test_data = _ensure_2d(test_data)

    work_dir = tempfile.mkdtemp(prefix="redlamp_")
    try:
        train_npy = os.path.join(work_dir, "train.npy")
        test_npy = os.path.join(work_dir, "test.npy")
        score_out = os.path.join(work_dir, "score.npy")
        timing_out = os.path.join(work_dir, "timing.json")
        np.save(train_npy, train_data.astype(np.float32))
        np.save(test_npy, test_data.astype(np.float32))

        cmd = [
            sys.executable,
            os.path.join(REDLAMP_DIR, "redlamp_detect.py"),
            "--train_npy",
            train_npy,
            "--test_npy",
            test_npy,
            "--score_out",
            score_out,
            "--timing_out",
            timing_out,
            "--window_size",
            str(args.window_size),
            "--window_step",
            str(args.train_stride),
            "--epochs",
            str(args.redlamp_epochs),
            "--batch_size",
            str(args.batch_size),
            "--lr",
            str(args.lr),
            "--embedding_dim",
            str(args.redlamp_embedding_dim),
            "--device",
            args.device if args.device else "cuda:0",
            "--seed",
            str(args.seed),
        ]
        subprocess.run(cmd, cwd=REDLAMP_DIR, check=True)

        scores = np.load(score_out)
        with open(timing_out, "r", encoding="utf-8") as fh:
            timing = json.load(fh)
        train_duration = float(timing.get("train_duration", 0.0))
        inference_time = float(timing.get("test_duration", 0.0))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    return np.asarray(scores).reshape(-1), train_duration, inference_time


def run_crossad(
    train_data: np.ndarray,
    test_data: np.ndarray,
    args: Namespace,
    device: torch.device,
) -> Tuple[np.ndarray, float, float]:
    # CrossAD is a self-contained project using cwd-relative top-level imports
    # (exp/, models/, data_provider/), a hardcoded .cuda(), and a torch==1.10 pin.
    # Run it as an isolated subprocess with cwd=CrossAD, reusing its in-memory seam
    # exp.exp_TSBAD.Exp_Anomaly_Detection. Data is exchanged via temporary .npy files.
    train_data = _ensure_2d(train_data)
    test_data = _ensure_2d(test_data)

    # Per-dataset config recipe (each leaf dir has model_configs_*.json + train_configs.json).
    configs_subdir = "UCR" if args.current_dataset == "UCR" else "TSB-AD-U"
    configs_path = os.path.join(CROSSAD_DIR, "configs", configs_subdir)

    work_dir = tempfile.mkdtemp(prefix="crossad_")
    try:
        train_npy = os.path.join(work_dir, "train.npy")
        test_npy = os.path.join(work_dir, "test.npy")
        score_out = os.path.join(work_dir, "score.npy")
        timing_out = os.path.join(work_dir, "timing.json")
        np.save(train_npy, train_data.astype(np.float32))
        np.save(test_npy, test_data.astype(np.float32))

        cmd = [
            sys.executable,
            os.path.join(CROSSAD_DIR, "crossad_detect.py"),
            "--train_npy",
            train_npy,
            "--test_npy",
            test_npy,
            "--score_out",
            score_out,
            "--timing_out",
            timing_out,
            "--configs_path",
            configs_path,
            "--model_config_id",
            str(args.crossad_model_config),
            "--epochs",
            str(args.crossad_epochs),
            "--train_stride",
            str(args.train_stride),
            "--gpu",
            "0",
            "--seed",
            str(args.seed),
        ]
        subprocess.run(cmd, cwd=CROSSAD_DIR, check=True)

        scores = np.load(score_out)
        with open(timing_out, "r", encoding="utf-8") as fh:
            timing = json.load(fh)
        train_duration = float(timing.get("train_duration", 0.0))
        inference_time = float(timing.get("test_duration", 0.0))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    return np.asarray(scores).reshape(-1), train_duration, inference_time


def run_hhad(
    train_data: np.ndarray,
    test_data: np.ndarray,
    args: Namespace,
    device: torch.device,
) -> Tuple[np.ndarray, float, float]:
    # HHAD is an HMM + Hellinger-distance detector (hmmlearn). Run its baseline scoring
    # in an isolated subprocess: it repeatedly resets the global np.random.seed(0) during
    # HMM training, and the original project's imports pull in tensorflow/Cython (the
    # adapter reimplements only the baseline, needing just hmmlearn/scipy/sklearn).
    train_data = _ensure_2d(train_data)
    test_data = _ensure_2d(test_data)

    work_dir = tempfile.mkdtemp(prefix="hhad_")
    try:
        train_npy = os.path.join(work_dir, "train.npy")
        test_npy = os.path.join(work_dir, "test.npy")
        score_out = os.path.join(work_dir, "score.npy")
        timing_out = os.path.join(work_dir, "timing.json")
        np.save(train_npy, train_data.astype(np.float32))
        np.save(test_npy, test_data.astype(np.float32))

        cmd = [
            sys.executable,
            os.path.join(HHAD_DIR, "hhad_detect.py"),
            "--train_npy", train_npy,
            "--test_npy", test_npy,
            "--score_out", score_out,
            "--timing_out", timing_out,
            "--window", str(args.hhad_window),
            "--max_states", str(args.hhad_max_states),
            "--pca", str(args.hhad_pca),
            "--seed", str(args.seed),
        ]
        subprocess.run(cmd, cwd=HHAD_DIR, check=True)

        scores = np.load(score_out)
        with open(timing_out, "r", encoding="utf-8") as fh:
            timing = json.load(fh)
        train_duration = float(timing.get("train_duration", 0.0))
        inference_time = float(timing.get("test_duration", 0.0))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    return np.asarray(scores).reshape(-1), train_duration, inference_time


def run_paano(
    train_data: np.ndarray,
    test_data: np.ndarray,
    args: Namespace,
    device: torch.device,
) -> Tuple[np.ndarray, float, float]:
    # PaAno's modules use top-level ``from utils.xxx import`` that collide with
    # this process's deep_learning/utils package, so run it as an isolated
    # subprocess (RedLamp pattern). Unlike RedLamp the cwd is the temporary work
    # dir, not the project root: PaAno's train_model writes its checkpoint
    # (best_trained_encoder.pth) to cwd, and the temp dir keeps that out of the
    # repo and away from concurrent runs. Imports still resolve to PaAno's own
    # copies because the script directory is sys.path[0].
    train_data = _ensure_2d(train_data)
    test_data = _ensure_2d(test_data)

    work_dir = tempfile.mkdtemp(prefix="paano_")
    try:
        train_npy = os.path.join(work_dir, "train.npy")
        test_npy = os.path.join(work_dir, "test.npy")
        score_out = os.path.join(work_dir, "score.npy")
        timing_out = os.path.join(work_dir, "timing.json")
        np.save(train_npy, train_data.astype(np.float32))
        np.save(test_npy, test_data.astype(np.float32))

        cmd = [
            sys.executable,
            os.path.join(PAANO_DIR, "paano_detect.py"),
            "--train_npy",
            train_npy,
            "--test_npy",
            test_npy,
            "--score_out",
            score_out,
            "--timing_out",
            timing_out,
            "--patch_size",
            str(args.paano_patch_size),
            "--num_iters",
            str(args.paano_num_iters),
            "--batch_size",
            str(args.paano_batch_size),
            "--lr",
            str(args.lr),
            "--use_revin" if args.paano_use_revin else "--no-use_revin",
            "--device",
            args.device if args.device else "cuda:0",
            "--seed",
            str(args.seed),
        ]
        subprocess.run(cmd, cwd=work_dir, check=True)

        scores = np.load(score_out)
        with open(timing_out, "r", encoding="utf-8") as fh:
            timing = json.load(fh)
        train_duration = float(timing.get("train_duration", 0.0))
        inference_time = float(timing.get("test_duration", 0.0))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    return np.asarray(scores).reshape(-1), train_duration, inference_time


def compute_model_scores(
    model_name: str,
    train_data: np.ndarray,
    test_data: np.ndarray,
    args: Namespace,
    device: torch.device,
) -> Tuple[np.ndarray, float, float]:
    if model_name == "AnomalyTransformer":
        return run_anomaly_transformer(train_data, test_data, args)
    if model_name == "xLSTMAD":
        return run_xlstmad(train_data, test_data, args)
    if model_name == "CutAddPaste":
        return run_cutaddpaste(train_data, test_data, args, device)
    if model_name == "RedLamp":
        return run_redlamp(train_data, test_data, args, device)
    if model_name == "CrossAD":
        return run_crossad(train_data, test_data, args, device)
    if model_name == "HHAD":
        return run_hhad(train_data, test_data, args, device)
    if model_name == "PaAno":
        return run_paano(train_data, test_data, args, device)
    raise ValueError(f"Unsupported model: {model_name}")


def run_model_for_dataset(
    model_name: str,
    args: Namespace,
    evaluator: TrainEvaluator,
    train_data_dict: Dict[str, np.ndarray],
    test_data_dict: Dict[str, np.ndarray],
    test_label_dict: Dict[str, np.ndarray],
    eval_groups: List[str],
    device: torch.device,
    overall_bar: Optional[tqdm] = None,
) -> Tuple[List[Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    metrics_list: List[Any] = []
    metric_records: List[Dict[str, Any]] = []
    error_records: List[Dict[str, Any]] = []
    run_suffix = _fraction_suffix(args.train_fraction)
    error_log_path = os.path.join(
        args.result_dir,
        model_name,
        args.current_dataset,
        f"train_errors_latest{run_suffix}.jsonl",
    )
    init_error_log(error_log_path)

    try:
        for group in tqdm(eval_groups, desc=f"{args.current_dataset} {model_name}"):
            try:
                train_slice = apply_train_fraction(
                    train_data_dict[group],
                    args.train_fraction,
                    floor=args.window_size,
                )
                raw_scores, train_duration, inference_time = compute_model_scores(
                    model_name=model_name,
                    train_data=train_slice,
                    test_data=test_data_dict[group],
                    args=args,
                    device=device,
                )
                target_length = len(flatten_series(test_label_dict[group]))
                scores = fit_score_length(minmax_normalize(raw_scores), target_length)
                metrics = evaluator.evaluate(
                    group=group,
                    model_name=model_name,
                    anomaly_scores=scores,
                    train_duration=train_duration,
                    inference_time=inference_time,
                )
                metrics_list.append(metrics)
                metric_records.append(flatten_metric_record(metrics, group, model_name))
            except Exception as exc:
                error_record = build_group_error_record(
                    stage="train",
                    dataset=args.current_dataset,
                    backend=model_name,
                    group=group,
                    exc=exc,
                )
                error_records.append(error_record)
                append_error_log(error_log_path, error_record)
                print(
                    f"{args.current_dataset} {model_name} group {group} error: {exc} "
                    f"(logged to {error_log_path})"
                )
            finally:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                if overall_bar is not None:
                    overall_bar.update(1)
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return metrics_list, metric_records, error_records


def save_model_summary(
    result_dir: str,
    model_name: str,
    eval_dataset: str,
    metrics_list: List[Any],
    metric_records: List[Dict[str, Any]],
    error_records: List[Dict[str, Any]],
    run_suffix: str = "",
) -> None:
    summary = summarize_eval_results(metrics_list)
    model_dir = os.path.join(result_dir, model_name, eval_dataset)
    os.makedirs(model_dir, exist_ok=True)

    summary_path = os.path.join(model_dir, f"train_summary_latest{run_suffix}.json")
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(serialize_summary(summary), file, indent=4, ensure_ascii=False)

    if metric_records:
        details_path = os.path.join(model_dir, f"train_summary_latest{run_suffix}.csv")
        pd.DataFrame(metric_records).to_csv(details_path, index=False)

    error_csv_path = os.path.join(model_dir, f"train_errors_latest{run_suffix}.csv")
    write_error_summary_csv(error_csv_path, error_records)

    print(f"{model_name} {eval_dataset} train summary: {summary}")


def parse_args() -> Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate from-scratch deep-learning anomaly "
        "detection baselines (AnomalyTransformer, xLSTMAD, CutAddPaste, "
        "RedLamp, CrossAD, HHAD, PaAno)."
    )
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument(
        "--eval_datasets",
        nargs="+",
        choices=["UCR", "TSB_AD"],
        default=["UCR", "TSB_AD"],
    )
    parser.add_argument("--eval_groups", nargs="+", default=None)
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="CUDA device id/name used for training. Default uses cuda:0.",
    )
    parser.add_argument(
        "--allow_cpu",
        action="store_true",
        help="Allow CPU execution for debugging. AnomalyTransformer and xLSTMAD "
        "require CUDA; by default training requires CUDA.",
    )
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--window_size", type=int, default=100)
    parser.add_argument(
        "--train_stride",
        type=int,
        default=1,
        help="Sliding-window stride for AnomalyTransformer/xLSTMAD TRAINING windows "
        "(inference stays stride=1 for point-level scoring). CutAddPaste ignores "
        "this and uses its fixed Config.time_step=16.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Training epochs for AnomalyTransformer. xLSTMAD (50) and "
        "CutAddPaste (300) use their internal hardcoded epoch counts.",
    )
    parser.add_argument(
        "--train_fraction",
        type=float,
        default=1.0,
        help="少样本训练：把每组训练序列压缩到该比例（保留尾部，靠近测试集）；"
        "下限为 --window_size。默认 1.0 全量。",
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--validation_size", type=float, default=0.2)
    parser.add_argument("--xlstm_embedding_dim", type=int, default=40)
    parser.add_argument(
        "--redlamp_epochs",
        type=int,
        default=100,
        help="Training epochs for RedLamp (its native default is 100).",
    )
    parser.add_argument("--redlamp_embedding_dim", type=int, default=128)
    parser.add_argument("--hhad_window", type=int, default=100, help="HHAD HMM window size.")
    parser.add_argument(
        "--hhad_max_states",
        type=int,
        default=10,
        help="HHAD max HMM states for BIC selection (lower = faster).",
    )
    parser.add_argument(
        "--hhad_pca",
        type=int,
        default=0,
        help="HHAD PCA components (0 = no PCA; required for univariate UCR/TSB_AD).",
    )
    parser.add_argument(
        "--paano_patch_size",
        type=int,
        default=96,
        help="PaAno patch size (the official run scripts use 96).",
    )
    parser.add_argument(
        "--paano_num_iters",
        type=int,
        default=100,
        help="PaAno training iterations (the official run scripts use 100).",
    )
    parser.add_argument(
        "--paano_batch_size",
        type=int,
        default=512,
        help="PaAno training batch size (its native default is 512).",
    )
    parser.add_argument(
        "--paano_use_revin",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable PaAno's in-network RevIN normalization (recommended).",
    )
    parser.add_argument(
        "--crossad_model_config",
        type=int,
        default=1,
        help="CrossAD model_configs_{id}.json id (per-dataset config dir is selected "
        "automatically: configs/UCR or configs/TSB-AD-U).",
    )
    parser.add_argument(
        "--crossad_epochs",
        type=int,
        default=20,
        help="CrossAD train_epochs for both UCR and TSB_AD (default 20). "
        "0 = use each config's own train_epochs (UCR=1, TSB-AD-U=20).",
    )
    parser.add_argument("--result_dir", type=str, default=RESULTS_DIR)
    parser.add_argument(
        "--save_score", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--save_figure", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fail_on_error", action="store_true")
    args = parser.parse_args()

    args.models = normalize_models(args.models)
    if args.eval_groups is not None and len(args.eval_datasets) != 1:
        raise ValueError(
            "--eval_groups can only be used with one --eval_datasets value."
        )
    return args


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    if device.type != "cuda" and not args.allow_cpu:
        raise RuntimeError(
            "Training is configured to require CUDA. Use --device 0/cuda:0, or "
            "pass --allow_cpu only for debugging (AnomalyTransformer and xLSTMAD "
            "still need a GPU)."
        )

    total_tasks = sum(
        len(resolve_eval_groups(dataset_name, args.eval_groups))
        for dataset_name in args.eval_datasets
    ) * len(args.models)

    run_suffix = _fraction_suffix(args.train_fraction)
    total_errors = 0
    overall_bar = tqdm(total=total_tasks, desc="overall train/test")
    for dataset_name in args.eval_datasets:
        eval_groups = resolve_eval_groups(dataset_name, args.eval_groups)
        train_data_dict, test_data_dict, test_label_dict, subsequence_dict = (
            load_dataset(
                data_name=dataset_name,
                group_name_list=eval_groups,
            )
        )
        evaluator = TrainEvaluator(
            train_data_dict=train_data_dict,
            test_data_dict=test_data_dict,
            test_label_dict=test_label_dict,
            subsequence_dict=subsequence_dict,
            eval_dataset=dataset_name,
            result_dir=args.result_dir,
            save_score=args.save_score,
            save_figure=args.save_figure,
            run_suffix=run_suffix,
        )

        for model_name in args.models:
            args.current_dataset = dataset_name
            metrics_list, metric_records, error_records = run_model_for_dataset(
                model_name=model_name,
                args=args,
                evaluator=evaluator,
                train_data_dict=train_data_dict,
                test_data_dict=test_data_dict,
                test_label_dict=test_label_dict,
                eval_groups=eval_groups,
                device=device,
                overall_bar=overall_bar,
            )
            save_model_summary(
                result_dir=args.result_dir,
                model_name=model_name,
                eval_dataset=dataset_name,
                metrics_list=metrics_list,
                metric_records=metric_records,
                error_records=error_records,
                run_suffix=run_suffix,
            )
            total_errors += len(error_records)
    overall_bar.close()

    if args.fail_on_error and total_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
