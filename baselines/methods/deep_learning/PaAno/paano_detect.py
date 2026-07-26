"""In-memory train+score adapter for PaAno, driven by train_deep_detection.py.

This script is meant to be launched as a SUBPROCESS. PaAno's modules use
top-level ``from utils.xxx import ...`` imports that collide with the parent
process's ``baselines/methods/deep_learning/utils`` package, so it cannot be
imported in-process like AnomalyTransformer/xLSTMAD. Running as a script puts
this directory (the PaAno project root) at sys.path[0], so ``from model ...`` /
``from train ...`` / ``from utils...`` resolve to PaAno's own copies.

Unlike redlamp_detect.py the driver sets ``cwd`` to a TEMPORARY work dir, not
the project root: PaAno's ``train_model`` writes ``best_trained_encoder.pth``
to the current working directory, and pointing cwd at the temp dir keeps that
checkpoint out of the repo and away from concurrent runs.

It bypasses PaAno's CSV loading (``load_and_split_data``) and its own metrics
(``get_metrics``), reproducing only the fit+score path of ``main.py``: patch
the concatenated train+test series with stride 1, train the PatchEncoder on
train patches, build the memory bank from train embeddings, score every patch
of the full series by top-k cosine distance, distribute patch scores back to
point level and keep the test segment. Evaluation/smoothing happens in the
parent driver's shared pipeline.

Inputs/outputs are exchanged through files:
  --train_npy / --test_npy : (T, C) float arrays (project-normalized)
  --score_out              : point-level anomaly score (length T_test) -> .npy
  --timing_out             : {"train_duration": float, "test_duration": float} -> .json
"""
import argparse
import json
import os
import random
import sys
import time

# Make PaAno's own top-level modules importable regardless of cwd (redundant
# with sys.path[0] when run as a script, but explicit).
PAANO_DIR = os.path.dirname(os.path.abspath(__file__))
if PAANO_DIR not in sys.path:
    sys.path.insert(0, PAANO_DIR)

import numpy as np
import torch
from torch.utils.data import DataLoader

from model import PatchEncoder
from train import train_model
from utils.data_preprocess import PatchCreator, preprocess_to_patches
from utils.evaluation import calculate_anomaly_scores, distribute_patch_scores_to_points
from utils.utils import create_memory_bank

# PaAno-internal fixed scoring settings (main.py lines 119/122).
MEMORY_BANK_NUM_CORES = 0.1
SCORE_TOP_K = 3


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg.isdigit():
        return torch.device(
            f"cuda:{device_arg}" if torch.cuda.is_available() else "cpu"
        )
    return torch.device(device_arg)


def load_series(path: str) -> np.ndarray:
    """Load a (T, C) float32 array (channels last)."""
    arr = np.load(path)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    return arr


def main() -> None:
    parser = argparse.ArgumentParser(description="PaAno in-memory train+score adapter.")
    parser.add_argument("--train_npy", required=True)
    parser.add_argument("--test_npy", required=True)
    parser.add_argument("--score_out", required=True)
    parser.add_argument("--timing_out", required=True)
    parser.add_argument("--patch_size", type=int, default=96)
    parser.add_argument("--num_iters", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--use_revin", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)

    train_data = load_series(args.train_npy)  # (T, C)
    test_data = load_series(args.test_npy)
    full_data = np.concatenate([train_data, test_data], axis=0)

    # PatchCreator.create_patches raises when a series is shorter than the
    # patch size; clamp so both the train series and the full series fit.
    patch_size = max(1, min(args.patch_size, len(train_data), len(full_data)))

    patch_creator = PatchCreator(L=patch_size, s=1, random_seed=args.seed)
    # Mirrors main.py: the "test" loader covers the full train+test series so
    # patches spanning the boundary are scored too. The labels argument is only
    # passed through by create_dataloaders, so dummies suffice.
    train_loader, test_loader, _ = patch_creator.create_dataloaders(
        train_data,
        full_data,
        np.zeros(len(full_data), dtype=np.float32),
        batch_size=args.batch_size,
    )

    # train_model squeezes each batch's index tensor (train.py:54); a trailing
    # batch of exactly 1 patch collapses to a 0-dim tensor and crashes at
    # train.py:87 (`_pre_mask[i]`). This happens whenever the stride-1 patch
    # count leaves remainder 1 over batch_size (e.g. len 2400, patch 96 ->
    # 2305 patches, 2305 % 128 == 1) — newly reachable with few-shot train
    # fractions. Drop the lone last patch, but only when >1 batch exists so the
    # loader never empties; non-colliding runs are untouched (bit-identical).
    train_ds = train_loader.dataset
    if len(train_ds) % args.batch_size == 1 and len(train_ds) > args.batch_size:
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True
        )

    xb, _ = next(iter(train_loader))
    in_channels = int(xb.shape[1])
    model = PatchEncoder(in_channels=in_channels, use_revin=args.use_revin).to(device)

    train_start = time.time()
    train_model(
        model,
        train_loader,
        preprocess_to_patches(train_data, patch_size=patch_size, stride=1),
        device,
        num_iter=args.num_iters,
        pretext_step=patch_size,
        lr=args.lr,
    )
    train_duration = time.time() - train_start

    test_start = time.time()
    memory_bank, _ = create_memory_bank(
        model, train_loader, device, num_cores=MEMORY_BANK_NUM_CORES
    )
    patch_scores = calculate_anomaly_scores(
        model, test_loader, memory_bank, device=device, top_k=SCORE_TOP_K
    )
    point_scores = distribute_patch_scores_to_points(
        patch_scores, patch_size=patch_size, num_points=len(full_data)
    )
    test_scores = np.asarray(point_scores, dtype=np.float64)[len(train_data):]
    inference_time = time.time() - test_start

    np.save(args.score_out, test_scores)
    with open(args.timing_out, "w", encoding="utf-8") as fh:
        json.dump(
            {"train_duration": float(train_duration), "test_duration": float(inference_time)},
            fh,
        )


if __name__ == "__main__":
    main()
