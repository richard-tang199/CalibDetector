"""In-memory train+score adapter for RedLamp, driven by train_deep_detection.py.

This script is meant to be launched as a SUBPROCESS with ``cwd`` set to this
directory (the RedLamp project root). Running it here means RedLamp's own
``import utils`` / ``import datautils`` / ``from models.meta import ConvAEC`` and
``from loaders... import ...`` resolve to RedLamp's local copies, fully isolated
from the parent ``train_deep_detection.py`` process (which has a *different*
``utils`` package on sys.path) and from RedLamp's global ``torch`` mutation in
``utils.init_dl_program`` (which we deliberately do not call).

It bypasses RedLamp's disk-coupled ``load_dataloader_aug`` and instead builds
``Loader_aug`` directly from in-memory arrays via ``Entity``, so it can train /
score on the (already normalized) per-group train/test series that the project's
``load_dataset`` produces for UCR and TSB_AD.

Inputs/outputs are exchanged through files:
  --train_npy / --test_npy : (T, C) float arrays (project-normalized)
  --score_out              : point-level anomaly score (length ~T_test) -> .npy
  --timing_out             : {"train_duration": float, "test_duration": float} -> .json
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch

# Resolve RedLamp's own modules (cwd / script dir is the RedLamp root).
from main import REDLAMP, anomaly_scoreing, model_parameters
from main import test as redlamp_test
from loaders.dataset import Entity
from loaders.loader_aug import Loader_aug

ANOMALY_TYPES = [
    "normal",
    "spike",
    "flip",
    "speedup",
    "noise",
    "cutoff",
    "average",
    "scale",
    "wander",
    "contextual",
    "upsidedown",
    "mixture",
]


class AttrDict(dict):
    """Minimal attribute-dict matching RedLamp's utils.AttrDict interface."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__dict__ = self

    def override(self, attrs):
        if isinstance(attrs, dict):
            self.__dict__.update(**attrs)
        return self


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


def to_channel_first(arr: np.ndarray, window_size: int) -> np.ndarray:
    """(T, C) -> (C, T), front-edge-padded so length >= window_size."""
    if len(arr) < window_size:
        pad = np.repeat(arr[:1], window_size - len(arr), axis=0)
        arr = np.concatenate([pad, arr], axis=0)
    return np.ascontiguousarray(arr.T)  # (C, T)


def build_loader(series_ct: np.ndarray, args, anomaly_types, window_step, shuffle):
    entity = Entity(Y=series_ct, name="series", verbose=False)
    return Loader_aug(
        dataset=entity,
        batch_size=args.batch_size,
        window_size=args.window_size,
        window_step=window_step,
        anomaly_types=anomaly_types,
        anomaly_types_for_dict=ANOMALY_TYPES,
        min_range=1,
        min_features=1,
        max_features=int(series_ct.shape[0]),
        fast_sampling=False,
        shuffle=shuffle,
        verbose=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="RedLamp in-memory train+score adapter.")
    parser.add_argument("--train_npy", required=True)
    parser.add_argument("--test_npy", required=True)
    parser.add_argument("--score_out", required=True)
    parser.add_argument("--timing_out", required=True)
    parser.add_argument("--window_size", type=int, default=100)
    parser.add_argument("--window_step", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--embedding_dim", type=int, default=128)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)

    train_data = load_series(args.train_npy)  # (T, C)
    test_data = load_series(args.test_npy)
    n_features = int(train_data.shape[1])

    train_ct = to_channel_first(train_data, args.window_size)  # (C, T)
    test_ct = to_channel_first(test_data, args.window_size)

    # 90/10 train/val split on the time axis (mirrors RedLamp's internal split).
    split = max(args.window_size, int(0.9 * train_ct.shape[1]))
    split = min(split, train_ct.shape[1])
    train_split = train_ct[:, :split]
    val_split = train_ct[:, split:]
    if val_split.shape[1] < args.window_size:
        # Too short to form a val window: fall back to the full train series.
        val_split = train_ct

    train_step = max(1, int(args.window_step))
    train_loader = build_loader(train_split, args, ANOMALY_TYPES, train_step, shuffle=True)
    val_loader = build_loader(val_split, args, ANOMALY_TYPES, train_step, shuffle=True)
    # Dense, anomaly-free windows for scoring (window_step=1 for point alignment).
    test_loader = build_loader(test_ct, args, ["normal"], 1, shuffle=False)

    # Build params exactly like RedLamp's main.py.
    margs = AttrDict(
        model="ConvAEC",
        n_features=n_features,
        window_size=args.window_size,
        embedding_dim=args.embedding_dim,
        anomaly_types=ANOMALY_TYPES,
        c_loss_ratio=0.1,
        apply_anomaly_mask=True,
        label_smoothing=True,
    )
    params = AttrDict(
        batch_size=args.batch_size,
        lr=args.lr,
        epoch=args.epochs,
        max_grad_norm=1.0,
        seed=args.seed,
    )
    params.override(model_parameters(margs))

    model_dir = os.path.join(os.path.dirname(os.path.abspath(args.score_out)), "redlamp_model")
    os.makedirs(model_dir, exist_ok=True)

    train_start = time.time()
    model = REDLAMP(model_dir=model_dir, params=params, device=device)
    model.train(train_loader, val_loader)
    train_duration = time.time() - train_start

    # REDLAMP.train only checkpoints when validation improves; guarantee a model exists.
    best_path = os.path.join(model_dir, "bestmodel.pkl")
    if not os.path.isfile(best_path):
        torch.save(model.model.state_dict(), best_path)

    test_start = time.time()
    test_inputs, test_pred, _mask, _label, test_pred_label, _enc = redlamp_test(
        test_loader, model_dir, params, device
    )
    window_scores = anomaly_scoreing(test_inputs, test_pred, test_pred_label, threshold=0.05)
    window_scores = np.asarray(window_scores).reshape(-1)
    # Map window-level scores to point level: each (stride-1) window contributes its
    # last timestep; prepend window_size-1 leading values (mirrors main.py).
    point_scores = np.concatenate(
        [np.zeros(args.window_size - 1, dtype=np.float64), window_scores]
    )
    inference_time = time.time() - test_start

    np.save(args.score_out, point_scores)
    with open(args.timing_out, "w", encoding="utf-8") as fh:
        json.dump(
            {"train_duration": float(train_duration), "test_duration": float(inference_time)},
            fh,
        )


if __name__ == "__main__":
    main()
