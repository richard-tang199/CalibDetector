import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv(override=True)


@dataclass
class TASKS:
    PRETRAINING: str = "pre-training"
    LONG_HORIZON_FORECASTING: str = "long-horizon-forecasting"
    SHORT_HORIZON_FORECASTING: str = "short-horizon-forecasting"
    CLASSIFICATION: str = "moment_anomaly_detection"
    IMPUTATION: str = "imputation"
    ANOMALY_DETECTION: str = "anomaly-detection"
    EMBED: str = "embed"


def set_transformers_cache_path(transformers_cache_path: str):
    os.environ["TRANSFORMERS_CACHE"] = transformers_cache_path


@dataclass
class PATHS:
    DATA_DIR: str = "data/Timeseries-PILE"
    CHECKPOINTS_DIR: str = "checkpoint"
    RESULTS_DIR: str = "result"
    WANDB_DIR: str = "wandb_dir"
