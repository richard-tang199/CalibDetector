# Copyright contributors to the TSFM project
#
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, random_split

from tsfm_public.models.tspulse.modeling_tspulse import TSPulseForReconstruction
from tsfm_public.models.tspulse.utils.helpers import PatchMaskingDatasetWrapper
from tsfm_public.toolkit.time_series_anomaly_detection_pipeline import (
    TimeSeriesAnomalyDetectionPipeline,
)

try:
    from baselines.TSB_AD.models.base import BaseDetector
    from baselines.TSB_AD.utils.dataset import TSPulseFinetuneDataset
except ModuleNotFoundError:
    from TSB_AD.models.base import BaseDetector
    from TSB_AD.utils.dataset import TSPulseFinetuneDataset


def attach_timestamp_column(
    df: pd.DataFrame,
    time_col: str = "timestamp",
    freq: str = "5s",
    start_date: str = "2002-01-01",
):
    n = df.shape[0]
    if time_col not in df:
        df[time_col] = pd.date_range(start_date, freq=freq, periods=n)
    return df


class TSPulsePipeline(BaseDetector):
    def __init__(
        self,
        model_path: str | None = None,
        batch_size: int = 256,
        aggr_win_size: int = 96,
        num_input_channels: int = 1,
        smoothing_window: int = 8,
        prediction_mode: str = "time",
        finetune_epochs: int = 20,
        finetune_validation: float = 0.2,
        finetune_lr: float = 1e-4,
        finetune_seed: int = 42,
        finetune_freeze_backbone: bool = False,
        finetune_decoder_mode: str = "common_channel",
        finetune_stride: int = 16,
        device: str | None = None,
        **kwargs,
    ):
        self._batch_size = batch_size
        self._headers = [f"x{i + 1}" for i in range(num_input_channels)]
        self._device = torch.device(
            device
            if device is not None
            else ("cuda:0" if torch.cuda.is_available() else "cpu")
        )

        if model_path is None:
            model_path = str(Path(__file__).resolve().parent / "tspulse_weight")

        if num_input_channels == 1:
            finetune_decoder_mode = "common_channel"

        if finetune_decoder_mode is None:
            if num_input_channels > 1:
                self.decoder_mode = "mix_channel"
            else:
                self.decoder_mode = "common_channel"
        else:
            self.decoder_mode = finetune_decoder_mode
        # Setting random seed
        random.seed(finetune_seed)
        np.random.seed(finetune_seed)
        # Loading the model to memory
        self._model = TSPulseForReconstruction.from_pretrained(
            model_path,
            num_input_channels=num_input_channels,
            decoder_mode=self.decoder_mode,
            scaling="revin",
            mask_type="user",
        )
        self._model.to(self._device)
        # Reading patch length from the loaded model instance
        p_length = self._model.config.patch_length
        if (aggr_win_size < p_length) or (aggr_win_size % p_length != 0):
            raise ValueError(
                f"Error: aggregation window must be greater than and multiple of patch_length={p_length}"
            )
        prediction_mode_array = [s_.strip() for s_ in str(prediction_mode).split("+")]
        # Storing pipeline configuration parameters
        self._pipeline_config = {
            "timestamp_column": "timestamp",
            "target_columns": self._headers.copy(),
            "prediction_mode": prediction_mode_array.copy(),
            "aggregation_length": aggr_win_size,
            "smoothing_window": smoothing_window,
            "least_significant_scale": 0.0,
            "least_significant_score": 1.0,
        }
        # Storing model finetuning parameters
        self._finetune_params = {
            "finetune_epochs": finetune_epochs,
            "finetune_validation": finetune_validation,
            "finetune_lr": finetune_lr,
            "finetune_seed": finetune_seed,
            "finetune_freeze_backbone": finetune_freeze_backbone,
            "finetune_stride": finetune_stride,
        }
        pipeline_device = (self._device.index or 0) if self._device.type == "cuda" else -1
        self._scorer = TimeSeriesAnomalyDetectionPipeline(
            self._model,
            target_columns=self._pipeline_config.get("target_columns"),
            prediction_mode=prediction_mode_array,
            aggregation_length=aggr_win_size,
            smoothing_window=self._pipeline_config.get("smoothing_window"),
            least_significant_scale=self._pipeline_config.get(
                "least_significant_scale"
            ),
            least_significant_score=self._pipeline_config.get(
                "least_significant_score"
            ),
            device=pipeline_device,
        )

    def zero_shot(self, x, label=None):
        self.decision_scores_ = self.decision_function(x)

    def _run_epoch(self, loader, optimizer=None, scheduler=None, desc: str = "TSPulse epoch"):
        is_train = optimizer is not None
        self._model.train(is_train)
        losses = []
        device = next(self._model.parameters()).device

        for batch in loader:
            batch = {
                key: value.to(device) if hasattr(value, "to") else value
                for key, value in batch.items()
            }

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.set_grad_enabled(is_train):
                output = self._model(**batch)
                loss = output.loss

            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self._model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

            losses.append(loss.detach().cpu())

        if not losses:
            return float("nan")
        return float(torch.stack(losses).mean().item())

    def fit(self, X, y=None):
        try:
            print("Fine-tuning TSPulse.")
            # Validation is disabled, so we train on the full series. We still cap
            # the epoch count for very small inputs, where there is little to learn
            # and overfitting is more likely.
            small_data = X.shape[0] < 3000

            if X.shape[0] < self._model.config.context_length:
                print("Skipping fine-tuning due to very short length")
                return

            tsTrain = X
            context_length = self._model.config.context_length
            finetune_stride = int(self._finetune_params.get("finetune_stride", 16))
            train_dataset = PatchMaskingDatasetWrapper(
                TSPulseFinetuneDataset(
                    tsTrain,
                    window_size=context_length,
                    stride=finetune_stride,
                    return_dict=True,
                ),
                window_length=self._pipeline_config.get("aggregation_length"),
                patch_length=self._model.config.patch_length,
                window_position="last",
            )
            if len(train_dataset) < 100:
                print("Skipping fine-tuning due to very few training samples")
                return

            # Per-epoch validation is disabled, so we skip building the validation
            # dataset/loader entirely to avoid the extra window precomputation.

            max_finetune_samples = 100_000
            if len(train_dataset) > max_finetune_samples:
                use_fraction = max_finetune_samples / len(train_dataset)
                # Randomly select use_fraction samples to make finetuning faster
                train_dataset, _ = random_split(
                    train_dataset, [use_fraction, 1 - use_fraction]
                )
                print(
                    f"Training samples are > max_finetune_samples ({max_finetune_samples}), using {round(use_fraction * 100)}% for faster fine-tuning."
                )

            freeze_backbone = self._finetune_params.get("finetune_freeze_backbone")
            # Freeze the backbone
            if freeze_backbone:
                # Freeze the backbone of the model
                for param in self._model.backbone.parameters():
                    param.requires_grad = False

            suggested_lr = self._finetune_params.get("finetune_lr", 1e-4)
            finetune_num_epochs: int = int(
                self._finetune_params.get("finetune_epochs", 20)
            )
            if small_data:
                finetune_num_epochs = min(5, finetune_num_epochs)

            finetune_batch_size = self._batch_size
            if len(train_dataset) < 500:
                finetune_batch_size = 16
            # The dataset is already materialised as in-memory tensors, so worker
            # processes only add spawn/pickle overhead (especially on Windows).
            # Default to single-process loading.
            num_workers = 0
            num_gpus = 1

            print(f"Fine-tune: Train samples = {len(train_dataset)}")

            train_loader = DataLoader(
                train_dataset,
                batch_size=finetune_batch_size,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=(self._device.type == "cuda"),
            )

            trainable_params = [p for p in self._model.parameters() if p.requires_grad]
            optimizer = AdamW(trainable_params, lr=suggested_lr)
            scheduler = OneCycleLR(
                optimizer,
                suggested_lr,
                epochs=finetune_num_epochs,
                steps_per_epoch=math.ceil(
                    len(train_dataset) / (finetune_batch_size * num_gpus)
                ),
            )

            # No per-epoch validation pass anymore. Track the best checkpoint by
            # training loss so a late diverging epoch cannot leave the model worse
            # than an earlier one, and keep early stopping on that signal.
            best_state = None
            best_train_loss = math.inf
            patience = 5
            threshold = 1e-5
            epochs_without_improvement = 0

            for epoch in range(finetune_num_epochs):
                train_loss = self._run_epoch(
                    train_loader,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    desc=f"TSPulse train {epoch + 1}/{finetune_num_epochs}",
                )
                print(
                    f"TSPulse epoch {epoch + 1}/{finetune_num_epochs}: "
                    f"train_loss={train_loss:.6f}"
                )

                if train_loss < best_train_loss - threshold:
                    best_train_loss = train_loss
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in self._model.state_dict().items()
                    }
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= patience:
                        break

            if best_state is not None:
                self._model.load_state_dict(best_state)
            self._model.eval()

        except Exception as e:
            print("Error occured in finetune. Error =", e)
            raise

    def decision_function(self, X):
        """
        Not used, present for API consistency by convention.
        """
        data = attach_timestamp_column(pd.DataFrame(X, columns=self._headers))
        score = self._scorer(data, batch_size=self._batch_size)
        if not isinstance(score, pd.DataFrame) or ("anomaly_score" not in score):
            raise ValueError("Error: expect anomaly_score column in the output!")

        score = score["anomaly_score"].values.ravel()
        norm_value = np.nanmax(np.asarray(score), axis=0, keepdims=True) + 1e-5
        anomaly_score = score / norm_value
        return anomaly_score
