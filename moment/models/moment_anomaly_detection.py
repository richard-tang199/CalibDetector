# -*-coding:utf-8-*-
from argparse import Namespace
import torch
import torch.nn as nn
from moment.models.moment import MOMENT, PretrainHead, ClassificationHead, MOMENTPipeline
from moment.utils.utils import control_randomness, make_dir_if_not_exists, parse_config
from moment.utils.config import Config
import argparse
import numpy as np
import os
from dataclasses import dataclass

proxy_url = "http://127.0.0.1:7891"
os.environ["HTTP_PROXY"] = proxy_url
os.environ["HTTPS_PROXY"] = proxy_url


@dataclass
class AnomalyDetectionOutput:
    loss: torch.Tensor
    predictions_patch: torch.Tensor
    predictions: torch.Tensor


class MomentAnomalyDetection(MOMENT):
    def __init__(self, configs: Namespace, **kwargs: dict):
        super().__init__(configs)
        if configs.task_name == "pre-training":
            self._load_pretrained_weights(configs.pretrained_weights_path)

        self.criterion = nn.BCEWithLogitsLoss(reduction="none")

    def _load_pretrained_weights(self, checkpoint_path: str) -> None:
        state_dict = torch.load(checkpoint_path, map_location=self.configs.device)
        load_result = self.load_state_dict(state_dict, strict=False)

        if load_result.missing_keys:
            print("Missing keys:")
            for key in load_result.missing_keys:
                print(f"  - {key}")

        if load_result.unexpected_keys:
            print("Unexpected keys:")
            for key in load_result.unexpected_keys:
                print(f"  - {key}")

        if not load_result.missing_keys and not load_result.unexpected_keys:
            print("all keys loaded successfully")

    def forward(self,
                input_window: torch.Tensor,
                labels: torch.Tensor,
                input_mask: torch.Tensor,
                **kwargs) -> AnomalyDetectionOutput:
        # input_window: [batch_size x n_channels x seq_len]
        # labels: [batch_size x seq_len]
        # input_mask: [batch_size x n_channels x seq_len]
        batch_size, num_channels, seq_len = input_window.shape

        # encoding_output: [batch_size x n_patches x d_model]
        encoding_output = self.embed(
            x_enc=input_window,
            input_mask=input_mask,
            reduction="none"
        )

        patch_encoding = encoding_output.embeddings
        input_mask_patch_view = encoding_output.input_mask
        # classification_output: [batch_size x n_patches x 1]
        classification_output = self.head(patch_encoding)
        # patch_labels: [batch_size x n_patches]
        patch_labels = labels.unfold(1, self.configs.patch_len, self.configs.patch_len)
        patch_labels = torch.sum(patch_labels, dim=-1)
        patch_labels = (patch_labels > 0).float()

        # loss: [batch_size x n_patches]
        loss = self.criterion(classification_output.squeeze(-1), patch_labels)
        # input_mask_patch_view = input_mask.unfold(dimension=-1, size=self.configs.patch_len, step=self.configs.patch_len)
        # # input_mask_patch_view: [batch_size x n_patches]
        # input_mask_patch_view = (input_mask_patch_view.sum(dim=-1) == self.configs.patch_len).long()
        loss = (loss * input_mask_patch_view).nansum() / (torch.sum(input_mask_patch_view) + 1e-7)

        # classification_patch_logits: [batch_size x n_patches x 1]
        classification_patch_logits = torch.nn.Sigmoid()(classification_output)

        # prediction_logits: [batch_size x n_patches x patch_len]
        prediction_logits = classification_patch_logits.repeat(1, 1, self.configs.patch_len)

        # prediction_logits: [batch_size x n_channels x seq_len]
        prediction_logits = prediction_logits.reshape(batch_size, num_channels, seq_len)


        return AnomalyDetectionOutput(loss=loss,
                                      predictions_patch=classification_patch_logits.permute(0, 2, 1),
                                      predictions=prediction_logits)


if __name__ == '__main__':
    config = Config(
        config_file_path="configs/pretraining/pretrain.yaml",
        default_config_file_path="configs/default.yaml"
    ).parse()

    config["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    config["checkpoint_path"] = "checkpoint"
    config["pretrained_weights_path"] = "../../moment_large//pytorch_model.bin"
    config["task_name"] = "classification"

    make_dir_if_not_exists(config["checkpoint_path"])
    config = parse_config(config)

    model = MomentAnomalyDetection(configs=config)
    model.to(config.device)

    sample = torch.rand(64, 1, 1024)
    input_mask = torch.ones(64, 1024)
    input_mask[:, 256:] = 0

    labels = torch.randint(0, 2, (64, 1024))
    sample = sample.to(config.device)
    labels = labels.to(config.device)
    input_mask = input_mask.to(config.device)
    output = model(sample, labels, input_mask)
    print(output.loss)

    # params = torch.load("moment_large//pytorch_model.bin")
    # model.load_state_dict(params, strict=False)
    # print(params)