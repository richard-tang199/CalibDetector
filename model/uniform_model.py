# -*-coding:utf-8-*-
from torch import Tensor
from moment.models.moment import MOMENT
from argparse import Namespace
import torch
from typing import List, Any
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from model.attention_layers import SimpleMultiheadAttention
from mantis.architecture import MantisV1, MantisV2
import scienceplots
import matplotlib.pyplot as plt

plt.style.use(["science", "no-latex", "nature"])

Default_layers = [4, 8, 12, 16, 20, 24]


class MantisAnomalyDetection(torch.nn.Module):
    def __init__(
        self, configs: Namespace | dict = None, choose_layers=None, **kwargs: dict
    ):
        super().__init__()

        if choose_layers is None:
            choose_layers = [4, 8, 12, 16, 20, 24]
        self.choose_layers = choose_layers
        self.model = MantisV2(device="cuda")
        self.model = self.model.from_pretrained("mantis_v2")

    def obtain_embedding(
        self,
        input_window: torch.Tensor,
        input_mask: torch.Tensor = None,
        reduction: str = "none",
        **kwargs,
    ) -> torch.Tensor:
        """
        input_window : [batch_size x n_channels x seq_len]
        input_mask  : [batch_size x seq_len]
        :return hidden_states_list: [n_layers x batch_size x n_patches x hidden_dim]
        """
        hidden_states_list = self.forward(input_window)
        return hidden_states_list

    def forward(
        self,
        input_window: torch.Tensor,
        input_mask: torch.Tensor = None,
        reduction: str = "none",
        **kwargs,
    ) -> torch.Tensor:
        input_window = F.interpolate(
            input_window, size=512, mode="linear", align_corners=False
        )
        if not self.training:
            self.model.eval()
        _, hidden_states_list = self.model(input_window)
        return hidden_states_list


class UniformAnomalyDetection(MOMENT):
    def __init__(self, configs: Namespace | dict, choose_layers=None, **kwargs: dict):
        super().__init__(configs, **kwargs)

        if choose_layers is None:
            choose_layers = [4, 8, 12, 16, 20, 24]
        self.choose_layers = choose_layers
        self._load_pretrained_weights(configs.pretrained_weights_path)

    def _load_pretrained_weights(self, checkpoint_path: str) -> None:
        state_dict = torch.load(
            checkpoint_path, map_location=f"cuda:{self.configs.device}"
        )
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

    def forward(
        self,
        input_window: torch.Tensor,
        input_mask: torch.Tensor = None,
        reduction: str = "none",
        **kwargs,
    ) -> torch.Tensor:
        """
        input_window : [batch_size x n_channels x seq_len]
        input_mask  : [batch_size x seq_len]
        use_hidden_states: [n_layers x batch_size x n_patches x hidden_dim]
        """
        # input_window = F.interpolate(input_window, size=512, mode="linear", align_corners=False)

        hidden_states_list = self.embed(
            x_enc=input_window, input_mask=input_mask, reduction=reduction
        ).embeddings

        hidden_states_list = [hidden_states_list[i - 1] for i in self.choose_layers]
        # use_hidden_states : [n_layers x batch_size x n_patches x hidden_dim]
        hidden_states_list = torch.stack(hidden_states_list, dim=0)
        return hidden_states_list

    def obtain_embedding(
        self,
        input_window: torch.Tensor,
        input_mask: torch.Tensor = None,
        reduction: str = "none",
        **kwargs,
    ) -> torch.Tensor:
        hidden_states_list = self.forward(input_window, input_mask, reduction, **kwargs)
        return hidden_states_list


class PrototypeAnomalyDetection(UniformAnomalyDetection):
    def __init__(self, configs: Namespace | dict, choose_layers=None, **kwargs: dict):
        super().__init__(configs, choose_layers, **kwargs)
        self.cross_attn = SimpleMultiheadAttention(
            embed_dim=self.d_model, num_heads=8, batch_first=True, dropout=0.0
        )

        self.embed_layer_index = [
            Default_layers.index(embed_layer) for embed_layer in self.embedding_layers
        ]
        # self.proj = nn.Linear(self.d_model, self.d_model, bias=True)
        # nn.init.eye_(self.proj.weight)
        # nn.init.zeros_(self.proj.bias)

        self.gate_net = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2, bias=True),
            nn.ReLU(),
            nn.Linear(self.d_model // 2, self.d_model, bias=True),
        )

        nn.init.zeros_(self.gate_net[-1].weight)
        nn.init.zeros_(self.gate_net[-1].bias)

        self.scale_clamp = 5.0
        self.norm_eps = 1e-6
        self.normal_ratio_margin = 5e-2
        self.expand_ratio = 1.5
        self.normal_loss_weight = 0.05

        self.memory_residual, self.memory_label = None, None
        self.max_memory_size = 1024

    def _apply_directional_gate(self, residual: Tensor) -> Tensor:
        residual_norm = torch.norm(residual, p=2, dim=-1, keepdim=True).clamp_min(
            self.norm_eps
        )
        gate_input = residual / residual_norm.detach()
        log_scale_vec = self.gate_net(gate_input)
        log_scale_vec = torch.clamp(
            log_scale_vec, min=-self.scale_clamp, max=self.scale_clamp
        )
        return torch.exp(log_scale_vec) * residual

    def obtain_embedding(
        self,
        input_window: torch.Tensor,
        input_mask: torch.Tensor = None,
        reduction: str = "none",
        **kwargs,
    ) -> torch.Tensor:
        """
        input_window : [batch_size x n_channels x seq_len]
        input_mask  : [batch_size x seq_len]
        use_hidden_states: [n_layers x batch_size x n_patches x hidden_dim]
        """
        hidden_states_list = self.embed(
            x_enc=input_window, input_mask=input_mask, reduction=reduction
        ).embeddings

        hidden_states_list = [hidden_states_list[i - 1] for i in self.choose_layers]
        # use_hidden_states : [n_layers x batch_size x n_patches x hidden_dim]
        hidden_states_list = torch.stack(hidden_states_list, dim=0)
        return hidden_states_list

    # cross attention with prototypes
    # def forward(self,
    #             original_windows: torch.Tensor,
    #             distorted_windows: torch.Tensor,
    #             distorted_labels: torch.Tensor,
    #             prototypes: torch.Tensor,
    #             attention_mask: torch.Tensor,
    #             **kwargs: dict) -> tuple[float , float , float , float]:
    #
    #     """
    #     :param original_windows: [batch_size, seq_len, n_ch]
    #     :param distorted_windows: [batch_size, seq_len, n_ch]
    #     :param distorted_labels: [batch_size, seq_len]
    #     :param prototypes: [batch_size, n_layers, num_prototypes, prototype_dim]
    #     :param attention_mask: [batch_size, num_prototypes]
    #     :param kwargs:
    #     :return:
    #     """
    #     original_windows = original_windows.permute(0, 2, 1) # batch_size, n_ch, seq_len
    #     input_mask = torch.ones(original_windows.size(0), original_windows.size(-1), device=original_windows.device) # batch_size, seq_len
    #     hidden_states = super().forward(
    #         input_window=original_windows,
    #         input_mask=input_mask).permute(1, 0, 2, 3) # batch_size, origin_layers, n_patches, hidden_dim
    #
    #     hidden_states = hidden_states[:, self.embed_layer_index, :, :] # batch_size, n_layers, n_patches, hidden_dim
    #     prototypes = prototypes[:, self.embed_layer_index, :, :] # batch_size, n_layers, num_prototypes, prototype_dim
    #
    #     batch_size, n_layers, n_patches, hidden_dim = hidden_states.shape
    #
    #     hidden_states = hidden_states[:, :, self.feature_index, :] # batch_size, n_layers, hidden_dim
    #     hidden_states = hidden_states.reshape(batch_size * n_layers, -1, hidden_dim) # batch_size * n_layers, 1, hidden_dim
    #     prototypes = prototypes.reshape(batch_size * n_layers, -1, hidden_dim) # batch_size * n_layers, num_prototypes, hidden_dim
    #
    #     # attention_mask: [batch_size, num_prototypes] -> attention_mask: [batch_size, n_layers, num_prototypes]
    #     attention_mask = attention_mask.unsqueeze(1).repeat(1, n_layers, 1)
    #     # attention_mask: [batch_size * n_layers, num_prototypes]
    #     attention_mask = attention_mask.reshape(batch_size * n_layers, -1)
    #
    #     attn_output, attn_output_weights = self.cross_attn(
    #         query=hidden_states,
    #         key=prototypes,
    #         value=prototypes,
    #         key_padding_mask=attention_mask,
    #         need_weights=True,
    #         average_attn_weights=True
    #     )
    #
    #     residual = hidden_states - attn_output # [batch_size * n_layers, 1, hidden_dim]
    #     residual = residual.reshape(batch_size, n_layers, -1, hidden_dim) # [batch_size, n_layers, 1, hidden_dim]
    #     residual = residual.permute(0, 2, 1, 3) # [batch_size, 1, n_layers, hidden_dim]
    #     residual = residual.reshape(batch_size, -1) # [batch_size, n_layers * hidden_dim]
    #     # residual = self.proj(residual) # [batch_size, hidden_dim // 4]
    #     loss = torch.mean(torch.sqrt((torch.sum(residual ** 2, dim=-1)) / hidden_dim))
    #
    #
    #     return loss, loss, loss, loss

    # consider abnormal residual projection
    def forward(
        self,
        original_windows: torch.Tensor,
        distorted_windows: torch.Tensor,
        distorted_labels: torch.Tensor,
        prototypes: torch.Tensor,
        attention_mask: torch.Tensor,
        **kwargs: dict,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        :param original_windows: [batch_size, seq_len, n_ch]
        :param distorted_windows: [batch_size, seq_len, n_ch]
        :param distorted_labels: [batch_size, seq_len]
        :param prototypes: [batch_size, n_layers, num_prototypes, prototype_dim]
        :param attention_mask: [batch_size, num_prototypes]
        :param kwargs:
        :return:
        """
        all_windows = torch.cat([original_windows, distorted_windows], dim=0).permute(
            0, 2, 1
        )  # 2 * batch_size, n_ch, seq_len
        input_mask = torch.ones(
            all_windows.size(0), all_windows.size(-1), device=all_windows.device
        )  # 2 * batch_size, seq_len

        hidden_states = (
            super()
            .forward(input_window=all_windows, input_mask=input_mask)
            .permute(1, 0, 2, 3)
        )  # 2 * batch_size, origin_layers, n_patches, hidden_dim

        hidden_states = hidden_states[
            :, self.embed_layer_index, :, :
        ]  # 2 * batch_size, n_layers, n_patches, hidden_dim
        prototypes = torch.cat(
            [prototypes, prototypes], dim=0
        )  # 2 * batch_size, all_layers, num_prototypes, prototype_dim
        prototypes = prototypes[
            :, self.embed_layer_index, :, :
        ]  # 2 * batch_size, n_layers, num_prototypes, prototype_dim

        batch_size, n_layers, n_patches, hidden_dim = hidden_states.shape
        hidden_states = hidden_states[
            :, :, self.feature_index, :
        ]  # 2 * batch_size, n_layers, hidden_dim
        hidden_states = hidden_states.reshape(
            batch_size * n_layers, -1, hidden_dim
        )  # 2 * batch_size * n_layers, 1, hidden_dim
        prototypes = prototypes.reshape(
            batch_size * n_layers, -1, hidden_dim
        )  # 2 * batch_size * n_layers, num_prototypes, hidden_dim

        # attention_mask: [batch_size, num_prototypes] -> attention_mask: [2 * batch_size, n_layers, num_prototypes]
        attention_mask = torch.cat([attention_mask, attention_mask], dim=0)
        attention_mask = attention_mask.unsqueeze(1).repeat(1, n_layers, 1)
        # attention_mask: [2 * batch_size * n_layers, num_prototypes]
        attention_mask = attention_mask.reshape(batch_size * n_layers, -1)

        attn_output, _ = self.cross_attn(
            query=hidden_states,
            key=prototypes,
            value=prototypes,
            key_padding_mask=attention_mask,
            need_weights=False,
            average_attn_weights=True,
        )  # [2 * batch*n_layers, 1, hidden_dim]

        residual = (hidden_states - attn_output).squeeze(1)
        transformed_residual = self._apply_directional_gate(residual)

        residual = residual.reshape(
            batch_size, n_layers, hidden_dim
        )  # [2 * batch_size, n_layers, hidden_dim]
        transformed_residual = transformed_residual.reshape(
            batch_size, n_layers, hidden_dim
        )  # [2 * batch_size, n_layers, hidden_dim]

        # Split the residuals into normal and abnormal
        normal_residual, abnormal_residual = torch.split(
            residual, batch_size // 2, dim=0
        )  # [batch_size, n_layers, hidden_dim]
        transformed_normal_residual, transformed_abnormal_residual = torch.split(
            transformed_residual, batch_size // 2, dim=0
        )  #  [batch_size, n_layers, hidden_dim]

        # mean across layers: [batch_size, n_layers] -> [batch_size]
        normal_residual_norm = torch.norm(normal_residual, p=2, dim=-1).mean(dim=-1)
        transformed_normal_residual_norm = torch.norm(
            transformed_normal_residual, p=2, dim=-1
        ).mean(dim=-1)

        normal_scale_ratio = transformed_normal_residual_norm / normal_residual_norm.detach().clamp_min(
            self.norm_eps
        )
        normal_loss = F.relu(
            (normal_scale_ratio - 1.0).abs() - self.normal_ratio_margin
        ).mean()

        abnormal_residual_norm = torch.norm(
            abnormal_residual, p=2, dim=-1
        ).mean(dim=-1)
        transformed_abnormal_residual_norm = torch.norm(
            transformed_abnormal_residual, p=2, dim=-1
        ).mean(dim=-1)
        abnormal_scale_ratio = transformed_abnormal_residual_norm / abnormal_residual_norm.detach().clamp_min(
            self.norm_eps
        )
        target_abnormal_ratio = self.expand_ratio * normal_scale_ratio.detach()
        abnormal_loss = F.relu(target_abnormal_ratio - abnormal_scale_ratio).mean()

        total_loss = self.normal_loss_weight * normal_loss + abnormal_loss
        aux_loss = torch.zeros_like(abnormal_loss)

        return total_loss, normal_loss, abnormal_loss, aux_loss

    # def forward(self,
    #             original_windows: torch.Tensor,
    #             distorted_windows: torch.Tensor,
    #             distorted_labels: torch.Tensor,
    #             prototypes: torch.Tensor,
    #             attention_mask: torch.Tensor,
    #             **kwargs: dict) -> tuple[float , float , float , float]:
    #     """
    #     :param distorted_windows: [batch_size, seq_len, n_ch]
    #     :param distorted_labels: [batch_size, seq_len]
    #     :param prototypes: [batch_size, n_layers, num_prototypes, prototype_dim]
    #     :param attention_mask: [batch_size, num_prototypes]
    #     :return:
    #     """
    #
    #     all_windows = torch.cat([original_windows, distorted_windows], dim=0).permute(0, 2, 1) # 2 * batch_size, n_ch, seq_len
    #     input_mask = torch.ones(all_windows.size(0), all_windows.size(-1), device=all_windows.device)
    #
    #     hidden_states = super().forward(
    #         input_window=all_windows,
    #         input_mask=input_mask
    #     ).permute(1, 0, 2, 3) # batch_size, n_layers, n_patches, hidden_dim
    #
    #     hidden_states = hidden_states[:, self.embed_layer_index, :, :] # batch_size, len(embed_layer_index), n_patches, hidden_dim
    #     prototypes = prototypes[:, self.embed_layer_index, :, :]
    #
    #     batch_size, n_layers, n_patches, hidden_dim = hidden_states.shape
    #
    #     # center_hidden_states: [batch_size, n_layers, hidden_dim]
    #     center_hidden_states_all = hidden_states[:, :, self.feature_index, :]
    #     # center_hidden_states: [batch_size * n_layers, 1, hidden_dim]
    #     center_hidden_states_all = center_hidden_states_all.reshape(batch_size * n_layers, -1, hidden_dim)
    #
    #     # prototypes: [2 * batch_size, n_layers, num_prototypes, hidden_dim]
    #     prototypes_all = torch.concatenate([prototypes, prototypes], dim=0)
    #     # prototypes: [batch_size * n_layers, num_prototypes, hidden_dim]
    #     prototypes_all = prototypes_all.reshape(batch_size * n_layers, -1, hidden_dim)
    #
    #     distorted_id = distorted_labels[distorted_labels != 0][0]
    #     distorted_id = torch.tensor(distorted_id, dtype=torch.int)
    #
    #     # distorted_labels: [batch_size, n_patches, patch_len]
    #     distorted_labels = distorted_labels.unfold(-1, self.patch_len, self.patch_len)
    #
    #     # distorted_labels: [batch_size, patch_length]
    #     distorted_labels = distorted_labels[:, self.feature_index].sum(dim=-1) # batch_size,
    #     assert distorted_labels.all(), "distorted_labels must be all nonzero"
    #     distorted_labels = distorted_id.repeat(distorted_labels.shape[0]).unsqueeze(-1) # batch_size, 1
    #
    #     # attention_mask: [batch_size, num_prototypes] -> attention_mask: [batch_size, n_layers, num_prototypes]
    #     attention_mask = attention_mask.unsqueeze(1).repeat(1, n_layers, 1)
    #     attention_mask = torch.concatenate([attention_mask, attention_mask], dim=0)
    #     # attention_mask: [batch_size * n_layers, num_prototypes]
    #     attention_mask = attention_mask.reshape(batch_size * n_layers, -1)
    #
    #     # attn_output: [batch_size * n_layers, 1, hidden_dim]
    #     # attn_output_weights: [batch_size * n_layers, 1, num_prototypes]
    #     # For a binary mask, a ``True`` value indicates that the corresponding ``key`` value will be ignored for the purpose of attention.
    #     attn_output_all, attn_output_weights_all = self.cross_attn(
    #         query=center_hidden_states_all,
    #         key=prototypes_all,
    #         value=prototypes_all,
    #         key_padding_mask=attention_mask,
    #         need_weights=True,
    #         average_attn_weights=True
    #     )
    #
    #     # residual_all: [batch_size * n_layers, 1, hidden_dim]
    #     residual_all = center_hidden_states_all - attn_output_all
    #     residual_all = residual_all.reshape(batch_size, n_layers, -1, hidden_dim) # batch_size, n_layers, n_patches, hidden_dim
    #     # original_residual, distorted_residual: [batch_size, n_layers, 1, hidden_dim]
    #     original_residual, distorted_residual = torch.split(residual_all, batch_size // 2, dim=0)
    #     # original_residual, distorted_residual: [batch_size, 1, n_layers, hidden_dim]
    #     original_residual, distorted_residual = original_residual.permute(0, 2, 1, 3), distorted_residual.permute(0, 2, 1, 3)
    #     # original_residual, distorted_residual: [batch_size, n_layers * hidden_dim]
    #     original_residual, distorted_residual = original_residual.reshape(batch_size // 2, -1), distorted_residual.reshape(batch_size // 2, -1)
    #     # original_residual, distorted_residual: [batch_size, hidden_dim // 4]
    #     original_residual, distorted_residual = self.proj(original_residual), self.proj(distorted_residual)
    #
    #     if self.memory_residual is None:
    #         self.memory_residual = distorted_residual.detach().clone()
    #         self.memory_label = distorted_labels.detach().clone()
    #
    #     loss, normal_loss, abnormal_loss, angular_loss = self.calculate_loss(
    #         original_residual,
    #         distorted_residual,
    #         distorted_labels,
    #         self.memory_residual,
    #         self.memory_label
    #     )
    #
    #     # update memory if distorted_labels is not -1
    #     if distorted_id != -1:
    #         self._update_memory(distorted_residual, distorted_labels)
    #     return loss, normal_loss, abnormal_loss, angular_loss

    # TODO: Loop load another distortion features
    def calculate_loss(
        self,
        original_residual,
        distorted_residual,
        distorted_label,
        memory_residual,
        memory_label,
    ) -> tuple[float | Any, Any, Any, Any]:
        """
        :param original_residual: batch_size, hidden_dim
        :param distorted_residual: batch_size, hidden_dim
        :param distorted_label: batch_size, 1
        :param memory_residual: num_memory, hidden
        :param memory_label: num_memory, 1
        :return:
        """
        huber_distance_normal = (
            torch.sqrt(1 + original_residual.pow(2).sum(dim=-1, keepdim=True)) - 1
        )  # batch_size, 1
        huber_distance_abnormal = (
            torch.sqrt(1 + distorted_residual.pow(2).sum(dim=-1, keepdim=True)) - 1
        )  # batch_size, 1
        # TODO: r_abnormal may need further consideration
        r_normal = min(huber_distance_normal.min(), huber_distance_abnormal.min()) * 0.9
        r_abnormal = (
            max(huber_distance_normal.max(), huber_distance_abnormal.max()) * 1.1
        )
        # huber_distance_normal[huber_distance_normal<torch.mean(huber_distance_normal)] = torch.mean(huber_distance_normal)
        # r_abnormal = huber_distance_normal +  3 * torch.std(huber_distance_normal) # batch_size, 1

        # loss for original residual
        d_normal = huber_distance_normal - r_normal
        weights = torch.exp(d_normal).detach()
        normal_loss = -F.logsigmoid(-d_normal) * weights  # log(1+exp(d)) * exp(d)

        # Decoupling angle and magnitude for distorted residual
        d_abnormal = r_abnormal - huber_distance_abnormal
        d_abnormal[d_abnormal < 0] = -torch.inf
        weights = torch.exp(d_abnormal).detach()
        abnormal_loss = -F.logsigmoid(-d_abnormal) * weights  # log(1+exp(d)) * exp(d)

        # consider abnormal angular loss
        distorted_residual_all = torch.concatenate(
            [distorted_residual, memory_residual.detach()], dim=0
        )
        distorted_label_all = torch.concatenate(
            [distorted_label, memory_label.detach()], dim=0
        )

        # exclude distorted_label_all == -1, cut_paste id
        valid_mask = distorted_label_all.squeeze() != -1
        distorted_residual_all = distorted_residual_all[valid_mask]
        distorted_label_all = distorted_label_all[valid_mask]

        if len(distorted_label_all) > 1:
            angular_loss = self.sup_con_loss(
                distorted_residual_all, distorted_label_all
            )
        else:
            angular_loss = torch.tensor(0.0, device=original_residual.device)

        loss = normal_loss + abnormal_loss + 0.1 * angular_loss
        return (
            loss.mean(),
            normal_loss.mean(),
            abnormal_loss.mean(),
            angular_loss.mean(),
        )

    def inference(
        self,
        original_windows: torch.Tensor,
        prototypes: torch.Tensor,
        window_label: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        :param original_windows: [batch_size, n_channels, seq_len]
        :param prototypes: [n_layers, num_prototypes, prototype_dim]
        :param window_label: [batch_size, Seq_len] (optional)
        :return: anomaly_scores: [batch_size, patch_len]
        """
        with torch.no_grad():
            input_mask = torch.ones(
                original_windows.size(0),
                original_windows.size(-1),
                device=original_windows.device,
            )
            hidden_states = (
                super()
                .forward(input_window=original_windows, input_mask=input_mask)
                .permute(1, 0, 2, 3)
            )  # batch_size, origin_layers, n_patches, hidden_dim

            hidden_states = hidden_states[:, self.embed_layer_index, :, :]
            prototypes = prototypes.unsqueeze(0).repeat(
                hidden_states.shape[0], 1, 1, 1
            )  # batch_size, origin_layers, num_prototypes, hidden_dim
            prototypes = prototypes[:, self.embed_layer_index, :, :]

            batch_size, n_layers, n_patches, hidden_dim = hidden_states.shape
            # hidden_states: [batch_size, n_layers, hidden_dim]
            hidden_states = hidden_states[:, :, self.feature_index, :]
            # center_hidden_states: [batch_size * n_layers, 1, hidden_dim]
            hidden_states = hidden_states.reshape(batch_size * n_layers, -1, hidden_dim)
            # prototypes: [batch_size, n_layers, num_prototypes, hidden_dim]
            prototypes = prototypes.reshape(batch_size * n_layers, -1, hidden_dim)
            # attn_output: [batch_size * n_layers, 1, hidden_dim]
            # attn_output_weights: [batch_size * n_layers, 1, num_prototypes]
            attn_output, attn_output_weights = self.cross_attn(
                query=hidden_states,
                key=prototypes,
                value=prototypes,
                need_weights=True,
                average_attn_weights=True,
            )
            if window_label is not None:
                window_label = window_label.squeeze()
                window_label = window_label.unfold(
                    -1, self.patch_len, self.patch_len
                )  # batch_size, n_patches, patch_len
                window_label = window_label[:, self.feature_index, :].sum(
                    -1
                )  # batch_size,
                window_label = (window_label != 0).long()  # batch_size,

                if window_label.any():
                    attn_output_weights = attn_output_weights.reshape(
                        batch_size, n_layers, -1
                    )  # batch_size, n_layers, num_prototypes
                    anomaly_attn_weights = attn_output_weights[
                        window_label.bool()
                    ]  # anomaly_window_num, n_layers, num_prototypes
                    normal_attn_weights = attn_output_weights[
                        ~window_label.bool()
                    ]  # normal_window_num, n_layers, num_prototypes
                    # mean over layers
                    mean_anomaly_attn_weights = torch.mean(
                        anomaly_attn_weights, dim=1
                    )  # anomaly_window_num, num_prototypes
                    mean_normal_attn_weights = torch.mean(
                        normal_attn_weights, dim=1
                    )  # normal_window_num, num_prototypes

                    anomaly_entropy = -torch.sum(
                        mean_anomaly_attn_weights
                        * torch.log(mean_anomaly_attn_weights + 1e-6),
                        dim=-1,
                    )  # anomaly_window_num
                    normal_entropy = -torch.sum(
                        mean_normal_attn_weights
                        * torch.log(mean_normal_attn_weights + 1e-6),
                        dim=-1,
                    )  # normal_window_num

                    # 绘制熵分布对比图
                    plt.figure(figsize=(12, 5))

                    # 左图:直方图对比
                    plt.subplot(1, 2, 1)
                    anomaly_entropy_np = anomaly_entropy.cpu().numpy()
                    normal_entropy_np = normal_entropy.cpu().numpy()

                    plt.hist(
                        anomaly_entropy_np,
                        bins=30,
                        alpha=0.6,
                        label="Anomaly",
                        edgecolor="black",
                    )
                    plt.hist(
                        normal_entropy_np,
                        bins=30,
                        alpha=0.6,
                        label="Normal",
                        edgecolor="black",
                    )
                    plt.xlabel("Entropy")
                    plt.ylabel("Frequency")
                    plt.title("Entropy Distribution Comparison")
                    plt.legend()
                    plt.grid(True, alpha=0.3)

                    # 右图:箱线图对比
                    plt.subplot(1, 2, 2)
                    data_to_plot = [anomaly_entropy_np, normal_entropy_np]
                    plt.boxplot(
                        data_to_plot,
                        labels=["Anomaly", "Normal"],
                        patch_artist=True,
                        boxprops=dict(facecolor="blue", alpha=0.6),
                        medianprops=dict(color="red", linewidth=2),
                    )
                    plt.ylabel("Entropy")
                    plt.title("Entropy Box Plot Comparison")
                    plt.grid(True, alpha=0.3)

                    # 添加统计信息
                    stats_text = f"Anomaly: μ={anomaly_entropy_np.mean():.3f}, σ={anomaly_entropy_np.std():.3f}\n"
                    stats_text += f"Normal: μ={normal_entropy_np.mean():.3f}, σ={normal_entropy_np.std():.3f}"
                    plt.text(
                        0.5,
                        0.98,
                        stats_text,
                        transform=plt.gcf().transFigure,
                        fontsize=10,
                        verticalalignment="top",
                        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
                    )

                    plt.tight_layout()
                    plt.savefig(
                        "entropy_distribution_comparison.png",
                        dpi=300,
                        bbox_inches="tight",
                    )
                    plt.close()

            # residual: [batch_size * n_layers, 1, hidden_dim]
            residual = (hidden_states - attn_output).squeeze(1)
            residual = self._apply_directional_gate(residual)
            residual = residual.reshape(
                batch_size, n_layers, -1, hidden_dim
            )  # batch_size, n_layers, n_patches, hidden_dim
            # residual: [batch_size, 1, n_layers, hidden_dim]
            residual = residual.permute(0, 2, 1, 3)
            # residual: [batch_size, n_layers * hidden_dim]
            residual = residual.reshape(batch_size, -1)

            huber_distance = torch.sqrt(
                torch.sum(residual.pow(2), dim=-1, keepdim=True) / hidden_dim
            )  # batch_size, 1
            # huber_distance = torch.sqrt(1 + residual.pow(2).sum(dim=-1, keepdim=True)) - 1  # batch_size, 1
            # anomaly_scores: [batch_size, patch_len]
            anomaly_scores = huber_distance.repeat(1, self.patch_len)
            return anomaly_scores

    # def inference(self, original_windows, prototypes):
    #     """
    #     :param original_windows: [batch_size, n_channels, seq_len]
    #     :param prototypes: [n_layers, num_prototypes, prototype_dim]
    #     :return: anomaly_scores: [batch_size, patch_len]
    #     """
    #     with torch.no_grad():
    #         input_mask = torch.ones(original_windows.size(0), original_windows.size(-1), device=original_windows.device)
    #         hidden_states = super().forward(
    #             input_window=original_windows,
    #             input_mask=input_mask
    #         ) # origin_layers, batch_size, n_patches, hidden_dim
    #
    #         hidden_states = hidden_states[self.embed_layer_index, :, :, :] # num_layers, batch_size, n_patches, hidden_dim
    #         prototypes = prototypes[self.embed_layer_index, :, :] # num_layers, num_prototypes, hidden_dim
    #
    #         hidden_states = hidden_states[:, :, self.feature_index, :] # num_layers, batch_size, hidden_dim
    #         n_layers, batch_size, hidden_dim = hidden_states.shape
    #
    #         matched_ref_features = None
    #         for i in range(n_layers):
    #             query_features_current_layer = hidden_states[i]
    #             memory_current_layer = prototypes[i]
    #             distance_current_layer = torch.cdist(query_features_current_layer, memory_current_layer, p=2)
    #             best_match_index = torch.argmin(distance_current_layer, dim=1)
    #             matched_ref_features_current_layer = memory_current_layer[best_match_index]
    #             matched_ref_features_current_layer = matched_ref_features_current_layer.unsqueeze(0)
    #             matched_ref_features_current_layer = matched_ref_features_current_layer.detach()
    #
    #             if matched_ref_features is None:
    #                 matched_ref_features = matched_ref_features_current_layer
    #             else:
    #                 # matched_ref_features: num_layers, batch_size, hidden_dim
    #                 matched_ref_features = torch.cat([matched_ref_features, matched_ref_features_current_layer], dim=0)
    #
    #         residual = hidden_states - matched_ref_features # num_layers, batch_size, hidden_dim
    #         residual = torch.mean(residual, dim=0) # batch_size, hidden_dim
    #         residual = torch.sqrt(torch.sum(residual.pow(2), dim=-1, keepdim=True) / hidden_dim)  # batch_size, 1
    #         anomaly_scores = residual.repeat(1, self.patch_len) # batch_size, patch_len
    #         return anomaly_scores

    @staticmethod
    def sup_con_loss(features, labels):
        """
        :param features: [batch_size, hidden_dim]
        :param labels: [batch_size, 1]
        :return:
        """
        device = features.device
        batch_size = features.shape[0]
        temperature = 0.1

        # L2 normalization
        features = F.normalize(features, dim=-1, p=2)

        # compute similarity matrix
        similarity_matrix = torch.matmul(features, features.T)

        # adjust labels
        labels = labels.view(-1, 1)

        # get mask
        mask = torch.eq(labels, labels.T).float().to(device)

        # get logits
        logits = similarity_matrix / temperature
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max.detach()

        # get mask for cross angle line
        logits_mask = torch.scatter(
            torch.ones_like(mask), 1, torch.arange(batch_size).view(-1, 1).to(device), 0
        )

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)

        mask_pos_pairs = mask * logits_mask
        # calculate the mean log_prob for positive pairs
        mean_log_prob_pos = (mask_pos_pairs * log_prob).sum(1)
        pos_per_sample = mask_pos_pairs.sum(1)
        pos_per_sample[pos_per_sample < 1e-6] = 1.0
        mean_log_prob_pos /= pos_per_sample

        loss = -mean_log_prob_pos.mean()

        return loss

    def _update_memory(self, distorted_residual, distorted_label):
        """
        :param distorted_residual: batch_size, hidden_dim
        :param distorted_label: batch_size, 1
        :return:
        """
        distorted_residual = distorted_residual.detach().clone()
        distorted_label = distorted_label.detach().clone()

        new_memory_residual = torch.cat(
            [self.memory_residual, distorted_residual], dim=0
        )
        new_memory_label = torch.cat([self.memory_label, distorted_label], dim=0)

        if new_memory_residual.shape[0] > self.max_memory_size:
            indices = np.random.choice(
                new_memory_residual.shape[0], self.max_memory_size, replace=False
            )
            del self.memory_residual, self.memory_label

            self.memory_residual = new_memory_residual[indices].detach()
            self.memory_label = new_memory_label[indices].detach()
        else:
            del self.memory_residual, self.memory_label
            self.memory_residual = new_memory_residual.detach()
            self.memory_label = new_memory_label.detach()

        # 统计self.memory_label中unique
        unique, counts = torch.unique(self.memory_label, return_counts=True)
        print(f"memory_label: {unique} {counts}")


if __name__ == "__main__":
    model = MantisAnomalyDetection()
    input_sample = torch.randn(64, 1, 512).to("cuda")
    embeddings = model.obtain_embedding(input_sample)
    print(embeddings.shape)
