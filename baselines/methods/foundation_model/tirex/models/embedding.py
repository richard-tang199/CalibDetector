# Copyright (c) NXAI GmbH.
# This software may be used and distributed according to the terms of the NXAI Community License Agreement.

import torch
import torch.nn as nn
import torch.nn.functional as F

from tirex.models.tirex import load_model
from tirex.models.tirex import nanmax, nanmin, nanstd


class TiRexEmbedding(nn.Module):
    def __init__(
        self,
        device: str | None = None,
        data_augmentation: bool = False,
        batch_size: int = 512,
        compile: bool = False,
    ) -> None:
        super().__init__()
        self.data_augmentation = data_augmentation
        self.number_of_patches = 8
        self.batch_size = batch_size

        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = device
        self._compile = compile

        self.model = load_model(
            path="NX-AI/TiRex", device=self.device, compile=self._compile
        )

    def _prepare_input_mask(
        self, data: torch.Tensor, input_mask: torch.Tensor | None
    ) -> torch.Tensor | None:
        if input_mask is None:
            return None
        if input_mask.shape == data.shape:
            return input_mask.to(device=data.device, dtype=torch.bool)
        if data.shape[1] == 1 and input_mask.shape == (data.shape[0], data.shape[-1]):
            return input_mask.unsqueeze(1).to(device=data.device, dtype=torch.bool)
        raise ValueError(
            f"input_mask must have shape {data.shape} or {(data.shape[0], data.shape[-1])}"
        )

    def _gen_emb_batched(
        self,
        data: torch.Tensor,
        input_mask: torch.Tensor | None = None,
        return_patch_mask: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        batches = list(torch.split(data, self.batch_size))
        mask_batches = (
            [None] * len(batches)
            if input_mask is None
            else list(torch.split(input_mask, self.batch_size))
        )
        embedding_list = []
        patch_mask_list = []
        for batch, batch_mask in zip(batches, mask_batches):
            if return_patch_mask:
                embedding, patch_mask = self.model.embed_context(
                    batch,
                    input_mask=batch_mask,
                    return_patch_mask=True,
                )
                patch_mask_list.append(patch_mask.cpu())
            else:
                embedding = self.model.embed_context(batch, input_mask=batch_mask)
            embedding_list.append(embedding.cpu())

        embeddings = torch.cat(embedding_list, dim=0)
        if return_patch_mask:
            return embeddings, torch.cat(patch_mask_list, dim=0)
        return embeddings

    def _calculate_n_patches(self, data: torch.Tensor) -> int:
        _, _, n_steps = data.shape
        n_patches = -(-n_steps // self.model.config.input_patch_size)
        return n_patches

    def get_patch_embeddings(
        self,
        data: torch.Tensor,
        input_mask: torch.Tensor | None = None,
        return_patch_mask: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        input_mask = self._prepare_input_mask(data, input_mask)
        if input_mask is not None:
            input_mask = input_mask & torch.isnan(data).logical_not()

        embedding_list = []
        patch_mask_list = []
        for var_idx, var_slice in enumerate(torch.unbind(data, dim=1)):
            var_input_mask = None if input_mask is None else input_mask[:, var_idx, :]
            if return_patch_mask:
                embedding, patch_mask = self._gen_emb_batched(
                    var_slice,
                    input_mask=var_input_mask,
                    return_patch_mask=True,
                )
                patch_mask_list.append(patch_mask)
            else:
                embedding = self._gen_emb_batched(var_slice, input_mask=var_input_mask)
            embedding_list.append(embedding)

        n_patches = self._calculate_n_patches(data)
        embeddings = torch.stack(embedding_list, dim=1)[:, :, -n_patches:, :, :]
        if return_patch_mask:
            patch_mask = torch.stack(patch_mask_list, dim=1)[:, :, -n_patches:]
            return embeddings, patch_mask
        return embeddings

    def forward(
        self, data: torch.Tensor, input_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        input_mask = self._prepare_input_mask(data, input_mask)
        if input_mask is not None:
            input_mask = input_mask & torch.isnan(data).logical_not()
        n_patches = self._calculate_n_patches(data)

        if input_mask is None:
            embedding = self.get_patch_embeddings(data)
            patch_mask = None
            masked_data = data
        else:
            embedding, patch_mask = self.get_patch_embeddings(
                data, input_mask=input_mask, return_patch_mask=True
            )
            masked_data = torch.where(input_mask, data, torch.nan)

        embedding = self.process_embedding(
            embedding[:, :, -n_patches:, :, :], patch_mask
        )

        if self.data_augmentation:
            # Difference Embedding
            diff_data = torch.diff(masked_data, dim=-1, prepend=masked_data[..., :0])
            n_patches = self._calculate_n_patches(diff_data)

            if input_mask is None:
                diff_embedding = self.get_patch_embeddings(diff_data)
                diff_patch_mask = None
            else:
                diff_input_mask = input_mask[..., 1:] & input_mask[..., :-1]
                diff_embedding, diff_patch_mask = self.get_patch_embeddings(
                    diff_data,
                    input_mask=diff_input_mask,
                    return_patch_mask=True,
                )

            diff_embedding = self.process_embedding(
                diff_embedding[:, :, -n_patches:, :, :], diff_patch_mask
            )
            embedding = torch.cat((diff_embedding, embedding), dim=-1)

            # Stats Embedding
            stat_features = self._generate_stats_features(masked_data)
            normalized_stats = self._normalize_stats(stat_features)
            normalized_stats = normalized_stats.to(embedding.device)

            # Concat all together
            embedding = torch.cat((embedding, normalized_stats), dim=-1)

        return embedding

    def process_embedding(
        self, embedding: torch.Tensor, patch_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        # embedding shape: (bs, var_dim, n_patches, n_layer, emb_dim)
        if patch_mask is None:
            embedding = torch.mean(embedding, dim=2)
        else:
            patch_weights = patch_mask.to(embedding.dtype).unsqueeze(-1).unsqueeze(-1)
            embedding = torch.sum(embedding * patch_weights, dim=2)
            embedding = embedding / patch_weights.sum(dim=2).clamp_min(1)
        embedding = torch.nn.functional.normalize(embedding, p=2, dim=-1)
        embedding = torch.transpose(embedding, 1, -2).flatten(start_dim=-2)  # var
        embedding = torch.transpose(embedding, 1, -2).flatten(start_dim=-2)  # layer
        embedding = F.layer_norm(embedding, (embedding.shape[-1],))
        return embedding

    def _normalize_stats(self, stat_features: torch.Tensor) -> torch.Tensor:
        dataset_mean = torch.nanmean(stat_features, dim=0, keepdim=True)
        dataset_std = nanstd(stat_features, dim=0, keepdim=True)
        stat_features = (stat_features - dataset_mean) / (dataset_std + 1e-8)
        stat_features = torch.nan_to_num(stat_features, nan=0.0)

        stat_features = (
            stat_features - stat_features.nanmean(dim=-1, keepdim=True)
        ) / (stat_features.std(dim=-1, keepdim=True) + 1e-8)
        return stat_features

    def _generate_stats_features(self, data: torch.Tensor) -> torch.Tensor:
        bs, variates, n_steps = data.shape

        patch_size = max(1, n_steps // self.number_of_patches)
        n_full_patches = n_steps // patch_size
        n_remain = n_steps % patch_size

        # [batch, variates, n_patches, patch_size]
        patches = data[..., : n_full_patches * patch_size].unfold(
            -1, patch_size, patch_size
        )

        # Stats for full patches
        patch_means = torch.nanmean(patches, dim=-1)
        patch_stds = nanstd(patches, dim=-1)
        patch_maxes = nanmax(patches, dim=-1)
        patch_mins = nanmin(patches, dim=-1)

        stats = [patch_means, patch_stds, patch_maxes, patch_mins]

        # Handle last smaller patch if needed
        if n_remain > 0:
            self._handle_remaining_patch(data, stats, n_full_patches * patch_size)

        stats = torch.stack(stats, dim=-1)  # [batch, variates, n_patches(+1), 4]
        return stats.flatten(start_dim=1)  # [batch, variates * n_patches * 4]

    def _handle_remaining_patch(
        self, data: torch.Tensor, stats: list[torch.Tensor], full_patch_length: int
    ) -> None:
        last_patch = data[..., full_patch_length:]

        mean_last = last_patch.mean(dim=-1, keepdim=True)
        std_last = last_patch.std(dim=-1, keepdim=True)
        max_last = last_patch.max(dim=-1, keepdim=True).values
        min_last = last_patch.min(dim=-1, keepdim=True).values

        stats[0] = torch.cat([stats[0], mean_last], dim=-1)
        stats[1] = torch.cat([stats[1], std_last], dim=-1)
        stats[2] = torch.cat([stats[2], max_last], dim=-1)
        stats[3] = torch.cat([stats[3], min_last], dim=-1)
