"""Patch-level hidden state extractor for Chronos-Bolt and Chronos-2.

Mirrors the interface of `tirex_embedding.LocalTiRexPatchHiddenStateExtractor` /
`TiRexAnomalyDetection`:

- accepts batched multi-channel input  [batch_size, n_channels, seq_len]
- accepts a point-level input_mask     [batch_size, seq_len] (1=valid, 0=padded)
- returns per-layer patch embeddings   [n_layers, batch_size, n_patches, hidden_dim]
  (channel-mean aggregation, identical to TiRex's reduction)

For Chronos-Bolt and Chronos-2 the model is univariate, so each channel is
encoded independently and aggregated via masked mean over channels (same as
TiRex). Padded positions in `input_window` are replaced by NaN before feeding
into the model so that the InstanceNorm uses `nanmean` and skips them, matching
the model's NaN-aware contract (see chronos_bolt.Patch / chronos2.model).
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn

from chronos import BaseChronosPipeline
from chronos.chronos2 import Chronos2Model
from chronos.chronos2.model import Chronos2EncoderBlock
from chronos.chronos_bolt import ChronosBoltModelForForecasting


def point_mask_to_patch_mask(point_mask: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Convert a point-level mask [batch, seq_len] to a patch-level mask [batch, n_patches].

    Mirrors the rule used inside Chronos-Bolt / Chronos-2 after the left
    padding: a patch is valid when *any* point inside it is valid. The input
    is left-padded to a multiple of ``patch_size`` with zeros (i.e. masked).
    """

    if point_mask.ndim != 2:
        raise ValueError(
            f"point_mask must have shape [batch_size, seq_len], got {tuple(point_mask.shape)}"
        )
    bool_mask = point_mask.to(dtype=torch.bool)
    length = bool_mask.shape[-1]
    remainder = length % patch_size
    if remainder != 0:
        pad = patch_size - remainder
        padding = torch.zeros(
            (*bool_mask.shape[:-1], pad), dtype=torch.bool, device=bool_mask.device
        )
        bool_mask = torch.cat([padding, bool_mask], dim=-1)
    tokens = bool_mask.unfold(dimension=-1, size=patch_size, step=patch_size)
    return tokens.any(dim=-1)


class _ChronosBackbone:
    """Adapter that hides the differences between Bolt and Chronos-2 backbones.

    Exposes:
        - encode_one_channel(context, point_mask) -> (per_layer_hidden, patch_mask)
            per_layer_hidden: [n_layers, batch, n_patches, hidden_dim]
            patch_mask      : [batch, n_patches] (bool)
        - patch_size, model_context_length, num_layers, hidden_dim
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.model.parameters()).dtype

    @property
    def patch_size(self) -> int:
        raise NotImplementedError

    @property
    def model_context_length(self) -> int:
        raise NotImplementedError

    @property
    def num_layers(self) -> int:
        raise NotImplementedError

    @property
    def hidden_dim(self) -> int:
        raise NotImplementedError

    def encode_one_channel(
        self, context: torch.Tensor, point_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError


class _BoltBackbone(_ChronosBackbone):
    model: ChronosBoltModelForForecasting

    @property
    def patch_size(self) -> int:
        return int(self.model.chronos_config.input_patch_size)

    @property
    def model_context_length(self) -> int:
        return int(self.model.chronos_config.context_length)

    @property
    def num_layers(self) -> int:
        return int(self.model.config.num_layers)

    @property
    def hidden_dim(self) -> int:
        return int(self.model.config.d_model)

    def encode_one_channel(
        self, context: torch.Tensor, point_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Replace padded positions by NaN so that InstanceNorm's nanmean
        # ignores them and the patch_mask computed downstream is correct.
        context = context.clone()
        context[~point_mask] = float("nan")

        chronos_cfg = self.model.chronos_config
        if context.shape[-1] > chronos_cfg.context_length:
            context = context[..., -chronos_cfg.context_length :]
            point_mask = point_mask[..., -chronos_cfg.context_length :]

        # Re-create the encoder forward up to its end while collecting per-layer
        # hidden states. The published `ChronosBoltModelForForecasting.encode`
        # already exposes everything we need except the per-layer outputs;
        # T5Stack supports `output_hidden_states=True` directly.
        mask = point_mask.to(context.dtype)
        scaled, _loc_scale = self.model.instance_norm(context)
        scaled = scaled.to(self.dtype)
        mask = mask.to(self.dtype)

        patched_context = self.model.patch(scaled)
        patched_mask = torch.nan_to_num(self.model.patch(mask), nan=0.0)
        patched_context = torch.where(patched_mask > 0.0, patched_context, 0.0)
        patched_context = torch.cat([patched_context, patched_mask], dim=-1)
        attention_mask = patched_mask.sum(dim=-1) > 0  # [B, n_patches]

        input_embeds = self.model.input_patch_embedding(patched_context)
        patch_mask_with_reg = attention_mask
        if self.model.chronos_config.use_reg_token:
            batch_size = input_embeds.shape[0]
            reg_input_ids = torch.full(
                (batch_size, 1), self.model.config.reg_token_id, device=input_embeds.device
            )
            reg_embeds = self.model.shared(reg_input_ids)
            input_embeds = torch.cat([input_embeds, reg_embeds], dim=-2)
            patch_mask_with_reg = torch.cat(
                [
                    attention_mask,
                    torch.ones((attention_mask.shape[0], 1), dtype=torch.bool, device=attention_mask.device),
                ],
                dim=-1,
            )

        encoder_outputs = self.model.encoder(
            attention_mask=patch_mask_with_reg.to(self.dtype),
            inputs_embeds=input_embeds,
            output_hidden_states=True,
            return_dict=True,
        )
        # hidden_states is a tuple of (num_layers + 1) tensors, each [B, P, d_model],
        # where the first entry is the input embedding (pre-encoder).
        all_hidden = encoder_outputs.hidden_states  # type: ignore[attr-defined]
        # Drop the embedding layer at index 0 and keep the L transformer outputs.
        per_layer = torch.stack(list(all_hidden[1:]), dim=0)  # [L, B, P, d_model]

        if self.model.chronos_config.use_reg_token:
            # Strip the [REG] token from per-patch outputs (last position).
            per_layer = per_layer[:, :, :-1, :]

        return per_layer, attention_mask.to(torch.bool)


class _Chronos2Backbone(_ChronosBackbone):
    model: Chronos2Model

    @property
    def patch_size(self) -> int:
        return int(self.model.chronos_config.input_patch_size)

    @property
    def model_context_length(self) -> int:
        return int(self.model.chronos_config.context_length)

    @property
    def num_layers(self) -> int:
        return int(self.model.config.num_layers)

    @property
    def hidden_dim(self) -> int:
        return int(self.model.config.d_model)

    def encode_one_channel(
        self, context: torch.Tensor, point_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        context = context.clone()
        context[~point_mask] = float("nan")

        # Use the model's own _prepare_patched_context to keep the time encoding
        # and patching logic identical to inference. We pass an explicit mask so
        # left-padding for "length % patch_size != 0" is handled by Patch and
        # the patch_mask is correctly recomputed from the mask we provide.
        patched_context, attention_mask, _loc_scale = self.model._prepare_patched_context(
            context=context, context_mask=point_mask.to(context.dtype)
        )

        input_embeds = self.model.input_patch_embedding(patched_context)

        batch_size = input_embeds.shape[0]
        if self.model.chronos_config.use_reg_token:
            reg_input_ids = torch.full(
                (batch_size, 1), self.model.config.reg_token_id, device=input_embeds.device
            )
            reg_embeds = self.model.shared(reg_input_ids)
            input_embeds = torch.cat([input_embeds, reg_embeds], dim=-2)
            ext_mask = torch.cat(
                [
                    attention_mask.to(self.dtype),
                    torch.ones(batch_size, 1, dtype=self.dtype, device=self.device),
                ],
                dim=-1,
            )
        else:
            ext_mask = attention_mask.to(self.dtype)

        group_ids = torch.arange(batch_size, dtype=torch.long, device=self.device)

        captured: list[torch.Tensor] = []

        def _hook(_module, _inputs, output):
            captured.append(output.hidden_states)

        encoder = self.model.encoder
        handles = [block.register_forward_hook(_hook) for block in encoder.block]
        try:
            encoder(
                inputs_embeds=input_embeds,
                group_ids=group_ids,
                attention_mask=ext_mask,
                output_attentions=False,
            )
        finally:
            for h in handles:
                h.remove()

        # captured[i] shape: [B, P_total, d_model], where P_total = P + (1 if REG)
        per_layer = torch.stack(captured, dim=0)  # [L, B, P_total, d_model]
        if self.model.chronos_config.use_reg_token:
            per_layer = per_layer[:, :, :-1, :]
        # Discard the future-patch hidden states. Here we did not append any
        # future patches, so per_layer's patch dim is exactly num_context_patches.
        return per_layer, attention_mask.to(torch.bool)


def _build_backbone(pipeline) -> _ChronosBackbone:
    cls_name = pipeline.__class__.__name__
    if cls_name == "ChronosBoltPipeline":
        return _BoltBackbone(pipeline.model)
    if cls_name == "Chronos2Pipeline":
        return _Chronos2Backbone(pipeline.model)
    raise ValueError(
        f"Unsupported pipeline {cls_name}. Only ChronosBoltPipeline and Chronos2Pipeline "
        "are supported (V1 ChronosPipeline does not produce patch embeddings)."
    )


class ChronosPatchHiddenStateExtractor:
    """Extract patch-level hidden states from Chronos-Bolt / Chronos-2 checkpoints.

    The backbone is univariate. Multi-channel input is encoded one channel at a
    time and aggregated by masked mean over channels, matching
    ``LocalTiRexPatchHiddenStateExtractor``.

    Parameters
    ----------
    checkpoint_path
        Local path or HF hub id passed to ``BaseChronosPipeline.from_pretrained``.
    device
        ``"cpu"`` or ``"cuda"`` (or any torch.device spec).
    torch_dtype
        Model dtype. Defaults to ``torch.float32``.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str | torch.device = "cpu",
        torch_dtype: torch.dtype = torch.float32,
    ) -> None:
        self.pipeline = BaseChronosPipeline.from_pretrained(
            str(checkpoint_path),
            device_map=str(device) if isinstance(device, str) else device,
            torch_dtype=torch_dtype,
        )
        self.pipeline.model.eval()
        self._patch_attn_implementation(self.pipeline.model)
        self.backbone = _build_backbone(self.pipeline)
        self.device = self.backbone.device

    @staticmethod
    def _patch_attn_implementation(model: nn.Module) -> None:
        """Compatibility shim for older `transformers` versions.

        Chronos-2's MHA reads ``self.config._attn_implementation`` (the runtime
        private attribute that newer ``PretrainedConfig.__init__`` sets from the
        public ``attn_implementation`` kwarg). On older transformers releases
        that setter doesn't exist. We walk every submodule and mirror the
        public value into the private one on every config we can reach
        (the encoder keeps a deepcopy, MHA stores yet another reference, etc.).
        """
        seen: set[int] = set()
        configs = []
        for module in [model, *model.modules()]:
            cfg = getattr(module, "config", None)
            if cfg is None or id(cfg) in seen:
                continue
            seen.add(id(cfg))
            configs.append(cfg)
        # Force "eager" — Chronos-2's SDPA path calls
        # `nn.functional.scaled_dot_product_attention(..., scale=1.0)`, but the
        # `scale=` kwarg only exists in PyTorch >= 2.1. The eager path is pure
        # matmul and works on every torch version we care about. Accuracy and
        # numerics are identical (eager is the reference; SDPA was added later
        # only for speed and matches it bit-for-bit at scale=1.0).
        for cfg in configs:
            try:
                object.__setattr__(cfg, "_attn_implementation", "eager")
                object.__setattr__(cfg, "attn_implementation", "eager")
            except (AttributeError, TypeError):
                pass

    # ---- introspection ----
    @property
    def patch_size(self) -> int:
        return self.backbone.patch_size

    @property
    def model_context_length(self) -> int:
        """Maximum input window length (in time steps) the model was trained for."""
        return self.backbone.model_context_length

    @property
    def max_num_patches(self) -> int:
        """Maximum number of patches the model can ingest at trained context length."""
        return self.model_context_length // self.patch_size

    @property
    def num_layers(self) -> int:
        return self.backbone.num_layers

    @property
    def hidden_dim(self) -> int:
        return self.backbone.hidden_dim

    # ---- core API ----
    def _validate(
        self, input_window: torch.Tensor, input_mask: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if input_window.ndim == 2:
            input_window = input_window.unsqueeze(1)  # [B, 1, L]
        if input_window.ndim != 3:
            raise ValueError(
                "input_window must have shape [batch, n_channels, seq_len] or [batch, seq_len], "
                f"got {tuple(input_window.shape)}"
            )

        batch_size, _, seq_len = input_window.shape
        input_window = input_window.to(device=self.device, dtype=torch.float32)

        if input_mask is None:
            input_mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device=self.device)
        else:
            if input_mask.shape != (batch_size, seq_len):
                raise ValueError(
                    f"input_mask must have shape {(batch_size, seq_len)}, "
                    f"got {tuple(input_mask.shape)}"
                )
            input_mask = input_mask.to(device=self.device, dtype=torch.bool)

        return input_window, input_mask

    @staticmethod
    def _aggregate_channels(
        channel_hidden: torch.Tensor, channel_patch_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # channel_hidden:     [B, C, L, P, D]
        # channel_patch_mask: [B, C, P]
        weights = channel_patch_mask.to(channel_hidden.dtype).unsqueeze(2).unsqueeze(-1)  # [B,C,1,P,1]
        weighted_sum = (channel_hidden * weights).sum(dim=1)  # [B, L, P, D]
        denom = weights.sum(dim=1).clamp_min(1.0)  # [B, 1, P, 1]
        hidden = weighted_sum / denom
        patch_mask = channel_patch_mask.any(dim=1)  # [B, P]
        return hidden, patch_mask

    @torch.inference_mode()
    def encode(
        self,
        input_window: torch.Tensor,
        input_mask: torch.Tensor | None = None,
        return_patch_mask: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Return patch hidden states for each encoder layer.

        Parameters
        ----------
        input_window
            ``[batch, n_channels, seq_len]`` (or ``[batch, seq_len]`` for univariate).
            Padded positions are arbitrary; mark them with ``input_mask=0``.
        input_mask
            ``[batch, seq_len]`` boolean / 0-1 mask. 1 = valid observation,
            0 = padded. If omitted, every position is treated as valid.

        Returns
        -------
        hidden_states
            ``[n_layers, batch, n_patches, hidden_dim]``.
        patch_mask
            (only if ``return_patch_mask=True``) ``[batch, n_patches]`` boolean
            patch validity (a patch is valid if *any* underlying point in *any*
            channel was valid).
        """

        input_window, input_mask = self._validate(input_window, input_mask)

        channel_hidden: list[torch.Tensor] = []
        channel_patch_mask: list[torch.Tensor] = []
        for channel_ctx in torch.unbind(input_window, dim=1):
            per_layer, p_mask = self.backbone.encode_one_channel(channel_ctx, input_mask)
            # per_layer: [L, B, P, D] -> permute to [B, L, P, D]
            channel_hidden.append(per_layer.permute(1, 0, 2, 3).contiguous())
            channel_patch_mask.append(p_mask)

        stacked_hidden = torch.stack(channel_hidden, dim=1)  # [B, C, L, P, D]
        stacked_pmask = torch.stack(channel_patch_mask, dim=1)  # [B, C, P]

        hidden, patch_mask = self._aggregate_channels(stacked_hidden, stacked_pmask)
        # Final layout matches TiRex: [L, B, P, D]
        hidden = hidden.permute(1, 0, 2, 3).contiguous()

        if return_patch_mask:
            return hidden, patch_mask
        return hidden

    def __call__(self, *args, **kwargs):
        return self.encode(*args, **kwargs)


class ChronosAnomalyDetection(nn.Module):
    """nn.Module wrapper exposing the TiRex-style ``obtain_embedding`` API.

    Returns ``[n_selected_layers, batch, n_patches, hidden_dim]``.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str | torch.device = "cuda",
        torch_dtype: torch.dtype = torch.float32,
        choose_layers: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self.extractor = ChronosPatchHiddenStateExtractor(
            checkpoint_path=checkpoint_path, device=device, torch_dtype=torch_dtype
        )
        self.model = self.extractor.pipeline.model

        num_layers = self.extractor.num_layers
        if choose_layers is None:
            choose_layers = list(range(1, num_layers + 1))
        self.choose_layers = [int(x) for x in choose_layers]
        for layer_idx in self.choose_layers:
            if layer_idx < 1 or layer_idx > num_layers:
                raise ValueError(
                    f"choose_layers entry {layer_idx} out of range [1, {num_layers}]"
                )

        self.d_model = self.extractor.hidden_dim
        self.patch_len = self.extractor.patch_size
        self.num_layers = num_layers

    def _apply(self, fn):
        result = super()._apply(fn)
        try:
            ref_param = next(result.model.parameters())
            result.extractor.device = ref_param.device
        except StopIteration:
            pass
        return result

    def train(self, mode: bool = True):
        super().train(mode)
        self.model.eval()
        return self

    def obtain_embedding(
        self,
        input_window: torch.Tensor,
        input_mask: torch.Tensor | None = None,
        **_,
    ) -> torch.Tensor:
        return self.forward(input_window, input_mask)

    def forward(
        self,
        input_window: torch.Tensor,
        input_mask: torch.Tensor | None = None,
        **_,
    ) -> torch.Tensor:
        if input_mask is not None and input_mask.dtype != torch.bool:
            input_mask = input_mask.bool()
        hidden = self.extractor.encode(input_window=input_window, input_mask=input_mask)
        selected = [hidden[layer_idx - 1] for layer_idx in self.choose_layers]
        return torch.stack(selected, dim=0)


if __name__ == "__main__":
    import sys

    # Allow user to pick the checkpoint via CLI; default to a small public Bolt model.
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "amazon/chronos-bolt-base"

    extractor = ChronosPatchHiddenStateExtractor(checkpoint_path="amazon/chronos-bolt-base", device="cuda")
    patch_size = extractor.patch_size
    ctx_len = extractor.model_context_length
    max_patches = extractor.max_num_patches

    print(f"checkpoint            = {ckpt}")
    print(f"pipeline              = {type(extractor.pipeline).__name__}")
    print(f"patch_size            = {patch_size}")
    print(f"model_context_length  = {ctx_len}  (max input window length)")
    print(f"max_num_patches       = {max_patches}  (= context_length / patch_size)")
    print(f"num_encoder_layers    = {extractor.num_layers}")
    print(f"hidden_dim            = {extractor.hidden_dim}")

    # Correctness check: padded values must not influence valid-patch embeddings.
    valid_patch_count = 3
    total_patch_count = 4
    valid_len = patch_size * valid_patch_count
    seq_len = patch_size * total_patch_count

    valid_prefix = torch.linspace(1.0, float(valid_len), valid_len, dtype=torch.float32)
    input_window_zero = torch.zeros((1, 1, seq_len), dtype=torch.float32)
    input_window_large = torch.full((1, 1, seq_len), 1000.0, dtype=torch.float32)

    for channel_idx in range(input_window_zero.shape[1]):
        channel_values = valid_prefix + channel_idx
        input_window_zero[0, channel_idx, :valid_len] = channel_values
        input_window_large[0, channel_idx, :valid_len] = channel_values

    input_mask = torch.zeros((1, seq_len), dtype=torch.bool)
    input_mask[:, :valid_len] = True

    hidden_no_mask_zero = extractor(input_window_zero)
    hidden_no_mask_large = extractor(input_window_large)
    hidden_mask_zero, patch_mask_zero = extractor(
        input_window_zero, input_mask=input_mask, return_patch_mask=True
    )
    hidden_mask_large, patch_mask_large = extractor(
        input_window_large, input_mask=input_mask, return_patch_mask=True
    )

    no_mask_diff = (
        (hidden_no_mask_zero[:, :, :valid_patch_count] - hidden_no_mask_large[:, :, :valid_patch_count])
        .abs()
        .max()
    )
    with_mask_diff = (
        (hidden_mask_zero[:, :, :valid_patch_count] - hidden_mask_large[:, :, :valid_patch_count])
        .abs()
        .max()
    )

    print()
    print(f"hidden_states_shape         = {tuple(hidden_mask_zero.shape)}")
    print(f"patch_mask_shape            = {tuple(patch_mask_zero.shape)}")
    print(f"patch_mask                  = {patch_mask_zero[0].tolist()}")
    print(f"no_mask_valid_patch_diff    = {float(no_mask_diff):.6g}  (should be > 0)")
    print(f"with_mask_valid_patch_diff  = {float(with_mask_diff):.6g}  (should be ~0)")

    assert no_mask_diff > 0, "Without input_mask, pad values should affect valid embeddings."
    torch.testing.assert_close(hidden_mask_zero, hidden_mask_large, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(patch_mask_zero, patch_mask_large)
    print("\nOK: input_mask correctly isolates valid patches from padding values.")
