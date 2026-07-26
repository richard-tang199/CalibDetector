from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn

from tirex.models.tirex import TiRexZero


class LocalTiRexPatchHiddenStateExtractor:
    """Extract patch-level hidden states from a local TiRex checkpoint.

    The TiRex backbone operates on one channel at a time. This helper accepts
    batched multi-channel input, applies the same point-level input_mask to each
    channel, extracts channel-wise patch hidden states, and returns a masked mean
    over channels with shape [n_layers, batch_size, n_patches, hidden_dim].
    """

    def __init__(
        self,
        checkpoint_path: str | Path = "tirex_weight",
        device: str = "cpu",
        backend: str = "torch",
    ) -> None:
        resolved_checkpoint_path = self._resolve_checkpoint_path(checkpoint_path)
        self.model = TiRexZero.from_pretrained(
            str(resolved_checkpoint_path), backend=backend, device=device
        )
        self.model.eval()
        self.device = device

    def _resolve_checkpoint_path(self, checkpoint_path: str | Path) -> Path:
        checkpoint_path = Path(checkpoint_path)
        if checkpoint_path.is_dir():
            checkpoint_path = checkpoint_path / "model.ckpt"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"TiRex checkpoint not found: {checkpoint_path}")
        return checkpoint_path

    def _validate_inputs(
        self,
        input_window: torch.Tensor,
        input_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if input_window.ndim != 3:
            raise ValueError(
                f"input_window must have shape [batch_size, n_channels, seq_len], got {tuple(input_window.shape)}"
            )

        input_window = input_window.to(device=self.device, dtype=torch.float32)

        if input_mask is None:
            return input_window, None

        expected_shape = (input_window.shape[0], input_window.shape[-1])
        if input_mask.shape != expected_shape:
            raise ValueError(
                f"input_mask must have shape {expected_shape}, got {tuple(input_mask.shape)}"
            )

        input_mask = input_mask.to(device=self.device, dtype=torch.bool)
        return input_window, input_mask

    def _aggregate_channels(
        self,
        channel_hidden_states: torch.Tensor,
        channel_patch_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        patch_mask = channel_patch_mask.any(dim=1)
        channel_weights = (
            channel_patch_mask.to(channel_hidden_states.dtype)
            .unsqueeze(-1)
            .unsqueeze(-1)
        )
        hidden_states = torch.sum(channel_hidden_states * channel_weights, dim=1)
        hidden_states = hidden_states / channel_weights.sum(dim=1).clamp_min(1.0)
        return hidden_states, patch_mask

    @torch.inference_mode()
    def encode(
        self,
        input_window: torch.Tensor,
        input_mask: torch.Tensor | None = None,
        max_context: int | None = None,
        return_patch_mask: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        input_window, input_mask = self._validate_inputs(input_window, input_mask)

        channel_hidden_states = []
        channel_patch_masks = []

        for channel_window in torch.unbind(input_window, dim=1):
            hidden_states, patch_mask = self.model.embed_context(
                channel_window,
                input_mask=input_mask,
                max_context=max_context,
                return_patch_mask=True,
            )
            channel_hidden_states.append(hidden_states)
            channel_patch_masks.append(patch_mask)

        channel_hidden_states = torch.stack(channel_hidden_states, dim=1)
        channel_patch_masks = torch.stack(channel_patch_masks, dim=1)

        hidden_states, patch_mask = self._aggregate_channels(
            channel_hidden_states, channel_patch_masks
        )
        hidden_states = hidden_states.permute(2, 0, 1, 3).contiguous()

        if return_patch_mask:
            return hidden_states, patch_mask

        return hidden_states

    @torch.inference_mode()
    def __call__(
        self,
        input_window: torch.Tensor,
        input_mask: torch.Tensor | None = None,
        max_context: int | None = None,
        return_patch_mask: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return self.encode(
            input_window=input_window,
            input_mask=input_mask,
            max_context=max_context,
            return_patch_mask=return_patch_mask,
        )


class TiRexAnomalyDetection(nn.Module):
    """MOMENT-compatible wrapper exposing TiRex patch hidden states.

    Mirrors the interface used by `UniformAnomalyDetection`:
    `obtain_embedding(input_window, input_mask)` returns
    `[n_layers, batch_size, n_patches, hidden_dim]` for the selected layers.
    """

    def __init__(
        self,
        checkpoint_path: str | Path = "tirex_weight",
        device: str | torch.device = "cuda",
        backend: str = "torch",
        choose_layers: Sequence[int] | None = None,
        **kwargs,
    ) -> None:
        super().__init__()
        if choose_layers is None:
            choose_layers = [4, 8, 12]
        self.choose_layers = [int(layer) for layer in choose_layers]

        self.extractor = LocalTiRexPatchHiddenStateExtractor(
            checkpoint_path=checkpoint_path,
            device=str(device),
            backend=backend,
        )
        self.tirex = self.extractor.model

        config = self.tirex.config
        self.d_model = int(config.block_kwargs["embedding_dim"])
        self.patch_len = int(config.input_patch_size)
        self.num_layers = int(config.block_kwargs["num_blocks"])

        for layer_idx in self.choose_layers:
            if layer_idx < 1 or layer_idx > self.num_layers:
                raise ValueError(
                    f"choose_layers entry {layer_idx} out of range [1, {self.num_layers}]"
                )

    def _apply(self, fn):
        result = super()._apply(fn)
        try:
            ref_param = next(result.tirex.parameters())
            result.extractor.device = str(ref_param.device)
        except StopIteration:
            pass
        return result

    def train(self, mode: bool = True):
        super().train(mode)
        self.tirex.eval()
        return self

    def obtain_embedding(
        self,
        input_window: torch.Tensor,
        input_mask: torch.Tensor | None = None,
        reduction: str = "none",
        **kwargs,
    ) -> torch.Tensor:
        return self.forward(input_window, input_mask, reduction=reduction, **kwargs)

    def forward(
        self,
        input_window: torch.Tensor,
        input_mask: torch.Tensor | None = None,
        reduction: str = "none",
        **kwargs,
    ) -> torch.Tensor:
        """
        input_window : [batch_size, n_channels, seq_len]
        input_mask   : [batch_size, seq_len] (bool / float), 1 = valid
        returns      : [n_selected_layers, batch_size, n_patches, hidden_dim]
        """
        if input_mask is not None and input_mask.dtype != torch.bool:
            input_mask = input_mask.bool()

        hidden_states = self.extractor.encode(
            input_window=input_window,
            input_mask=input_mask,
        )  # [n_layers, batch_size, n_patches, hidden_dim]

        selected = [hidden_states[layer_idx - 1] for layer_idx in self.choose_layers]
        return torch.stack(selected, dim=0)


def point_mask_to_patch_mask(point_mask: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Convert a point-level mask [batch_size, seq_len] to [batch_size, n_patches].

    This mirrors TiRex's current patch-level validity rule after length alignment:
    a patch is valid when any point inside that patch is valid.
    """

    if point_mask.ndim != 2:
        raise ValueError(
            f"point_mask must have shape [batch_size, seq_len], got {tuple(point_mask.shape)}"
        )
    token_mask = point_mask.to(dtype=torch.bool).unfold(
        dimension=-1, size=patch_size, step=patch_size
    )
    return token_mask.any(dim=-1)


if __name__ == "__main__":
    extractor = LocalTiRexPatchHiddenStateExtractor()
    patch_size = extractor.model.config.input_patch_size
    valid_patch_count = 3
    total_patch_count = 4
    valid_len = patch_size * valid_patch_count
    seq_len = patch_size * total_patch_count

    valid_prefix = torch.linspace(1.0, float(valid_len), valid_len, dtype=torch.float32)
    input_window_zero = torch.zeros((1, 3, seq_len), dtype=torch.float32)
    input_window_large = torch.full((1, 3, seq_len), 1, dtype=torch.float32)

    for channel_idx in range(input_window_zero.shape[1]):
        channel_values = valid_prefix + channel_idx
        input_window_zero[0, channel_idx, :valid_len] = channel_values
        input_window_large[0, channel_idx, :valid_len] = channel_values

    input_mask = torch.zeros((1, seq_len), dtype=torch.bool)
    input_mask[:, :valid_len] = True

    hidden_no_mask_zero = extractor(input_window_zero)
    hidden_no_mask_large = extractor(input_window_large)
    hidden_mask_zero, patch_mask_zero = extractor(
        input_window_zero,
        input_mask=input_mask,
        return_patch_mask=True,
    )
    hidden_mask_large, patch_mask_large = extractor(
        input_window_large,
        input_mask=input_mask,
        return_patch_mask=True,
    )

    no_mask_valid_diff = (
        (
            hidden_no_mask_zero[:, :, :valid_patch_count, :]
            - hidden_no_mask_large[:, :, :valid_patch_count, :]
        )
        .abs()
        .max()
    )
    with_mask_valid_diff = (
        (
            hidden_mask_zero[:, :, :valid_patch_count, :]
            - hidden_mask_large[:, :, :valid_patch_count, :]
        )
        .abs()
        .max()
    )

    assert (
        no_mask_valid_diff > 0
    ), "Without input_mask, changing pad values should affect valid patch embeddings."
    torch.testing.assert_close(hidden_mask_zero, hidden_mask_large, rtol=0.0, atol=0.0)
    torch.testing.assert_close(patch_mask_zero, patch_mask_large)

    print("hidden_states_shape", tuple(hidden_mask_zero.shape))
    print("patch_mask_shape", tuple(patch_mask_zero.shape))
    print("no_mask_valid_patch_max_abs", float(no_mask_valid_diff))
    print("with_mask_valid_patch_max_abs", float(with_mask_valid_diff))
    print("patch_mask", patch_mask_zero[0].tolist())
