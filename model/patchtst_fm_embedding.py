"""Patch-level hidden-state extractor for PatchTST-FM.

Mirrors the interface of ``chronos_embedding.ChronosAnomalyDetection`` /
``tirex_embedding.TiRexAnomalyDetection`` so the embedding-based detection
drivers (``residual_detection_dynamic.py`` / ``meta_detection.py``) can use it
as an ``embedding_backend``:

- accepts batched input               ``[batch, n_channels, seq_len]`` (or ``[batch, seq_len]``)
- accepts a point-level input_mask    ``[batch, seq_len]`` (1 = valid, 0 = padded)
- returns per-(chosen)-layer patch embeddings
                                      ``[n_selected_layers, batch, n_patches, d_model]``

The drivers feed a sequence that is the concatenation of ``max_patches`` (64)
patches, each resampled to ``moment_patch_size`` points. For this backend
``moment_patch_size`` must equal the model's ``d_patch`` (16), so the model's
patchification (``seq_len // d_patch``) reproduces exactly the driver's logical
patches, and patch index ``i`` of the output coincides with logical patch ``i``.

PatchTST-FM's native context is 8192 (512 patches) and ``PatchTSTFMModel.forward``
hardcodes ``reshape(B, 512, 16)``, so we cannot call it on the driver's shorter
(``64 * 16 = 1024``) input. Instead we compose the backbone's public submodules
(``norm_fn`` -> patchify -> ``in_layer`` -> ``pos_embed`` -> ``blocks``) for the
actual number of patches ``N = seq_len // d_patch`` (<= 512), which every piece
supports unmodified. No edits to the ``tsfm_public`` package are required.

Variable-length windows: each window has a different number of valid patches;
the trailing patches are zero-padding flagged by ``input_mask == 0``. They are
handled as *missing* observations (excluded from RevIN stats, zeroed and flagged
through the ``in_layer`` missing channel) and are **never** put into the
attention mask -- a fully-padded query patch would otherwise yield
``softmax(-inf) = NaN`` that propagates to the valid patches via ``0 * NaN``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn

# ``tsfm_public`` is not installed; it only resolves when the bundled
# foundation-model directory is on ``sys.path``. Add it relative to this file
# (``<repo>/model/patchtst_fm_embedding.py`` -> ``<repo>/baselines/methods/foundation_model``).
_FOUNDATION_MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "baselines",
    "methods",
    "foundation_model",
)
if _FOUNDATION_MODEL_DIR not in sys.path:
    sys.path.insert(0, _FOUNDATION_MODEL_DIR)

from tsfm_public.models.patchtst_fm.modeling_patchtst_fm import (  # noqa: E402
    PatchTSTFMForPrediction,
)


class PatchTSTFMAnomalyDetection(nn.Module):
    """nn.Module wrapper exposing the Chronos/TiRex-style ``obtain_embedding`` API.

    Returns ``[n_selected_layers, batch, n_patches, d_model]``.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str | torch.device = "cuda",
        choose_layers: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self._full = PatchTSTFMForPrediction.from_pretrained(str(checkpoint_path))
        # The backbone owns the pieces we need: RevIN, patch in-projection,
        # learned positional embedding and the stack of transformer blocks.
        self.backbone = self._full.backbone
        self.d_model = int(self.backbone.config.d_model)  # 1024
        self.patch_len = int(self.backbone.config.d_patch)  # 16
        self.num_layers = int(self.backbone.config.n_layer)  # 20

        if choose_layers is None:
            # Default to the middle transformer layer.
            choose_layers = [self.num_layers // 2]
        self.choose_layers = [int(x) for x in choose_layers]
        for layer_idx in self.choose_layers:
            if layer_idx < 1 or layer_idx > self.num_layers:
                raise ValueError(
                    f"choose_layers entry {layer_idx} out of range [1, {self.num_layers}]"
                )

        self.to(device)
        self.eval()

    def train(self, mode: bool = True):
        # The backbone is frozen; keep it in eval regardless of the wrapper mode
        # (mirror ChronosAnomalyDetection / TiRexAnomalyDetection).
        super().train(mode)
        self._full.eval()
        return self

    def obtain_embedding(
        self,
        input_window: torch.Tensor,
        input_mask: torch.Tensor | None = None,
        **_,
    ) -> torch.Tensor:
        return self.forward(input_window, input_mask)

    @torch.no_grad()
    def forward(
        self,
        input_window: torch.Tensor,
        input_mask: torch.Tensor | None = None,
        **_,
    ) -> torch.Tensor:
        # input_window: [B, n_channels, L] or [B, L]; input_mask: [B, L] (1=valid).
        # Univariate backbone -> encode each channel, masked-mean over channels.
        if input_window.ndim == 2:
            input_window = input_window.unsqueeze(1)
        if input_window.ndim != 3:
            raise ValueError(
                "input_window must have shape [batch, n_channels, seq_len] or "
                f"[batch, seq_len], got {tuple(input_window.shape)}"
            )

        device = next(self.backbone.parameters()).device
        x = input_window.to(device=device, dtype=torch.float32)
        batch_size, n_channels, seq_len = x.shape
        if seq_len % self.patch_len != 0:
            raise ValueError(
                f"seq_len {seq_len} must be a multiple of d_patch {self.patch_len}."
            )

        if input_mask is None:
            point_mask = torch.ones(
                batch_size, seq_len, dtype=torch.bool, device=device
            )
        else:
            point_mask = input_mask.to(device=device).bool()
            if point_mask.shape != (batch_size, seq_len):
                raise ValueError(
                    f"input_mask must have shape {(batch_size, seq_len)}, "
                    f"got {tuple(point_mask.shape)}"
                )

        channel_hidden = []  # each: [n_layer, B, N, D]
        channel_patch_mask = []  # each: [B, N]
        for channel_ctx in torch.unbind(x, dim=1):
            per_layer, patch_mask = self._encode_one_channel(channel_ctx, point_mask)
            channel_hidden.append(per_layer)
            channel_patch_mask.append(patch_mask)

        # Masked mean over channels (a patch contributes for a channel only if it
        # is valid in that channel). For the univariate detection pipeline this is
        # an identity, but it keeps the contract identical to Chronos/TiRex.
        stacked = torch.stack(channel_hidden, dim=0)  # [C, n_layer, B, N, D]
        weights = (
            torch.stack(channel_patch_mask, dim=0)  # [C, B, N]
            .to(stacked.dtype)
            .unsqueeze(1)  # [C, 1, B, N]
            .unsqueeze(-1)  # [C, 1, B, N, 1]
        )
        hidden = (stacked * weights).sum(dim=0) / weights.sum(dim=0).clamp_min(1.0)
        # hidden: [n_layer, B, N, D]

        selected = [hidden[layer_idx - 1] for layer_idx in self.choose_layers]
        return torch.stack(selected, dim=0)  # [n_selected, B, N, D]

    def _encode_one_channel(
        self, ctx: torch.Tensor, point_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # ctx: [B, L], point_mask: [B, L] bool (True = valid observation).
        d = self.patch_len
        batch_size, seq_len = ctx.shape
        n_patches = seq_len // d

        miss = ~point_mask  # True = excluded / padding (RevIN treats mask=True as excluded)
        # Zero the non-observed positions *before* RevIN. They are excluded from the
        # stats and re-zeroed below anyway, but RevIN's masked mean computes
        # ``x * (~miss)`` and ``NaN * 0 == NaN`` -- so a NaN/inf in the padded region
        # would otherwise poison the per-window mean/std and turn every (incl. valid)
        # patch embedding into NaN. The driver zero-pads, but this keeps the wrapper
        # robust to arbitrary padding content (matching the chronos wrapper).
        ctx = torch.where(miss, torch.zeros_like(ctx), ctx)
        x_target = self.backbone.norm_fn.fit_transform(ctx, mask=miss)
        x_input = torch.where(miss, torch.zeros_like(x_target), x_target)

        x_patch = x_input.reshape(batch_size, n_patches, d)  # [B, N, d]
        mask_patch = miss.reshape(batch_size, n_patches, d).to(x_patch.dtype)  # 1 on padding

        # in_layer expects [..., d_patch * 2]: the (zeroed) values plus the
        # observed-flag channel ``1 - mask`` so the model knows which patches are real.
        h = self.backbone.in_layer(torch.cat([x_patch, 1.0 - mask_patch], dim=-1))
        h = self.backbone.pos_embed(h)

        outs = []
        for block in self.backbone.blocks:
            # attn_mask=None: every patch attends to every patch. Padding patches
            # are flagged-missing (zeroed value + flag), never attention-masked,
            # so no all -inf row -> no NaN.
            h = block(h, None)
            outs.append(h)
        per_layer = torch.stack(outs, dim=0)  # [n_layer, B, N, D]

        # A patch is valid if any of its points is valid.
        patch_mask = point_mask.reshape(batch_size, n_patches, d).any(dim=-1)  # [B, N]
        return per_layer, patch_mask


if __name__ == "__main__":
    # Correctness check: shape, NaN-safety, and that padded values do not leak
    # into the valid-patch embeddings (mirrors chronos_embedding's self-test).
    ckpt = (
        sys.argv[1]
        if len(sys.argv) > 1
        else os.path.join(_FOUNDATION_MODEL_DIR, "patchtst-fm-r1")
    )
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = PatchTSTFMAnomalyDetection(checkpoint_path=ckpt, device=dev, choose_layers=[10])

    patch = model.patch_len  # 16
    max_patches = 64
    valid_patches = 3
    seq_len = patch * max_patches
    valid_len = patch * valid_patches

    signal = torch.linspace(1.0, float(valid_len), valid_len)
    x_zero = torch.zeros(1, 1, seq_len)
    x_large = torch.full((1, 1, seq_len), 1000.0)
    x_zero[0, 0, :valid_len] = signal
    x_large[0, 0, :valid_len] = signal

    input_mask = torch.zeros(1, seq_len, dtype=torch.bool)
    input_mask[:, :valid_len] = True

    emb_zero = model.obtain_embedding(x_zero, input_mask=input_mask)
    emb_large = model.obtain_embedding(x_large, input_mask=input_mask)
    emb_nomask = model.obtain_embedding(x_zero)

    print(f"checkpoint        = {ckpt}")
    print(f"d_model           = {model.d_model}")
    print(f"patch_len         = {model.patch_len}")
    print(f"num_layers        = {model.num_layers}")
    print(f"choose_layers     = {model.choose_layers}")
    print(f"embedding_shape   = {tuple(emb_zero.shape)}  (expect [1, 1, {max_patches}, {model.d_model}])")
    print(f"any_nan           = {bool(torch.isnan(emb_zero).any())}  (expect False)")

    valid_diff = (
        (emb_zero[:, :, :valid_patches] - emb_large[:, :, :valid_patches]).abs().max()
    )
    print(f"masked_valid_diff = {float(valid_diff):.3g}  (expect ~0: padding must not affect valid patches)")

    assert emb_zero.shape == (1, 1, max_patches, model.d_model)
    assert not torch.isnan(emb_zero).any()
    torch.testing.assert_close(
        emb_zero[:, :, :valid_patches], emb_large[:, :, :valid_patches], rtol=1e-4, atol=1e-4
    )
    print("\nOK: shape correct, NaN-free, and input_mask isolates valid patches from padding.")
