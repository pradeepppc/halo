"""Fused kernels and memory-aware checkpoint bypass for Muse Glimmer (``muse_glimmer`` / ``muse_glimmer_text``).

Muse Glimmer's recipes run with ``use_liger_kernel: false`` because upstream Liger's applier was not validated on the
family. This module applies verified, fp32-accumulating fusions via ``apply_family_patches``:
1. Fused linear cross-entropy (``fused_head_ce_sum`` with ``MuseHeadTransform`` ``logit_scale`` + ``softcap``) when
   ``skip_logits=True`` is requested by ``DistributedSFTTrainer``, eliminating ``[B, S, 202048]`` fp32 logits,
   ``F.cross_entropy``, ``argmax``, and ``entropy_from_logits``.
2. Native ``F.rms_norm`` in fp32 for both Gemma-style ``(1 + w)`` sandwich norms and weightless QK/embed norms.
3. Halo's Triton ``GluCombine.silu()`` for ``MuseGlimmerTextMLP``.
4. Single-GPU VRAM-aware activation-checkpointing bypass across ``GradientCheckpointingLayer``s when saved
   activations fit comfortably in free VRAM (automatically keeping checkpointing active at long sequences / ``max``
   batches).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import ModelOutput
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.fused_glu import GluCombine, is_silu_activation
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger.cross_entropy import fused_head_ce_sum
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.head_transform import MuseHeadTransform
from halo.models.introspection.config_access import text_config
from halo.runtime.ranks import is_multi_rank_run

_SILU_COMBINE = GluCombine.silu()

# Upstream originals captured before apply_muse_glimmer_patches replaces them.
_RMS_NORM_CLS = getattr(modeling_muse_glimmer, "MuseGlimmerRMSNorm", None)
_CENTERED_RMS_NORM_CLS = getattr(modeling_muse_glimmer, "MuseGlimmerTextCenteredRMSNorm", None)
_MLP_CLS = getattr(modeling_muse_glimmer, "MuseGlimmerTextMLP", None) or getattr(
    modeling_muse_glimmer, "MuseGlimmerMLP", None
)
UPSTREAM_RMS_NORM_FORWARD = _RMS_NORM_CLS.forward if _RMS_NORM_CLS is not None else None
UPSTREAM_CENTERED_RMS_NORM_FORWARD = _CENTERED_RMS_NORM_CLS.forward if _CENTERED_RMS_NORM_CLS is not None else None
UPSTREAM_MLP_FORWARD = _MLP_CLS.forward if _MLP_CLS is not None else None
UPSTREAM_CAUSAL_LM_FORWARD = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration.forward


@dataclass
class MuseGlimmerFusedOutput(ModelOutput):
    """Minimal ModelOutput for ``skip_logits=True`` SFT steps: carries ``loss`` and ``token_accuracy`` with
    ``logits=None`` so ``DistributedSFTTrainer._record_loss_metrics`` skips ``argmax`` and ``entropy_from_logits``."""

    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    token_accuracy: torch.Tensor | None = None
    past_key_values: Any = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None


def _rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Native fused ``F.rms_norm`` in fp32 for ``MuseGlimmerRMSNorm`` (weightless or standard weight)."""
    eps = self.eps if hasattr(self, "eps") else self.variance_epsilon
    weight = getattr(self, "weight", None)
    if weight is None or not getattr(self, "with_scale", True):
        return F.rms_norm(x.float(), (x.shape[-1],), None, eps).type_as(x)
    return F.rms_norm(x.float(), (x.shape[-1],), weight.float(), eps).type_as(x)


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Native fused ``F.rms_norm`` in fp32 for Gemma-style ``(1 + w)`` ``MuseGlimmerTextCenteredRMSNorm``."""
    eps = self.eps if hasattr(self, "eps") else self.variance_epsilon
    return F.rms_norm(x.float(), (x.shape[-1],), 1.0 + self.weight.float(), eps).type_as(x)


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Fused Triton SwiGLU preserving all LoRA projections on ``gate_proj``, ``up_proj``, ``down_proj``."""
    is_silu = getattr(self, "_halo_is_silu", None)
    if is_silu is None:
        is_silu = is_silu_activation(self.act_fn)
        self._halo_is_silu = is_silu
    if is_silu:
        return self.down_proj(_SILU_COMBINE(self.gate_proj(x), self.up_proj(x)))
    return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def _checkpoint_bypass_layer_count(backbone: nn.Module, num_tokens: int, device: torch.device) -> int:
    """Number of decoder layers whose activation checkpointing can be safely bypassed on single-GPU CUDA.

    Calibrated to Muse Glimmer's bf16 saved-activation footprint (~(18*H + 4*I)*2 bytes/token/layer, ~332 KB/tok/layer
    on 30B) and includes PyTorch's cached-but-unallocated blocks so the count stays consistent across steps. Leaves
    >=45% of free VRAM + 20 GiB reserve so ``batch=max`` and long sequences never OOM."""
    if device.type != "cuda" or is_multi_rank_run() or num_tokens <= 0:
        return 0
    cfg = text_config(getattr(backbone, "config", None))
    num_layers = getattr(cfg, "num_hidden_layers", None)
    hidden_size = getattr(cfg, "hidden_size", None)
    intermediate_size = getattr(cfg, "intermediate_size", None) or (hidden_size * 4 if hidden_size else None)
    if not num_layers or not hidden_size or not intermediate_size:
        return 0
    bytes_per_layer = num_tokens * (18 * hidden_size + 4 * intermediate_size) * 2
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    cached_free = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
    torch_free = free_bytes + cached_free
    budget = min(int(torch_free * 0.55) - 20 * (1 << 30), int(total_bytes * 0.45))
    if budget < bytes_per_layer:
        return 0
    return min(int(num_layers), int(budget // bytes_per_layer))


@contextmanager
def _maybe_bypass_activation_checkpointing(backbone: nn.Module, num_tokens: int, device: torch.device):
    """Temporarily disables per-layer ``gradient_checkpointing`` on up to ``k`` decoder layers that fit in the VRAM
    budget, restoring every toggled module in ``finally``."""
    if not backbone.training:
        yield
        return
    bypass_k = _checkpoint_bypass_layer_count(backbone, num_tokens, device)
    if bypass_k <= 0:
        yield
        return
    layers = [m for m in getattr(backbone, "layers", ()) if getattr(m, "gradient_checkpointing", False)]
    if not layers:
        yield
        return
    toggled: list[nn.Module] = layers[:bypass_k]
    if bypass_k >= len(layers) and getattr(backbone, "gradient_checkpointing", False):
        toggled.append(backbone)
    for m in toggled:
        m.gradient_checkpointing = False
    try:
        yield
    finally:
        for m in toggled:
            m.gradient_checkpointing = True


def _can_use_fused_head(head: nn.Module) -> bool:
    """True when ``head`` is a plain bias-free ``nn.Linear`` (no PEFT tuner wrapped around ``lm_head``)."""
    return isinstance(head, nn.Linear) and type(head).forward is nn.Linear.forward and head.bias is None


def _compute_fused_head_loss(
    model: nn.Module,
    hidden_states: torch.Tensor,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    num_items_in_batch: torch.Tensor | int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact fp32 cross-entropy loss and token accuracy under ``MuseHeadTransform`` without materializing
    ``[B, S, V]`` logits on CUDA."""
    if shift_labels is not None:
        flat_hidden = hidden_states.contiguous().view(-1, hidden_states.size(-1))
        flat_targets = shift_labels.contiguous().view(-1)
    else:
        flat_hidden = hidden_states[:, :-1, :].contiguous().view(-1, hidden_states.size(-1))
        flat_targets = labels[:, 1:].contiguous().view(-1)

    head = model.lm_head
    transform = MuseHeadTransform.transform(model.config)
    if flat_hidden.is_cuda and _can_use_fused_head(head):
        loss_sum, predicted = fused_head_ce_sum(
            head,
            transform,
            flat_hidden,
            flat_targets,
            frozen_head=not head.weight.requires_grad,
        )
    else:
        logits = transform.project(head, flat_hidden).float()
        loss_sum = F.cross_entropy(logits, flat_targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum")
        with torch.no_grad():
            predicted = logits.argmax(dim=-1)

    valid = flat_targets != LABEL_IGNORE_INDEX
    valid_count = valid.sum().clamp(min=1)
    if num_items_in_batch is not None:
        denom = num_items_in_batch.to(loss_sum.device) if torch.is_tensor(num_items_in_batch) else num_items_in_batch
        loss = loss_sum / denom
    else:
        loss = loss_sum / valid_count

    with torch.no_grad():
        token_accuracy = ((predicted == flat_targets) & valid).sum().to(torch.float32) / valid_count
    return loss, token_accuracy


def _causal_lm_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    pixel_values: torch.FloatTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    past_key_values: Any = None,
    inputs_embeds: torch.FloatTensor | None = None,
    labels: torch.LongTensor | None = None,
    use_cache: bool | None = None,
    logits_to_keep: int | torch.Tensor = 0,
    skip_logits: bool | None = None,
    **kwargs,
):
    shift_labels = kwargs.pop("shift_labels", None)
    # Only activate the fused no-logits head when explicitly requested (DistributedSFTTrainer); direct callers
    # inspecting ``outputs.logits`` run the stock upstream forward unchanged.
    if not skip_logits or (labels is None and shift_labels is None):
        if shift_labels is not None:
            kwargs["shift_labels"] = shift_labels
        return UPSTREAM_CAUSAL_LM_FORWARD(
            self,
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            **kwargs,
        )

    num_items_in_batch = kwargs.pop("num_items_in_batch", None)
    kwargs.pop("return_token_accuracy", None)
    kwargs.pop("use_token_scaling", None)

    ref_tensor = input_ids if input_ids is not None else inputs_embeds
    num_tokens = int(ref_tensor.shape[0] * ref_tensor.shape[1]) if ref_tensor is not None else 0
    device = ref_tensor.device if ref_tensor is not None else next(self.parameters()).device
    lm_backbone = getattr(self.model, "language_model", self.model)

    with _maybe_bypass_activation_checkpointing(lm_backbone, num_tokens, device):
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

    hidden_states = outputs.last_hidden_state
    if isinstance(logits_to_keep, int) and logits_to_keep > 0:
        hidden_states = hidden_states[:, -logits_to_keep:, :]
    elif not isinstance(logits_to_keep, int):
        hidden_states = hidden_states[:, logits_to_keep, :]

    loss, token_accuracy = _compute_fused_head_loss(self, hidden_states, labels, shift_labels, num_items_in_batch)
    return MuseGlimmerFusedOutput(
        loss=loss,
        logits=None,
        token_accuracy=token_accuracy,
        past_key_values=getattr(outputs, "past_key_values", None),
        hidden_states=getattr(outputs, "hidden_states", None),
        attentions=getattr(outputs, "attentions", None),
    )


def apply_muse_glimmer_patches() -> None:
    """Idempotent family patch for Muse Glimmer (RMSNorm, SwiGLU, fused head CE under ``skip_logits=True``)."""
    if _RMS_NORM_CLS is not None and _RMS_NORM_CLS.forward is not _rms_norm_forward:
        patch_layer_forward(_RMS_NORM_CLS, _rms_norm_forward)

    if _CENTERED_RMS_NORM_CLS is not None and _CENTERED_RMS_NORM_CLS.forward is not _centered_rms_norm_forward:
        patch_layer_forward(_CENTERED_RMS_NORM_CLS, _centered_rms_norm_forward)

    if _MLP_CLS is not None and _MLP_CLS.forward is not _mlp_forward:
        patch_layer_forward(_MLP_CLS, _mlp_forward)

    lm_cls = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration
    if lm_cls.forward is not _causal_lm_forward:
        lm_cls.forward = _causal_lm_forward
        lm_cls._halo_supports_fused_skip_logits = True
