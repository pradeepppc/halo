"""CPU numerical parity and guardrail tests for Muse Glimmer fused patches."""

from __future__ import annotations

import pytest
import torch
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.families.muse_glimmer import (
    UPSTREAM_CAUSAL_LM_FORWARD,
    UPSTREAM_CENTERED_RMS_NORM_FORWARD,
    UPSTREAM_MLP_FORWARD,
    UPSTREAM_RMS_NORM_FORWARD,
    MuseGlimmerFusedOutput,
    _checkpoint_bypass_layer_count,
    _maybe_bypass_activation_checkpointing,
    apply_muse_glimmer_patches,
)
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import _record_loss_metrics
from tests.common.models import TINY_MUSE_GLIMMER_TEXT_CONFIG

pytestmark = pytest.mark.cpu


def _tiny_glimmer() -> MuseGlimmerForConditionalGeneration:
    torch.manual_seed(0)
    cfg = MuseGlimmerConfig(text_config=TINY_MUSE_GLIMMER_TEXT_CONFIG)
    cfg.text_config._attn_implementation = "eager"
    model = MuseGlimmerForConditionalGeneration(cfg)
    model.eval()
    return model


def test_muse_glimmer_rms_norm_parity_weighted_and_weightless() -> None:
    apply_muse_glimmer_patches()
    torch.manual_seed(1)
    model = _tiny_glimmer()
    layer = model.model.language_model.layers[0]

    # Weighted (1 + w) sandwich norm (MuseGlimmerTextCenteredRMSNorm)
    weighted = layer.input_layernorm
    with torch.no_grad():
        weighted.weight.normal_(0.0, 0.2)
    x = torch.randn(2, 8, weighted.weight.shape[0], dtype=torch.bfloat16)
    fused = weighted(x)
    eager = UPSTREAM_CENTERED_RMS_NORM_FORWARD(weighted, x)
    assert fused.dtype == eager.dtype == torch.bfloat16
    torch.testing.assert_close(fused, eager, atol=1e-2, rtol=1e-2)
    # Exact fp32 parity
    x32 = x.float()
    torch.testing.assert_close(weighted(x32), UPSTREAM_CENTERED_RMS_NORM_FORWARD(weighted, x32), atol=1e-6, rtol=1e-6)

    # Weightless QK norm
    qk_norm = layer.self_attn.qk_norm
    q = torch.randn(2, 4, 8, model.config.text_config.head_dim, dtype=torch.float32)
    torch.testing.assert_close(qk_norm(q), UPSTREAM_RMS_NORM_FORWARD(qk_norm, q), atol=1e-6, rtol=1e-6)


def test_muse_glimmer_mlp_parity() -> None:
    apply_muse_glimmer_patches()
    torch.manual_seed(2)
    model = _tiny_glimmer()
    mlp = model.model.language_model.layers[0].mlp
    x = torch.randn(2, 6, model.config.text_config.hidden_size, dtype=torch.float32)
    torch.testing.assert_close(mlp(x), UPSTREAM_MLP_FORWARD(mlp, x), atol=1e-6, rtol=1e-6)


def test_muse_glimmer_skip_logits_loss_and_accuracy_parity() -> None:
    apply_muse_glimmer_patches()
    torch.manual_seed(3)
    model = _tiny_glimmer()
    model.train()

    vocab = model.config.text_config.vocab_size
    input_ids = torch.randint(1, vocab, (2, 10))
    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    labels[:, :3] = LABEL_IGNORE_INDEX
    num_items = (labels[:, 1:] != LABEL_IGNORE_INDEX).sum()

    # Direct call without skip_logits must still return full logits identically to upstream.
    eager_out = UPSTREAM_CAUSAL_LM_FORWARD(
        model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        use_cache=False,
        num_items_in_batch=num_items,
    )
    direct_out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        use_cache=False,
        num_items_in_batch=num_items,
    )
    assert direct_out.logits is not None
    torch.testing.assert_close(direct_out.logits, eager_out.logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(direct_out.loss, eager_out.loss, atol=1e-5, rtol=1e-5)

    # skip_logits=True returns MuseGlimmerFusedOutput with logits=None, matching loss and token_accuracy.
    fused_out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        use_cache=False,
        skip_logits=True,
        num_items_in_batch=num_items,
    )
    assert isinstance(fused_out, MuseGlimmerFusedOutput)
    assert fused_out.logits is None
    assert fused_out.token_accuracy is not None
    torch.testing.assert_close(fused_out.loss, eager_out.loss, atol=1e-5, rtol=1e-5)

    shift_logits = eager_out.logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid = shift_labels != LABEL_IGNORE_INDEX
    expected_acc = ((shift_logits.argmax(dim=-1) == shift_labels) & valid).sum().float() / valid.sum()
    torch.testing.assert_close(fused_out.token_accuracy, expected_acc, atol=1e-6, rtol=1e-6)

    # Verify _record_loss_metrics consumes MuseGlimmerFusedOutput cleanly with logits=None.
    metrics = WorldMetrics()
    _record_loss_metrics(
        metrics,
        fused_out,
        {"input_ids": input_ids, "attention_mask": attention_mask},
        labels,
        cp_shard=None,
        training=True,
    )
    flushed = metrics.flush()
    assert "mean_token_accuracy" in flushed
    assert abs(flushed["mean_token_accuracy"] - float(expected_acc)) < 1e-5


def test_muse_glimmer_checkpoint_bypass_toggles_partial_and_full_layers(monkeypatch) -> None:
    model = _tiny_glimmer()
    model.train()
    model.gradient_checkpointing_enable()
    lm = model.model.language_model
    num_layers = len(lm.layers)
    assert num_layers >= 2

    # CPU device must never bypass checkpointing.
    assert _checkpoint_bypass_layer_count(lm, 16, torch.device("cpu")) == 0
    assert lm.gradient_checkpointing is True
    assert all(layer.gradient_checkpointing is True for layer in lm.layers)

    # Partial bypass: first k layers disabled, remaining layers + backbone stay checkpointed.
    k = num_layers // 2
    monkeypatch.setattr("halo.models.families.muse_glimmer._checkpoint_bypass_layer_count", lambda *a, **kw: k)
    with _maybe_bypass_activation_checkpointing(lm, 16, torch.device("cpu")):
        assert lm.gradient_checkpointing is True
        assert all(layer.gradient_checkpointing is False for layer in lm.layers[:k])
        assert all(layer.gradient_checkpointing is True for layer in lm.layers[k:])
    assert all(layer.gradient_checkpointing is True for layer in lm.layers)

    # Full bypass: all layers + backbone disabled and restored cleanly.
    monkeypatch.setattr("halo.models.families.muse_glimmer._checkpoint_bypass_layer_count", lambda *a, **kw: num_layers)
    with _maybe_bypass_activation_checkpointing(lm, 16, torch.device("cpu")):
        assert lm.gradient_checkpointing is False
        assert all(layer.gradient_checkpointing is False for layer in lm.layers)
    assert lm.gradient_checkpointing is True
    assert all(layer.gradient_checkpointing is True for layer in lm.layers)
