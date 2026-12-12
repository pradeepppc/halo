"""CPU parity tests for packed full-logits offline GRPO scoring, selective log-softmax, and Qwen3 native RMSNorm."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.kernels.selective_log_softmax import fast_selective_log_softmax
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer

pytestmark = pytest.mark.cpu


def _tiny_qwen3() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    cfg._attn_implementation = "eager"
    model = Qwen3ForCausalLM(cfg)
    model.eval()
    return model


def _stub_trainer(model: Qwen3ForCausalLM) -> OfflineGRPOTrainer:
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer.model = model
    trainer.accelerator = SimpleNamespace(unwrap_model=lambda m: m)
    trainer._use_chunked_grpo_logprobs = False
    trainer._pp_runner = None
    trainer._armed_completion_term = None
    trainer._armed_row_spans = None
    trainer._given_row_spans = None
    return trainer


def test_qwen3_dense_liger_spec_uses_native_rms_norm() -> None:
    qwen3_specs = [spec for spec in LIGER_FAMILY_SPECS if "qwen3" in spec.model_types]
    assert len(qwen3_specs) == 1
    spec = qwen3_specs[0]
    assert spec.rms_norm == ("Qwen3RMSNorm",)
    assert spec.rms_norm_kernel == "native"
    assert spec.delegates_to_upstream is True
    assert spec.upstream_off == ("rms_norm",)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fast_selective_log_softmax_forward_backward_parity(dtype: torch.dtype) -> None:
    torch.manual_seed(42)
    logits = torch.randn(7, 5, 64, dtype=dtype, requires_grad=True)
    logits_ref = logits.detach().clone().requires_grad_(True)
    index = torch.randint(0, 64, (7, 5))

    out = fast_selective_log_softmax(logits, index)
    out_ref = F.log_softmax(logits_ref, dim=-1).gather(-1, index.unsqueeze(-1)).squeeze(-1)

    assert out.dtype == dtype
    torch.testing.assert_close(out, out_ref, rtol=1e-5, atol=1e-5)

    grad_out = torch.randn_like(out)
    out.backward(grad_out)
    out_ref.backward(grad_out)
    torch.testing.assert_close(logits.grad, logits_ref.grad, rtol=1e-4, atol=1e-4)


def test_packed_full_logits_matches_padded_batch1_with_padding() -> None:
    model = _tiny_qwen3()
    trainer = _stub_trainer(model)
    assert trainer._can_pack_full_logits(model, batch_size=1, logits_to_keep=6, vision_inputs={})

    # Left-padded prompt (2 pads + 4 real) + right-padded completion (4 real + 2 pads)
    prompt_ids = torch.tensor([[0, 0, 5, 6, 7, 8]])
    prompt_mask = torch.tensor([[0, 0, 1, 1, 1, 1]])
    comp_ids = torch.tensor([[9, 10, 11, 12, 0, 0]])
    comp_mask = torch.tensor([[1, 1, 1, 1, 0, 0]])

    input_ids = torch.cat([prompt_ids, comp_ids], dim=1)
    attention_mask = torch.cat([prompt_mask, comp_mask], dim=1)
    logits_to_keep = comp_ids.size(1)

    packed_logps = trainer._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep, {})

    ref_logits = model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=logits_to_keep + 1).logits
    ref_logits = ref_logits[:, :-1, :][:, -logits_to_keep:]
    ref_logps = F.log_softmax(ref_logits, dim=-1).gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1)

    # Real completion positions must match bit-tightly; right-padded tail is zeroed by _completion_window.
    torch.testing.assert_close(packed_logps[:, :4], ref_logps[:, :4], rtol=1e-5, atol=1e-5)
    assert torch.all(packed_logps[:, 4:] == 0)


def test_can_pack_full_logits_guards_batch_gt_1_on_eager_and_vision() -> None:
    model = _tiny_qwen3()
    trainer = _stub_trainer(model)
    # Eager backend must NOT varlen-pack batch > 1.
    assert not trainer._can_pack_full_logits(model, batch_size=4, logits_to_keep=6, vision_inputs={})
    # Vision inputs must NOT pack.
    assert not trainer._can_pack_full_logits(
        model, batch_size=1, logits_to_keep=6, vision_inputs={"pixel_values": torch.zeros(1)}
    )
    # Flash backend enables batch > 1 packing.
    model.config._attn_implementation = "flash_attention_2"
    assert trainer._can_pack_full_logits(model, batch_size=4, logits_to_keep=6, vision_inputs={})


def test_unpadded_single_row_fast_path_matches_padded() -> None:
    model = _tiny_qwen3()
    trainer = _stub_trainer(model)
    trainer.data_collator = OfflineGRPODataCollatorWithPadding(pad_token_id=0)

    prompt_ids = torch.tensor([[5, 6, 7, 8]])
    comp_ids = torch.tensor([[9, 10, 11, 12]])
    input_ids = torch.cat([prompt_ids, comp_ids], dim=1)
    attention_mask = torch.ones_like(input_ids)
    logits_to_keep = comp_ids.size(1)

    fast_logps = trainer._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep, {})
    ref_logits = model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=logits_to_keep + 1).logits
    ref_logits = ref_logits[:, :-1, :][:, -logits_to_keep:]
    ref_logps = F.log_softmax(ref_logits, dim=-1).gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1)

    torch.testing.assert_close(fast_logps, ref_logps, rtol=1e-5, atol=1e-5)
    # CPU device must never bypass gradient checkpointing.
    assert not OfflineGRPOTrainer._activations_fit_in_vram(model.model, 16, torch.device("cpu"))


def test_maybe_bypass_activation_checkpointing_toggles_every_layer(monkeypatch) -> None:
    model = _tiny_qwen3()
    model.train()
    model.gradient_checkpointing_enable()
    backbone = model.model

    assert backbone.gradient_checkpointing is True
    assert all(layer.gradient_checkpointing is True for layer in backbone.layers)

    monkeypatch.setattr(OfflineGRPOTrainer, "_activations_fit_in_vram", staticmethod(lambda *a, **kw: True))
    with OfflineGRPOTrainer._maybe_bypass_activation_checkpointing(backbone, 16, torch.device("cpu")):
        assert backbone.gradient_checkpointing is False
        assert all(layer.gradient_checkpointing is False for layer in backbone.layers)

    assert backbone.gradient_checkpointing is True
    assert all(layer.gradient_checkpointing is True for layer in backbone.layers)
