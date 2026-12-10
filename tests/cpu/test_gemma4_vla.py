"""CPU unit tests for Gemma4ParallelActionModel codec, bidirectional masks, and base-VLM action parsing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from projects.gemma4_vla.action_codec import CHUNK_HORIZON, NUM_BINS, NUM_CONT_DOFS, ActionCodec, chunk_log_prob
from projects.gemma4_vla.eval_libero import _parse_base_vlm_action
from projects.gemma4_vla.model import _build_prefix_bidirectional_mask

pytestmark = pytest.mark.cpu


def test_action_codec_roundtrip_and_serialization(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    actions = rng.uniform(-0.8, 0.8, size=(512, 7)).astype(np.float32)
    actions[:, 6] = np.where(rng.random(512) > 0.5, 1.0, -1.0)
    proprios = rng.normal(0.0, 0.5, size=(512, 8)).astype(np.float32)

    codec = ActionCodec.fit(actions=actions, proprios=proprios)
    save_path = tmp_path / "action_codec.json"
    codec.save(save_path)
    loaded = ActionCodec.load(save_path)

    chunk = actions[:CHUNK_HORIZON]
    cont_norm, cont_bins, grip_cls = loaded.encode_chunk(chunk)
    assert cont_norm.shape == (CHUNK_HORIZON, NUM_CONT_DOFS)
    assert cont_bins.shape == (CHUNK_HORIZON, NUM_CONT_DOFS)
    assert grip_cls.shape == (CHUNK_HORIZON,)
    assert int(cont_bins.min()) >= 0 and int(cont_bins.max()) < NUM_BINS

    centers = loaded.bin_centers(torch.device("cpu"), torch.float32)
    recon = loaded.denormalize_cont(centers[torch.from_numpy(cont_bins)].numpy())
    # Quantization error over 256 bins should stay tightly bounded inside [-1, 1] normalized space
    np.testing.assert_allclose(recon, np.clip(chunk[:, :6], loaded.p1, loaded.p99), atol=0.02)


def test_chunk_log_prob_matches_manual_sum() -> None:
    torch.manual_seed(0)
    B = 3
    cont_logits = torch.randn(B, CHUNK_HORIZON, NUM_CONT_DOFS, NUM_BINS)
    grip_logits = torch.randn(B, CHUNK_HORIZON, 2)
    cont_bins = torch.randint(0, NUM_BINS, (B, CHUNK_HORIZON, NUM_CONT_DOFS))
    grip_cls = torch.randint(0, 2, (B, CHUNK_HORIZON))

    lp = chunk_log_prob(cont_logits, grip_logits, cont_bins, grip_cls)
    assert lp.shape == (B,)
    assert torch.all(lp < 0.0)

    manual_c = torch.log_softmax(cont_logits, dim=-1).gather(-1, cont_bins.unsqueeze(-1)).squeeze(-1).sum(dim=(1, 2))
    manual_g = torch.log_softmax(grip_logits, dim=-1).gather(-1, grip_cls.unsqueeze(-1)).squeeze(-1).sum(dim=1)
    torch.testing.assert_close(lp, manual_c + manual_g, atol=1e-5, rtol=1e-5)


def test_prefix_bidirectional_mask_blocks_future_prefix_allows_bidirectional_queries() -> None:
    prefix_mask = torch.tensor([[1, 1, 1, 0]], dtype=torch.long)  # 1 pad token at pos 3
    n_queries = 4
    mask = _build_prefix_bidirectional_mask(prefix_mask, num_queries=n_queries, dtype=torch.float32)
    assert mask.shape == (1, 1, 8, 8)
    # Prefix is causal: pos 0 cannot attend to pos 1, pos 2 can attend to pos 0
    assert mask[0, 0, 0, 1].item() < -1e4
    assert mask[0, 0, 2, 0].item() == 0.0
    # Action queries (pos 4..7) attend bidirectionally to each other AND to valid prefix tokens (0..2), not pad (3)
    assert mask[0, 0, 4, 7].item() == 0.0
    assert mask[0, 0, 7, 4].item() == 0.0
    assert mask[0, 0, 4, 2].item() == 0.0
    assert mask[0, 0, 4, 3].item() < -1e4
    # Prefix tokens cannot attend forward to action queries
    assert mask[0, 0, 2, 4].item() < -1e4


def test_parse_base_vlm_action() -> None:
    parsed = _parse_base_vlm_action("Action: [0.25, -0.5, 2.0, 0, 0.1, -0.1, 0.8]")
    np.testing.assert_allclose(parsed, [0.25, -0.5, 1.0, 0.0, 0.1, -0.1, 1.0], atol=1e-6)
    fallback = _parse_base_vlm_action("I cannot control the robot arm directly.")
    np.testing.assert_allclose(fallback, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], atol=1e-6)
