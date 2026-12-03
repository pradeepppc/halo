"""Train-only percentile action codec, Gaussian soft labels, and local-window decoder."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

NUM_CONT_DOFS = 6  # dx, dy, dz, droll, dpitch, dyaw
NUM_TOTAL_DOFS = 7  # + gripper
NUM_BINS = 256
CHUNK_HORIZON = 8


@dataclass
class ActionCodec:
    """Normalizes 6 continuous DoFs via train-only q01/q99 into 256 bins; gripper is binary."""

    q01: np.ndarray  # shape (6,)
    q99: np.ndarray  # shape (6,)
    proprio_mean: np.ndarray  # shape (P,)
    proprio_std: np.ndarray  # shape (P,)
    num_bins: int = NUM_BINS

    @classmethod
    def fit(cls, actions: np.ndarray, proprios: np.ndarray, num_bins: int = NUM_BINS) -> "ActionCodec":
        """Fit normalization stats strictly on training-split arrays."""
        cont = actions[:, :NUM_CONT_DOFS]
        q01 = np.percentile(cont, 1, axis=0).astype(np.float32)
        q99 = np.percentile(cont, 99, axis=0).astype(np.float32)
        # Guard against degenerate zero-range dimensions
        span = np.where((q99 - q01) < 1e-6, 1.0, q99 - q01)
        q99 = (q01 + span).astype(np.float32)

        p_mean = proprios.mean(axis=0).astype(np.float32)
        p_std = proprios.std(axis=0).astype(np.float32)
        p_std = np.where(p_std < 1e-6, 1.0, p_std).astype(np.float32)
        return cls(q01=q01, q99=q99, proprio_mean=p_mean, proprio_std=p_std, num_bins=num_bins)

    def normalize_proprio(self, proprio: np.ndarray) -> np.ndarray:
        return ((proprio - self.proprio_mean) / self.proprio_std).astype(np.float32)

    def normalize_cont(self, cont_actions: np.ndarray) -> np.ndarray:
        """Map continuous actions (..., 6) to [-1, 1] using q01/q99."""
        scaled = 2.0 * (cont_actions - self.q01) / (self.q99 - self.q01) - 1.0
        return np.clip(scaled, -1.0, 1.0).astype(np.float32)

    def denormalize_cont(self, norm_actions: np.ndarray) -> np.ndarray:
        """Map [-1, 1] continuous actions (..., 6) back to raw simulator scale."""
        return (0.5 * (norm_actions + 1.0) * (self.q99 - self.q01) + self.q01).astype(np.float32)

    def encode_chunk(self, raw_chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Encode raw chunk (H, 7) -> (cont_norm (H, 6), cont_bins (H, 6), gripper_cls (H,))."""
        cont_norm = self.normalize_cont(raw_chunk[:, :NUM_CONT_DOFS])
        cont_bins = np.rint((cont_norm + 1.0) * 0.5 * (self.num_bins - 1)).astype(np.int64)
        cont_bins = np.clip(cont_bins, 0, self.num_bins - 1)
        # LIBERO gripper: +1 = close, -1 = open -> class 1 for >= 0, class 0 for < 0
        gripper_cls = (raw_chunk[:, 6] >= 0.0).astype(np.int64)
        return cont_norm, cont_bins, gripper_cls

    def bin_centers(self, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.linspace(-1.0, 1.0, self.num_bins, device=device, dtype=dtype)

    def decode_logits(
        self,
        cont_logits: torch.Tensor,
        gripper_logits: torch.Tensor,
        mode: str = "local_exp",
        window_radius: int = 4,
    ) -> np.ndarray:
        """Decode (B, H, 6, 256) + (B, H, 2) logits into raw simulator actions (B, H, 7)."""
        probs = F.softmax(cont_logits.float(), dim=-1)  # (B, H, 6, 256)
        centers = self.bin_centers(cont_logits.device, torch.float32)  # (256,)

        if mode == "argmax":
            idx = probs.argmax(dim=-1)
            norm_cont = centers[idx]
        elif mode == "expected":
            norm_cont = (probs * centers).sum(dim=-1)
        elif mode == "local_exp":
            # Local-window expectation around argmax: sub-bin smooth without bimodal averaging
            peak = probs.argmax(dim=-1, keepdim=True)  # (B, H, 6, 1)
            bins = torch.arange(self.num_bins, device=probs.device).view(1, 1, 1, -1)
            mask = (bins - peak).abs() <= window_radius
            local_p = probs * mask.to(probs.dtype)
            local_p = local_p / local_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            norm_cont = (local_p * centers).sum(dim=-1)
        else:
            raise ValueError(f"Unknown decode mode: {mode!r}")

        norm_np = norm_cont.detach().cpu().numpy()
        raw_cont = self.denormalize_cont(norm_np)

        # Binary gripper: class 1 -> +1.0, class 0 -> -1.0
        grip_prob = F.softmax(gripper_logits.float(), dim=-1)[..., 1]
        raw_grip = np.where(grip_prob.detach().cpu().numpy() >= 0.5, 1.0, -1.0).astype(np.float32)[..., None]
        return np.concatenate([raw_cont, raw_grip], axis=-1)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "q01": self.q01.tolist(),
            "q99": self.q99.tolist(),
            "proprio_mean": self.proprio_mean.tolist(),
            "proprio_std": self.proprio_std.tolist(),
            "num_bins": self.num_bins,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ActionCodec":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            q01=np.array(data["q01"], dtype=np.float32),
            q99=np.array(data["q99"], dtype=np.float32),
            proprio_mean=np.array(data["proprio_mean"], dtype=np.float32),
            proprio_std=np.array(data["proprio_std"], dtype=np.float32),
            num_bins=int(data.get("num_bins", NUM_BINS)),
        )


def gaussian_soft_targets(
    bin_indices: torch.Tensor,
    num_bins: int = NUM_BINS,
    sigma: float = 1.5,
) -> torch.Tensor:
    """Build normalized Gaussian soft-label distributions over `num_bins` around `bin_indices`."""
    bins = torch.arange(num_bins, device=bin_indices.device, dtype=torch.float32)
    diff = bins - bin_indices.unsqueeze(-1).float()
    weights = torch.exp(-0.5 * (diff / sigma) ** 2)
    return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def sample_chunk_actions(
    cont_logits: torch.Tensor,
    gripper_logits: torch.Tensor,
    temperature: float = 0.35,
    top_k: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample smooth discrete action chunk (cont_bins, grip_cls) and exact chunk log-prob for GRPO."""
    scaled_cont = cont_logits.float() / max(temperature, 1e-4)
    if 0 < top_k < scaled_cont.size(-1):
        topk_vals, topk_idx = scaled_cont.topk(top_k, dim=-1)
        filtered = torch.full_like(scaled_cont, float("-inf"))
        filtered.scatter_(-1, topk_idx, topk_vals)
        sample_probs = F.softmax(filtered, dim=-1)
    else:
        sample_probs = F.softmax(scaled_cont, dim=-1)

    flat_p = sample_probs.reshape(-1, sample_probs.size(-1))
    cont_bins = torch.multinomial(flat_p, num_samples=1).view(cont_logits.shape[:-1])

    grip_probs = F.softmax(gripper_logits.float() / max(temperature, 1e-4), dim=-1)
    flat_g = grip_probs.reshape(-1, 2)
    grip_cls = torch.multinomial(flat_g, num_samples=1).view(gripper_logits.shape[:-1])

    log_prob = chunk_log_prob(cont_logits, gripper_logits, cont_bins, grip_cls)
    return cont_bins, grip_cls, log_prob


def chunk_log_prob(
    cont_logits: torch.Tensor,
    gripper_logits: torch.Tensor,
    cont_bins: torch.Tensor,
    grip_cls: torch.Tensor,
) -> torch.Tensor:
    """Compute exact factorized log-probability (B,) of an H=8 x 7-DoF discrete action chunk."""
    cont_lp = F.log_softmax(cont_logits.float(), dim=-1)
    taken_cont = cont_lp.gather(-1, cont_bins.unsqueeze(-1)).squeeze(-1)  # (B, H, 6)
    grip_lp = F.log_softmax(gripper_logits.float(), dim=-1)
    taken_grip = grip_lp.gather(-1, grip_cls.unsqueeze(-1)).squeeze(-1)  # (B, H)
    return taken_cont.sum(dim=(-2, -1)) + taken_grip.sum(dim=-1)
