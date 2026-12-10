"""PyTorch Gemma4ParallelActionModel for Halo 1.3.0 FSDP2 SFT & Online GRPO across LIBERO suites.

Architecture:
  1. Frozen bf16 Gemma 4 E2B backbone and SigLIP vision tower (`unfreeze_vision_top_layers=0` default)
     with LoRA adapters (`lora_r=32`) on text attention/MLP projections and multimodal projector.
  2. Bidirectional attention among the 56 learned action-query tokens (H=8 x 7 DoF) while keeping
     causal/prefix attention to dual-camera image + instruction + 8-D proprioception tokens.
  3. 6 separate per-DoF 256-bin heads (dx, dy, dz, droll, dpitch, dyaw) trained with Gaussian
     soft-label CE (sigma=1.0) + expected-value L1 (weight=15.0), plus a dedicated binary gripper head.
  4. Compact ~203 MB checkpoint format at lora_r=32 (185 MB LoRA adapter + 18 MB action heads/queries/proprio).
"""

from __future__ import annotations

from dataclasses import dataclass
import contextlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

from peft import LoraConfig, PeftModel, get_peft_model
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForImageTextToText

from projects.gemma4_vla.action_codec import (
    CHUNK_HORIZON,
    NUM_BINS,
    NUM_CONT_DOFS,
    NUM_TOTAL_DOFS,
    gaussian_soft_targets,
)


@dataclass
class ParallelActionOutput:
    loss: torch.Tensor | None
    cont_logits: torch.Tensor      # (B, H, 6, 256)
    gripper_logits: torch.Tensor   # (B, H, 2)
    metrics: dict[str, torch.Tensor]


def _resolve_lora_target_modules(
    base_model: nn.Module,
    unfreeze_vision_top_layers: int = 6,
) -> list[str]:
    """Select exact module paths for LLM layers, multimodal projector, and top-N vision layers."""
    targets: list[str] = []

    # Discover max vision layer index so we adapt only the top N layers
    vision_layer_indices: set[int] = set()
    for name, mod in base_model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if "vision" in name and ".layers." in name:
            after = name.split(".layers.", 1)[1]
            idx_str = after.split(".", 1)[0]
            if idx_str.isdigit():
                vision_layer_indices.add(int(idx_str))

    top_vision_cutoff = (
        (max(vision_layer_indices) - unfreeze_vision_top_layers + 1)
        if (vision_layer_indices and unfreeze_vision_top_layers > 0)
        else 10**9
    )

    llm_proj_suffixes = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

    for name, mod in base_model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        leaf = name.rsplit(".", 1)[-1]

        # 1. Vision-to-LLM multimodal projector (e.g., multi_modal_projector / mm_input_projection)
        if "multi_modal_projector" in name or "mm_input_projection" in name or "embed_vision" in name:
            targets.append(name)
            continue

        # 2. Top-N vision encoder layers (spatial precision for tabletop bowls/rims).
        # Gemma 4 wraps vision projections in Gemma4ClippableLinear whose inner nn.Linear is `.linear`.
        if "vision" in name and ".layers." in name:
            idx_str = name.split(".layers.", 1)[1].split(".", 1)[0]
            parts = name.split(".")
            if idx_str.isdigit() and int(idx_str) >= top_vision_cutoff and any(s in parts for s in llm_proj_suffixes):
                targets.append(name)
            continue

        # 3. All language-model decoder layers (skip audio tower if present)
        if "audio" in name or "vision" in name:
            continue
        if ".layers." in name and leaf in llm_proj_suffixes:
            targets.append(name)

    return targets


def _build_prefix_bidirectional_mask(
    prefix_mask: torch.Tensor,
    num_queries: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build 4D additive attention mask (B, 1, L_tot, L_tot):
    - Prefix tokens attend causally to valid prefix tokens.
    - All `num_queries` action queries attend to all valid prefix tokens AND bidirectionally to each other.
    """
    bsz, prefix_len = prefix_mask.shape
    total_len = prefix_len + num_queries
    device = prefix_mask.device

    # Allow matrix: True = can attend
    allow = torch.zeros((bsz, total_len, total_len), dtype=torch.bool, device=device)

    # Causal within prefix
    causal_prefix = torch.tril(torch.ones((prefix_len, prefix_len), dtype=torch.bool, device=device))
    valid_key_prefix = prefix_mask.bool().unsqueeze(1)  # (B, 1, prefix_len)
    allow[:, :prefix_len, :prefix_len] = causal_prefix.unsqueeze(0) & valid_key_prefix

    # Action queries attend to all valid prefix tokens AND bidirectionally to all action queries
    allow[:, prefix_len:, :prefix_len] = valid_key_prefix.expand(bsz, num_queries, prefix_len)
    allow[:, prefix_len:, prefix_len:] = True

    neg_inf = torch.finfo(dtype).min
    mask_4d = torch.where(allow, torch.zeros((), dtype=dtype, device=device), torch.full((), neg_inf, dtype=dtype, device=device))
    return mask_4d.unsqueeze(1)


class Gemma4ParallelActionModel(nn.Module):
    """Single-forward-pass H=8 x 7-DoF parallel action model on top of Gemma 4 E2B IT."""

    def __init__(
        self,
        model_id: str = "google/gemma-4-E2B-it",
        proprio_dim: int = 8,
        horizon: int = CHUNK_HORIZON,
        num_bins: int = NUM_BINS,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        unfreeze_vision_top_layers: int = 6,
        ce_sigma: float = 1.5,
        l1_weight: float = 5.0,
        gripper_weight: float = 1.0,
        gradient_checkpointing: bool = True,
        init_lora: bool = True,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.proprio_dim = proprio_dim
        self.horizon = horizon
        self.num_bins = num_bins
        self.num_queries = horizon * NUM_TOTAL_DOFS
        self.ce_sigma = ce_sigma
        self.l1_weight = l1_weight
        self.gripper_weight = gripper_weight
        self.unfreeze_vision_top_layers = unfreeze_vision_top_layers

        cfg = AutoConfig.from_pretrained(model_id)
        if getattr(cfg, "audio_config", None) is not None:
            cfg.audio_config._attn_implementation = "eager"
        if getattr(cfg, "text_config", None) is not None:
            cfg.text_config._attn_implementation = "sdpa"
        if getattr(cfg, "vision_config", None) is not None:
            cfg.vision_config._attn_implementation = "sdpa"

        # Enable Halo's verified Gemma 4 fused kernels (native F.rms_norm + Triton GeGLU; 100% LoRA-safe).
        # Fail loud on CUDA unless HALO_ALLOW_NO_LIGER=1 is explicitly set.
        if torch.cuda.is_available() and os.environ.get("HALO_ALLOW_NO_LIGER", "0") != "1":
            from halo.model_loading.liger.dispatch import apply_liger_kernel

            applied = apply_liger_kernel(
                cfg,
                liger_kernel_config={
                    "rms_norm": True,
                    "geglu": True,
                    "cross_entropy": False,
                    "fused_linear_cross_entropy": False,
                },
            )
            if not applied:
                raise RuntimeError("Halo Gemma 4 Liger kernels did not apply on CUDA.")
            print(f"Applied Halo Liger kernels for Gemma 4: {applied}", flush=True)

        base = AutoModelForImageTextToText.from_pretrained(
            model_id,
            config=cfg,
            torch_dtype=torch.bfloat16,
        )
        base.requires_grad_(False)

        if init_lora:
            target_modules = _resolve_lora_target_modules(
                base, unfreeze_vision_top_layers=unfreeze_vision_top_layers
            )
            if not target_modules:
                raise RuntimeError(f"Found no LoRA target modules in {model_id}")

            n_vis = sum(1 for t in target_modules if "vision" in t and ".layers." in t)
            n_proj = sum(1 for t in target_modules if "multi_modal_projector" in t or "mm_input_projection" in t or "embed_vision" in t)
            n_llm = len(target_modules) - n_vis - n_proj
            print(f"LoRA targets matched: vision={n_vis}, projector={n_proj}, llm={n_llm}", flush=True)

            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                bias="none",
                target_modules=target_modules,
            )
            self.backbone = get_peft_model(base, lora_cfg)
        else:
            self.backbone = base

        if gradient_checkpointing:
            self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        # Keep LoRA adapter parameters in fp32 for optimizer stability
        for p in self.backbone.parameters():
            if p.requires_grad:
                p.data = p.data.float()

        text_cfg = getattr(base.config, "text_config", base.config)
        self.hidden_size = int(text_cfg.hidden_size)
        self.config = base.config

        # Continuous proprioception token projector (fp32)
        self.proprio_proj = nn.Sequential(
            nn.Linear(proprio_dim, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )

        # 56 learned action-query embeddings (H=8 x 7 DoF) in fp32
        self.action_queries = nn.Parameter(torch.randn(1, self.num_queries, self.hidden_size) * 0.02)
        self.action_norm = nn.LayerNorm(self.hidden_size)

        # 6 separate per-DoF 256-bin heads + 1 dedicated binary gripper head (fp32)
        self.cont_heads = nn.ModuleList([nn.Linear(self.hidden_size, num_bins) for _ in range(NUM_CONT_DOFS)])
        self.gripper_head = nn.Linear(self.hidden_size, 2)

        self.register_buffer("bin_centers", torch.linspace(-1.0, 1.0, num_bins, dtype=torch.float32), persistent=False)
        self._soft_target_sigma: float | None = None
        self._soft_target_table: torch.Tensor | None = None

    def _get_soft_target_table(self, device: torch.device) -> torch.Tensor:
        if (
            self._soft_target_table is None
            or self._soft_target_sigma != self.ce_sigma
            or self._soft_target_table.device != device
        ):
            idx = torch.arange(self.num_bins, device=device, dtype=torch.long)
            self._soft_target_table = gaussian_soft_targets(idx, num_bins=self.num_bins, sigma=self.ce_sigma)
            self._soft_target_sigma = self.ce_sigma
        return self._soft_target_table

    def _get_inner_model(self) -> nn.Module:
        """Unwrap PeftModel to access Gemma4's multimodal `.model` (embedding + vision + language)."""
        base = self.backbone.get_base_model() if hasattr(self.backbone, "get_base_model") else self.backbone
        return base

    def _encode_multimodal_prefix(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
        image_position_ids: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build multimodal prefix embeddings (text + fused vision tokens)."""
        base = self._get_inner_model()
        inner = base.model
        inputs_embeds = inner.get_input_embeddings()(input_ids)

        if pixel_values is not None and hasattr(inner, "get_image_features"):
            if image_position_ids is not None:
                img_out = inner.get_image_features(pixel_values, image_position_ids)
            elif image_grid_thw is not None:
                img_out = inner.get_image_features(pixel_values, image_grid_thw=image_grid_thw)
            else:
                img_out = inner.get_image_features(pixel_values)

            # Gemma4Model.get_image_features returns BaseModelOutputWithPooling whose pooler_output is a tuple of tensors
            if hasattr(img_out, "pooler_output") and img_out.pooler_output is not None:
                img_feats = img_out.pooler_output
            elif hasattr(img_out, "last_hidden_state"):
                img_feats = img_out.last_hidden_state
            else:
                img_feats = img_out

            if isinstance(img_feats, (tuple, list)):
                img_feats = torch.cat([f.reshape(-1, f.shape[-1]) for f in img_feats], dim=0)
            else:
                img_feats = img_feats.reshape(-1, img_feats.shape[-1])

            img_feats = img_feats.to(inputs_embeds.device, inputs_embeds.dtype)
            image_token_id = getattr(base.config, "image_token_id", None) or getattr(
                base.config, "image_token_index", None
            )
            if image_token_id is not None:
                img_mask = (input_ids == image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
                inputs_embeds = inputs_embeds.masked_scatter(img_mask, img_feats)

        return inputs_embeds, attention_mask

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        proprio: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
        image_position_ids: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        cont_norm: torch.Tensor | None = None,
        cont_bins: torch.Tensor | None = None,
        gripper_cls: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> ParallelActionOutput:
        use_bf16_amp = input_ids.is_cuda
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if use_bf16_amp
            else contextlib.nullcontext()
        )
        with amp_ctx:
            inputs_embeds, prefix_mask = self._encode_multimodal_prefix(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_position_ids=image_position_ids,
                image_grid_thw=image_grid_thw,
            )
            bsz = inputs_embeds.size(0)
            embed_dtype = inputs_embeds.dtype

            # Append 1 proprioception token + 56 learned action-query tokens (match FSDP2 param dtype)
            proprio_dtype = self.proprio_proj[0].weight.dtype
            proprio_tok = self.proprio_proj(proprio.to(proprio_dtype)).to(embed_dtype).unsqueeze(1)  # (B, 1, D)
            queries = self.action_queries.to(embed_dtype).expand(bsz, -1, -1)  # (B, 56, D)

            full_embeds = torch.cat([inputs_embeds, proprio_tok, queries], dim=1)
            one_mask = torch.ones((bsz, 1), dtype=prefix_mask.dtype, device=prefix_mask.device)
            full_prefix_mask = torch.cat([prefix_mask, one_mask], dim=1)

            mask_4d = _build_prefix_bidirectional_mask(
                full_prefix_mask,
                num_queries=self.num_queries,
                dtype=embed_dtype,
            )

            # Forward through Gemma 4's language model backbone.
            # Gemma 4 E2B uses Per-Layer Embeddings (PLE): compute frozen per_layer_inputs under no_grad()
            # and pad with zeros for the 1+56 continuous proprio/action-query tokens so Transformers never
            # attempts an O(V) reverse-lookup from inputs_embeds.
            base = self._get_inner_model()
            lang_model = getattr(base.model, "language_model", base.model)
            per_layer_inputs = None
            if hasattr(lang_model, "get_per_layer_inputs") and getattr(lang_model.config, "hidden_size_per_layer_input", 0):
                with torch.no_grad():
                    prefix_ple = lang_model.get_per_layer_inputs(input_ids, None)
                    extra_ple = torch.zeros(
                        (bsz, 1 + self.num_queries, prefix_ple.shape[2], prefix_ple.shape[3]),
                        dtype=prefix_ple.dtype,
                        device=prefix_ple.device,
                    )
                    per_layer_inputs = torch.cat([prefix_ple, extra_ple], dim=1)

            lang_kwargs: dict[str, Any] = {
                "inputs_embeds": full_embeds,
                "attention_mask": mask_4d,
                "use_cache": False,
                "return_dict": True,
            }
            if per_layer_inputs is not None:
                lang_kwargs["per_layer_inputs"] = per_layer_inputs
            outputs = lang_model(**lang_kwargs)

        head_dtype = self.action_norm.weight.dtype
        action_hidden = self.action_norm(outputs.last_hidden_state[:, -self.num_queries :, :].to(head_dtype))
        action_hidden = action_hidden.view(bsz, self.horizon, NUM_TOTAL_DOFS, self.hidden_size)

        cont_logits = torch.stack(
            [self.cont_heads[d](action_hidden[:, :, d, :]) for d in range(NUM_CONT_DOFS)],
            dim=2,
        ).float()  # (B, H, 6, 256) in fp32 for stable softmax/CE
        gripper_logits = self.gripper_head(action_hidden[:, :, 6, :]).float()  # (B, H, 2)

        loss: torch.Tensor | None = None
        metrics: dict[str, torch.Tensor] = {}

        if cont_bins is not None and cont_norm is not None and gripper_cls is not None:
            # 1. Exact 1-hot CE (ce_sigma <= 0) or precomputed Gaussian soft-label CE (ce_sigma > 0)
            log_probs = F.log_softmax(cont_logits, dim=-1)
            if self.ce_sigma <= 0.0:
                ce_loss = F.nll_loss(log_probs.reshape(-1, self.num_bins), cont_bins.reshape(-1))
            else:
                soft_targets = self._get_soft_target_table(cont_bins.device)[cont_bins]
                ce_loss = -(soft_targets * log_probs).sum(dim=-1).mean()

            # 2. Differentiable expected-value L1 loss
            probs = log_probs.exp()
            centers = self.bin_centers.to(probs.device)
            exp_val = (probs * centers).sum(dim=-1)  # (B, H, 6)
            l1_exp = F.l1_loss(exp_val, cont_norm.float())

            # 3. Dedicated binary CE for gripper DoF
            grip_loss = F.cross_entropy(gripper_logits.reshape(-1, 2), gripper_cls.reshape(-1))

            loss = ce_loss + self.l1_weight * l1_exp + self.gripper_weight * grip_loss

            with torch.no_grad():
                pred_bins = cont_logits.argmax(dim=-1)
                exact_acc = (pred_bins == cont_bins).float().mean()
                l1_argmax = F.l1_loss(centers[pred_bins], cont_norm.float())
                grip_acc = (gripper_logits.argmax(dim=-1) == gripper_cls).float().mean()
                metrics = {
                    "ce_loss": ce_loss.detach(),
                    "l1_exp": l1_exp.detach(),
                    "l1_argmax": l1_argmax.detach(),
                    "exact_bin_acc": exact_acc.detach(),
                    "gripper_acc": grip_acc.detach(),
                }

        return ParallelActionOutput(
            loss=loss,
            cont_logits=cont_logits,
            gripper_logits=gripper_logits,
            metrics=metrics,
        )

    def trainable_param_summary(self) -> dict[str, int]:
        lora_params = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        head_params = (
            sum(p.numel() for p in self.proprio_proj.parameters())
            + self.action_queries.numel()
            + sum(p.numel() for p in self.action_norm.parameters())
            + sum(p.numel() for p in self.cont_heads.parameters())
            + sum(p.numel() for p in self.gripper_head.parameters())
        )
        return {"lora_params": lora_params, "head_params": head_params, "total_trainable": lora_params + head_params}

    @staticmethod
    def _to_full_cpu(t: torch.Tensor) -> torch.Tensor:
        if hasattr(t, "full_tensor"):
            t = t.full_tensor()
        return t.detach().cpu()

    def save_vla_checkpoint(
        self,
        out_dir: Path,
        is_rank0: bool = True,
        extra_out_dirs: list[Path] | None = None,
    ) -> None:
        """Save compact adapter + action heads checkpoint (LoRA adapter + action heads/queries/proprio).

        FSDP2-safe: ALL ranks must call this together so DTensor `full_tensor()` collectives
        complete without deadlocking; only rank 0 writes files (staged on local NVMe first).
        """
        lora_sd: dict[str, torch.Tensor] = {}
        for name, param in self.backbone.named_parameters():
            if param.requires_grad:
                lora_sd[name] = self._to_full_cpu(param)

        heads_payload = {
            "proprio_proj": {k: self._to_full_cpu(v) for k, v in self.proprio_proj.state_dict().items()},
            "action_queries": self._to_full_cpu(self.action_queries),
            "action_norm": {k: self._to_full_cpu(v) for k, v in self.action_norm.state_dict().items()},
            "cont_heads": {k: self._to_full_cpu(v) for k, v in self.cont_heads.state_dict().items()},
            "gripper_head": {k: self._to_full_cpu(v) for k, v in self.gripper_head.state_dict().items()},
        }

        if is_rank0:
            with tempfile.TemporaryDirectory(prefix="vla_ckpt_") as tmp_str:
                tmp_dir = Path(tmp_str)
                self.backbone.save_pretrained(tmp_dir / "lora_adapter", state_dict=lora_sd)
                torch.save(heads_payload, tmp_dir / "action_heads.pt")
                meta = {
                    "model_id": self.model_id,
                    "proprio_dim": self.proprio_dim,
                    "horizon": self.horizon,
                    "num_bins": self.num_bins,
                    "unfreeze_vision_top_layers": self.unfreeze_vision_top_layers,
                }
                (tmp_dir / "vla_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
                targets = [out_dir, *(extra_out_dirs or [])]
                for dst in targets:
                    dst.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(tmp_dir, dst, dirs_exist_ok=True)

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()

    @classmethod
    def from_vla_checkpoint(
        cls,
        ckpt_dir: Path,
        device: str | torch.device = "cuda",
        is_trainable: bool = False,
    ) -> "Gemma4ParallelActionModel":
        meta = json.loads((ckpt_dir / "vla_meta.json").read_text(encoding="utf-8"))
        model = cls(
            model_id=meta["model_id"],
            proprio_dim=meta["proprio_dim"],
            horizon=meta["horizon"],
            num_bins=meta["num_bins"],
            unfreeze_vision_top_layers=meta.get("unfreeze_vision_top_layers", 6),
            gradient_checkpointing=False,
            init_lora=False,
        )
        model.backbone = PeftModel.from_pretrained(
            model.backbone,
            ckpt_dir / "lora_adapter",
            is_trainable=is_trainable,
        )
        state = torch.load(ckpt_dir / "action_heads.pt", map_location="cpu", weights_only=True)
        model.proprio_proj.load_state_dict(state["proprio_proj"])
        model.action_queries.data.copy_(state["action_queries"])
        model.action_norm.load_state_dict(state["action_norm"])
        model.cont_heads.load_state_dict(state["cont_heads"])
        model.gripper_head.load_state_dict(state["gripper_head"])
        return model.to(device)
