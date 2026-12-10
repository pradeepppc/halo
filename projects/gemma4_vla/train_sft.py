"""Halo 1.3.0 FSDP2 SFT trainer entrypoint for Gemma4ParallelActionModel across LIBERO suites."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch
from transformers import AutoProcessor, Trainer, TrainerCallback, TrainingArguments

from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.construction.ctor_slots import resolve_ctor_positions
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from projects.gemma4_vla.action_codec import ActionCodec
from projects.gemma4_vla.libero_data import (
    LiberoSpatialDataset,
    ParallelActionCollator,
    index_libero_spatial,
)
from projects.gemma4_vla.model import Gemma4ParallelActionModel

_CTOR_POSITIONS = resolve_ctor_positions(Trainer, "model", "args", "data_collator", "train_dataset")


class ParallelActionHaloTrainer(DistributedTrainerMixin, Trainer):
    """Halo DistributedTrainerMixin subclass for Gemma4ParallelActionModel SFT."""

    PP_REFUSAL = "ParallelActionHaloTrainer runs single-node DP/FSDP2 on Gemma 4 E2B"

    def __init__(self, *args: Any, codec: ActionCodec, **kwargs: Any) -> None:
        self.vla_codec = codec
        kwargs = self._init_distributed_config(kwargs, ctor_args=args, ctor_positions=_CTOR_POSITIONS)
        super().__init__(*args, **kwargs)
        self._configure_distributed_modes()
        # Accumulate detached 0-d GPU tensors to avoid per-microbatch `.item()` cudaStreamSynchronize stalls
        self._running_metrics: dict[str, list[torch.Tensor]] = {}

    def compute_loss(self, model, inputs, return_outputs: bool = False, num_items_in_batch=None):
        outputs = model(**inputs)
        for k, v in outputs.metrics.items():
            self._running_metrics.setdefault(k, []).append(v.detach())
        if return_outputs:
            return outputs.loss, outputs
        return outputs.loss

    def prediction_step(self, model, inputs, prediction_loss_only: bool, ignore_keys=None):
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            outputs = model(**inputs)
            for k, v in outputs.metrics.items():
                self._running_metrics.setdefault(f"eval_{k}", []).append(v.detach())
        return (outputs.loss.detach(), None, None)

    def log(self, logs: dict[str, float], *args: Any, **kwargs: Any) -> None:
        if self._running_metrics:
            for k, vals in list(self._running_metrics.items()):
                if vals:
                    mean_t = torch.stack(vals).float().mean()
                    logs[k] = round(float(mean_t.item()), 5)
            self._running_metrics.clear()
        super().log(logs, *args, **kwargs)

    def _save(self, output_dir: str | None = None, state_dict=None) -> None:
        out = Path(output_dir or self.args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        unwrapped = self.accelerator.unwrap_model(self.model) if hasattr(self, "accelerator") else self.model
        unwrapped.save_vla_checkpoint(out)
        self.vla_codec.save(out / "action_codec.json")


class VlaCheckpointCallback(TrainerCallback):
    """Persists Modal Volume on every save and mirrors the lowest eval_l1_exp checkpoint to `best/`."""

    def __init__(
        self,
        output_dir: Path,
        codec: ActionCodec,
        modal_volume_name: str = "",
    ) -> None:
        self.output_dir = output_dir
        self.codec = codec
        self.best_l1 = float("inf")
        self._volume = None
        if modal_volume_name:
            try:
                import modal

                self._volume = modal.Volume.from_name(modal_volume_name)
            except Exception as exc:
                print(f"[warn] Could not bind Modal volume {modal_volume_name!r}: {exc}", flush=True)

    def _commit(self) -> None:
        if self._volume is not None:
            self._volume.commit()
            print("[checkpoint] Committed Modal Volume.", flush=True)

    def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
        if model is None:
            return
        is_rank0 = state.is_world_process_zero
        is_best = False
        if is_rank0 and metrics:
            l1 = metrics.get("eval_l1_exp")
            if l1 is not None and float(l1) < self.best_l1:
                self.best_l1 = float(l1)
                is_best = True
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            device = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"
            flag = torch.tensor([1 if is_best else 0], dtype=torch.int64, device=device)
            torch.distributed.broadcast(flag, src=0)
            is_best = bool(flag.item())

        latest_dir = self.output_dir / "latest"
        best_dir = self.output_dir / "best"
        extra_dirs = [best_dir] if is_best else []
        unwrapped = model.module if hasattr(model, "module") else model
        unwrapped.save_vla_checkpoint(latest_dir, is_rank0=is_rank0, extra_out_dirs=extra_dirs)

        if is_rank0:
            self.codec.save(latest_dir / "action_codec.json")
            if is_best:
                self.codec.save(best_dir / "action_codec.json")
                (best_dir / "best_metrics.json").write_text(
                    json.dumps(
                        {
                            "step": state.global_step,
                            **{k: float(v) for k, v in (metrics or {}).items() if isinstance(v, (int, float))},
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                print(
                    f"[checkpoint] New best eval_l1_exp={self.best_l1:.5f} at step {state.global_step} -> {best_dir}",
                    flush=True,
                )
            else:
                print(f"[checkpoint] Saved latest VLA checkpoint at step {state.global_step} -> {latest_dir}", flush=True)
            self._commit()

    def on_save(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self._commit()


def _resolve_resume_path(output_dir: Path, resume_arg: str) -> str | None:
    if not resume_arg:
        return None
    if resume_arg != "auto":
        return resume_arg
    ckpts = sorted(
        (p for p in output_dir.glob("checkpoint-*") if p.is_dir() and p.name.split("-")[-1].isdigit()),
        key=lambda p: int(p.name.split("-")[-1]),
    )
    return str(ckpts[-1]) if ckpts else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Gemma4ParallelActionModel via Halo FSDP2 across LIBERO suites.")
    parser.add_argument("--model_id", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument(
        "--libero_dir",
        type=str,
        required=True,
        help="Path (or comma-separated paths) to LIBERO HDF5 directories, e.g. /outputs/libero_spatial,/outputs/libero_90",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=0, help="0 sets lora_alpha = 2 * lora_r")
    parser.add_argument("--unfreeze_vision_top_layers", type=int, default=0)
    parser.add_argument("--ce_sigma", type=float, default=1.0)
    parser.add_argument("--l1_weight", type=float, default=15.0)
    parser.add_argument("--random_crop", action="store_true")
    parser.add_argument("--no_gradient_checkpointing", action="store_true")
    parser.add_argument("--init_from_vla_checkpoint", type=Path, default=None)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--warmup_steps", type=int, default=50)
    parser.add_argument("--num_epochs", type=float, default=3.0)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--eval_steps", type=int, default=500)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--max_eval_samples", type=int, default=2000)
    parser.add_argument("--dataloader_num_workers", type=int, default=6)
    parser.add_argument("--resume_from_checkpoint", type=str, default="")
    parser.add_argument("--modal_volume_name", type=str, default="")
    parser.add_argument("--hub_repo", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    libero_dirs = [Path(p.strip()) for p in args.libero_dir.split(",") if p.strip()]
    print(f"Indexing LIBERO suites from {[str(d) for d in libero_dirs]} ...", flush=True)
    train_refs, val_refs, fitted_codec = index_libero_spatial(libero_dirs)
    if args.max_eval_samples > 0 and len(val_refs) > args.max_eval_samples:
        # Uniform stride keeps all tasks proportionally represented in val_refs
        stride = max(1, len(val_refs) // args.max_eval_samples)
        val_refs = val_refs[::stride][: args.max_eval_samples]
    print(f"Indexed {len(train_refs)} train frames and {len(val_refs)} held-out val frames.", flush=True)

    if args.init_from_vla_checkpoint is not None and (args.init_from_vla_checkpoint / "action_codec.json").exists():
        codec = ActionCodec.load(args.init_from_vla_checkpoint / "action_codec.json")
        print(f"Loaded existing ActionCodec from {args.init_from_vla_checkpoint / 'action_codec.json'}", flush=True)
    else:
        codec = fitted_codec

    if int(os.environ.get("RANK", "0")) == 0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        codec.save(args.output_dir / "action_codec.json")

    processor = AutoProcessor.from_pretrained(args.model_id, use_fast=True)
    train_ds = LiberoSpatialDataset(
        train_refs,
        codec,
        image_size=args.image_size,
        augment=True,
        random_crop=args.random_crop,
    )
    val_ds = LiberoSpatialDataset(val_refs, codec, image_size=args.image_size, augment=False)
    collator = ParallelActionCollator(processor)

    use_gc = not args.no_gradient_checkpointing
    lora_alpha = args.lora_alpha if args.lora_alpha > 0 else 2 * args.lora_r
    if args.init_from_vla_checkpoint is not None:
        print(f"Warm-starting Gemma4ParallelActionModel from {args.init_from_vla_checkpoint} (gc={use_gc})", flush=True)
        model = Gemma4ParallelActionModel.from_vla_checkpoint(
            args.init_from_vla_checkpoint,
            device="cpu",
            is_trainable=True,
        )
        model.ce_sigma = args.ce_sigma
        model.l1_weight = args.l1_weight
        if use_gc:
            model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for p in model.backbone.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    else:
        model = Gemma4ParallelActionModel(
            model_id=args.model_id,
            lora_r=args.lora_r,
            lora_alpha=lora_alpha,
            unfreeze_vision_top_layers=args.unfreeze_vision_top_layers,
            ce_sigma=args.ce_sigma,
            l1_weight=args.l1_weight,
            gradient_checkpointing=use_gc,
        )
    print("Trainable param summary:", json.dumps(model.trainable_param_summary()), flush=True)

    num_workers = max(0, args.dataloader_num_workers)
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=max(args.batch_size, 64),
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_steps,
        weight_decay=0.01,
        optim="adamw_torch_fused",
        num_train_epochs=args.num_epochs,
        max_steps=args.max_steps,
        bf16=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="no",
        dataloader_num_workers=num_workers,
        dataloader_persistent_workers=num_workers > 0,
        dataloader_prefetch_factor=4 if num_workers > 0 else None,
        dataloader_pin_memory=True,
        accelerator_config={"non_blocking": True},
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
    )

    ckpt_cb = VlaCheckpointCallback(
        output_dir=args.output_dir,
        codec=codec,
        modal_volume_name=args.modal_volume_name,
    )
    # Disable Halo's AdamWBF16 (whose fp32 LoRA fallback runs an eager ~5,000-kernel loop) so
    # PyTorch fused AdamW runs in 1-2 multi-tensor CUDA launches; defer FSDP grad sync across accum.
    parallelism_cfg = ParallelismConfig(
        bf16_optimizer=False,
        fsdp_reshard_after_backward=False,
        fsdp_defer_grad_sync=True,
    )
    trainer = ParallelActionHaloTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        parallelism_config=parallelism_cfg,
        callbacks=[ckpt_cb],
        codec=codec,
    )
    resume_path = _resolve_resume_path(args.output_dir, args.resume_from_checkpoint)
    if resume_path:
        print(f"Resuming Halo SFT from {resume_path}", flush=True)
    trainer.train(resume_from_checkpoint=resume_path)
    final_dir = args.output_dir / "final"
    unwrapped = trainer.accelerator.unwrap_model(trainer.model) if hasattr(trainer, "accelerator") else trainer.model
    is_rank0 = trainer.is_world_process_zero()
    unwrapped.save_vla_checkpoint(final_dir, is_rank0=is_rank0)
    if is_rank0:
        codec.save(final_dir / "action_codec.json")
        print(f"Saved final VLA checkpoint to {final_dir}", flush=True)

    if args.hub_repo and is_rank0:
        from huggingface_hub import HfApi

        upload_src = args.output_dir / "best" if (args.output_dir / "best").exists() else final_dir
        api = HfApi()
        api.create_repo(args.hub_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(folder_path=str(upload_src), repo_id=args.hub_repo, repo_type="model")
        print(f"Uploaded {upload_src} to https://huggingface.co/{args.hub_repo}", flush=True)


if __name__ == "__main__":
    main()
