"""Halo 1.3.0 SFT trainer entrypoint for Gemma4ParallelActionModel on LIBERO-Spatial."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoProcessor, Trainer, TrainingArguments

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
        self._running_metrics: dict[str, list[float]] = {}

    def compute_loss(self, model, inputs, return_outputs: bool = False, num_items_in_batch=None):
        outputs = model(**inputs)
        for k, v in outputs.metrics.items():
            self._running_metrics.setdefault(k, []).append(float(v.item()))
        if return_outputs:
            return outputs.loss, outputs
        return outputs.loss

    def prediction_step(self, model, inputs, prediction_loss_only: bool, ignore_keys=None):
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            outputs = model(**inputs)
            for k, v in outputs.metrics.items():
                self._running_metrics.setdefault(f"eval_{k}", []).append(float(v.item()))
        return (outputs.loss.detach(), None, None)

    def log(self, logs: dict[str, float], *args: Any, **kwargs: Any) -> None:
        if self._running_metrics:
            for k, vals in list(self._running_metrics.items()):
                if vals:
                    logs[k] = round(sum(vals) / len(vals), 5)
            self._running_metrics.clear()
        super().log(logs, *args, **kwargs)

    def _save(self, output_dir: str | None = None, state_dict=None) -> None:
        out = Path(output_dir or self.args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        unwrapped = self.accelerator.unwrap_model(self.model) if hasattr(self, "accelerator") else self.model
        unwrapped.save_vla_checkpoint(out)
        self.vla_codec.save(out / "action_codec.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Gemma4ParallelActionModel via Halo on LIBERO-Spatial.")
    parser.add_argument("--model_id", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--libero_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--unfreeze_vision_top_layers", type=int, default=6)
    parser.add_argument("--ce_sigma", type=float, default=1.5)
    parser.add_argument("--l1_weight", type=float, default=5.0)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--num_epochs", type=float, default=3.0)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--eval_steps", type=int, default=250)
    parser.add_argument("--save_steps", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Indexing LIBERO-Spatial from {args.libero_dir} ...", flush=True)
    train_refs, val_refs, codec = index_libero_spatial(args.libero_dir)
    print(f"Indexed {len(train_refs)} train frames and {len(val_refs)} held-out val frames.", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    codec.save(args.output_dir / "action_codec.json")

    processor = AutoProcessor.from_pretrained(args.model_id)
    train_ds = LiberoSpatialDataset(train_refs, codec, image_size=args.image_size, augment=True)
    val_ds = LiberoSpatialDataset(val_refs, codec, image_size=args.image_size, augment=False)
    collator = ParallelActionCollator(processor)

    model = Gemma4ParallelActionModel(
        model_id=args.model_id,
        lora_r=args.lora_r,
        unfreeze_vision_top_layers=args.unfreeze_vision_top_layers,
        ce_sigma=args.ce_sigma,
        l1_weight=args.l1_weight,
        gradient_checkpointing=True,
    )
    print("Trainable param summary:", json.dumps(model.trainable_param_summary()), flush=True)

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        weight_decay=0.01,
        num_train_epochs=args.num_epochs,
        max_steps=args.max_steps,
        bf16=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        dataloader_num_workers=4,
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
    )

    trainer = ParallelActionHaloTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        parallelism_config=ParallelismConfig(),
        codec=codec,
    )
    trainer.train()
    trainer.save_model(str(args.output_dir / "final"))
    print(f"Saved final VLA checkpoint to {args.output_dir / 'final'}", flush=True)


if __name__ == "__main__":
    main()
