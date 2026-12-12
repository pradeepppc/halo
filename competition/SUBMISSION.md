# Optimization of Muse-Glimmer-30B LoRA SFT

- Track: `opt-meta`, partner track `modal`
- Category: `sft-step-time`
- Model: `meta-models/Muse-Glimmer-30B`, reference row `muse-glimmer-30b-sft-lora-1gpu`
- Base commit: `f46dfdbb0bd1217101ed308fd449485d0602d01e`
- Public fork branch: `opt-meta-sft` on `pradeepppc/halo`

## What changed and why

In Halo 1.3.1, `muse-glimmer-30b-sft-lora-1gpu` runs with `use_liger_kernel: false` and `gradient_checkpointing: true`. All 52 decoder layers therefore execute eager PyTorch for 208 Gemma-style centered RMSNorms and weightless norms, 52 SwiGLU MLPs, and a 202,048-vocabulary fp32 language-model head with `logit_scale=0.196` and `softcap=20.0`, followed by `F.cross_entropy`, `argmax`, and `entropy_from_logits` over the full logits tensor. At short and medium sequence lengths on a 180 GiB B200, full checkpointing also recomputes all 52 layers despite abundant free memory.

This submission adds a clean Muse Glimmer family optimization patch that activates during model preparation and SFT training while keeping loss math exact:

1. **Fused 202k-vocabulary linear cross-entropy** in `halo/models/families/muse_glimmer.py` and `halo/trainers/sft.py`. When `SFTTrainer` passes `skip_logits=True` during training, `_compute_fused_head_loss` invokes Halo's `fused_head_ce_sum` with `MuseHeadTransform` (`logit_scale=0.196`, `softcap=20.0`, fp32 accumulation, frozen head, and predicted tokens), removing the `[B, S, 202048]` fp32 logits allocation, `F.cross_entropy`, and `entropy_from_logits`. Direct callers without `skip_logits=True` keep exact upstream `.logits` behavior.
2. **Native fp32 `F.rms_norm`** in `halo/models/families/muse_glimmer.py`. Replaces eager `MuseGlimmerRMSNorm` and `MuseGlimmerTextCenteredRMSNorm` (`1 + w` scaling in fp32) with single-kernel `F.rms_norm`.
3. **Fused Triton SwiGLU** in `halo/models/families/muse_glimmer.py`. Replaces eager `act_fn(gate) * up` inside `MuseGlimmerTextMLP` with Halo's `GluCombine.silu()`, preserving all LoRA projections.
4. **Selective per-layer activation checkpointing bypass** in `halo/models/families/muse_glimmer.py`. On single-GPU CUDA, `_checkpoint_bypass_layer_count` estimates saved activations per layer and disables `gradient_checkpointing` on the first `k` layers that fit inside `min(0.55 * free_vram - 20 GiB, 0.45 * total_vram)`, restoring every layer flag in `finally` and keeping full checkpointing on at max-batch points.

## Headline result

Measured on Modal 1x NVIDIA B200 using `public.ecr.aws/whitecircle/halo:blackwell-1.3.1` and unmodified `scripts/benchmarks/reference/compare.py run` and `report` with 3 interleaved repeats per side and one discarded warm-up launch per side:

| Point (`muse-glimmer-30b-sft-lora-1gpu`) | Base `f46dfdbb` | Head `43a2cf11` | Speedup | Peak GiB (base / head) |
|---|---:|---:|---:|---:|
| `seq 1k, batch 1` | `2,953.6` | `4,570.6` | **`1.547x`** | `61.0 / 77.7` |
| `seq 1k, batch 32` | `4,109.1` | `5,280.4` | **`1.285x`** | `165.9 / 130.7` |
| `seq 2k, batch 1` | `3,644.0` | `5,947.2` | **`1.632x`** | `64.4 / 97.8` |
| `seq 2k, batch 16` | `4,092.5` | `5,239.1` | **`1.280x`** | `165.9 / 130.7` |
| `seq 4k, batch 1` | `3,950.9` | `5,660.2` | **`1.433x`** | `71.2 / 106.9` |
| `seq 4k, batch 8` | `4,058.6` | `5,163.4` | **`1.272x`** | `165.9 / 130.7` |
| `seq 8k, batch 1` | `4,097.0` | `5,214.7` | **`1.273x`** | `84.7 / 111.5` |
| `seq 8k, batch 4` | `4,188.4` | `5,100.9` | **`1.218x`** | `165.9 / 130.7` |
| `seq 16k, batch 1` | `4,133.2` | `5,074.3` | **`1.228x`** | `111.8 / 117.9` |
| `seq 16k, batch 2` | `4,149.5` | `5,016.3` | **`1.209x`** | `165.9 / 130.7` |
| `seq 32k, batch 1` | `4,007.1` | `4,845.9` | **`1.209x`** | `165.9 / 130.8` |
| **Geometric mean** | **`3,926.8 tok/s/GPU`** | **`5,180.4 tok/s/GPU`** | **`1.319x` (`+31.9%`)** | **`-35.2 GiB` on max batch** |

All seven reference checks passed on every point and repeat: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`. Optimizer update records matched base identically (`728 / 728` parameters across all 12 points), and CPU pytest across four Muse Glimmer and SFT suites passed (`33 passed, 0 failed`). Logs live under `competition/results/opt_meta_sft/`.

## Reproduce command

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --seq 4096 --batch 1
```

To run the full 12-point comparison against `base_commit`:

```bash
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu --base f46dfdbb0bd1217101ed308fd449485d0602d01e --repeats 3
```

## Platforms used

Modal 1x NVIDIA B200 and CPU16 containers running `public.ecr.aws/whitecircle/halo:blackwell-1.3.1` with persistent Volume `halo-runs` executed the CPU pytest suite, two 1-repeat previews, and the full 12-point 3-repeat `compare.py` sweep in about 4.1 B200 GPU-hours total.

## Reused work and limitations

- Builds on [whitecircle/halo](https://github.com/whitecircle/halo), `meta-models/Muse-Glimmer-30B`, and `HuggingFaceH4/ultrachat_200k`.
- Fused head cross-entropy runs during SFT training when `skip_logits=True` and labels are provided; direct callers requesting `.logits` are untouched. Selective per-layer activation checkpointing bypass runs only on single-GPU CUDA when estimated activations stay within free memory headroom, leaving full checkpointing on whenever memory is tight.

## Acknowledgment

- GitHub handle: `pradeepppc`
- Date: 2026-12-13
- Confirmed acceptance to the Halo Competition, Competition Terms, branch README, Dec 13 11:59 PM PT cutoff, `halo-competition` GitHub App installation, and public submission requirements.
