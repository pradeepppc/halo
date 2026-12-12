# Optimization of Offline GRPO on Qwen3-4B

- Track: `opt-hf`, partner track `modal`
- Category: `other`
- Model: `Qwen/Qwen3-4B-Instruct-2507`, reference row `qwen3-4b-offline-grpo-1gpu`
- Base commit: `f46dfdbb0bd1217101ed308fd449485d0602d01e`
- Public fork branch: `opt-hf-grpo` on `pradeepppc/halo`

## What changed and why

On `qwen3-4b-offline-grpo-1gpu`, Halo 1.3.1 runs full-logits offline GRPO over variable-length UltraFeedback completions with `gradient_checkpointing: true`. At `batch=8`, left-padded prompts and right-padded completions push roughly 40 to 50 percent padding tokens through all 36 decoder layers, the 151,936-vocab `lm_head`, and `selective_log_softmax`. At `batch=1`, the 4B model uses only 31.4 GiB on a 180 GiB B200 yet still recomputes all 36 layers during backward while running upstream `LigerRMSNorm` across 145 norms per step.

This submission applies four general optimizations while keeping training math identical:

1. **Unpadded varlen packing and completion-only projection** in `halo/trainers/grpo/offline/trainer.py`. For `batch > 1` on text-only causal models with FlashAttention, `_packed_full_logits_impl` packs real tokens into a single unpadded sequence using Halo's `build_packed_rows` and `_packed_hidden_state`, then projects only real completion hidden states through `lm_head`. For unpadded `batch == 1`, a zero-sync direct slice avoids packing overhead and host synchronization.
2. **Fused Triton `selective_log_softmax`** in `halo/kernels/selective_log_softmax.py`. Computes online fp32 log-sum-exp over bf16 logits, saves only `[N]` fp32 log-sum-exp values for backward, and avoids materializing `[N, V]` intermediate log-softmax tensors while matching PyTorch bf16 arithmetic.
3. **Dense Qwen3 native RMSNorm** in `halo/model_loading/liger/family_specs.py`. Adds a dense `qwen3` `LigerFamilySpec` with `rms_norm_kernel="native"`, routing all 145 `Qwen3RMSNorm` modules to `F.rms_norm`.
4. **VRAM-aware per-layer activation checkpointing bypass** in `halo/trainers/grpo/offline/trainer.py`. On single-GPU CUDA, when estimated saved activations stay below 45 percent of free VRAM and 35 percent of total VRAM, `_maybe_bypass_activation_checkpointing` temporarily clears `gradient_checkpointing` across `backbone` and every `GradientCheckpointingLayer` in a `try/finally` block, restoring all flags immediately afterward.

## Headline result

Measured on Modal 1x NVIDIA B200 using `public.ecr.aws/whitecircle/halo:blackwell-1.3.1` and unmodified `scripts/benchmarks/reference/compare.py run` and `report` with 3 interleaved repeats per side and one discarded warm-up launch per side:

| Point (`qwen3-4b-offline-grpo-1gpu`) | Base `f46dfdbb` | Head `c35690fd` | Speedup | Peak GiB (base/head) |
|---|---:|---:|---:|---:|
| `seq 6k, batch 1` | `5.28 samples/s/GPU` | `9.64 samples/s/GPU` | **`1.827x`** | `31.4 / 31.4` |
| `seq 6k, batch 8` | `29.2 samples/s/GPU` | `49.0 samples/s/GPU` | **`1.681x`** | `31.4 / 49.9` |
| **Geometric mean** | **`12.4 samples/s/GPU`** | **`21.7 samples/s/GPU`** | **`1.753x` (`+75.3%`)** | — |

All four reference checks passed on every repeat: `finite_loss ok`, `batch_digests ok`, `step1_loss ok`, and `loss_mean ok`. Step-1 gradient norms matched base at `3.3 / 3.3` and `1.4 / 1.4`, and every optimizer step updated all `398 / 398` parameters. Across 10 CPU offline GRPO and Liger test suites including `tests/cpu/trainers/test_fast_offline_grpo.py`, `pytest -m cpu` reported `282 passed, 5 skipped, 0 failed`. Logs live under `competition/results/opt_hf_grpo/`.

## Reproduce command

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --seq 6144 --batch 8
```

To compare against `base_commit`:

```bash
python scripts/benchmarks/reference/compare.py run qwen3-4b-offline-grpo-1gpu --base f46dfdbb0bd1217101ed308fd449485d0602d01e --repeats 3
```

## Platforms used

Modal 1x NVIDIA B200 and CPU16 containers running `public.ecr.aws/whitecircle/halo:blackwell-1.3.1` with persistent Volume `halo-runs` executed the 10-suite CPU pytest run, three 1-repeat B200 previews, and the official 3-repeat `compare.py` sweep in about 0.65 B200 GPU-hours total.

## Reused work and limitations

- Builds on [whitecircle/halo](https://github.com/whitecircle/halo), `Qwen/Qwen3-4B-Instruct-2507`, and `openbmb/UltraFeedback`.
- Varlen batch packing activates on text-only causal models using FlashAttention for `batch > 1`, with a zero-sync view for unpadded `batch == 1`. Fused Triton `selective_log_softmax` falls back to PyTorch on non-CUDA devices. VRAM-aware activation checkpointing bypass runs only on single-GPU CUDA when estimated activations stay within free memory headroom, keeping checkpointing active whenever memory is tight or sequences are long.

## Acknowledgment

- GitHub handle: `pradeepppc`
- Date: 2026-12-12
- Confirmed acceptance to the Halo Competition, Competition Terms, branch README, Dec 13 11:59 PM PT cutoff, `halo-competition` GitHub App installation, and public submission requirements.
