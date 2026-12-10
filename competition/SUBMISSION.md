# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-E2B-it
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal
- Team lead: @pradeepppc
- Branch of the public fork that holds the final code: work

## What changed and why

Unmodified `google/gemma-4-E2B-it` has no continuous robot action head and scores 0.0% on closed-loop manipulation. Under `projects/gemma4_vla/`, we freeze the `bf16` backbone and SigLIP vision tower and add rank-32 LoRA adapters, an 8-D proprioception MLP, and 56 learned bidirectional action-query tokens. Six 256-bin continuous heads and a binary gripper head decode an 8-step by 7-DoF action chunk in one forward pass without autoregressive token decoding, while keeping exact factorized chunk log-probabilities for online reinforcement learning.

We train one unified checkpoint across all four official LIBERO suites: Spatial, Object, Goal, and Long, covering 40 tasks. Stage 1 runs Halo 1.3.0 `DistributedTrainerMixin` FSDP2 supervised fine-tuning on Modal 4x B200 with Halo Gemma 4 Liger kernels, fused fp32 AdamW, Gaussian soft cross-entropy, and expected-value L1 loss. Stage 2 refines the checkpoint with multi-suite Online GRPO RL in MuJoCo, followed by 40 rounds of interleaved 4-suite gradient-accumulated GRPO polish anchored to a frozen reference policy.

## Result

One unified 203 MB checkpoint lifts closed-loop LIBERO 4-suite success from 0.0% for base `google/gemma-4-E2B-it` to 84.5% across 400 official trials, solving 338 of 400 trials with every task at 50% or higher and all 20 Object and Goal tasks at 80% or higher. We measured on Modal B200 GPUs in `bf16` using dual 224x224 `agentview` and `eye_in_hand` cameras, 8-D proprioception, and `local_exp` decoding with temporal ensembling at `k=0.05`. Each task ran 10 trials at `max_steps=300`, or 520 on `libero_10`, with training seed 42 and 23.97 Hz average pure-forward throughput.

| Measured point | Baseline | Value |
|---|---:|---:|
| Unified 4-suite official average, Halo FSDP2 SFT, 5 epochs, `lora_r=32`, 400 trials | 0.0% | 81.0% |
| Unified Halo SFT per suite: Spatial / Object / Goal / Long, 100 trials each | 0.0% | 90.0% / 78.0% / 90.0% / 66.0% |
| Unified 4-suite official average, Multi-suite GRPO Pass 1 (`round-40`), 400 trials | 0.0% | 84.0% |
| Unified GRPO Pass 1 per suite: Spatial / Object / Goal / Long, 100 trials each | 0.0% | 83.0% / 86.0% / 94.0% / 73.0% |
| Unified 4-suite official average, Interleaved 4-suite GRPO polish (`final`), 400 trials | 0.0% | 84.5% |
| Unified GRPO polish per suite: Spatial / Object / Goal / Long, 100 trials each | 0.0% | 83.0% / 92.0% / 92.0% / 71.0% |
| Unseen 1.5 cm XY object perturbation, 4-suite average, 200 trials (152/200) | 0.0% | 76.0% |
| Unseen 1.5 cm XY perturbation per suite: Spatial / Object / Goal / Long, 50 trials each | 0.0% | 80.0% / 78.0% / 84.0% / 62.0% |
| General VLM 20-prompt regression check on unified 4-suite model, LoRA active | 90.0% | 15.0% |
| General VLM 20-prompt regression check on unified 4-suite model, `disable_adapter()` | 90.0% | 90.0% |
| Single-suite LIBERO-Spatial official 100 trials, SFT v2 plus GRPO `round-20` on H200 | 0.0% | 86.0% |
| Single-suite LIBERO-Spatial zero-shot probe on LIBERO-Object, 24 trials | 0.0% | 0.0% |
| Negative ablation: 130-task SFT 0.35 epochs unpolished on LIBERO-Spatial, 50 trials | 0.0% | 18.0% |
| Negative ablation: 130-task plus 1.43-epoch polish, unfrozen vision, no crop, 50 trials | 0.0% | 38.0% |

## How to reproduce

```bash
python -m projects.gemma4_vla.eval_libero --checkpoint_repo=pradeeppallikila/gemma4-e2b-libero-4suite-vla --suite=all --trials_per_task=10 --image_size=224 --replan_steps=2 --decode_mode=local_exp --temporal_ensemble
```

The command requires 1 B200 GPU and runs sequentially in about 85 minutes for all 400 closed-loop trials, or about 41 minutes across four parallel Modal B200 containers via `projects/gemma4_vla/modal_vla.py`.

## What it builds on

- https://huggingface.co/google/gemma-4-E2B-it
- https://github.com/Lifelong-Robot-Learning/LIBERO
- https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets
- https://github.com/whitecircle/halo

## Limits

This model starts from raw `google/gemma-4-E2B-it` with zero robotics pretraining, so it still trails robotics-pretrained VLAs such as OpenVLA-OFT and pi0, which reach 94 to 98% across LIBERO suites after 970k to 10,000+ hours of robot data. It does surpass OpenVLA-7B, which reports a 76.5% 4-suite average. Under unseen 1.5 cm XY object perturbations across all four suites, success drops from 84.5% to 76.0%, with all 40 tasks still solving. Keeping the unified rank-32 robotics LoRA active lowers 20-prompt general QA accuracy from 90.0% to 15.0%, while calling `disable_adapter()` restores exact 90.0% base behavior without extra memory. All evaluations ran in headless MuJoCo simulation rather than on physical Franka hardware.

## Acknowledgment

- Rules read and accepted by: @pradeepppc, 2026-12-02
