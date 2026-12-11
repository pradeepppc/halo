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

Unmodified `google/gemma-4-E2B-it` has no continuous robot action head and scores 0.0% across 80 closed-loop LIBERO trials. Under `projects/gemma4_vla/`, we freeze the `bf16` backbone and SigLIP vision tower and add rank-32 LoRA adapters, an 8-D proprioception MLP, and 56 learned bidirectional action-query tokens. Six 256-bin continuous heads and a binary gripper head decode an 8-step by 7-DoF action chunk in one forward pass without autoregressive token decoding, while keeping exact factorized chunk log-probabilities for online reinforcement learning.

We train one unified 203 MB checkpoint across all four official LIBERO suites: Spatial, Object, Goal, and Long, covering 40 tasks. Stage 1 subclasses Halo 1.3.0 `DistributedTrainerMixin` directly for continuous action-chunk losses while inheriting Halo FSDP2 sharding, `ParallelismConfig`, and Gemma 4 Liger kernels on Modal 4x B200. Stage 2 runs 80 rounds of interleaved 4-suite gradient-accumulated Online GRPO RL in MuJoCo with `--eval_holdout_trials=10`, training strictly on `init_states[10..49]` while evaluation scores unseen `init_states[0..9]`.

## Result

One unified 203 MB checkpoint lifts closed-loop LIBERO 4-suite success from 0.0% for base `google/gemma-4-E2B-it` to 85.0% across 400 strictly held-out official trials, solving 340 of 400 trials with every suite improving over SFT and 17 of 40 tasks reaching 10/10. We measured on Modal B200 GPUs in `bf16` using dual 224x224 `agentview` and `eye_in_hand` cameras, 8-D proprioception, and `local_exp` decoding with temporal ensembling at `k=0.05`. Each task ran 10 trials at `max_steps=300`, or 520 on `libero_10`, with training seed 42 and 21.28 Hz average pure-forward throughput.

| Measured point | Baseline | Value |
|---|---:|---:|
| Base `google/gemma-4-E2B-it` zero-shot 4-suite average, 80 trials | 0.0% | 0.0% |
| Unified 4-suite official average, Halo FSDP2 SFT, 5 epochs, `lora_r=32`, 400 trials | 0.0% | 81.0% |
| Unified Halo SFT per suite: Spatial / Object / Goal / Long, 100 trials each | 0.0% | 90.0% / 78.0% / 90.0% / 66.0% |
| Unified 4-suite official average, Leak-free interleaved GRPO, 80 rounds, 400 trials | 0.0% | 85.0% |
| Leak-free interleaved GRPO per suite: Spatial / Object / Goal / Long, 100 trials each | 0.0% | 91.0% / 87.0% / 94.0% / 68.0% |
| Unseen 1.5 cm XY object perturbation, 4-suite average, 200 trials (135/200) | 0.0% | 67.5% |
| Unseen 1.5 cm XY perturbation per suite: Spatial / Object / Goal / Long, 50 trials each | 0.0% | 66.0% / 66.0% / 86.0% / 52.0% |
| General VLM 20-prompt regression check on unified 4-suite model, LoRA active | 90.0% | 10.0% |
| General VLM 20-prompt regression check on unified 4-suite model, `disable_adapter()` | 90.0% | 90.0% |
| Single-suite LIBERO-Spatial official 100 trials, SFT v2 plus GRPO `round-20` on H200 | 0.0% | 86.0% |
| Single-suite LIBERO-Spatial 50-trial unseen 1.5 cm XY perturbation on H200 | 0.0% | 52.0% |
| Single-suite LIBERO-Spatial General VLM 20-prompt check, LoRA active | 90.0% | 60.0% |
| Negative ablation: 130-task SFT 0.35 epochs unpolished on LIBERO-Spatial, 50 trials | 0.0% | 18.0% |

## How to reproduce

```bash
python -m projects.gemma4_vla.eval_libero --checkpoint_repo=pradeeppallikila/gemma4-e2b-libero-4suite-vla --suite=all --trials_per_task=10 --image_size=224 --replan_steps=2 --decode_mode=local_exp --temporal_ensemble --seed=0
```

Passing `--checkpoint_repo=google/gemma-4-E2B-it` scores the unmodified base model with the same evaluator. On 1 B200 GPU with MuJoCo 3.2.7 EGL and LIBERO installed atop `halo:blackwell-1.3.0`, all 400 trials run sequentially in about 85 minutes. Across four parallel Modal B200 containers via `projects/gemma4_vla/modal_vla.py`, the same 400 trials finish in about 41 minutes with zero tokens.

## What it builds on

- https://huggingface.co/google/gemma-4-E2B-it
- https://github.com/Lifelong-Robot-Learning/LIBERO
- https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets
- https://github.com/whitecircle/halo

## Limits

This model starts from raw `google/gemma-4-E2B-it` with zero robotics pretraining, so it still trails robotics-pretrained VLAs such as OpenVLA-OFT and pi0, which reach 94 to 98% across LIBERO suites after 970k to 10,000+ hours of robot data. It does surpass OpenVLA-7B, which reports a 76.5% 4-suite average. Under unseen 1.5 cm XY object perturbations across all four suites, success drops from 85.0% to 67.5%. Keeping the unified rank-32 robotics LoRA active lowers 20-prompt general QA accuracy from 90.0% to 10.0%, while calling `disable_adapter()` restores exact 90.0% base behavior without extra memory. All evaluations ran in headless MuJoCo 3.2.7 EGL simulation rather than on physical Franka hardware.

## Acknowledgment

- Rules read and accepted by: @pradeepppc, 2026-12-02
