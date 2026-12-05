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

Unmodified `google/gemma-4-E2B-it` has no continuous robot action head and scores 0.0% on closed-loop manipulation. Under `projects/gemma4_vla/`, we wrap the frozen `bf16` backbone with LoRA adapters, an 8-D proprioception projection, 56 learned bidirectional action-query tokens, six 256-bin continuous heads, and a binary gripper head. The model predicts an 8-step by 7-DoF action chunk in one forward pass without autoregressive token decoding, while keeping exact factorized chunk log-probabilities for online reinforcement learning. We train the adapter and heads with Halo 1.3.0 `DistributedTrainerMixin` supervised fine-tuning using Gaussian soft cross-entropy and expected-value L1 loss, then refine the policy with Online GRPO in MuJoCo using a frozen supervised reference KL anchor and round-robin task coverage.

## Result

Closed-loop task success on LIBERO-Spatial rises from 0.0% for base `google/gemma-4-E2B-it` to 86.0% across 100 official trials, with 10 trials per task and all 10 tasks solving. We measured on 1 H200 GPU in `bf16` with dual 224x224 `agentview` and `eye_in_hand` cameras, 8-D proprioception, `local_exp` decoding with temporal ensembling at `k=0.05`, `max_steps=300`, training seed 42, and 12.19 Hz pure-forward throughput.

| Measured point | Baseline | Value |
|---|---:|---:|
| Stage 1a Halo SFT v1, 3 epochs, Modal B200, 50 trials | 0.0% | 54.0% |
| 130-task generalist SFT, 0.35 epochs, unpolished, 50 trials | 0.0% | 18.0% |
| 130-task generalist plus 1.43-epoch polish, unfrozen vision, no crop, 50 trials | 0.0% | 38.0% |
| Stage 1b Halo SFT v2 best checkpoint, `l1_weight=15`, random crop, 50 trials | 0.0% | 52.0% |
| Stage 1b Halo SFT v2 final checkpoint, `l1_weight=15`, random crop, 50 trials | 0.0% | 58.0% |
| Stage 2 Online GRPO RL round-20, `replan_steps=2`, 50 trials | 0.0% | 76.0% |
| Stage 2 Online GRPO RL round-30, `replan_steps=2`, 50 trials | 0.0% | 72.0% |
| Stage 2 Online GRPO RL round-20 with temporal ensembling, 50 trials | 0.0% | 84.0% |
| Official 100-trial LIBERO-Spatial eval, GRPO round-20 with temporal ensembling | 0.0% | 86.0% |
| Unseen 1.5 cm XY tabletop object perturbation, 50 trials | 0.0% | 52.0% |
| General VLM 20-prompt regression check, LoRA active | 90.0% | 60.0% |
| General VLM 20-prompt regression check, `disable_adapter()` | 90.0% | 90.0% |

## How to reproduce

```bash
python -m projects.gemma4_vla.eval_libero --checkpoint_dir=/tmp/eval_ckpt --suite=libero_spatial --trials_per_task=10 --image_size=224 --replan_steps=2 --decode_mode=local_exp --temporal_ensemble
```

The command requires 1 H200 GPU and runs in 34 minutes for all 100 closed-loop trials.

## What it builds on

- https://huggingface.co/google/gemma-4-E2B-it
- https://github.com/Lifelong-Robot-Learning/LIBERO
- https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets
- https://github.com/whitecircle/halo

## Limits

This submission evaluates the 10-task LIBERO-Spatial suite rather than all four LIBERO suites; our 130-task pretraining run covered 0.35 epochs and scored 18.0% unpolished on LIBERO-Spatial. Frontier policies pretrained on 970k to 10,000+ hours of robotics demonstrations reach 96 to 99% on LIBERO-Spatial, whereas this run starts from raw `google/gemma-4-E2B-it` with no robotics pretraining. Unseen 1.5 cm XY object perturbations reduce success from 86.0% to 52.0%. Leaving the robotics LoRA active lowers 20-prompt general QA accuracy from 90.0% to 60.0%, while calling `disable_adapter()` restores exact 90.0% base behavior.

## Acknowledgment

- Rules read and accepted by: @pradeepppc, 2026-12-02
