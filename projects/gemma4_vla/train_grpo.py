"""Stage 3 Online GRPO RL for Gemma4ParallelActionModel on LIBERO-Spatial.

Uses:
  - Low-temperature + top-k local sampling (T=0.35, k=8) for smooth physical rollouts
  - Exact closed-form factorized chunk log-probabilities over 6x256 + binary gripper
  - Frozen SFT reference KL anchor (beta=0.02) + PPO/GRPO clipped surrogate
  - Hard-task oversampling (automatically focuses rollouts on lower-success tasks)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoProcessor

from projects.gemma4_vla.action_codec import (
    ActionCodec,
    chunk_log_prob,
    sample_chunk_actions,
)
from projects.gemma4_vla.eval_libero import load_task_init_states, make_libero_env, prepare_step_inputs
from projects.gemma4_vla.model import Gemma4ParallelActionModel


@dataclass
class ChunkTransition:
    batch: dict[str, torch.Tensor]  # CPU tensors for replay during GRPO update
    cont_bins: torch.Tensor         # (1, H, 6)
    grip_cls: torch.Tensor          # (1, H)
    old_log_prob: float


def rollout_grpo_episode(
    model: Gemma4ParallelActionModel,
    processor: Any,
    codec: ActionCodec,
    env: Any,
    init_state: np.ndarray,
    instruction: str,
    image_size: int,
    replan_steps: int,
    temperature: float,
    top_k: int,
    max_steps: int = 250,
) -> tuple[list[ChunkTransition], float, bool]:
    """Collect one stochastic closed-loop episode and return (transitions, reward, success)."""
    env.reset()
    obs = env.set_init_state(init_state)
    noop = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    for _ in range(10):
        obs, _, _, _ = env.step(noop)

    device = next(model.parameters()).device
    transitions: list[ChunkTransition] = []
    centers = codec.bin_centers(device, torch.float32)
    min_ee_z = 999.0
    gripper_toggled = False
    last_grip: float | None = None

    for step in range(0, max_steps, replan_steps):
        batch = prepare_step_inputs(processor, codec, obs, instruction, image_size, device)
        with torch.inference_mode():
            out = model(**batch)
            cont_bins, grip_cls, lp = sample_chunk_actions(
                out.cont_logits,
                out.gripper_logits,
                temperature=temperature,
                top_k=top_k,
            )
            norm_cont = centers[cont_bins].cpu().numpy()
            raw_cont = codec.denormalize_cont(norm_cont)[0]
            raw_grip = np.where(grip_cls[0].cpu().numpy() == 1, 1.0, -1.0).astype(np.float32)[:, None]
            chunk = np.concatenate([raw_cont, raw_grip], axis=-1)

        cpu_batch = {k: v.detach().cpu() for k, v in batch.items()}
        transitions.append(
            ChunkTransition(
                batch=cpu_batch,
                cont_bins=cont_bins.detach().cpu(),
                grip_cls=grip_cls.detach().cpu(),
                old_log_prob=float(lp.item()),
            )
        )

        for k in range(min(replan_steps, max_steps - step)):
            act = chunk[k]
            if last_grip is not None and (act[6] * last_grip < 0):
                gripper_toggled = True
            last_grip = float(act[6])
            obs, _, done, _ = env.step(act)
            min_ee_z = min(min_ee_z, float(obs["robot0_eef_pos"][2]))
            if done:
                # Binary success + efficiency bonus
                eff_bonus = 0.15 * max(0.0, 1.0 - (step + k) / max_steps)
                return transitions, round(1.0 + eff_bonus, 4), True

    # Shaped partial credit on failure so 0%-pass tasks still get non-zero GRPO variance
    partial = 0.0
    if min_ee_z < 0.88:
        partial += 0.05  # descended toward tabletop
    if gripper_toggled:
        partial += 0.05  # attempted grasp/release
    return transitions, round(partial, 4), False


def main() -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    parser = argparse.ArgumentParser(description="Online GRPO RL for Gemma4ParallelActionModel on LIBERO-Spatial.")
    parser.add_argument("--sft_checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--task_ids", type=str, default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--group_size", type=int, default=6)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--replan_steps", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.20)
    parser.add_argument("--top_k", type=int, default=4)
    parser.add_argument("--kl_beta", type=float, default=0.02)
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    args = parser.parse_args()

    from libero.libero import benchmark

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    codec = ActionCodec.load(args.sft_checkpoint / "action_codec.json")
    policy = Gemma4ParallelActionModel.from_vla_checkpoint(
        args.sft_checkpoint,
        device=device,
        is_trainable=True,
    )
    policy.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for p in policy.backbone.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    ref_model = Gemma4ParallelActionModel.from_vla_checkpoint(args.sft_checkpoint, device=device)
    ref_model.eval()
    ref_model.requires_grad_(False)
    processor = AutoProcessor.from_pretrained(policy.model_id)

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.learning_rate, weight_decay=0.01)

    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    task_ids = [int(x) for x in args.task_ids.split(",") if x.strip()]
    task_success_ema = {tid: 0.5 for tid in task_ids}
    task_visits = {tid: 0 for tid in task_ids}
    last_tid: int | None = None

    args.output_dir.mkdir(parents=True, exist_ok=True)
    codec.save(args.output_dir / "action_codec.json")

    for r in range(1, args.rounds + 1):
        # First full pass visits every task round-robin so EMA estimates are grounded;
        # afterward focus on learnable / non-saturated tasks (no back-to-back repeats).
        if r <= len(task_ids):
            tid = task_ids[r - 1]
        else:
            candidates = [t for t in task_ids if t != last_tid] or task_ids
            # Prioritize borderline tasks (0.05..0.85) + gently cover under-visited tasks
            raw_w = []
            for t in candidates:
                ema = task_success_ema[t]
                # Peak weight around 0.2–0.7 where GRPO has strong positive+negative signal; still explore 0.0 tasks
                w = max(0.15, 1.0 - 0.8 * ema) / (1.0 + 0.15 * task_visits[t])
                raw_w.append(w)
            weights = np.array(raw_w, dtype=np.float64)
            weights /= weights.sum()
            tid = int(np.random.choice(candidates, p=weights))
        last_tid = tid
        task_visits[tid] += 1

        task = suite.get_task(tid)
        init_states = load_task_init_states(suite, tid)
        init_idx = int(np.random.randint(0, len(init_states)))
        env = make_libero_env(task, resolution=max(256, args.image_size))

        policy.eval()
        group_trajs: list[list[ChunkTransition]] = []
        rewards: list[float] = []
        successes: list[bool] = []
        for _ in range(args.group_size):
            trajs, rew, ok = rollout_grpo_episode(
                model=policy,
                processor=processor,
                codec=codec,
                env=env,
                init_state=init_states[init_idx],
                instruction=task.language,
                image_size=args.image_size,
                replan_steps=args.replan_steps,
                temperature=args.temperature,
                top_k=args.top_k,
            )
            group_trajs.append(trajs)
            rewards.append(rew)
            successes.append(ok)
        env.close()

        sr = sum(successes) / len(successes)
        task_success_ema[tid] = 0.8 * task_success_ema[tid] + 0.2 * sr

        rew_arr = np.array(rewards, dtype=np.float32)
        std = float(rew_arr.std())
        if std < 1e-6:
            print(f"[round {r}/{args.rounds}] task={tid} sr={sr:.2f} rewards={rewards} (zero variance, skip)", flush=True)
            continue

        advs = (rew_arr - float(rew_arr.mean())) / (std + 1e-6)
        policy.train()
        optimizer.zero_grad()

        total_loss_val = 0.0
        total_steps = sum(len(t) for t in group_trajs)
        for traj, adv in zip(group_trajs, advs):
            adv_t = torch.tensor(float(adv), dtype=torch.float32, device=device)
            for tr in traj:
                batch = {k: v.to(device) for k, v in tr.batch.items()}
                c_bins = tr.cont_bins.to(device)
                g_cls = tr.grip_cls.to(device)

                out = policy(**batch)
                new_lp = chunk_log_prob(out.cont_logits, out.gripper_logits, c_bins, g_cls)
                with torch.no_grad():
                    ref_out = ref_model(**batch)
                    ref_lp = chunk_log_prob(ref_out.cont_logits, ref_out.gripper_logits, c_bins, g_cls)

                # Length-normalized per-token ratio & KL over the 56 action tokens (H=8 x 7 DoF)
                n_tok = float(policy.num_queries)
                log_ratio = (new_lp - tr.old_log_prob) / n_tok
                ratio = torch.exp(log_ratio.clamp(-10.0, 10.0))
                surr1 = ratio * adv_t
                surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_t
                kl = ((new_lp - ref_lp) / n_tok).pow(2) * 0.5
                step_loss = (-torch.minimum(surr1, surr2) + args.kl_beta * kl).mean() / max(1, total_steps)
                step_loss.backward()
                total_loss_val += float(step_loss.item())

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        print(
            f"[round {r}/{args.rounds}] task={tid} sr={sr:.2f} mean_r={rew_arr.mean():.3f} loss={total_loss_val:.4f}",
            flush=True,
        )

        if r % 10 == 0 or r == args.rounds:
            ckpt = args.output_dir / f"round-{r}"
            policy.save_vla_checkpoint(ckpt)
            codec.save(ckpt / "action_codec.json")

    final_dir = args.output_dir / "final"
    policy.save_vla_checkpoint(final_dir)
    codec.save(final_dir / "action_codec.json")
    print(json.dumps({"finished": True, "final_checkpoint": str(final_dir), "task_ema": task_success_ema}, indent=2))


if __name__ == "__main__":
    main()
