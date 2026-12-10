"""Multi-suite Online GRPO RL for Gemma4ParallelActionModel on LIBERO.

Uses:
  - Low-temperature + top-k local sampling (T=0.20, k=4) for smooth physical rollouts
  - Exact closed-form factorized chunk log-probabilities over 6x256 + binary gripper
  - Frozen reference KL anchor (beta=0.02-0.025) + PPO/GRPO clipped surrogate
  - Strict train/eval init-state holdout (`--eval_holdout_trials=10`): GRPO trains ONLY on
    `init_states[eval_holdout_trials:]` while evaluation scores strictly unseen `init_states[:eval_holdout_trials]`
  - Optional interleaved 4-suite gradient accumulation (`--interleave_suites --grad_accum_rounds=4`)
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


def _collate_transitions(items: list[ChunkTransition], device: torch.device) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Concatenate same-task transitions along dim 0 for fast mini-batched GRPO updates."""
    keys = items[0].batch.keys()
    batch = {
        k: torch.cat([it.batch[k] for it in items], dim=0).to(device, non_blocking=True)
        for k in keys
    }
    c_bins = torch.cat([it.cont_bins for it in items], dim=0).to(device, non_blocking=True)
    g_cls = torch.cat([it.grip_cls for it in items], dim=0).to(device, non_blocking=True)
    old_lps = torch.tensor([it.old_log_prob for it in items], dtype=torch.float32, device=device)
    return batch, c_bins, g_cls, old_lps


def main() -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    parser = argparse.ArgumentParser(description="Multi-suite Online GRPO RL for Gemma4ParallelActionModel on LIBERO.")
    parser.add_argument("--sft_checkpoint", type=Path, required=True)
    parser.add_argument(
        "--ref_checkpoint",
        type=Path,
        default=None,
        help="Optional frozen KL reference checkpoint (defaults to --sft_checkpoint).",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--suites",
        type=str,
        default="libero_spatial",
        help="Comma-separated LIBERO suites (e.g. libero_spatial,libero_object,libero_goal,libero_10)",
    )
    parser.add_argument("--task_ids", type=str, default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--group_size", type=int, default=6)
    parser.add_argument("--update_batch_size", type=int, default=32)
    parser.add_argument(
        "--grad_accum_rounds",
        type=int,
        default=1,
        help="Accumulate GRPO gradients across N rounds before stepping optimizer (e.g. 4 with --interleave_suites for balanced 4-suite updates).",
    )
    parser.add_argument(
        "--interleave_suites",
        action="store_true",
        help="Cycle suites 1-by-1 (Spatial[i], Object[i], Goal[i], Long[i]) instead of finishing one suite before starting the next.",
    )
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--replan_steps", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.20)
    parser.add_argument("--top_k", type=int, default=4)
    parser.add_argument("--kl_beta", type=float, default=0.02)
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--eval_holdout_trials",
        type=int,
        default=10,
        help="Leading init_states indices [0..eval_holdout_trials-1] strictly held out for evaluation.",
    )
    parser.add_argument("--no_gradient_checkpointing", action="store_true")
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--modal_volume_name", type=str, default="")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    from libero.libero import benchmark

    modal_vol = None
    if args.modal_volume_name:
        try:
            import modal

            modal_vol = modal.Volume.from_name(args.modal_volume_name)
        except Exception as exc:
            print(f"[warn] Could not bind Modal volume {args.modal_volume_name!r}: {exc}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    codec = ActionCodec.load(args.sft_checkpoint / "action_codec.json")
    policy = Gemma4ParallelActionModel.from_vla_checkpoint(
        args.sft_checkpoint,
        device=device,
        is_trainable=True,
    )
    if not args.no_gradient_checkpointing:
        policy.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for p in policy.backbone.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    ref_ckpt = args.ref_checkpoint or args.sft_checkpoint
    ref_model = Gemma4ParallelActionModel.from_vla_checkpoint(ref_ckpt, device=device)
    ref_model.eval()
    ref_model.requires_grad_(False)
    processor = AutoProcessor.from_pretrained(policy.model_id, use_fast=True)

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.learning_rate,
        weight_decay=0.01,
        fused=device.type == "cuda",
    )

    suite_names = [s.strip() for s in args.suites.split(",") if s.strip()]
    bench_dict = benchmark.get_benchmark_dict()
    suites = {name: bench_dict[name]() for name in suite_names}
    raw_tids = [int(x) for x in args.task_ids.split(",") if x.strip()]
    if args.interleave_suites:
        task_pool: list[tuple[str, int]] = [
            (sname, tid)
            for tid in raw_tids
            for sname in suite_names
            if tid < suites[sname].n_tasks
        ]
    else:
        task_pool = [
            (sname, tid)
            for sname in suite_names
            for tid in raw_tids
            if tid < suites[sname].n_tasks
        ]
    task_success_ema: dict[tuple[str, int], float] = {k: 0.5 for k in task_pool}
    task_visits: dict[tuple[str, int], int] = {k: 0 for k in task_pool}
    last_key: tuple[str, int] | None = None

    args.output_dir.mkdir(parents=True, exist_ok=True)
    codec.save(args.output_dir / "action_codec.json")

    grad_accum_rounds = max(1, args.grad_accum_rounds)
    holdout = max(0, args.eval_holdout_trials)
    print(
        f"[config] suites={suite_names} rounds={args.rounds} interleave={args.interleave_suites} "
        f"grad_accum_rounds={grad_accum_rounds} eval_holdout_trials={holdout} "
        f"(trains strictly on init_states[{holdout}:], eval uses [0:{holdout}])",
        flush=True,
    )
    accum_active = 0
    opt_steps = 0
    optimizer.zero_grad(set_to_none=True)

    for r in range(1, args.rounds + 1):
        # First full pass visits every (suite, task) round-robin; afterward focus on non-saturated tasks.
        if r <= len(task_pool):
            key = task_pool[r - 1]
        else:
            if len(suite_names) > 1 and last_key is not None:
                candidates = [k for k in task_pool if k[0] != last_key[0]] or task_pool
            else:
                candidates = [k for k in task_pool if k != last_key] or task_pool
            raw_w = [
                max(0.15, 1.0 - 0.8 * task_success_ema[k]) / (1.0 + 0.5 * task_visits[k])
                for k in candidates
            ]
            weights = np.array(raw_w, dtype=np.float64)
            weights /= weights.sum()
            key = candidates[int(np.random.choice(len(candidates), p=weights))]
        last_key = key
        task_visits[key] += 1
        sname, tid = key

        suite = suites[sname]
        task = suite.get_task(tid)
        init_states = load_task_init_states(suite, tid)
        if holdout >= len(init_states):
            raise ValueError(
                f"eval_holdout_trials ({holdout}) must be < len(init_states) ({len(init_states)}) for {sname}/task={tid}"
            )
        init_idx = int(np.random.randint(holdout, len(init_states)))
        env = make_libero_env(task, resolution=max(256, args.image_size), seed=args.seed)
        ep_max_steps = 520 if sname == "libero_10" else 260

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
                max_steps=ep_max_steps,
            )
            group_trajs.append(trajs)
            rewards.append(rew)
            successes.append(ok)
        env.close()

        sr = sum(successes) / len(successes)
        task_success_ema[key] = 0.8 * task_success_ema[key] + 0.2 * sr

        rew_arr = np.array(rewards, dtype=np.float32)
        std = float(rew_arr.std())
        if std < 1e-6:
            print(f"[round {r}/{args.rounds}] {sname}/task={tid} sr={sr:.2f} rewards={rewards} (zero variance, skip)", flush=True)
        else:
            advs = (rew_arr - float(rew_arr.mean())) / (std + 1e-6)
            flat_items: list[ChunkTransition] = []
            flat_advs: list[float] = []
            for traj, adv in zip(group_trajs, advs):
                for tr in traj:
                    flat_items.append(tr)
                    flat_advs.append(float(adv))

            total_steps = len(flat_items)
            mb_size = max(1, args.update_batch_size)
            n_tok = float(policy.num_queries)

            policy.train()
            total_loss_t = torch.zeros((), dtype=torch.float32, device=device)

            for start in range(0, total_steps, mb_size):
                end = min(start + mb_size, total_steps)
                batch, c_bins, g_cls, old_lps = _collate_transitions(flat_items[start:end], device)
                adv_t = torch.tensor(flat_advs[start:end], dtype=torch.float32, device=device)

                out = policy(**batch)
                new_lp = chunk_log_prob(out.cont_logits, out.gripper_logits, c_bins, g_cls)
                with torch.inference_mode():
                    ref_out = ref_model(**batch)
                    ref_lp = chunk_log_prob(ref_out.cont_logits, ref_out.gripper_logits, c_bins, g_cls)

                log_ratio = (new_lp - old_lps) / n_tok
                ratio = torch.exp(log_ratio.clamp(-10.0, 10.0))
                surr1 = ratio * adv_t
                surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_t
                kl = ((new_lp - ref_lp) / n_tok).pow(2) * 0.5
                mb_loss = (-torch.minimum(surr1, surr2) + args.kl_beta * kl).sum() / max(1, total_steps * grad_accum_rounds)
                mb_loss.backward()
                total_loss_t += mb_loss.detach()

            accum_active += 1
            print(
                f"[round {r}/{args.rounds}] {sname}/task={tid} sr={sr:.2f} mean_r={rew_arr.mean():.3f} loss={float(total_loss_t.item()):.4f} steps={total_steps} accum={accum_active}/{grad_accum_rounds}",
                flush=True,
            )

        if (r % grad_accum_rounds == 0 or r == args.rounds) and accum_active > 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_steps += 1
            print(f"  -> [opt_step {opt_steps}] stepped across {accum_active} accumulated task(s)", flush=True)
            accum_active = 0

        if r % args.save_every == 0 or r == args.rounds:
            ckpt = args.output_dir / f"round-{r}"
            policy.save_vla_checkpoint(ckpt)
            codec.save(ckpt / "action_codec.json")
            if modal_vol is not None:
                modal_vol.commit()

    final_dir = args.output_dir / "final"
    policy.save_vla_checkpoint(final_dir)
    codec.save(final_dir / "action_codec.json")
    if modal_vol is not None:
        modal_vol.commit()
    ema_out = {f"{s}:{t}": round(v, 4) for (s, t), v in task_success_ema.items()}
    print(json.dumps({"finished": True, "final_checkpoint": str(final_dir), "task_ema": ema_out}, indent=2))


if __name__ == "__main__":
    main()
