"""1-command closed-loop LIBERO MuJoCo evaluator for both base Gemma 4 E2B and Gemma4ParallelActionModel."""

from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from projects.gemma4_vla.action_codec import CHUNK_HORIZON, ActionCodec
from projects.gemma4_vla.libero_data import flip_libero_image
from projects.gemma4_vla.model import Gemma4ParallelActionModel


def _obs_to_proprio(obs: dict[str, Any]) -> np.ndarray:
    ee_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)[:3]
    # Convert quaternion to axis-angle or take euler/quat[:3] to match LIBERO HDF5 8-D proprio
    from robosuite.utils.transform_utils import quat2axisangle

    ee_ori = np.asarray(quat2axisangle(obs["robot0_eef_quat"]), dtype=np.float32)[:3]
    grip = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)[:2]
    return np.concatenate([ee_pos, ee_ori, grip], axis=0).astype(np.float32)


def load_task_init_states(suite: Any, task_id: int) -> np.ndarray:
    """Load LIBERO init states under PyTorch 2.6+ (which defaults torch.load to weights_only=True)."""
    from libero.libero import get_libero_path

    task = suite.get_task(task_id)
    init_path = os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
    return torch.load(init_path, weights_only=False)


def make_libero_env(task: Any, resolution: int = 256, seed: int = 0):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(
        bddl_file_name=bddl_file,
        camera_heights=resolution,
        camera_widths=resolution,
    )
    env.seed(seed)
    return env


_PROMPT_CACHE: dict[str, str] = {}


def prepare_step_inputs(
    processor: Any,
    codec: ActionCodec,
    obs: dict[str, Any],
    instruction: str,
    image_size: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    front = Image.fromarray(flip_libero_image(obs["agentview_image"])).resize(
        (image_size, image_size), Image.BILINEAR
    )
    wrist = Image.fromarray(flip_libero_image(obs["robot0_eye_in_hand_image"])).resize(
        (image_size, image_size), Image.BILINEAR
    )
    text = _PROMPT_CACHE.get(instruction)
    if text is None:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "image"},
                    {"type": "text", "text": f"Task: {instruction}\nPredict the next 8-step robot action chunk."},
                ],
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        _PROMPT_CACHE[instruction] = text
    proc_out = processor(text=[text], images=[[front, wrist]], padding=True, return_tensors="pt")
    proprio = torch.tensor(codec.normalize_proprio(_obs_to_proprio(obs)), dtype=torch.float32).unsqueeze(0)

    batch: dict[str, torch.Tensor] = {
        "input_ids": proc_out["input_ids"].to(device, non_blocking=True),
        "attention_mask": proc_out["attention_mask"].to(device, non_blocking=True),
        "proprio": proprio.to(device, non_blocking=True),
    }
    for key in ("pixel_values", "image_position_ids", "image_grid_thw"):
        if key in proc_out and proc_out[key] is not None:
            batch[key] = proc_out[key].to(device, non_blocking=True)
    return batch


def evaluate_single_trial(
    model: Gemma4ParallelActionModel,
    processor: Any,
    codec: ActionCodec,
    env: Any,
    init_state: np.ndarray,
    instruction: str,
    image_size: int = 224,
    replan_steps: int = 2,
    decode_mode: str = "local_exp",
    temporal_ensemble: bool = False,
    ensemble_k: float = 0.05,
    max_steps: int = 300,
    num_wait_steps: int = 10,
    perturb_init_std: float = 0.0,
    seed: int = 0,
    save_video_path: Path | None = None,
) -> tuple[bool, int, float, int]:
    """Run one closed-loop episode; returns (success, env_steps, total_fwd_sec, fwd_calls)."""
    env.reset()
    state = init_state.copy()
    obs = env.set_init_state(state)
    if perturb_init_std > 0.0:
        # Physically valid XY perturbation (in meters) on free-body tabletop objects only
        rng = np.random.default_rng(12345 + seed * 100003 + int(abs(float(state[0])) * 1e6) % 100000)
        sim = getattr(env, "env", env).sim
        for j in range(sim.model.njnt):
            # mjJNT_FREE == 0 (7 qpos: x, y, z, qw, qx, qy, qz)
            if int(sim.model.jnt_type[j]) == 0:
                adr = int(sim.model.jnt_qposadr[j])
                sim.data.qpos[adr : adr + 2] += rng.normal(0.0, perturb_init_std, size=2)
        sim.forward()

    # Settle physics for initial wait steps (standard LIBERO protocol)
    noop = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    for _ in range(num_wait_steps):
        obs, _, _, _ = env.step(noop)

    device = next(model.parameters()).device
    action_queue: deque[np.ndarray] = deque()
    chunk_history: list[tuple[int, np.ndarray]] = []
    frames: list[np.ndarray] = []
    total_fwd_sec = 0.0
    fwd_calls = 0

    for step in range(max_steps):
        if save_video_path is not None:
            front_v = flip_libero_image(obs["agentview_image"])
            wrist_v = flip_libero_image(obs["robot0_eye_in_hand_image"])
            frames.append(np.concatenate([front_v, wrist_v], axis=1))
        need_plan = temporal_ensemble or (len(action_queue) == 0)
        if need_plan:
            batch = prepare_step_inputs(processor, codec, obs, instruction, image_size, device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = model(**batch)
                chunk = codec.decode_logits(out.cont_logits, out.gripper_logits, mode=decode_mode)[0]  # (H, 7)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            total_fwd_sec += time.perf_counter() - t0
            fwd_calls += 1

            if temporal_ensemble:
                chunk_history.append((step, chunk))
                # Exponentially weighted average over overlapping chunks (ACT-style)
                candidates = []
                weights = []
                for start_t, ch in chunk_history[-CHUNK_HORIZON:]:
                    offset = step - start_t
                    if 0 <= offset < ch.shape[0]:
                        candidates.append(ch[offset])
                        weights.append(np.exp(-ensemble_k * offset))
                w = np.array(weights, dtype=np.float32)
                w = w / w.sum()
                action = np.sum(np.stack(candidates, axis=0) * w[:, None], axis=0)
                action[6] = 1.0 if action[6] >= 0.0 else -1.0
            else:
                for a in chunk[:replan_steps]:
                    action_queue.append(a)
                action = action_queue.popleft()
        else:
            action = action_queue.popleft()

        obs, _, done, _ = env.step(action)
        if done or (hasattr(env, "check_success") and env.check_success()):
            if save_video_path is not None and frames:
                import imageio.v2 as imageio

                out_p = save_video_path.with_name(save_video_path.name.replace("_fail.mp4", "_success.mp4"))
                out_p.parent.mkdir(parents=True, exist_ok=True)
                imageio.mimsave(str(out_p), frames, fps=20)
            return True, step + 1, total_fwd_sec, fwd_calls

    if save_video_path is not None and frames:
        import imageio.v2 as imageio

        save_video_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(save_video_path), frames, fps=20)
    return False, max_steps, total_fwd_sec, fwd_calls


_FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d+|\.\d+|\d+)")


def _parse_base_vlm_action(text: str) -> np.ndarray:
    """Parse 7-DoF [dx, dy, dz, droll, dpitch, dyaw, gripper] floats from zero-shot VLM text."""
    nums = [float(x) for x in _FLOAT_RE.findall(text)[:7]]
    if len(nums) < 7:
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    act = np.clip(np.asarray(nums, dtype=np.float32), -1.0, 1.0)
    act[6] = 1.0 if act[6] >= 0.0 else -1.0
    return act


def evaluate_single_trial_base_vlm(
    base_model: Any,
    processor: Any,
    env: Any,
    init_state: np.ndarray,
    instruction: str,
    image_size: int = 224,
    replan_steps: int = 8,
    max_steps: int = 300,
    num_wait_steps: int = 10,
    perturb_init_std: float = 0.0,
    seed: int = 0,
) -> tuple[bool, int, float, int]:
    """Zero-shot closed-loop MuJoCo evaluation for an unmodified base VLM (e.g., google/gemma-4-E2B-it)."""
    env.reset()
    state = init_state.copy()
    obs = env.set_init_state(state)
    if perturb_init_std > 0.0:
        rng = np.random.default_rng(12345 + seed * 100003 + int(abs(float(state[0])) * 1e6) % 100000)
        sim = getattr(env, "env", env).sim
        for j in range(sim.model.njnt):
            if int(sim.model.jnt_type[j]) == 0:
                adr = int(sim.model.jnt_qposadr[j])
                sim.data.qpos[adr : adr + 2] += rng.normal(0.0, perturb_init_std, size=2)
        sim.forward()

    noop = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    for _ in range(num_wait_steps):
        obs, _, _, _ = env.step(noop)

    device = next(base_model.parameters()).device
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    prompt_key = f"base::{instruction}"
    text = _PROMPT_CACHE.get(prompt_key)
    if text is None:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "image"},
                    {
                        "type": "text",
                        "text": (
                            f"Robot task: {instruction}\n"
                            "Output ONLY 7 comma-separated numbers in [-1, 1] for "
                            "[dx, dy, dz, droll, dpitch, dyaw, gripper]."
                        ),
                    },
                ],
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        _PROMPT_CACHE[prompt_key] = text

    action = noop.copy()
    total_fwd_sec = 0.0
    fwd_calls = 0
    step_stride = max(1, replan_steps)

    for step in range(max_steps):
        if step % step_stride == 0:
            front = Image.fromarray(flip_libero_image(obs["agentview_image"])).resize(
                (image_size, image_size), Image.BILINEAR
            )
            wrist = Image.fromarray(flip_libero_image(obs["robot0_eye_in_hand_image"])).resize(
                (image_size, image_size), Image.BILINEAR
            )
            inputs = processor(text=[text], images=[[front, wrist]], padding=True, return_tensors="pt").to(device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                out_ids = base_model.generate(**inputs, max_new_tokens=32, do_sample=False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            total_fwd_sec += time.perf_counter() - t0
            fwd_calls += 1
            gen = tokenizer.decode(out_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
            action = _parse_base_vlm_action(gen)

        obs, _, done, _ = env.step(action)
        if done or (hasattr(env, "check_success") and env.check_success()):
            return True, step + 1, total_fwd_sec, fwd_calls

    return False, max_steps, total_fwd_sec, fwd_calls


def _eval_one_suite(
    model: Any,
    processor: Any,
    codec: ActionCodec | None,
    suite_name: str,
    args: argparse.Namespace,
    ckpt_label: str,
) -> dict[str, Any]:
    from libero.libero import benchmark

    is_base_vlm = codec is None
    max_steps = args.max_steps if args.max_steps > 0 else (520 if suite_name == "libero_10" else 300)
    suite = benchmark.get_benchmark_dict()[suite_name]()
    task_results: dict[str, Any] = {}
    total_ok = 0
    total_trials = 0
    total_env_steps = 0
    total_fwd_sec = 0.0
    total_fwd_calls = 0
    t_wall0 = time.perf_counter()

    for task_id in range(suite.n_tasks):
        task = suite.get_task(task_id)
        init_states = load_task_init_states(suite, task_id)
        env = make_libero_env(task, resolution=max(256, args.image_size), seed=args.seed)
        n_trials = min(args.trials_per_task, len(init_states))
        ok = 0
        trial_steps: list[int] = []
        for trial in range(n_trials):
            if is_base_vlm:
                success, steps, fwd_s, fwd_n = evaluate_single_trial_base_vlm(
                    base_model=model,
                    processor=processor,
                    env=env,
                    init_state=init_states[trial],
                    instruction=task.language,
                    image_size=args.image_size,
                    replan_steps=max(8, args.replan_steps),
                    max_steps=max_steps,
                    perturb_init_std=args.perturb_init_std,
                    seed=args.seed,
                )
            else:
                vid_path = (
                    args.save_video_dir / f"{suite_name}_task{task_id}_trial{trial}_fail.mp4"
                    if (args.save_video_dir is not None and trial < 2)
                    else None
                )
                success, steps, fwd_s, fwd_n = evaluate_single_trial(
                    model=model,
                    processor=processor,
                    codec=codec,
                    env=env,
                    init_state=init_states[trial],
                    instruction=task.language,
                    image_size=args.image_size,
                    replan_steps=args.replan_steps,
                    decode_mode=args.decode_mode,
                    temporal_ensemble=args.temporal_ensemble,
                    max_steps=max_steps,
                    perturb_init_std=args.perturb_init_std,
                    seed=args.seed,
                    save_video_path=vid_path,
                )
            ok += int(success)
            trial_steps.append(steps)
            total_env_steps += steps
            total_fwd_sec += fwd_s
            total_fwd_calls += fwd_n
        env.close()

        total_ok += ok
        total_trials += n_trials
        task_results[f"task_{task_id}"] = {
            "language": task.language,
            "success": ok,
            "trials": n_trials,
            "rate": round(ok / max(1, n_trials), 4),
            "steps": trial_steps,
        }
        print(f"[{suite_name}] Task {task_id} ({task.language}): {ok}/{n_trials} steps={trial_steps}", flush=True)

    wall_sec = time.perf_counter() - t_wall0
    return {
        "checkpoint_dir": ckpt_label,
        "model_mode": "base_vlm_zeroshot" if is_base_vlm else "vla_parallel_chunk",
        "suite": suite_name,
        "seed": args.seed,
        "decode_mode": "zeroshot_text" if is_base_vlm else args.decode_mode,
        "replan_steps": max(8, args.replan_steps) if is_base_vlm else args.replan_steps,
        "temporal_ensemble": False if is_base_vlm else args.temporal_ensemble,
        "perturb_init_std": args.perturb_init_std,
        "overall_success": total_ok,
        "overall_trials": total_trials,
        "overall_rate": round(total_ok / max(1, total_trials), 4),
        "pure_forward_hz": round(
            (total_fwd_calls * (1 if (args.temporal_ensemble and not is_base_vlm) else args.replan_steps))
            / max(1e-6, total_fwd_sec),
            2,
        ),
        "end_to_end_hz": round(total_env_steps / max(1e-6, wall_sec), 2),
        "tasks": task_results,
    }


def main() -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    parser = argparse.ArgumentParser(description="Closed-loop LIBERO evaluator for Gemma 4 E2B base or VLA.")
    parser.add_argument("--checkpoint_dir", type=Path, default=None)
    parser.add_argument(
        "--checkpoint_repo",
        type=str,
        default="",
        help="Public HuggingFace repo ID: VLA checkpoint (with action_codec.json) or base VLM (e.g. google/gemma-4-E2B-it).",
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="libero_spatial",
        choices=["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90", "all"],
    )
    parser.add_argument("--trials_per_task", type=int, default=10)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--replan_steps", type=int, default=2)
    parser.add_argument("--decode_mode", type=str, default="local_exp", choices=["local_exp", "expected", "argmax"])
    parser.add_argument("--temporal_ensemble", action="store_true")
    parser.add_argument("--max_steps", type=int, default=0, help="0 uses suite default (300, or 520 for libero_10).")
    parser.add_argument("--perturb_init_std", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_video_dir", type=Path, default=None)
    parser.add_argument("--output_json", type=Path, default=None)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.checkpoint_dir is None:
        if not args.checkpoint_repo:
            parser.error("Provide either --checkpoint_dir or --checkpoint_repo.")
        from huggingface_hub import snapshot_download

        ckpt_path = Path(snapshot_download(args.checkpoint_repo))
        ckpt_label = args.checkpoint_repo
    else:
        ckpt_path = args.checkpoint_dir
        ckpt_label = str(args.checkpoint_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    codec_file = ckpt_path / "action_codec.json"
    if codec_file.exists():
        codec: ActionCodec | None = ActionCodec.load(codec_file)
        model: Any = Gemma4ParallelActionModel.from_vla_checkpoint(ckpt_path, device=device)
        model.eval()
        processor = AutoProcessor.from_pretrained(model.model_id)
    else:
        print(f"[eval_libero] No action_codec.json in {ckpt_label}; running base VLM zero-shot evaluation.", flush=True)
        codec = None
        model = AutoModelForImageTextToText.from_pretrained(str(ckpt_path), torch_dtype=torch.bfloat16).to(device)
        model.eval()
        processor = AutoProcessor.from_pretrained(str(ckpt_path))

    if args.suite == "all":
        suite_names = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
        suite_reports = {
            s: _eval_one_suite(model, processor, codec, s, args, ckpt_label)
            for s in suite_names
        }
        total_ok = sum(r["overall_success"] for r in suite_reports.values())
        total_trials = sum(r["overall_trials"] for r in suite_reports.values())
        report: dict[str, Any] = {
            "checkpoint": ckpt_label,
            "model_mode": "base_vlm_zeroshot" if codec is None else "vla_parallel_chunk",
            "seed": args.seed,
            "temporal_ensemble": False if codec is None else args.temporal_ensemble,
            "perturb_init_std": args.perturb_init_std,
            "total_success": total_ok,
            "total_trials": total_trials,
            "overall_avg_rate": round(sum(r["overall_rate"] for r in suite_reports.values()) / len(suite_reports), 4),
            "suites": suite_reports,
        }
    else:
        report = _eval_one_suite(model, processor, codec, args.suite, args, ckpt_label)

    print(json.dumps(report, indent=2), flush=True)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
