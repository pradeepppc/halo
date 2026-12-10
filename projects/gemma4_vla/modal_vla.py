"""Modal B200 runner for Halo 1.3.0 Gemma4ParallelActionModel across all 4 LIBERO suites.

Runs unified 40-task Halo FSDP2 SFT on Modal 4x B200, 4-way/5-way parallel serverless evaluation
(400 official closed-loop MuJoCo trials in ~41 min wall clock), and mini-batched multi-suite
Online GRPO RL with strict train/eval init-state holdout (`--eval_holdout_trials=10`).

Public judge-ready examples (zero tokens or private volumes needed):
    uvx modal run projects/gemma4_vla/modal_vla.py::eval_all_4_suites
    uvx modal run projects/gemma4_vla/modal_vla.py::eval_all_4_suites --checkpoint-repo google/gemma-4-E2B-it --trials-per-task 2
    uvx modal run projects/gemma4_vla/modal_vla.py::train_sft_4gpu --num-epochs 5.0
    uvx modal run projects/gemma4_vla/modal_vla.py::train_grpo --sft-ckpt-name gemma4-e2b-vla-4suite-r32/final --interleave-suites --grad-accum-rounds 4 --rounds 80
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

import modal

app = modal.App("halo-ft-gemma4-libero-vla")
LOCAL_PROJECT_DIR = Path(__file__).resolve().parent
VOLUME = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
# Public repos (google/gemma-4-E2B-it, LIBERO-datasets, our VLA checkpoint) require no token.
# Forward HF_TOKEN only if the caller explicitly sets it locally.
OPTIONAL_HF_SECRETS = (
    [modal.Secret.from_dict({"HF_TOKEN": os.environ["HF_TOKEN"]})]
    if os.environ.get("HF_TOKEN")
    else []
)

# Halo 1.3.0 Blackwell GPU image + headless MuJoCo 3.2.7 EGL + LIBERO + robosuite
vla_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .apt_install("libegl1", "libgl1", "libgles2", "libosmesa6-dev", "patchelf", "git")
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' "
        "'mujoco>=3.2.0' 'h5py>=3.11' 'robosuite==1.4.1' 'bddl' 'easydict' 'cloudpickle' 'gym' 'einops'",
        "git clone --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git /opt/LIBERO && "
        "pip install --no-deps -e /opt/LIBERO",
    )
    .run_commands(
        "pip uninstall -y mujoco mujoco-core mujoco-studio mujoco-studio-wasm || true",
        "rm -rf /usr/local/lib/python3.12/dist-packages/mujoco*",
        "pip install 'mujoco==3.2.7' 'matplotlib' 'imageio' 'imageio-ffmpeg' 'termcolor' 'scipy'",
    )
    .env(
        {
            "PYTHONPATH": "/workspace:/opt/LIBERO",
            "HALO_IN_CONTAINER": "1",
            "MUJOCO_GL": "egl",
            "PYOPENGL_PLATFORM": "egl",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            # Keep temp/staging & Triton caches on fast local NVMe, NOT network volume
            "TMPDIR": "/tmp",
            "TRITON_CACHE_DIR": "/tmp/triton_cache",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir(str(LOCAL_PROJECT_DIR), remote_path="/workspace/projects/gemma4_vla")
)


def _ensure_dirs() -> None:
    for sub in ("hf", "hf/datasets", "checkpoints", "evals", "videos"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    Path("/tmp/triton_cache").mkdir(parents=True, exist_ok=True)
    libero_cfg_dir = Path.home() / ".libero"
    libero_cfg_dir.mkdir(parents=True, exist_ok=True)
    libero_cfg = libero_cfg_dir / "config.yaml"
    if not libero_cfg.exists():
        libero_cfg.write_text(
            "benchmark_root: /opt/LIBERO/libero/libero\n"
            "bddl_files: /opt/LIBERO/libero/libero/bddl_files\n"
            "init_states: /opt/LIBERO/libero/libero/init_files\n"
            "datasets: /tmp/libero_nvme\n"
            "assets: /opt/LIBERO/libero/libero/assets\n",
            encoding="utf-8",
        )


def _stage_libero_to_nvme(suites: list[str], local_dir: str = "/tmp/libero_nvme") -> str:
    """Download requested LIBERO suites directly to fast local NVMe via parallel hf-xet."""
    from huggingface_hub import snapshot_download

    Path(local_dir).mkdir(parents=True, exist_ok=True)
    patterns = [f"{s}/*" for s in suites]
    snapshot_download(
        "yifengzhu-hf/LIBERO-datasets",
        repo_type="dataset",
        allow_patterns=patterns,
        local_dir=local_dir,
    )
    return ",".join(f"{local_dir}/{s}" for s in suites)


@app.function(
    image=vla_image,
    gpu="B200:4",
    cpu=24.0,
    memory=131072,
    volumes={"/mnt/halo": VOLUME},
    secrets=OPTIONAL_HF_SECRETS,
    timeout=6 * 3600,
)
def train_sft_4gpu(
    run_name: str = "gemma4-e2b-vla-4suite-r32",
    suites: str = "libero_spatial,libero_object,libero_goal,libero_10",
    image_size: int = 224,
    lora_r: int = 32,
    unfreeze_vision_top_layers: int = 0,
    ce_sigma: float = 1.0,
    l1_weight: float = 15.0,
    random_crop: bool = True,
    no_gradient_checkpointing: bool = True,
    batch_size_per_gpu: int = 32,
    grad_accum: int = 1,
    learning_rate: float = 2.5e-4,
    warmup_steps: int = 100,
    num_epochs: float = 5.0,
    max_steps: int = -1,
    eval_steps: int = 1000,
    max_eval_samples: int = 2000,
    dataloader_num_workers: int = 4,
    init_ckpt_name: str = "",
) -> None:
    """Train unified 40-task Gemma4ParallelActionModel via Halo 1.3.0 FSDP2 on Modal 4x B200."""
    _ensure_dirs()
    suite_list = [s.strip() for s in suites.split(",") if s.strip()]
    libero_dirs_arg = _stage_libero_to_nvme(suite_list)

    cmd = [
        "torchrun",
        "--nproc_per_node=4",
        "-m",
        "projects.gemma4_vla.train_sft",
        "--model_id=google/gemma-4-E2B-it",
        f"--libero_dir={libero_dirs_arg}",
        f"--output_dir=/mnt/halo/checkpoints/{run_name}",
        f"--image_size={image_size}",
        f"--lora_r={lora_r}",
        f"--unfreeze_vision_top_layers={unfreeze_vision_top_layers}",
        f"--ce_sigma={ce_sigma}",
        f"--l1_weight={l1_weight}",
        f"--batch_size={batch_size_per_gpu}",
        f"--grad_accum={grad_accum}",
        f"--learning_rate={learning_rate}",
        f"--warmup_steps={warmup_steps}",
        f"--num_epochs={num_epochs}",
        f"--max_steps={max_steps}",
        f"--eval_steps={eval_steps}",
        f"--save_steps={eval_steps}",
        f"--max_eval_samples={max_eval_samples}",
        f"--dataloader_num_workers={dataloader_num_workers}",
        "--modal_volume_name=halo-runs",
    ]
    if random_crop:
        cmd.append("--random_crop")
    if no_gradient_checkpointing:
        cmd.append("--no_gradient_checkpointing")
    if init_ckpt_name:
        stage_ckpt = Path("/tmp/init_vla_ckpt")
        if stage_ckpt.exists():
            shutil.rmtree(stage_ckpt)
        shutil.copytree(f"/mnt/halo/checkpoints/{init_ckpt_name}", stage_ckpt)
        cmd.append(f"--init_from_vla_checkpoint={stage_ckpt}")

    subprocess.run(cmd, cwd="/workspace", check=True)
    VOLUME.commit()


@app.function(
    image=vla_image,
    gpu="B200",
    cpu=8.0,
    memory=32768,
    volumes={"/mnt/halo": VOLUME},
    secrets=OPTIONAL_HF_SECRETS,
    timeout=3 * 3600,
)
def eval_libero(
    ckpt_name: str = "",
    checkpoint_repo: str = "pradeeppallikila/gemma4-e2b-libero-4suite-vla",
    suite: str = "libero_spatial",
    trials_per_task: int = 10,
    image_size: int = 224,
    replan_steps: int = 2,
    decode_mode: str = "local_exp",
    temporal_ensemble: bool = True,
    perturb_init_std: float = 0.0,
    seed: int = 0,
    save_videos: bool = True,
    output_name: str = "",
) -> dict[str, Any]:
    """Run closed-loop LIBERO MuJoCo evaluation on Modal B200 (public HF repo or Volume checkpoint)."""
    _ensure_dirs()
    VOLUME.reload()

    if ckpt_name:
        stage_ckpt = Path("/tmp/eval_ckpt")
        if stage_ckpt.exists():
            shutil.rmtree(stage_ckpt)
        shutil.copytree(f"/mnt/halo/checkpoints/{ckpt_name}", stage_ckpt)
        ckpt_args = [f"--checkpoint_dir={stage_ckpt}"]
        safe_ckpt = ckpt_name.replace("/", "_")
    else:
        ckpt_args = [f"--checkpoint_repo={checkpoint_repo}"]
        safe_ckpt = checkpoint_repo.replace("/", "_")

    perturb_suffix = f"_perturb{perturb_init_std}" if perturb_init_std > 0 else ""
    seed_suffix = f"_seed{seed}" if seed != 0 else ""
    out_file = output_name or f"modal_{safe_ckpt}_{suite}{perturb_suffix}{seed_suffix}.json"
    out_path = Path(f"/mnt/halo/evals/{out_file}")
    cmd = [
        "python",
        "-m",
        "projects.gemma4_vla.eval_libero",
        *ckpt_args,
        f"--suite={suite}",
        f"--trials_per_task={trials_per_task}",
        f"--image_size={image_size}",
        f"--replan_steps={replan_steps}",
        f"--decode_mode={decode_mode}",
        f"--perturb_init_std={perturb_init_std}",
        f"--seed={seed}",
        f"--output_json={out_path}",
    ]
    if temporal_ensemble:
        cmd.append("--temporal_ensemble")
    if save_videos:
        cmd.append(f"--save_video_dir=/mnt/halo/videos/{safe_ckpt}")
    subprocess.run(cmd, cwd="/workspace", check=True)
    VOLUME.commit()
    return json.loads(out_path.read_text(encoding="utf-8"))


@app.function(
    image=vla_image,
    gpu="B200",
    cpu=4.0,
    memory=32768,
    volumes={"/mnt/halo": VOLUME},
    secrets=OPTIONAL_HF_SECRETS,
    timeout=30 * 60,
)
def check_general_vlm(
    ckpt_name: str = "",
    checkpoint_repo: str = "pradeeppallikila/gemma4-e2b-libero-4suite-vla",
    output_name: str = "",
) -> dict[str, Any]:
    """Run 20-prompt general VLM capability regression check (LoRA-active vs disable_adapter base)."""
    _ensure_dirs()
    VOLUME.reload()
    if ckpt_name:
        stage_ckpt = Path("/tmp/vlm_check_ckpt")
        if stage_ckpt.exists():
            shutil.rmtree(stage_ckpt)
        shutil.copytree(f"/mnt/halo/checkpoints/{ckpt_name}", stage_ckpt)
        ckpt_args = [f"--checkpoint_dir={stage_ckpt}"]
        safe_ckpt = ckpt_name.replace("/", "_")
    else:
        ckpt_args = [f"--checkpoint_repo={checkpoint_repo}"]
        safe_ckpt = checkpoint_repo.replace("/", "_")

    out_file = output_name or f"modal_{safe_ckpt}_general_vlm.json"
    out_path = Path(f"/mnt/halo/evals/{out_file}")
    cmd = [
        "python",
        "-m",
        "projects.gemma4_vla.check_general_vlm",
        *ckpt_args,
        f"--output_json={out_path}",
    ]
    subprocess.run(cmd, cwd="/workspace", check=True)
    VOLUME.commit()
    return json.loads(out_path.read_text(encoding="utf-8"))


@app.local_entrypoint()
def eval_all_4_suites(
    ckpt_name: str = "",
    checkpoint_repo: str = "pradeeppallikila/gemma4-e2b-libero-4suite-vla",
    trials_per_task: int = 10,
    replan_steps: int = 2,
    temporal_ensemble: bool = True,
    perturb_init_std: float = 0.0,
    seed: int = 0,
    save_videos: bool = True,
    with_vlm_check: bool = False,
) -> None:
    """Fan out 4 parallel Modal B200 containers across all 4 LIBERO suites (plus optional VLM check)."""
    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    handles = [
        eval_libero.spawn(
            ckpt_name=ckpt_name,
            checkpoint_repo=checkpoint_repo,
            suite=s,
            trials_per_task=trials_per_task,
            replan_steps=replan_steps,
            temporal_ensemble=temporal_ensemble,
            perturb_init_std=perturb_init_std,
            seed=seed,
            save_videos=save_videos,
        )
        for s in suites
    ]
    vlm_handle = (
        check_general_vlm.spawn(ckpt_name=ckpt_name, checkpoint_repo=checkpoint_repo)
        if with_vlm_check
        else None
    )
    reports = [h.get() for h in handles]
    summary: dict[str, Any] = {
        "target": ckpt_name or checkpoint_repo,
        "seed": seed,
        "temporal_ensemble": temporal_ensemble,
        "perturb_init_std": perturb_init_std,
        "suites": {
            r["suite"]: {"success": r["overall_success"], "trials": r["overall_trials"], "rate": r["overall_rate"]}
            for r in reports
        },
        "avg_rate": round(sum(r["overall_rate"] for r in reports) / len(reports), 4),
    }
    if vlm_handle is not None:
        vlm_res = vlm_handle.get()
        summary["general_vlm"] = {
            "base_correct": vlm_res["base_correct"],
            "base_accuracy": vlm_res["base_accuracy"],
            "lora_active_correct": vlm_res["lora_active_correct"],
            "lora_active_accuracy": vlm_res["lora_active_accuracy"],
        }
    print(json.dumps(summary, indent=2))


@app.function(
    image=vla_image,
    gpu="B200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": VOLUME},
    secrets=OPTIONAL_HF_SECRETS,
    timeout=6 * 3600,
)
def train_grpo(
    sft_ckpt_name: str = "gemma4-e2b-vla-4suite-r32/final",
    ref_ckpt_name: str = "",
    run_name: str = "gemma4-e2b-vla-4suite-grpo-clean",
    suites: str = "libero_spatial,libero_object,libero_goal,libero_10",
    rounds: int = 80,
    group_size: int = 6,
    update_batch_size: int = 32,
    grad_accum_rounds: int = 4,
    interleave_suites: bool = True,
    learning_rate: float = 2e-5,
    replan_steps: int = 2,
    temperature: float = 0.20,
    top_k: int = 4,
    kl_beta: float = 0.02,
    seed: int = 42,
    eval_holdout_trials: int = 10,
    save_every: int = 40,
) -> None:
    """Run leak-free multi-suite Online GRPO RL on Modal B200 (strictly holding out eval init_states[0..9])."""
    _ensure_dirs()
    VOLUME.reload()
    stage_ckpt = Path("/tmp/grpo_sft_ckpt")
    if stage_ckpt.exists():
        shutil.rmtree(stage_ckpt)
    shutil.copytree(f"/mnt/halo/checkpoints/{sft_ckpt_name}", stage_ckpt)

    cmd = [
        "python",
        "-m",
        "projects.gemma4_vla.train_grpo",
        f"--sft_checkpoint={stage_ckpt}",
        f"--output_dir=/mnt/halo/checkpoints/{run_name}",
        f"--suites={suites}",
        f"--rounds={rounds}",
        f"--group_size={group_size}",
        f"--update_batch_size={update_batch_size}",
        f"--grad_accum_rounds={grad_accum_rounds}",
        f"--learning_rate={learning_rate}",
        f"--replan_steps={replan_steps}",
        f"--temperature={temperature}",
        f"--top_k={top_k}",
        f"--kl_beta={kl_beta}",
        f"--seed={seed}",
        f"--eval_holdout_trials={eval_holdout_trials}",
        f"--save_every={save_every}",
        "--no_gradient_checkpointing",
        "--modal_volume_name=halo-runs",
    ]
    if interleave_suites:
        cmd.append("--interleave_suites")
    if ref_ckpt_name:
        stage_ref = Path("/tmp/grpo_ref_ckpt")
        if stage_ref.exists():
            shutil.rmtree(stage_ref)
        shutil.copytree(f"/mnt/halo/checkpoints/{ref_ckpt_name}", stage_ref)
        cmd.append(f"--ref_checkpoint={stage_ref}")
    subprocess.run(cmd, cwd="/workspace", check=True)
    VOLUME.commit()
