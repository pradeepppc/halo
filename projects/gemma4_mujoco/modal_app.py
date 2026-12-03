"""Modal runner for MuJoCo simulation, dataset generation, Halo SFT/GRPO, and eval.

Everything runs on Modal (CPU for MuJoCo simulation & dataset generation; B200/H200/H100 for Halo
training and evaluation) — nothing needs to be installed locally beyond the `modal` CLI (`uvx modal`).

Examples:
    uvx modal run projects/gemma4_mujoco/modal_app.py::test_sim
    uvx modal run projects/gemma4_mujoco/modal_app.py::generate_dataset --train-per-family 200 --val-per-family 20
    uvx modal run projects/gemma4_mujoco/modal_app.py::eval_checkpoint --model-id google/gemma-4-E4B-it --count-per-family 10
    uvx modal run projects/gemma4_mujoco/modal_app.py::train_sft --max-steps 200
"""

from __future__ import annotations

from pathlib import Path
import subprocess

import modal

APP_NAME = "halo-ft-gemma4-mujoco"
app = modal.App(APP_NAME)

LOCAL_PROJECT_DIR = Path(__file__).resolve().parent
VOLUME = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

# Lightweight CPU image for MuJoCo physics verification & SFT dataset generation
sim_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("mujoco>=3.2.0", "numpy>=1.26", "datasets>=3.0", "huggingface_hub>=0.28")
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf"})
    .add_local_dir(str(LOCAL_PROJECT_DIR), remote_path="/workspace/projects/gemma4_mujoco")
)

# Halo 1.3.0 Blackwell GPU image (B200) for training & evaluation
halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' 'mujoco>=3.2.0'"
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir(str(LOCAL_PROJECT_DIR), remote_path="/workspace/projects/gemma4_mujoco")
)


def _ensure_dirs() -> None:
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "datasets", "evals"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)


@app.function(image=sim_image, cpu=4.0, memory=4096, timeout=600)
def test_sim(count_per_family: int = 5) -> dict:
    """Smoke-test all 5 MuJoCo task families and the physics oracle on Modal CPU."""
    from projects.gemma4_mujoco.oracle import solve_with_oracle
    from projects.gemma4_mujoco.tasks import TASK_FAMILIES, generate_split

    tasks = generate_split(start_seed=0, count_per_family=count_per_family)
    results = {fam: {"ok": 0, "fail": 0} for fam in TASK_FAMILIES}
    for task in tasks:
        try:
            _, grade = solve_with_oracle(task)
            if grade.success:
                results[task.family]["ok"] += 1
            else:
                results[task.family]["fail"] += 1
        except Exception as exc:
            print(f"[FAIL] {task.task_id}: {exc}")
            results[task.family]["fail"] += 1
    print("Oracle self-test results:", results)
    return results


@app.function(
    image=sim_image,
    cpu=4.0,
    memory=8192,
    volumes={"/mnt/halo": VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def generate_dataset(
    dataset_name: str = "mujoco-tabletop-v1",
    train_per_family: int = 200,
    val_per_family: int = 20,
    push_to_hub: str = "",
) -> None:
    """Generate verified SFT train/test JSONL splits on Modal CPU and save to the Volume."""
    _ensure_dirs()
    out_dir = f"/mnt/halo/datasets/{dataset_name}"
    cmd = [
        "python",
        "-m",
        "projects.gemma4_mujoco.generate_sft_data",
        f"--output_dir={out_dir}",
        f"--train_per_family={train_per_family}",
        f"--val_per_family={val_per_family}",
    ]
    if push_to_hub:
        cmd.append(f"--push_to_hub={push_to_hub}")
    subprocess.run(cmd, cwd="/workspace", check=True)
    VOLUME.commit()


@app.function(
    image=halo_image,
    gpu="B200",
    volumes={"/mnt/halo": VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_sft(
    model_id: str = "google/gemma-4-E4B-it",
    dataset_name: str = "mujoco-tabletop-v1",
    run_name: str = "gemma4-e4b-mujoco-sft-lora",
    use_peft: bool = True,
    max_steps: int = 250,
    learning_rate: float = 1e-4,
    hub_model_id: str = "",
) -> int:
    """Run Halo 1.3.0 SFT on Gemma 4 E4B using the verified MuJoCo tool-use dataset."""
    import os
    import whitehalo as wh

    _ensure_dirs()
    os.chdir("/workspace")
    dataset_dir = f"/mnt/halo/datasets/{dataset_name}"
    output_dir = Path(f"/mnt/halo/checkpoints/{run_name}")

    extra = [
        wh.ConfigEntry(key="conversation_field", value="prompt"),
        wh.ConfigEntry(key="tools_field", value="tools"),
        wh.ConfigEntry(key="assistant_message_template", value="<|turn>model\n"),
        wh.ConfigEntry(key="pad_token", value="<pad>"),
        wh.ConfigEntry(key="attn_implementation", value="sdpa"),
        wh.ConfigEntry(key="moe_balancing", value="none"),
        wh.ConfigEntry(key="use_peft", value=use_peft),
        wh.ConfigEntry(key="lora_r", value=32),
        wh.ConfigEntry(key="lora_alpha", value=64),
        wh.ConfigEntry(
            key="lora_target_modules",
            value=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
        wh.ConfigEntry(key="per_device_train_batch_size", value=1),
        wh.ConfigEntry(key="per_device_eval_batch_size", value=1),
        wh.ConfigEntry(key="gradient_accumulation_steps", value=8),
        wh.ConfigEntry(key="learning_rate", value=learning_rate),
        wh.ConfigEntry(key="lr_scheduler_type", value="cosine"),
        wh.ConfigEntry(key="warmup_steps", value=15),
        wh.ConfigEntry(key="max_steps", value=max_steps),
        wh.ConfigEntry(key="max_length", value=4096),
        wh.ConfigEntry(key="packing", value=False),
        wh.ConfigEntry(key="gradient_checkpointing", value=True),
        wh.ConfigEntry(key="eval_strategy", value="steps"),
        wh.ConfigEntry(key="eval_steps", value=50),
        wh.ConfigEntry(key="save_strategy", value="steps"),
        wh.ConfigEntry(key="save_steps", value=50),
        wh.ConfigEntry(key="save_total_limit", value=2),
        wh.ConfigEntry(key="save_only_model", value=True),
        wh.ConfigEntry(key="logging_steps", value=5),
        wh.ConfigEntry(key="report_to", value="none"),
        wh.ConfigEntry(key="seed", value=42),
    ]
    if hub_model_id:
        extra.extend(
            [
                wh.ConfigEntry(key="push_to_hub", value=True),
                wh.ConfigEntry(key="hub_model_id", value=hub_model_id),
            ]
        )

    cfg = wh.InlineConfig(
        model_name_or_path=model_id,
        output_dir=output_dir,
        dataset=(dataset_dir,),
        extra=tuple(extra),
    )
    result = wh.sft(cfg)
    VOLUME.commit()
    return result.returncode


@app.function(
    image=halo_image,
    gpu="B200",
    volumes={"/mnt/halo": VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def eval_checkpoint(
    model_id: str = "google/gemma-4-E4B-it",
    adapter_path: str = "",
    start_seed: int = 20000,
    count_per_family: int = 10,
    temperature: float = 0.0,
    num_rollouts: int = 1,
    output_name: str = "eval_base.json",
    save_grpo_name: str = "",
) -> None:
    """Evaluate a base or fine-tuned Gemma 4 model in MuJoCo on Modal GPU."""
    _ensure_dirs()
    cmd = [
        "python",
        "-m",
        "projects.gemma4_mujoco.eval_model",
        f"--model_id={model_id}",
        f"--start_seed={start_seed}",
        f"--count_per_family={count_per_family}",
        f"--temperature={temperature}",
        f"--num_rollouts={num_rollouts}",
        f"--output_json=/mnt/halo/evals/{output_name}",
    ]
    if adapter_path:
        cmd.append(f"--adapter_path={adapter_path}")
    if save_grpo_name:
        cmd.append(f"--save_offline_grpo_jsonl=/mnt/halo/datasets/{save_grpo_name}")
    subprocess.run(cmd, cwd="/workspace", check=True)
    VOLUME.commit()
