"""Lightweight CPU-only Modal app for MuJoCo simulation tests & SFT dataset generation.

Kept separate from `modal_app.py` so CPU jobs never wait for the 45 GB Halo GPU image
or require `huggingface-secret` just to run physics tests and write local Volume datasets.

Examples:
    uvx modal run projects/gemma4_mujoco/modal_sim.py::test_sim
    uvx modal run projects/gemma4_mujoco/modal_sim.py::generate_dataset --train-per-family 200 --val-per-family 20
"""

from __future__ import annotations

from pathlib import Path
import subprocess

import modal

app = modal.App("halo-ft-gemma4-mujoco-sim")
LOCAL_PROJECT_DIR = Path(__file__).resolve().parent
VOLUME = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

sim_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("mujoco>=3.2.0", "numpy>=1.26", "datasets>=3.0", "huggingface_hub>=0.28")
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf"})
    .add_local_dir(str(LOCAL_PROJECT_DIR), remote_path="/workspace/projects/gemma4_mujoco")
)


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
                print(f"[INCOMPLETE] {task.task_id}: violations={grade.violations} collisions={grade.collisions}")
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
    timeout=1800,
)
def generate_dataset(
    dataset_name: str = "mujoco-tabletop-v1",
    train_per_family: int = 200,
    val_per_family: int = 20,
) -> None:
    """Generate verified SFT train/test JSONL splits on Modal CPU and save to the Volume."""
    out_dir = Path(f"/mnt/halo/datasets/{dataset_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "python",
        "-m",
        "projects.gemma4_mujoco.generate_sft_data",
        f"--output_dir={out_dir}",
        f"--train_per_family={train_per_family}",
        f"--val_per_family={val_per_family}",
    ]
    subprocess.run(cmd, cwd="/workspace", check=True)
    VOLUME.commit()
