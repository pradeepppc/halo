"""Modal B200 runner for Halo 1.3.0 Gemma4ParallelActionModel on LIBERO-Spatial.

Runs data download, Halo SFT, closed-loop LIBERO MuJoCo evaluation, and Online GRPO RL
entirely on Modal (nothing installed locally).

Prerequisites (once):
    uvx modal setup
    uvx modal secret create huggingface-secret HF_TOKEN=hf_...

Examples:
    uvx modal run projects/gemma4_vla/modal_vla.py::prepare_libero_data
    uvx modal run projects/gemma4_vla/modal_vla.py::train_sft --max-steps 50       # quick smoke test
    uvx modal run projects/gemma4_vla/modal_vla.py::train_sft --num-epochs 3.0     # full 3-epoch SFT
    uvx modal run projects/gemma4_vla/modal_vla.py::eval_libero --ckpt-name gemma4-e2b-vla-sft/final
    uvx modal run projects/gemma4_vla/modal_vla.py::train_grpo --sft-ckpt-name gemma4-e2b-vla-sft/final
"""

from __future__ import annotations

from pathlib import Path
import subprocess

import modal

app = modal.App("halo-ft-gemma4-libero-vla")
LOCAL_PROJECT_DIR = Path(__file__).resolve().parent
VOLUME = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

# Halo 1.3.0 Blackwell GPU image + headless MuJoCo EGL + LIBERO + robosuite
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
        "pip install 'mujoco==3.2.7' 'matplotlib' 'imageio' 'termcolor' 'scipy'",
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
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir(str(LOCAL_PROJECT_DIR), remote_path="/workspace/projects/gemma4_vla")
)


def _ensure_dirs() -> None:
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "libero_spatial", "evals"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    # Pre-create ~/.libero/config.yaml so LIBERO never prompts interactively on import
    libero_cfg_dir = Path.home() / ".libero"
    libero_cfg_dir.mkdir(parents=True, exist_ok=True)
    libero_cfg = libero_cfg_dir / "config.yaml"
    if not libero_cfg.exists():
        libero_cfg.write_text(
            "benchmark_root: /opt/LIBERO/libero/libero\n"
            "bddl_files: /opt/LIBERO/libero/libero/bddl_files\n"
            "init_states: /opt/LIBERO/libero/libero/init_files\n"
            "datasets: /mnt/halo\n"
            "assets: /opt/LIBERO/libero/libero/assets\n",
            encoding="utf-8",
        )


@app.function(
    image=vla_image,
    cpu=4.0,
    memory=8192,
    volumes={"/mnt/halo": VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def prepare_libero_data(hf_dataset_repo: str = "openvla/modified_libero_rlds") -> None:
    """Download official LIBERO-Spatial HDF5 demos onto the Modal Volume."""
    _ensure_dirs()
    out_dir = Path("/mnt/halo/libero_spatial")
    existing = list(out_dir.glob("*_demo.hdf5"))
    if len(existing) >= 10:
        print(f"LIBERO-Spatial already present ({len(existing)} HDF5 files) in {out_dir}")
        return

    # Use LIBERO's official HuggingFace downloader (downloads 10 libero_spatial *_demo.hdf5 files)
    subprocess.run(
        [
            "python",
            "/opt/LIBERO/benchmark_scripts/download_libero_datasets.py",
            "--download-dir",
            "/mnt/halo",
            "--datasets",
            "libero_spatial",
            "--use-huggingface",
        ],
        input="y\n",
        text=True,
        check=True,
    )
    VOLUME.commit()
    files = sorted(out_dir.glob("*_demo.hdf5"))
    print(f"Prepared {len(files)} LIBERO-Spatial HDF5 files in {out_dir}")


@app.function(
    image=vla_image,
    gpu="B200",
    volumes={"/mnt/halo": VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_sft(
    run_name: str = "gemma4-e2b-vla-sft",
    image_size: int = 224,
    unfreeze_vision_top_layers: int = 6,
    batch_size: int = 8,
    grad_accum: int = 4,
    learning_rate: float = 2e-4,
    num_epochs: float = 3.0,
    max_steps: int = -1,
    eval_steps: int = 500,
    save_steps: int = 500,
    resume_from_checkpoint: str = "",
    hub_repo: str = "",
) -> None:
    """Train Gemma4ParallelActionModel with Halo DistributedTrainerMixin on 1x B200."""
    _ensure_dirs()
    cmd = [
        "python",
        "-m",
        "projects.gemma4_vla.train_sft",
        "--model_id=google/gemma-4-E2B-it",
        "--libero_dir=/mnt/halo/libero_spatial",
        f"--output_dir=/mnt/halo/checkpoints/{run_name}",
        f"--image_size={image_size}",
        f"--unfreeze_vision_top_layers={unfreeze_vision_top_layers}",
        f"--batch_size={batch_size}",
        f"--grad_accum={grad_accum}",
        f"--learning_rate={learning_rate}",
        f"--num_epochs={num_epochs}",
        f"--max_steps={max_steps}",
        f"--eval_steps={eval_steps}",
        f"--save_steps={save_steps}",
        "--modal_volume_name=halo-runs",
    ]
    if resume_from_checkpoint:
        cmd.append(f"--resume_from_checkpoint={resume_from_checkpoint}")
    if hub_repo:
        cmd.append(f"--hub_repo={hub_repo}")
    subprocess.run(cmd, cwd="/workspace", check=True)
    VOLUME.commit()


@app.function(
    image=vla_image,
    gpu="B200",
    volumes={"/mnt/halo": VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def eval_libero(
    ckpt_name: str = "gemma4-e2b-vla-sft/final",
    suite: str = "libero_spatial",
    trials_per_task: int = 10,
    image_size: int = 224,
    replan_steps: int = 2,
    decode_mode: str = "local_exp",
    temporal_ensemble: bool = False,
    perturb_init_std: float = 0.0,
    output_name: str = "eval_libero_sft.json",
) -> None:
    """Run closed-loop LIBERO MuJoCo evaluation on Modal B200."""
    _ensure_dirs()
    cmd = [
        "python",
        "-m",
        "projects.gemma4_vla.eval_libero",
        f"--checkpoint_dir=/mnt/halo/checkpoints/{ckpt_name}",
        f"--suite={suite}",
        f"--trials_per_task={trials_per_task}",
        f"--image_size={image_size}",
        f"--replan_steps={replan_steps}",
        f"--decode_mode={decode_mode}",
        f"--perturb_init_std={perturb_init_std}",
        f"--output_json=/mnt/halo/evals/{output_name}",
    ]
    if temporal_ensemble:
        cmd.append("--temporal_ensemble")
    subprocess.run(cmd, cwd="/workspace", check=True)
    VOLUME.commit()


@app.function(
    image=vla_image,
    gpu="B200",
    volumes={"/mnt/halo": VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_grpo(
    sft_ckpt_name: str = "gemma4-e2b-vla-sft/final",
    run_name: str = "gemma4-e2b-vla-grpo",
    rounds: int = 40,
    group_size: int = 6,
    replan_steps: int = 4,
    temperature: float = 0.35,
    top_k: int = 8,
    kl_beta: float = 0.02,
) -> None:
    """Run Stage 3 Online GRPO RL on LIBERO-Spatial starting from an SFT checkpoint."""
    _ensure_dirs()
    cmd = [
        "python",
        "-m",
        "projects.gemma4_vla.train_grpo",
        f"--sft_checkpoint=/mnt/halo/checkpoints/{sft_ckpt_name}",
        f"--output_dir=/mnt/halo/checkpoints/{run_name}",
        f"--rounds={rounds}",
        f"--group_size={group_size}",
        f"--replan_steps={replan_steps}",
        f"--temperature={temperature}",
        f"--top_k={top_k}",
        f"--kl_beta={kl_beta}",
    ]
    subprocess.run(cmd, cwd="/workspace", check=True)
    VOLUME.commit()
