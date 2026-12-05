"""HuggingFace Jobs launcher for Halo 1.3.0 Gemma 4 E2B VLA on LIBERO-Spatial.

Runs on HuggingFace Jobs using Halo's official ECR Public images (`hopper-1.3.0` for H200,
`blackwell-1.3.0` for RTX PRO 6000) and persists checkpoints/datasets in a private HF Storage Bucket.

One-time setup:
    uvx --from "huggingface_hub>=1.8.0" hf auth login
    uvx --from "huggingface_hub>=1.8.0" hf buckets create halo-runs --private

Examples:
    uvx --from "huggingface_hub>=1.8.0" python projects/gemma4_vla/hf_jobs.py prepare-libero
    uvx --from "huggingface_hub>=1.8.0" python projects/gemma4_vla/hf_jobs.py sft-polish \
        --init-ckpt checkpoints/gemma4-e2b-vla-sft-3ep/best --run-name gemma4-e2b-vla-polish
    uvx --from "huggingface_hub>=1.8.0" python projects/gemma4_vla/hf_jobs.py eval \
        --ckpt checkpoints/gemma4-e2b-vla-polish/best --trials 10
    uvx --from "huggingface_hub>=1.8.0" python projects/gemma4_vla/hf_jobs.py grpo \
        --sft-ckpt checkpoints/gemma4-e2b-vla-polish/best --rounds 40
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi, Volume, get_token, run_job

LOCAL_PROJECT_DIR = Path(__file__).resolve().parent

FLAVOR_IMAGE = {
    "cpu-upgrade": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    "h200": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    "h200x2": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    "h200x4": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    "rtx-pro-6000": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
    "rtx-pro-6000x2": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
    "rtx-pro-6000x4": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
}

FLAVOR_GPUS = {
    "cpu-upgrade": 0,
    "h200": 1,
    "h200x2": 2,
    "h200x4": 4,
    "rtx-pro-6000": 1,
    "rtx-pro-6000x2": 2,
    "rtx-pro-6000x4": 4,
}

BOOTSTRAP_SH = """
set -euo pipefail
export PYTHONPATH="/workspace:/outputs/code:/opt/LIBERO"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export HF_HOME=/outputs/hf
export HF_DATASETS_CACHE=/outputs/hf/datasets
export TMPDIR=/tmp
mkdir -p /outputs/hf/datasets /outputs/checkpoints /outputs/libero_spatial /outputs/evals ~/.libero
cat > ~/.libero/config.yaml <<'EOF'
benchmark_root: /opt/LIBERO/libero/libero
bddl_files: /opt/LIBERO/libero/libero/bddl_files
init_states: /opt/LIBERO/libero/libero/init_files
datasets: /outputs
assets: /opt/LIBERO/libero/libero/assets
EOF

# Install headless MuJoCo 3.2.7 + LIBERO + robosuite into the container
apt-get update -qq && apt-get install -y -qq libegl1 libgl1 libgles2 libosmesa6-dev patchelf git >/dev/null
pip install -q 'mujoco==3.2.7' 'h5py>=3.11' 'robosuite==1.4.1' 'bddl' 'easydict' 'cloudpickle' 'gym' 'einops' 'matplotlib' 'imageio' 'imageio-ffmpeg' 'termcolor' 'scipy'
if [ ! -d /opt/LIBERO ]; then
  git clone -q --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git /opt/LIBERO
  pip install -q --no-deps -e /opt/LIBERO
fi
"""


def _get_user_and_token() -> tuple[str, str]:
    token = os.environ.get("HF_TOKEN") or get_token()
    if not token:
        raise RuntimeError(
            "Not logged in to HuggingFace. Run: uvx --from 'huggingface_hub>=1.8.0' hf auth login"
        )
    api = HfApi(token=token)
    who = api.whoami()
    return str(who["name"]), token


def _sync_code_to_bucket(user: str, bucket: str, token: str) -> None:
    """Sync local `projects/gemma4_vla` into the HF bucket in one batched call."""
    api = HfApi(token=token)
    bucket_id = f"{user}/{bucket}"
    uploads = [(str(p), f"code/projects/gemma4_vla/{p.name}") for p in sorted(LOCAL_PROJECT_DIR.glob("*.py"))]
    api.batch_bucket_files(bucket_id=bucket_id, add=uploads)
    print(f"Synced {len(uploads)} files -> hf://buckets/{bucket_id}/code/projects/gemma4_vla/")


def _snapshot_download_cmd(suites: list[str], local_dir: str = "/outputs") -> str:
    """Download LIBERO HDF5 suites directly from `yifengzhu-hf/LIBERO-datasets` via parallel hf-xet (~850 MB/s)."""
    patterns = [f"{s}/*" for s in suites]
    return (
        "python -c \"from huggingface_hub import snapshot_download; "
        f"snapshot_download('yifengzhu-hf/LIBERO-datasets', repo_type='dataset', "
        f"allow_patterns={patterns!r}, local_dir={local_dir!r})\""
    )


def _submit(
    *,
    name: str,
    script: str,
    flavor: str,
    timeout: str,
    bucket: str,
    user: str,
    token: str,
) -> None:
    image = FLAVOR_IMAGE[flavor]
    full_cmd = BOOTSTRAP_SH + "\n" + script.strip() + "\n"
    job = run_job(
        image=image,
        command=["bash", "-lc", full_cmd],
        flavor=flavor,
        timeout=timeout,
        name=name,
        env={
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "HF_HOME": "/outputs/hf",
        },
        secrets={"HF_TOKEN": token},
        volumes=[Volume(type="bucket", source=f"{user}/{bucket}", mount_path="/outputs")],
        token=token,
    )
    print(f"Submitted HF Job: {job.id}")
    print(f"Dashboard:        {job.url}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit Halo Gemma 4 VLA jobs to HuggingFace Jobs.")
    parser.add_argument("--bucket", type=str, default="halo-runs")
    parser.add_argument("--flavor", type=str, default="h200", choices=list(FLAVOR_IMAGE.keys()))
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare-libero", help="Download LIBERO HDF5 suites into the HF bucket (runs on cpu-upgrade).")
    p_prep.add_argument("--suites", type=str, default="libero_spatial,libero_object,libero_goal,libero_10,libero_90")

    p_sft = sub.add_parser("sft-polish", help="Run Halo SFT (fresh or warm-start polish) on HF Jobs.")
    p_sft.add_argument("--suites", type=str, default="libero_spatial")
    p_sft.add_argument("--init-ckpt", type=str, default="")
    p_sft.add_argument("--run-name", type=str, default="gemma4-e2b-vla-polish")
    p_sft.add_argument("--batch-size", type=int, default=32)
    p_sft.add_argument("--learning-rate", type=float, default=5e-5)
    p_sft.add_argument("--ce-sigma", type=float, default=0.5)
    p_sft.add_argument("--l1-weight", type=float, default=5.0)
    p_sft.add_argument("--random-crop", action="store_true")
    p_sft.add_argument("--num-epochs", type=float, default=1.0)
    p_sft.add_argument("--max-steps", type=int, default=-1)
    p_sft.add_argument("--eval-steps", type=int, default=500)
    p_sft.add_argument("--max-eval-samples", type=int, default=2000)
    p_sft.add_argument("--timeout", type=str, default="6h")
    p_sft.add_argument("--hub-repo", type=str, default="")

    p_ev = sub.add_parser("eval", help="Run closed-loop LIBERO MuJoCo EGL eval on HF Jobs.")
    p_ev.add_argument("--ckpt", type=str, required=True)
    p_ev.add_argument("--suite", type=str, default="libero_spatial")
    p_ev.add_argument("--trials", type=int, default=10)
    p_ev.add_argument("--replan-steps", type=int, default=2)
    p_ev.add_argument("--decode-mode", type=str, default="local_exp")
    p_ev.add_argument("--temporal-ensemble", action="store_true")
    p_ev.add_argument("--perturb-init-std", type=float, default=0.0)
    p_ev.add_argument("--save-video-dir", type=str, default="")
    p_ev.add_argument("--output-name", type=str, default="eval_hf.json")

    p_lock = sub.add_parser("lock-in", help="Run 100-trial official eval + perturbed-init eval + videos + general VLM regression check.")
    p_lock.add_argument("--ckpt", type=str, required=True)
    p_lock.add_argument("--replan-steps", type=int, default=2)
    p_lock.add_argument("--temporal-ensemble", action="store_true")
    p_lock.add_argument("--tag", type=str, default="champion")

    p_grpo = sub.add_parser("grpo", help="Run Stage 3 Online GRPO RL on HF Jobs.")
    p_grpo.add_argument("--sft-ckpt", type=str, required=True)
    p_grpo.add_argument("--run-name", type=str, default="gemma4-e2b-vla-grpo")
    p_grpo.add_argument("--rounds", type=int, default=40)
    p_grpo.add_argument("--group-size", type=int, default=6)
    p_grpo.add_argument("--replan-steps", type=int, default=2)
    p_grpo.add_argument("--temperature", type=float, default=0.20)
    p_grpo.add_argument("--top-k", type=int, default=4)
    p_grpo.add_argument("--kl-beta", type=float, default=0.02)

    args = parser.parse_args()
    user, token = _get_user_and_token()
    _sync_code_to_bucket(user, args.bucket, token)

    if args.cmd == "prepare-libero":
        suite_list = [s.strip() for s in args.suites.split(",") if s.strip()]
        _submit(
            name="vla-prepare-libero",
            script=_snapshot_download_cmd(suite_list),
            flavor="cpu-upgrade",
            timeout="1h",
            bucket=args.bucket,
            user=user,
            token=token,
        )
    elif args.cmd == "sft-polish":
        suite_list = [s.strip() for s in args.suites.split(",") if s.strip()]
        # Download directly onto 3 TB local NVMe via parallel hf-xet (~850 MB/s, ~90s for all 130 tasks)
        libero_dirs_arg = ",".join(f"/tmp/libero_nvme/{s}" for s in suite_list)
        dl_checks = f"mkdir -p /tmp/libero_nvme && {_snapshot_download_cmd(suite_list, local_dir='/tmp/libero_nvme')}"
        if args.init_ckpt:
            dl_checks += f"\nrm -rf /tmp/init_vla_ckpt && cp -r /outputs/{args.init_ckpt} /tmp/init_vla_ckpt"
            init_flag = "--init_from_vla_checkpoint=/tmp/init_vla_ckpt"
        else:
            init_flag = ""
        crop_flag = "--random_crop" if args.random_crop else ""
        hub_flag = f"--hub_repo={args.hub_repo}" if args.hub_repo else ""
        n_gpus = max(1, FLAVOR_GPUS.get(args.flavor, 1))
        launcher = (
            f"torchrun --nproc_per_node={n_gpus} -m projects.gemma4_vla.train_sft"
            if n_gpus > 1
            else "python -m projects.gemma4_vla.train_sft"
        )
        per_gpu_bs = max(1, args.batch_size // n_gpus)
        script = f"""
{dl_checks}
{launcher} \\
  --model_id=google/gemma-4-E2B-it \\
  --libero_dir={libero_dirs_arg} \\
  --output_dir=/outputs/checkpoints/{args.run_name} \\
  --image_size=224 \\
  --unfreeze_vision_top_layers=6 \\
  --ce_sigma={args.ce_sigma} \\
  --l1_weight={args.l1_weight} \\
  --batch_size={per_gpu_bs} \\
  --grad_accum=1 \\
  --learning_rate={args.learning_rate} \\
  --num_epochs={args.num_epochs} \\
  --max_steps={args.max_steps} \\
  --eval_steps={args.eval_steps} \\
  --save_steps={args.eval_steps} \\
  --max_eval_samples={args.max_eval_samples} \\
  {crop_flag} {init_flag} {hub_flag}
"""
        _submit(
            name=f"vla-{args.run_name}",
            script=script,
            flavor=args.flavor,
            timeout=args.timeout,
            bucket=args.bucket,
            user=user,
            token=token,
        )
    elif args.cmd == "eval":
        suite_list = [s.strip() for s in args.suite.split(",") if s.strip()]
        out_stem = args.output_name[:-5] if args.output_name.endswith(".json") else args.output_name
        eval_lines = [
            "rm -rf /tmp/eval_ckpt && cp -r /outputs/" + args.ckpt + " /tmp/eval_ckpt",
        ]
        te_flag = "--temporal_ensemble" if args.temporal_ensemble else ""
        pert_flag = f"--perturb_init_std={args.perturb_init_std}" if args.perturb_init_std > 0 else ""
        vid_flag = f"--save_video_dir=/outputs/{args.save_video_dir}" if args.save_video_dir else ""
        for s in suite_list:
            out_file = f"{out_stem}_{s}.json" if len(suite_list) > 1 else args.output_name
            eval_lines.append(
                f"python -m projects.gemma4_vla.eval_libero \\\n"
                f"  --checkpoint_dir=/tmp/eval_ckpt \\\n"
                f"  --suite={s} \\\n"
                f"  --trials_per_task={args.trials} \\\n"
                f"  --image_size=224 \\\n"
                f"  --replan_steps={args.replan_steps} \\\n"
                f"  --decode_mode={args.decode_mode} \\\n"
                f"  {te_flag} {pert_flag} {vid_flag} \\\n"
                f"  --output_json=/outputs/evals/{out_file}"
            )
        script = "\n".join(eval_lines)
        job_suffix = "all4" if len(suite_list) > 1 else suite_list[0]
        _submit(
            name=f"vla-eval-{job_suffix}",
            script=script,
            flavor=args.flavor,
            timeout="2h",
            bucket=args.bucket,
            user=user,
            token=token,
        )
    elif args.cmd == "lock-in":
        te_flag = "--temporal_ensemble" if args.temporal_ensemble else ""
        script = f"""
rm -rf /tmp/eval_ckpt && cp -r /outputs/{args.ckpt} /tmp/eval_ckpt
echo "=== 1/3: Official 100-trial libero_spatial eval + side-by-side rollout videos ==="
python -m projects.gemma4_vla.eval_libero \\
  --checkpoint_dir=/tmp/eval_ckpt \\
  --suite=libero_spatial \\
  --trials_per_task=10 \\
  --image_size=224 \\
  --replan_steps={args.replan_steps} \\
  --decode_mode=local_exp \\
  {te_flag} \\
  --save_video_dir=/outputs/videos/{args.tag} \\
  --output_json=/outputs/evals/{args.tag}_official_100.json

echo "=== 2/3: Unseen perturbed-init generalization eval (std=0.015, 50 trials) ==="
python -m projects.gemma4_vla.eval_libero \\
  --checkpoint_dir=/tmp/eval_ckpt \\
  --suite=libero_spatial \\
  --trials_per_task=5 \\
  --image_size=224 \\
  --replan_steps={args.replan_steps} \\
  --decode_mode=local_exp \\
  --perturb_init_std=0.015 \\
  {te_flag} \\
  --output_json=/outputs/evals/{args.tag}_perturbed_50.json

echo "=== 3/3: Base vs LoRA-active Gemma 4 E2B general capability regression check ==="
python -m projects.gemma4_vla.check_general_vlm \\
  --checkpoint_dir=/tmp/eval_ckpt \\
  --output_json=/outputs/evals/{args.tag}_general_vlm.json
"""
        _submit(
            name=f"vla-lockin-{args.tag}",
            script=script,
            flavor=args.flavor,
            timeout="2h",
            bucket=args.bucket,
            user=user,
            token=token,
        )
    elif args.cmd == "grpo":
        script = f"""
rm -rf /tmp/grpo_sft_ckpt && cp -r /outputs/{args.sft_ckpt} /tmp/grpo_sft_ckpt
python -m projects.gemma4_vla.train_grpo \\
  --sft_checkpoint=/tmp/grpo_sft_ckpt \\
  --output_dir=/outputs/checkpoints/{args.run_name} \\
  --rounds={args.rounds} \\
  --group_size={args.group_size} \\
  --image_size=224 \\
  --replan_steps={args.replan_steps} \\
  --temperature={args.temperature} \\
  --top_k={args.top_k} \\
  --kl_beta={args.kl_beta}
"""
        _submit(
            name=f"vla-{args.run_name}",
            script=script,
            flavor=args.flavor,
            timeout="4h",
            bucket=args.bucket,
            user=user,
            token=token,
        )


if __name__ == "__main__":
    main()
