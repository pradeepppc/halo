"""Generate physics-verified Halo SFT datasets and disjoint eval specs."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from projects.gemma4_mujoco.oracle import make_sft_row, solve_with_oracle
from projects.gemma4_mujoco.tasks import TASK_FAMILIES, generate_split


def build_split_jsonl(
    out_path: Path,
    start_seed: int,
    count_per_family: int,
) -> dict[str, int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tasks = generate_split(start_seed=start_seed, count_per_family=count_per_family)
    kept_by_family: Counter[str] = Counter()
    failed = 0

    with out_path.open("w", encoding="utf-8") as f:
        for task in tasks:
            try:
                messages, grade = solve_with_oracle(task)
            except Exception:
                failed += 1
                continue
            if not grade.success:
                failed += 1
                continue
            row = make_sft_row(task, messages, grade)
            f.write(json.dumps(row) + "\n")
            kept_by_family[task.family] += 1

    return {"kept": sum(kept_by_family.values()), "failed": failed, **dict(kept_by_family)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate MuJoCo tabletop SFT dataset for Halo.")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--train_per_family", type=int, default=200)
    parser.add_argument("--val_per_family", type=int, default=20)
    parser.add_argument("--train_start_seed", type=int, default=0)
    parser.add_argument("--val_start_seed", type=int, default=10000)
    parser.add_argument("--push_to_hub", type=str, default="")
    parser.add_argument("--private", action="store_true", default=True)
    args = parser.parse_args()

    train_path = args.output_dir / "train.jsonl"
    val_path = args.output_dir / "test.jsonl"

    train_stats = build_split_jsonl(train_path, args.train_start_seed, args.train_per_family)
    val_stats = build_split_jsonl(val_path, args.val_start_seed, args.val_per_family)

    summary = {
        "families": list(TASK_FAMILIES),
        "train": train_stats,
        "test": val_stats,
        "train_seed_range": [args.train_start_seed, args.train_start_seed + args.train_per_family - 1],
        "val_seed_range": [args.val_start_seed, args.val_start_seed + args.val_per_family - 1],
    }
    print(json.dumps(summary, indent=2))

    if args.push_to_hub:
        from datasets import Dataset, DatasetDict

        ds = DatasetDict(
            {
                "train": Dataset.from_json(str(train_path)),
                "test": Dataset.from_json(str(val_path)),
            }
        )
        ds.push_to_hub(args.push_to_hub, private=args.private)
        print(f"Pushed dataset to https://huggingface.co/datasets/{args.push_to_hub}")


if __name__ == "__main__":
    main()
