"""1-command reproducible evaluator (and Offline GRPO rollout collector) for Gemma 4 in MuJoCo."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from typing import Any

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from projects.gemma4_mujoco.sim import SYSTEM_PROMPT, TOOLS_SCHEMA, GradeResult, TabletopSim
from projects.gemma4_mujoco.tasks import TASK_FAMILIES, TaskSpec, generate_split

# Matches Gemma 4 native tool call blocks: <|tool_call>call:NAME{...}<tool_call|>
_GEMMA4_TOOL_RE = re.compile(
    r"<\|tool_call>call:([a-zA-Z0-9_]+)(\{.*?\})<tool_call\|>", re.DOTALL
)
# Fallback JSON tool call pattern: {"name": "...", "arguments": {...}}
_JSON_TOOL_RE = re.compile(r'\{\s*"name"\s*:\s*"([a-zA-Z0-9_]+)"\s*,\s*"arguments"\s*:\s*(\{.*?\})\s*\}', re.DOTALL)


def _parse_gemma4_args(raw: str) -> dict[str, Any]:
    """Parse Gemma 4's compact key:value or JSON argument object."""
    text = raw.strip()
    if text == "{}":
        return {}
    # Replace Gemma 4's <|"|> quote tokens with standard JSON double quotes
    text = text.replace('<|"|>', '"')
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Quote unquoted keys like {x:0.1,y:-0.2,z:0.18} -> {"x":0.1,"y":-0.2,"z":0.18}
    quoted = re.sub(r'([{\s,])([a-zA-Z_][a-zA-Z0-9_]*)\s*:', r'\1"\2":', text)
    try:
        parsed = json.loads(quoted)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    return {}


def extract_tool_calls(text: str) -> list[dict[str, Any]]:
    """Extract tool calls from a Gemma 4 assistant turn."""
    calls: list[dict[str, Any]] = []
    for match in _GEMMA4_TOOL_RE.finditer(text):
        name = match.group(1)
        args = _parse_gemma4_args(match.group(2))
        calls.append({"type": "function", "function": {"name": name, "arguments": args}})
    if calls:
        return calls

    for match in _JSON_TOOL_RE.finditer(text):
        name = match.group(1)
        args = _parse_gemma4_args(match.group(2))
        calls.append({"type": "function", "function": {"name": name, "arguments": args}})
    return calls


def strip_tool_markup(text: str) -> str:
    cleaned = _GEMMA4_TOOL_RE.sub("", text)
    cleaned = re.sub(r"<\|channel>thought.*?<channel\|>", "", cleaned, flags=re.DOTALL)
    return cleaned.strip()


def run_episode(
    model: Any,
    processor: Any,
    task: TaskSpec,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
) -> tuple[list[dict[str, Any]], GradeResult]:
    """Run one multi-turn tool-calling episode in MuJoCo."""
    sim = TabletopSim(task)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task.instruction},
    ]

    tokenizer = getattr(processor, "tokenizer", processor)
    stop_strings = ["<|tool_response>", "<turn|>", "<eos>"]

    for _ in range(task.max_turns):
        prompt_text = processor.apply_chat_template(
            messages,
            tools=TOOLS_SCHEMA,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0.0,
            "stop_strings": stop_strings,
            "tokenizer": tokenizer,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.95

        with torch.inference_mode():
            out_ids = model.generate(**inputs, **gen_kwargs)

        new_ids = out_ids[0][inputs["input_ids"].shape[-1] :]
        reply = tokenizer.decode(new_ids, skip_special_tokens=False)
        calls = extract_tool_calls(reply)

        if not calls:
            messages.append({"role": "assistant", "content": strip_tool_markup(reply)})
            break

        messages.append(
            {
                "role": "assistant",
                "content": strip_tool_markup(reply),
                "tool_calls": calls,
            }
        )
        for call in calls:
            fn = call["function"]
            obs = sim.execute_tool(fn["name"], fn["arguments"])
            messages.append({"role": "tool", "name": fn["name"], "content": obs})
            if sim.finished:
                break

        if sim.finished:
            break

    grade = sim.evaluate_goal(settle_first=True)
    return messages, grade


def load_model_and_processor(model_id: str, adapter_path: str | None = None) -> tuple[Any, Any]:
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, processor


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Gemma 4 on MuJoCo tabletop tasks.")
    parser.add_argument("--model_id", type=str, default="google/gemma-4-E4B-it")
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--start_seed", type=int, default=20000)
    parser.add_argument("--count_per_family", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--num_rollouts", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--output_json", type=Path, default=None)
    parser.add_argument("--save_offline_grpo_jsonl", type=Path, default=None)
    args = parser.parse_args()

    model, processor = load_model_and_processor(args.model_id, args.adapter_path)
    tasks = generate_split(start_seed=args.start_seed, count_per_family=args.count_per_family)

    per_family: dict[str, list[GradeResult]] = defaultdict(list)
    grpo_rows: list[dict[str, Any]] = []

    for idx, task in enumerate(tasks, start=1):
        completions: list[list[dict[str, Any]]] = []
        rewards: list[float] = []
        for _ in range(args.num_rollouts):
            messages, grade = run_episode(
                model,
                processor,
                task,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )
            per_family[task.family].append(grade)
            # Messages after [system, user] form the multi-turn completion
            completions.append(messages[2:])
            rewards.append(grade.shaped_reward)

        if args.save_offline_grpo_jsonl:
            grpo_rows.append(
                {
                    "task_id": task.task_id,
                    "family": task.family,
                    "seed": task.seed,
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": task.instruction},
                    ],
                    "completions": completions,
                    "rewards": rewards,
                    "tools": TOOLS_SCHEMA,
                }
            )
        if idx % 5 == 0 or idx == len(tasks):
            all_g = [g for gs in per_family.values() for g in gs]
            sr = sum(g.success for g in all_g) / max(1, len(all_g))
            mr = sum(g.shaped_reward for g in all_g) / max(1, len(all_g))
            print(f"[{idx}/{len(tasks)}] running success={sr:.3f} mean_reward={mr:.3f}", flush=True)

    all_grades = [g for gs in per_family.values() for g in gs]
    report: dict[str, Any] = {
        "model_id": args.model_id,
        "adapter_path": args.adapter_path,
        "start_seed": args.start_seed,
        "count_per_family": args.count_per_family,
        "num_rollouts": args.num_rollouts,
        "overall": {
            "episodes": len(all_grades),
            "success_rate": round(sum(g.success for g in all_grades) / max(1, len(all_grades)), 4),
            "mean_shaped_reward": round(sum(g.shaped_reward for g in all_grades) / max(1, len(all_grades)), 4),
            "mean_steps": round(sum(g.steps for g in all_grades) / max(1, len(all_grades)), 2),
            "collision_rate": round(sum(g.collisions > 0 for g in all_grades) / max(1, len(all_grades)), 4),
        },
        "by_family": {
            fam: {
                "episodes": len(per_family[fam]),
                "success_rate": round(sum(g.success for g in per_family[fam]) / max(1, len(per_family[fam])), 4),
                "mean_shaped_reward": round(
                    sum(g.shaped_reward for g in per_family[fam]) / max(1, len(per_family[fam])), 4
                ),
            }
            for fam in TASK_FAMILIES
            if per_family[fam]
        },
    }
    print(json.dumps(report, indent=2))

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.save_offline_grpo_jsonl:
        args.save_offline_grpo_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.save_offline_grpo_jsonl.open("w", encoding="utf-8") as f:
            for row in grpo_rows:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
