"""General capability regression check for Gemma 4 E2B VLA (base vs LoRA-active vs adapter-disabled).

Verifies that fine-tuning LoRA adapters + action heads on LIBERO-Spatial preserves Gemma 4 E2B's
general language reasoning, arithmetic, spatial logic, and instruction-following capabilities
(both with the robotics LoRA active and with `disable_adapter()` for exact 0-forgetting chat mode).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any

import torch
from transformers import AutoProcessor

from projects.gemma4_vla.model import Gemma4ParallelActionModel

PROMPTS: list[dict[str, str]] = [
    {"id": "math_1", "q": "What is 17 * 24? Reply with only the integer.", "ans": "408"},
    {"id": "math_2", "q": "If a robot moves 3.5 cm per step for 12 steps, how many centimeters does it travel? Reply with only the integer.", "ans": "42"},
    {"id": "math_3", "q": "A box holds 8 bowls. How many full boxes are needed for 56 bowls? Reply with only the integer.", "ans": "7"},
    {"id": "math_4", "q": "Compute 1000 - 347. Reply with only the integer.", "ans": "653"},
    {"id": "math_5", "q": "What is (15 + 9) / 4? Reply with only the integer.", "ans": "6"},
    {"id": "logic_1", "q": "The red mug is left of the blue plate. The green bowl is right of the blue plate. Which item is in the middle? Reply with two words.", "ans": "blue plate"},
    {"id": "logic_2", "q": "A bowl is inside the top drawer. Before picking up the bowl, what must the robot open first? Reply in 2-4 words.", "ans": "drawer"},
    {"id": "logic_3", "q": "All Franka Panda arms have 7 joints. Robot A is a Franka Panda arm. How many joints does Robot A have? Reply with only the integer.", "ans": "7"},
    {"id": "logic_4", "q": "If North is +Y and East is +X, which direction is -X? Reply with one word.", "ans": "west"},
    {"id": "logic_5", "q": "Which is heavier: 1 kilogram of steel or 500 grams of feathers? Reply in 3-5 words.", "ans": "steel"},
    {"id": "fact_1", "q": "What is the capital of France? Reply with one word.", "ans": "paris"},
    {"id": "fact_2", "q": "What is the chemical symbol for water? Reply with the formula only.", "ans": "h2o"},
    {"id": "fact_3", "q": "How many degrees are in a right angle? Reply with only the integer.", "ans": "90"},
    {"id": "fact_4", "q": "Which planet is known as the Red Planet? Reply with one word.", "ans": "mars"},
    {"id": "fact_5", "q": "In Python, what keyword defines a function? Reply with one word.", "ans": "def"},
    {"id": "inst_1", "q": "Return valid JSON with keys 'action' set to 'grasp' and 'object' set to 'bowl'. Output JSON only.", "ans": "grasp"},
    {"id": "inst_2", "q": "List the numbers 1, 2, 3 separated by commas and nothing else.", "ans": "1, 2, 3"},
    {"id": "inst_3", "q": "Answer YES or NO: Is 29 a prime number?", "ans": "yes"},
    {"id": "inst_4", "q": "Answer YES or NO: Can a closed gripper pick up a wide bowl without opening first?", "ans": "no"},
    {"id": "inst_5", "q": "What is the opposite of 'open'? Reply with one word.", "ans": "close"},
]


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _score_mode(backbone: Any, processor: Any, device: torch.device) -> dict[str, Any]:
    correct = 0
    rows: list[dict[str, Any]] = []
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor

    for item in PROMPTS:
        messages = [{"role": "user", "content": [{"type": "text", "text": item["q"]}]}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.inference_mode():
            out_ids = backbone.generate(
                **inputs,
                max_new_tokens=32,
                do_sample=False,
            )
        gen = tokenizer.decode(out_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        ok = _normalize(item["ans"]) in _normalize(gen)
        if item["id"] == "inst_1":
            try:
                parsed = json.loads(gen.strip("` \n").removeprefix("json").strip())
                ok = parsed.get("action") == "grasp" and parsed.get("object") == "bowl"
            except Exception:
                ok = False
        correct += int(ok)
        rows.append({"id": item["id"], "expected": item["ans"], "output": gen, "ok": ok})

    return {
        "correct": correct,
        "total": len(PROMPTS),
        "accuracy": round(correct / len(PROMPTS), 4),
        "items": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="General capability regression check for Gemma 4 E2B VLA.")
    parser.add_argument("--checkpoint_dir", type=Path, default=None)
    parser.add_argument(
        "--checkpoint_repo",
        type=str,
        default="",
        help="Optional public HuggingFace model repo ID to auto-download when --checkpoint_dir is omitted.",
    )
    parser.add_argument("--output_json", type=Path, required=True)
    args = parser.parse_args()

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
    vla = Gemma4ParallelActionModel.from_vla_checkpoint(ckpt_path, device=device)
    vla.eval()
    processor = AutoProcessor.from_pretrained(vla.model_id)

    # 1. With VLA LoRA adapter active
    lora_active = _score_mode(vla.backbone, processor, device)
    # 2. With LoRA adapter disabled (exact unmodified google/gemma-4-E2B-it base weights)
    with vla.backbone.disable_adapter():
        base_model = _score_mode(vla.backbone, processor, device)

    report = {
        "checkpoint_dir": ckpt_label,
        "base_model_id": vla.model_id,
        "base_accuracy": base_model["accuracy"],
        "base_correct": f"{base_model['correct']}/{base_model['total']}",
        "lora_active_accuracy": lora_active["accuracy"],
        "lora_active_correct": f"{lora_active['correct']}/{lora_active['total']}",
        "base_details": base_model,
        "lora_active_details": lora_active,
    }
    print(
        json.dumps(
            {
                "base_correct": report["base_correct"],
                "base_accuracy": report["base_accuracy"],
                "lora_active_correct": report["lora_active_correct"],
                "lora_active_accuracy": report["lora_active_accuracy"],
            },
            indent=2,
        ),
        flush=True,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
