"""
Core generation engine: enumerates slot combinations per template,
samples prompt variants, and emits SFT records in two formats:

  text     — Qwen2.5 native ChatML string (consumed by Unsloth directly)
  messages — role/content list (consumed via tokenizer.apply_chat_template)

Using both fields avoids silent template mismatches when switching between
Qwen and Llama model families during Stage 3 experiments.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
from pathlib import Path
from typing import Iterator

from data.chatml_formatter import format_chatml_text
from data.templates import ALL_TEMPLATES, SYSTEM_PROMPT

SEED = 42
TRAIN_RATIO = 0.82
MAX_PER_TEMPLATE = 12


def _slot_combinations(slots: dict[str, list]) -> list[dict]:
    if not slots:
        return [{}]
    keys = list(slots.keys())
    values = list(slots.values())
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def _stable_id(template_id: str, prompt: str) -> str:
    digest = hashlib.sha1(f"{template_id}|{prompt}".encode()).hexdigest()[:8]
    return f"{template_id}_{digest}"


def _generate_examples(template: dict) -> Iterator[dict]:
    combos = _slot_combinations(template["slots"])
    variants = template["prompt_variants"]
    seen: set[str] = set()
    count = 0

    for combo in combos:
        for variant in variants:
            if count >= MAX_PER_TEMPLATE:
                return
            try:
                prompt = variant.format(**combo)
                plan = template["make_plan"](combo)
                key = f"{prompt}|{json.dumps(plan, sort_keys=True)}"
                if key in seen:
                    continue
                seen.add(key)
                yield {
                    "id": _stable_id(template["id"], prompt),
                    "category": template["category"],
                    "complexity": template["complexity"],
                    "edge_type": template.get("edge_type"),
                    "prompt": prompt,
                    "plan": plan,
                }
                count += 1
            except (KeyError, IndexError):
                continue


def generate_dataset(templates: list[dict] = ALL_TEMPLATES, seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    raw: list[dict] = []

    for tmpl in templates:
        examples = list(_generate_examples(tmpl))
        rng.shuffle(examples)
        raw.extend(examples)

    rng.shuffle(raw)

    split_idx = int(len(raw) * TRAIN_RATIO)
    for i, ex in enumerate(raw):
        ex["split"] = "train" if i < split_idx else "eval"

    return raw


def to_sft_record(ex: dict) -> dict:
    """
    Produce a training record with both ChatML text and structured messages.

    The `text` field is the canonical Qwen2.5 ChatML-formatted string used
    directly by Unsloth's SFTTrainer when dataset_text_field="text".
    The `messages` field enables HuggingFace apply_chat_template() for
    adapter-free Llama-family training.
    """
    completion = json.dumps(ex["plan"], separators=(",", ":"))
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": ex["prompt"]},
        {"role": "assistant", "content": completion},
    ]
    return {
        "id": ex["id"],
        "text": format_chatml_text(messages),
        "messages": messages,
        "metadata": {
            "category": ex["category"],
            "complexity": ex["complexity"],
            "edge_type": ex["edge_type"],
            "split": ex["split"],
        },
    }


def write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  Wrote {len(records):>4} records → {path}")
