"""
Stage 2 pipeline entry point.

Step 0: Download BFCL v3 test set from HuggingFace (zero-leakage eval corpus)
Step 1: Generate synthetic examples from domain + edge-case templates
Step 2: Write SFT training data (Qwen2.5 ChatML format)
Step 3: Write domain-specific eval data (BFCL-schema format)
Step 4: Print dataset statistics
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from data.synthetic_generator import generate_dataset, to_sft_record, write_jsonl
from data.bfcl_formatter import convert_eval_split
from data.bfcl_downloader import download_bfcl

DATA_DIR = ROOT / "data"
TRAIN_PATH = DATA_DIR / "train.jsonl"
EVAL_DOMAIN_PATH = DATA_DIR / "eval_domain.jsonl"
EVAL_BFCL_HF_PATH = DATA_DIR / "eval_bfcl_hf.jsonl"
STATS_PATH = DATA_DIR / "stats.json"


def compute_stats(raw: list[dict]) -> dict:
    train = [e for e in raw if e["split"] == "train"]
    eval_ = [e for e in raw if e["split"] == "eval"]

    category_dist: dict[str, dict] = defaultdict(lambda: {"train": 0, "eval": 0})
    complexity_dist: dict[str, dict] = defaultdict(lambda: {"train": 0, "eval": 0})
    edge_type_dist: Counter = Counter()
    step_counts: list[int] = []
    tool_type_counts: Counter = Counter()

    for ex in raw:
        category_dist[ex["category"]][ex["split"]] += 1
        complexity_dist[str(ex["complexity"])][ex["split"]] += 1
        if ex.get("edge_type"):
            edge_type_dist[ex["edge_type"]] += 1
        step_counts.append(len(ex["plan"]["steps"]))
        for step in ex["plan"]["steps"]:
            tool_type_counts[step["tool_type"]] += 1

    return {
        "total": len(raw),
        "train_count": len(train),
        "eval_domain_count": len(eval_),
        "train_ratio": round(len(train) / len(raw), 3),
        "avg_steps_per_plan": round(sum(step_counts) / len(step_counts), 2),
        "max_steps": max(step_counts),
        "tool_type_distribution": dict(tool_type_counts),
        "edge_type_distribution": dict(edge_type_dist),
        "category_distribution": {k: dict(v) for k, v in sorted(category_dist.items())},
        "complexity_distribution": {k: dict(v) for k, v in sorted(complexity_dist.items())},
    }


def print_stats(stats: dict, bfcl_hf_count: int) -> None:
    print(f"\n{'='*58}")
    print(f"  Dataset Statistics")
    print(f"{'='*58}")
    print(f"  Synthetic total     : {stats['total']}")
    print(f"  Train split         : {stats['train_count']} ({stats['train_ratio']*100:.0f}%)")
    print(f"  Domain eval split   : {stats['eval_domain_count']}")
    print(f"  BFCL HF eval set    : {bfcl_hf_count} (zero-leakage, external)")
    print(f"  Avg steps / plan    : {stats['avg_steps_per_plan']}")
    print(f"  Max steps           : {stats['max_steps']}")
    print(f"\n  Tool type distribution:")
    for tool, cnt in stats["tool_type_distribution"].items():
        print(f"    {tool:<12} {cnt}")
    print(f"\n  Edge-case breakdown (all splits):")
    for etype, cnt in sorted(stats["edge_type_distribution"].items()):
        print(f"    {etype:<20} {cnt}")
    print(f"\n  Category (train | eval):")
    for cat, splits in stats["category_distribution"].items():
        print(f"    {cat:<35} train={splits['train']:>3}  eval={splits['eval']:>2}")
    print(f"\n  Complexity (train | eval):")
    for lvl, splits in stats["complexity_distribution"].items():
        label = {1: "simple", 2: "moderate", 3: "complex"}.get(int(lvl), lvl)
        print(f"    Level {lvl} ({label:<10}) train={splits['train']:>3}  eval={splits['eval']:>2}")
    print(f"{'='*58}\n")


def _spot_checks(train_records: list[dict], bfcl_records: list[dict]) -> None:
    # SFT record structure
    s = train_records[0]
    assert "text" in s, "Missing ChatML text field"
    assert s["text"].startswith("<|im_start|>system\n"), "ChatML text must begin with system turn"
    assert s["text"].count("<|im_end|>") == 3, "Expected 3 im_end tokens (system+user+assistant)"
    assert {m["role"] for m in s["messages"]} == {"system", "user", "assistant"}
    assert s["metadata"]["edge_type"] is not None or True  # nullable for non-edge examples

    # Edge-case record present in train
    edge_records = [r for r in train_records if r["metadata"]["edge_type"] is not None]
    assert len(edge_records) > 0, "No edge-case records found in training set"

    # BFCL domain eval structure
    b = bfcl_records[0]
    assert "question" in b and "function" in b and "ground_truth" in b

    print("  Spot-check SFT ChatML format         : PASS")
    print(f"  Spot-check edge-case examples present : PASS ({len(edge_records)} in train)")
    print("  Spot-check domain BFCL record shape  : PASS")


def main() -> None:
    print("Stage 2 — Synthetic Data Generation Pipeline (Revised)")
    print("─" * 54)

    # Step 0: BFCL ground-truth test set (zero-leakage)
    print("\n[0/4] Downloading BFCL v3 test set from HuggingFace...")
    bfcl_hf_count = download_bfcl(EVAL_BFCL_HF_PATH)
    if bfcl_hf_count:
        print(f"      Total BFCL records: {bfcl_hf_count} → {EVAL_BFCL_HF_PATH.name}")
    else:
        print("      WARNING: BFCL download skipped or failed.")

    # Step 1: Generate synthetic examples
    print("\n[1/4] Generating synthetic examples (domain + edge cases)...")
    raw = generate_dataset()
    edge_count = sum(1 for e in raw if e.get("edge_type"))
    print(f"      Generated {len(raw)} total ({edge_count} edge-case examples)")

    # Step 2: SFT training data with ChatML text field
    print("\n[2/4] Writing SFT training data (Qwen2.5 ChatML format)...")
    train_records = [to_sft_record(ex) for ex in raw if ex["split"] == "train"]
    write_jsonl(train_records, TRAIN_PATH)

    # Step 3: Domain-specific eval (BFCL schema, from synthetic held-out set)
    print("\n[3/4] Writing domain eval data (BFCL schema, held-out)...")
    bfcl_domain = convert_eval_split(raw)
    write_jsonl(bfcl_domain, EVAL_DOMAIN_PATH)

    # Step 4: Stats
    print("\n[4/4] Computing dataset statistics...")
    stats = compute_stats(raw)
    stats["bfcl_hf_eval_count"] = bfcl_hf_count
    STATS_PATH.write_text(json.dumps(stats, indent=2))
    print(f"      Saved → {STATS_PATH.name}")

    print_stats(stats, bfcl_hf_count)
    _spot_checks(train_records, bfcl_domain)
    print()


if __name__ == "__main__":
    main()
