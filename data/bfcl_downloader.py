"""
Downloads BFCL v3 questions and ground-truth answers directly from
gorilla-llm/Berkeley-Function-Calling-Leaderboard on HuggingFace.

Categories pulled:
  BFCL_v3_simple   — 400 single-function questions
  BFCL_v3_multiple — 200 multi-function questions
  BFCL_v3_sql      — 100 SQL generation questions

Ground truth lives in possible_answer/{name}. These files use list-wrapped
parameter values to accommodate equivalent-but-distinct valid completions
(e.g., unit=["units", ""] means either is acceptable for AST matching).

No BFCL example is ever present in our synthetic training data — the sources
are structurally disjoint, providing zero train-test leakage by construction.

--- Attribution ---
This module downloads the Berkeley Function Calling Leaderboard (BFCL) v3 dataset,
released by UC Berkeley's Sky Computing Lab under the Apache 2.0 license.

Dataset:  https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard
Paper:    Yan, S., et al. "Berkeley Function Calling Leaderboard." UC Berkeley, 2024.
          https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html

This project uses BFCL exclusively for out-of-domain evaluation.
No BFCL data was used during training.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

HF_REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"

CATEGORIES: list[tuple[str, str]] = [
    ("BFCL_v3_simple.json",   "possible_answer/BFCL_v3_simple.json"),
    ("BFCL_v3_multiple.json", "possible_answer/BFCL_v3_multiple.json"),
    ("BFCL_v3_sql.json",      "possible_answer/BFCL_v3_sql.json"),
]


def _load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _normalize_question(raw_question: Any) -> str:
    """
    BFCL has two question formats depending on category:
      simple/multiple: [[{"role": "user", "content": "..."}]]  (nested list)
      sql:             [{"role": "user", "content": "..."}]    (flat list)
    Both collapse to the user's content string.
    """
    if not raw_question:
        return ""
    first = raw_question[0]
    if isinstance(first, list):
        turn = first[0]
    elif isinstance(first, dict):
        turn = first
    else:
        return str(raw_question)
    return turn.get("content", "")


def _infer_category(filename: str) -> str:
    stem = Path(filename).stem
    return stem.replace("BFCL_v3_", "")


def download_bfcl(output_path: Path) -> int:
    """
    Download all three BFCL v3 categories, merge questions with answers,
    normalise the schema, and write to `output_path` as JSONL.

    Returns the number of records written.
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("  ERROR: huggingface_hub not installed. Run: pip install huggingface_hub", file=sys.stderr)
        return 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0

    with output_path.open("w", encoding="utf-8") as out_f:
        for q_file, a_file in CATEGORIES:
            category = _infer_category(q_file)
            print(f"  Fetching {q_file} + {a_file} ...")

            try:
                q_path = hf_hub_download(repo_id=HF_REPO, filename=q_file, repo_type="dataset")
                a_path = hf_hub_download(repo_id=HF_REPO, filename=a_file, repo_type="dataset")
            except Exception as e:
                print(f"    WARNING: Could not download {q_file}: {e}", file=sys.stderr)
                continue

            questions = _load_jsonl(q_path)
            answers = _load_jsonl(a_path)

            # Index answers by id for O(1) join
            answer_map: dict[str, list[dict]] = {
                rec["id"]: rec["ground_truth"] for rec in answers
            }

            for q in questions:
                qid = q["id"]
                ground_truth = answer_map.get(qid, [])
                record = {
                    "id": qid,
                    "bfcl_category": category,
                    "question": _normalize_question(q["question"]),
                    "function": q.get("function", []),
                    "ground_truth": ground_truth,
                }
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                total += 1

            print(f"    {len(questions):>4} records  (category={category})")

    return total
