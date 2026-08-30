"""
Stage 5 — Automated 4-Way Evaluation Suite.

Arms:
  1  Base model  + Unconstrained decoding
  2  Base model  + Constrained decoding  (strict prompt + JSON extraction)
  3  SFT (QLoRA) + Unconstrained decoding
  4  SFT (QLoRA) + Constrained decoding  (strict prompt + JSON extraction)

Datasets:
  A  eval_domain.jsonl   — synthetic held-out, our schemas   (semantic + structural)
  B  eval_bfcl_hf.jsonl  — Berkeley Function Calling Leaderboard v3, out-of-domain
                           (structural only; see data/bfcl_downloader.py for attribution)

Attribution — BFCL v3:
  Yan, S., et al. "Berkeley Function Calling Leaderboard." UC Berkeley, 2024.
  Dataset: https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard
  License: Apache 2.0
  Used here for out-of-domain evaluation only. No BFCL data was used during training.

Usage:
  python evals/run_evals.py                          # 50 examples, domain only
  python evals/run_evals.py --full                   # all examples, both datasets
  python evals/run_evals.py --include-bfcl           # 50 + BFCL
  python evals/run_evals.py --base-model <path>      # override base model
  python evals/run_evals.py --adapter-path <path>    # point to QLoRA checkpoint
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from evals.metrics import (
    ArmMetrics, ExampleScore,
    aggregate, score_example, score_example_structural_only,
)
from schemas.execution_plan import ExecutionPlan

DATA_DIR  = ROOT / "data"
EVALS_DIR = ROOT / "evals"
REPORT_PATH = EVALS_DIR / "report.md"

DOMAIN_EVAL = DATA_DIR / "eval_domain.jsonl"
BFCL_EVAL   = DATA_DIR / "eval_bfcl_hf.jsonl"

DEFAULT_BASE_MODEL  = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_ADAPTER_DIR = str(ROOT / "training" / "adapters")

ARM_LABELS = {
    "arm1": "Base + Unconstrained",
    "arm2": "Base + Constrained",
    "arm3": "SFT  + Unconstrained",
    "arm4": "SFT  + Constrained",
}

# ---------------------------------------------------------------------------
# System prompt (must match training data)
# ---------------------------------------------------------------------------

try:
    from data.templates import SYSTEM_PROMPT
except Exception:
    SYSTEM_PROMPT = "You are an Enterprise Execution Engine. Translate the user's natural language request into a structured JSON ExecutionPlan."

CONSTRAINED_SUFFIX = (
    "\n\nIMPORTANT: Respond ONLY with a valid JSON object. "
    "No explanation, no markdown code fences, no preamble. "
    "Start your response with { and end with }."
)

# ---------------------------------------------------------------------------
# mlx-lm inference
# ---------------------------------------------------------------------------

def _load_mlx(base_model: str, adapter_path: Optional[str] = None):
    try:
        from mlx_lm import load
        if adapter_path and Path(adapter_path).exists():
            model, tokenizer = load(base_model, adapter_path=adapter_path)
        else:
            model, tokenizer = load(base_model)
        return model, tokenizer
    except Exception as e:
        print(f"  [ERROR] Failed to load model: {e}")
        return None, None


def _build_prompt(user_message: str, constrained: bool, tokenizer) -> str:
    system = SYSTEM_PROMPT
    if constrained:
        system = system + CONSTRAINED_SUFFIX

    messages = [
        {"role": "system", "content": system},
        {"role": "user",   "content": user_message},
    ]

    try:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return prompt
    except Exception:
        # Fallback: manual ChatML
        return (
            f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{user_message}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )


def _extract_json(text: str) -> str:
    """Pull the first {...} block out of raw model output."""
    text = text.strip()
    # Strip markdown code fences
    text = re.sub(r"```(?:json)?\s*", "", text).strip()
    text = re.sub(r"```\s*$", "", text).strip()
    try:
        json.loads(text)
        return text
    except Exception:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        candidate = match.group(0)
        try:
            json.loads(candidate)
            return candidate
        except Exception:
            return candidate
    return text


def _infer(model, tokenizer, user_message: str, constrained: bool, max_tokens: int = 512) -> str:
    if model is None or tokenizer is None:
        return ""
    try:
        from mlx_lm import generate
        prompt = _build_prompt(user_message, constrained, tokenizer)
        output = generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, verbose=False)
        if constrained:
            output = _extract_json(output)
        return output.strip()
    except Exception as e:
        return ""


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _get_user_message(record: dict, is_bfcl_hf: bool) -> str:
    """Extract the plain user text from a record."""
    if is_bfcl_hf:
        return record.get("question", "")
    q = record.get("question", [])
    if isinstance(q, list) and q and isinstance(q[0], list):
        return q[0][0].get("content", "")
    if isinstance(q, list) and q and isinstance(q[0], dict):
        return q[0].get("content", "")
    return str(q)


def _ground_truth_plan(record: dict) -> dict:
    """Reconstruct ExecutionPlan dict from domain eval record."""
    steps = []
    for i, gt_call in enumerate(record.get("ground_truth", []), start=1):
        if "execute_sql" in gt_call:
            c = gt_call["execute_sql"]
            steps.append({
                "step_number": i,
                "tool_type": "SQL",
                "call": {"query": c.get("query", ""), "database_name": c.get("database_name", "enterprise_db")},
            })
        elif "call_rest_api" in gt_call:
            c = gt_call["call_rest_api"]
            steps.append({
                "step_number": i,
                "tool_type": "REST_API",
                "call": {
                    "service_name": c.get("service_name", ""),
                    "endpoint":     c.get("endpoint", ""),
                    "method":       c.get("method", "GET"),
                    "parameters":   c.get("parameters", {}),
                    "headers":      c.get("headers"),
                },
            })
    return {"steps": steps}


# ---------------------------------------------------------------------------
# Single-arm runner
# ---------------------------------------------------------------------------

def run_arm_on_dataset(
    arm_key: str,
    model,
    tokenizer,
    examples: list[dict],
    max_examples: int,
    is_bfcl_hf: bool,
    constrained: bool,
) -> list[ExampleScore]:
    arm_label = ARM_LABELS[arm_key]
    subset = examples[:max_examples] if max_examples > 0 else examples
    scores: list[ExampleScore] = []

    print(f"\n  Running {arm_label} on {len(subset)} examples ({'BFCL HF' if is_bfcl_hf else 'Domain'})...")

    for i, rec in enumerate(subset, start=1):
        user_msg  = _get_user_message(rec, is_bfcl_hf)
        generated = _infer(model, tokenizer, user_msg, constrained)

        if is_bfcl_hf:
            score = score_example_structural_only(rec["id"], generated)
        else:
            gt_plan = _ground_truth_plan(rec)
            score   = score_example(rec["id"], generated, gt_plan)

        scores.append(score)

        if i % 10 == 0 or i == len(subset):
            pct_valid = sum(s.is_valid_json for s in scores) / len(scores) * 100
            print(f"    [{i:>3}/{len(subset)}] valid_json={pct_valid:.0f}%")

    return scores


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def _fmt(val: Optional[float], suffix: str = "%") -> str:
    return f"{val:.1f}{suffix}" if val is not None else "N/A"


def _metrics_row(label: str, metrics: ArmMetrics) -> str:
    return (
        f"| {label:<32} "
        f"| {_fmt(metrics.pct_valid_json):>10} "
        f"| {_fmt(metrics.pct_schema_compliant):>12} "
        f"| {_fmt(metrics.sql_ast_match_rate):>14} "
        f"| {_fmt(metrics.rest_micro_precision):>17} "
        f"| {_fmt(metrics.rest_micro_recall):>14} "
        f"| {_fmt(metrics.rest_micro_f1):>12} "
        f"| {_fmt(metrics.rest_macro_accuracy):>16} |"
    )


def _table_header() -> str:
    h = (
        f"| {'Arm':<32} "
        f"| {'Valid JSON %':>10} "
        f"| {'Schema Cmpl %':>12} "
        f"| {'SQL AST Match %':>14} "
        f"| {'REST µ-Precision':>17} "
        f"| {'REST µ-Recall':>14} "
        f"| {'REST µ-F1':>12} "
        f"| {'REST Macro Acc':>16} |"
    )
    sep = "|" + "|".join(["-" * (len(col) + 2) for col in h.split("|")[1:-1]]) + "|"
    return h + "\n" + sep


def generate_report(
    domain_arm_metrics: dict[str, ArmMetrics],
    bfcl_arm_metrics:   dict[str, ArmMetrics],
    args: argparse.Namespace,
) -> str:
    ts = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    lines: list[str] = []

    lines += [
        "# Enterprise Execution Engine — Evaluation Report",
        "",
        f"**Generated:** {ts}  ",
        f"**Base model:** `{args.base_model}`  ",
        f"**Adapter:** `{args.adapter_path}`  ",
        f"**Max examples / dataset:** {'all' if args.full else args.max_examples}  ",
        f"**Inference backend:** mlx-lm (Apple Silicon native)  ",
        "",
        "---",
        "",
        "## Thesis",
        "",
        "> Constrained decoding (strict prompt + JSON extraction) improves structural validity.",
        "> SFT rewires domain reasoning. Their combination (Arm 4) achieves both.",
        "",
        "---",
    ]

    lines += [
        "",
        "## Section 1 — Domain Eval (`eval_domain.jsonl`)",
        "",
        "_Synthetic held-out set, our schemas. Full semantic + structural scoring._",
        "",
        _table_header(),
    ]
    for arm_key, label in ARM_LABELS.items():
        m = domain_arm_metrics.get(arm_key)
        if m:
            lines.append(_metrics_row(label, m))

    n_domain = next(iter(domain_arm_metrics.values())).n_examples if domain_arm_metrics else 0
    lines += ["", f"_n = {n_domain} examples per arm_", ""]

    if bfcl_arm_metrics:
        lines += [
            "---",
            "",
            "## Section 2 — BFCL Benchmark (`eval_bfcl_hf.jsonl`) — Out-of-Domain Robustness",
            "",
            "_Berkeley Function Calling Leaderboard v3 (simple + multiple + sql categories)._  ",
            "_Structural metrics only — model generates ExecutionPlan format, BFCL uses different schemas._",
            "",
            "| Arm                             | Valid JSON % | Schema Cmpl % |",
            "|---------------------------------|-------------|---------------|",
        ]
        for arm_key, label in ARM_LABELS.items():
            m = bfcl_arm_metrics.get(arm_key)
            if m:
                lines.append(
                    f"| {label:<31} | {_fmt(m.pct_valid_json):>11} | {_fmt(m.pct_schema_compliant):>13} |"
                )
        n_bfcl = next(iter(bfcl_arm_metrics.values())).n_examples if bfcl_arm_metrics else 0
        lines += ["", f"_n = {n_bfcl} examples per arm_", ""]

    lines += [
        "---",
        "",
        "## Thesis Validation Summary",
        "",
    ]

    arm1 = domain_arm_metrics.get("arm1")
    arm2 = domain_arm_metrics.get("arm2")
    arm3 = domain_arm_metrics.get("arm3")
    arm4 = domain_arm_metrics.get("arm4")

    if arm1 and arm2 and arm3 and arm4:
        lines += [
            "| Claim | Evidence |",
            "|-------|----------|",
            f"| Constrained decoding improves structural validity | Arm 2 vs Arm 1: Valid JSON Δ = {arm2.pct_valid_json - arm1.pct_valid_json:+.1f}% |",
            f"| SFT improves domain reasoning | Arm 3 vs Arm 1: Schema Cmpl Δ = {arm3.pct_schema_compliant - arm1.pct_schema_compliant:+.1f}% |",
            f"| SFT + Constrained is best overall | Arm 4 vs Arm 1: Valid JSON Δ = {arm4.pct_valid_json - arm1.pct_valid_json:+.1f}% |",
            "",
        ]

    lines += [
        "---",
        "",
        "_Report generated by `evals/run_evals.py` — Enterprise Execution Engine Portfolio Project_",
    ]

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="4-way eval suite (mlx-lm backend)")
    p.add_argument("--base-model",   default=DEFAULT_BASE_MODEL)
    p.add_argument("--adapter-path", default=DEFAULT_ADAPTER_DIR)
    p.add_argument("--max-examples", type=int, default=50)
    p.add_argument("--full",         action="store_true", help="Run all examples")
    p.add_argument("--include-bfcl", action="store_true", help="Also run BFCL benchmark")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    max_ex = 0 if args.full else args.max_examples

    print("=" * 60)
    print("  Stage 5 — 4-Way Evaluation Suite (mlx-lm)")
    print("=" * 60)
    print(f"  Base model   : {args.base_model}")
    print(f"  Adapter path : {args.adapter_path}")
    print(f"  Max examples : {'all' if args.full else args.max_examples}")
    print(f"  BFCL enabled : {args.full or args.include_bfcl}")

    adapter_exists = Path(args.adapter_path).exists()

    print("\n[1/3] Loading eval datasets...")
    domain_examples = _load_jsonl(DOMAIN_EVAL)
    bfcl_examples   = _load_jsonl(BFCL_EVAL) if (args.full or args.include_bfcl) else []
    print(f"  Domain examples : {len(domain_examples)}")
    print(f"  BFCL examples   : {len(bfcl_examples)}")

    print("\n[2/3] Running inference across all 4 arms...")

    domain_results: dict[str, list[ExampleScore]] = {}
    bfcl_results:   dict[str, list[ExampleScore]] = {}

    # Load base model once for arms 1+2
    print(f"\n  Loading base model: {args.base_model}")
    base_model, base_tokenizer = _load_mlx(args.base_model)

    for arm_key, constrained in [("arm1", False), ("arm2", True)]:
        domain_results[arm_key] = run_arm_on_dataset(
            arm_key, base_model, base_tokenizer, domain_examples, max_ex,
            is_bfcl_hf=False, constrained=constrained,
        )
        if bfcl_examples:
            bfcl_results[arm_key] = run_arm_on_dataset(
                arm_key, base_model, base_tokenizer, bfcl_examples, max_ex,
                is_bfcl_hf=True, constrained=constrained,
            )

    # Free base model memory before loading SFT
    del base_model, base_tokenizer

    # Load SFT model once for arms 3+4
    if adapter_exists:
        print(f"\n  Loading SFT model: {args.base_model} + {args.adapter_path}")
        sft_model, sft_tokenizer = _load_mlx(args.base_model, adapter_path=args.adapter_path)

        for arm_key, constrained in [("arm3", False), ("arm4", True)]:
            domain_results[arm_key] = run_arm_on_dataset(
                arm_key, sft_model, sft_tokenizer, domain_examples, max_ex,
                is_bfcl_hf=False, constrained=constrained,
            )
            if bfcl_examples:
                bfcl_results[arm_key] = run_arm_on_dataset(
                    arm_key, sft_model, sft_tokenizer, bfcl_examples, max_ex,
                    is_bfcl_hf=True, constrained=constrained,
                )
    else:
        print(f"\n  [SKIP] No adapter found at {args.adapter_path} — skipping arms 3 & 4.")

    # Aggregate
    print("\n[3/3] Aggregating metrics and generating report...")

    domain_arm_metrics: dict[str, ArmMetrics] = {
        k: aggregate(v, ARM_LABELS[k], "domain") for k, v in domain_results.items()
    }
    bfcl_arm_metrics: dict[str, ArmMetrics] = {
        k: aggregate(v, ARM_LABELS[k], "bfcl_hf") for k, v in bfcl_results.items()
    }

    # Terminal summary
    print("\n" + "=" * 60)
    print("  Domain Eval — Quick Summary")
    print("=" * 60)
    print(f"  {'Arm':<28} {'Valid JSON':>10} {'Schema OK':>10} {'SQL AST':>8} {'REST-µF1':>10}")
    print("  " + "-" * 70)
    for arm_key, label in ARM_LABELS.items():
        m = domain_arm_metrics.get(arm_key)
        if m:
            print(f"  {label:<28} {_fmt(m.pct_valid_json):>10} {_fmt(m.pct_schema_compliant):>10} "
                  f"{_fmt(m.sql_ast_match_rate):>8} {_fmt(m.rest_micro_f1):>10}")

    if bfcl_arm_metrics:
        print("\n" + "=" * 60)
        print("  BFCL HF Eval — Structural Robustness")
        print("=" * 60)
        for arm_key, label in ARM_LABELS.items():
            m = bfcl_arm_metrics.get(arm_key)
            if m:
                print(f"  {label:<28} {_fmt(m.pct_valid_json):>10} {_fmt(m.pct_schema_compliant):>10}")

    report_md = generate_report(domain_arm_metrics, bfcl_arm_metrics, args)
    REPORT_PATH.write_text(report_md, encoding="utf-8")
    print(f"\n  Report saved → {REPORT_PATH}")
    print("\n" + report_md)


if __name__ == "__main__":
    main()
