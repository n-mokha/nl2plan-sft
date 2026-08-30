"""
Stage 5 scoring primitives.

Structural  — valid JSON, Pydantic schema compliance
SQL         — sqlglot AST match with WHERE-predicate-order normalisation (Q3: option C)
REST        — parameter Precision & Recall, micro (per-step) and macro (per-plan) (Q4: option C)
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

try:
    import sqlglot
    from sqlglot import expressions as exp
    SQLGLOT_OK = True
except ImportError:
    SQLGLOT_OK = False

sys.path.insert(0, str(Path(__file__).parent.parent))
from schemas.execution_plan import ExecutionPlan


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class RESTStepScore:
    precision: float
    recall: float

    @property
    def f1(self) -> float:
        denom = self.precision + self.recall
        return 2 * self.precision * self.recall / denom if denom else 0.0


@dataclass
class ExampleScore:
    example_id: str
    is_valid_json: bool
    is_schema_compliant: bool
    sql_ast_match: Optional[bool] = None       # None when no SQL steps
    rest_micro: Optional[RESTStepScore] = None  # per-step average
    rest_macro: Optional[float] = None          # 0.0 or 1.0 — whole-plan pass/fail


@dataclass
class ArmMetrics:
    arm_name: str
    dataset: str
    n_examples: int
    pct_valid_json: float
    pct_schema_compliant: float
    sql_ast_match_rate: Optional[float]
    rest_micro_precision: Optional[float]
    rest_micro_recall: Optional[float]
    rest_micro_f1: Optional[float]
    rest_macro_accuracy: Optional[float]


# ---------------------------------------------------------------------------
# Structural metrics
# ---------------------------------------------------------------------------

def is_valid_json(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except (json.JSONDecodeError, TypeError):
        return False


def is_schema_compliant(text: str) -> bool:
    try:
        ExecutionPlan.model_validate_json(text)
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# SQL metrics — binary with WHERE-predicate-order normalisation
# ---------------------------------------------------------------------------

def _flatten_and_predicates(node) -> list:
    """Recursively collect leaf predicates from an AND tree."""
    if isinstance(node, exp.And):
        return _flatten_and_predicates(node.left) + _flatten_and_predicates(node.right)
    return [node]


def _normalise_sql(query: str) -> Optional[str]:
    """
    Parse with sqlglot, sort WHERE predicates lexicographically, re-serialise.
    Returns None when the query cannot be parsed.
    """
    if not SQLGLOT_OK:
        return query.strip().upper()
    try:
        tree = sqlglot.parse_one(query)
    except Exception:
        return None

    where = tree.find(exp.Where)
    if where is not None:
        predicates = _flatten_and_predicates(where.this)
        sorted_sql = sorted(p.sql() for p in predicates)
        rebuilt = " AND ".join(sorted_sql)
        try:
            new_cond = sqlglot.parse_one(rebuilt)
            where.set("this", new_cond)
        except Exception:
            pass

    return tree.sql().strip()


def sql_ast_match(generated: str, ground_truth: str) -> bool:
    gen_norm = _normalise_sql(generated)
    gt_norm = _normalise_sql(ground_truth)
    if gen_norm is None or gt_norm is None:
        return False
    return gen_norm == gt_norm


# ---------------------------------------------------------------------------
# REST metrics — precision, recall, F1 at parameter level
# ---------------------------------------------------------------------------

def _param_keys(params: dict) -> set[str]:
    """Flat set of top-level parameter keys, ignoring step-reference values."""
    return {k for k, v in params.items() if not (isinstance(v, str) and v.startswith("{{"))}


def score_rest_step(gen_call: dict, gt_call: dict) -> RESTStepScore:
    """Score one REST step's parameters against ground truth."""
    gen_keys = _param_keys(gen_call.get("parameters", {}))
    gt_keys = _param_keys(gt_call.get("parameters", {}))

    if not gt_keys and not gen_keys:
        return RESTStepScore(precision=1.0, recall=1.0)

    intersection = gen_keys & gt_keys
    precision = len(intersection) / len(gen_keys) if gen_keys else 0.0
    recall = len(intersection) / len(gt_keys) if gt_keys else 0.0
    return RESTStepScore(precision=precision, recall=recall)


def score_rest_micro(gen_steps: list[dict], gt_steps: list[dict]) -> RESTStepScore:
    """Average precision & recall across all matched REST steps."""
    rest_gen = [s for s in gen_steps if s.get("tool_type") == "REST_API"]
    rest_gt = [s for s in gt_steps if s.get("tool_type") == "REST_API"]

    if not rest_gt:
        return RESTStepScore(precision=1.0, recall=1.0)

    step_scores: list[RESTStepScore] = []
    for i, gt_step in enumerate(rest_gt):
        gen_step = rest_gen[i] if i < len(rest_gen) else {}
        step_scores.append(score_rest_step(
            gen_step.get("call", {}),
            gt_step.get("call", {}),
        ))

    avg_p = sum(s.precision for s in step_scores) / len(step_scores)
    avg_r = sum(s.recall for s in step_scores) / len(step_scores)
    return RESTStepScore(precision=avg_p, recall=avg_r)


def score_rest_macro(gen_plan: dict, gt_plan: dict) -> float:
    """Whole-plan pass (1.0) or fail (0.0) based on all REST steps matching."""
    rest_gt = [s for s in gt_plan.get("steps", []) if s.get("tool_type") == "REST_API"]
    rest_gen = [s for s in gen_plan.get("steps", []) if s.get("tool_type") == "REST_API"]

    if not rest_gt:
        return 1.0

    if len(rest_gen) != len(rest_gt):
        return 0.0

    for gen_s, gt_s in zip(rest_gen, rest_gt):
        score = score_rest_step(gen_s.get("call", {}), gt_s.get("call", {}))
        if score.precision < 1.0 or score.recall < 1.0:
            return 0.0
    return 1.0


# ---------------------------------------------------------------------------
# Per-example scoring
# ---------------------------------------------------------------------------

def _extract_sql_pairs(gen_plan: dict, gt_plan: dict) -> list[tuple[str, str]]:
    """Zip SQL steps from generated and ground truth plans."""
    gen_sql = [s["call"]["query"] for s in gen_plan.get("steps", [])
               if s.get("tool_type") == "SQL" and "call" in s]
    gt_sql = [s["call"]["query"] for s in gt_plan.get("steps", [])
              if s.get("tool_type") == "SQL" and "call" in s]
    return list(zip(gen_sql, gt_sql))


def score_example(example_id: str, generated_text: str, ground_truth_plan: dict) -> ExampleScore:
    """Score one generated output against its ground-truth ExecutionPlan dict."""
    valid = is_valid_json(generated_text)
    compliant = is_schema_compliant(generated_text) if valid else False

    sql_match: Optional[bool] = None
    rest_micro: Optional[RESTStepScore] = None
    rest_macro: Optional[float] = None

    if compliant:
        try:
            gen_plan = json.loads(generated_text)
        except Exception:
            gen_plan = {}

        sql_pairs = _extract_sql_pairs(gen_plan, ground_truth_plan)
        if sql_pairs:
            sql_match = all(sql_ast_match(g, r) for g, r in sql_pairs)

        gt_steps = ground_truth_plan.get("steps", [])
        has_rest = any(s.get("tool_type") == "REST_API" for s in gt_steps)
        if has_rest:
            rest_micro = score_rest_micro(gen_plan.get("steps", []), gt_steps)
            rest_macro = score_rest_macro(gen_plan, ground_truth_plan)

    return ExampleScore(
        example_id=example_id,
        is_valid_json=valid,
        is_schema_compliant=compliant,
        sql_ast_match=sql_match,
        rest_micro=rest_micro,
        rest_macro=rest_macro,
    )


def score_example_structural_only(example_id: str, generated_text: str) -> ExampleScore:
    """Structural-only scoring for out-of-domain examples (BFCL benchmark)."""
    valid = is_valid_json(generated_text)
    compliant = is_schema_compliant(generated_text) if valid else False
    return ExampleScore(
        example_id=example_id,
        is_valid_json=valid,
        is_schema_compliant=compliant,
    )


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate(scores: list[ExampleScore], arm_name: str, dataset: str) -> ArmMetrics:
    n = len(scores)
    if n == 0:
        return ArmMetrics(arm_name=arm_name, dataset=dataset, n_examples=0,
                          pct_valid_json=0, pct_schema_compliant=0,
                          sql_ast_match_rate=None, rest_micro_precision=None,
                          rest_micro_recall=None, rest_micro_f1=None,
                          rest_macro_accuracy=None)

    pct_valid = sum(s.is_valid_json for s in scores) / n * 100
    pct_compliant = sum(s.is_schema_compliant for s in scores) / n * 100

    sql_scores = [s.sql_ast_match for s in scores if s.sql_ast_match is not None]
    sql_rate = (sum(sql_scores) / len(sql_scores) * 100) if sql_scores else None

    rest_micro_scores = [s.rest_micro for s in scores if s.rest_micro is not None]
    if rest_micro_scores:
        avg_p = sum(s.precision for s in rest_micro_scores) / len(rest_micro_scores)
        avg_r = sum(s.recall for s in rest_micro_scores) / len(rest_micro_scores)
        micro = RESTStepScore(precision=avg_p, recall=avg_r)
    else:
        micro = None

    macro_scores = [s.rest_macro for s in scores if s.rest_macro is not None]
    macro_acc = (sum(macro_scores) / len(macro_scores) * 100) if macro_scores else None

    return ArmMetrics(
        arm_name=arm_name,
        dataset=dataset,
        n_examples=n,
        pct_valid_json=round(pct_valid, 1),
        pct_schema_compliant=round(pct_compliant, 1),
        sql_ast_match_rate=round(sql_rate, 1) if sql_rate is not None else None,
        rest_micro_precision=round(micro.precision * 100, 1) if micro else None,
        rest_micro_recall=round(micro.recall * 100, 1) if micro else None,
        rest_micro_f1=round(micro.f1 * 100, 1) if micro else None,
        rest_macro_accuracy=round(macro_acc, 1) if macro_acc is not None else None,
    )
