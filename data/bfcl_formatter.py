"""
Converts raw execution plan examples into Berkeley Function Calling Leaderboard (BFCL)
format for evaluation. Ground truth is expressed as a list of function calls
(one per step) that the AST-matching evaluator will compare against.
"""

from __future__ import annotations

import json
from typing import Any

# ---------------------------------------------------------------------------
# BFCL tool schema: two tools model the execution engine's capabilities.
# ---------------------------------------------------------------------------

BFCL_FUNCTIONS: list[dict] = [
    {
        "name": "execute_sql",
        "description": (
            "Execute a SQL SELECT query against the enterprise relational database. "
            "Tables: users, orders, activity_logs."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The raw SQL query string to execute.",
                },
                "database_name": {
                    "type": "string",
                    "description": "Target database identifier.",
                    "enum": ["enterprise_db"],
                },
            },
            "required": ["query", "database_name"],
        },
    },
    {
        "name": "call_rest_api",
        "description": (
            "Invoke a REST API endpoint on a registered internal microservice. "
            "Available services: crm_service, notification_service."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "service_name": {
                    "type": "string",
                    "description": "Logical microservice name.",
                    "enum": ["crm_service", "notification_service"],
                },
                "endpoint": {
                    "type": "string",
                    "description": "Relative endpoint path, e.g. /users or /tickets/42.",
                },
                "method": {
                    "type": "string",
                    "enum": ["GET", "POST", "PUT", "DELETE"],
                },
                "headers": {
                    "type": "object",
                    "description": "Optional HTTP headers.",
                    "additionalProperties": {"type": "string"},
                },
                "parameters": {
                    "type": "object",
                    "description": "Query parameters for GET; request body for POST/PUT.",
                },
            },
            "required": ["service_name", "endpoint", "method", "parameters"],
        },
    },
]


# ---------------------------------------------------------------------------
# Conversion helpers
# ---------------------------------------------------------------------------

def _step_to_function_call(step: dict) -> dict:
    """Map one ExecutionPlan step to a BFCL ground-truth function call entry."""
    call = step["call"]
    if step["tool_type"] == "SQL":
        return {
            "execute_sql": {
                "query": call["query"],
                "database_name": call["database_name"],
            }
        }
    # REST_API
    fc: dict[str, Any] = {
        "service_name": call["service_name"],
        "endpoint": call["endpoint"],
        "method": call["method"],
        "parameters": call.get("parameters", {}),
    }
    if call.get("headers"):
        fc["headers"] = call["headers"]
    return {"call_rest_api": fc}


def to_bfcl_record(ex: dict) -> dict:
    """
    Convert a raw example dict to BFCL format.

    BFCL schema:
      id         — unique example identifier
      question   — [[{"role": "user", "content": "..."}]]
      function   — list of available tool schemas
      ground_truth — list of {function_name: {args}} dicts, one per plan step
    """
    ground_truth = [_step_to_function_call(step) for step in ex["plan"]["steps"]]

    return {
        "id": ex["id"],
        "question": [[{"role": "user", "content": ex["prompt"]}]],
        "function": BFCL_FUNCTIONS,
        "ground_truth": ground_truth,
        "metadata": {
            "category": ex["category"],
            "complexity": ex["complexity"],
        },
    }


def convert_eval_split(raw_examples: list[dict]) -> list[dict]:
    """Filter to eval split and convert all examples to BFCL format."""
    return [to_bfcl_record(ex) for ex in raw_examples if ex["split"] == "eval"]
