"""
Stage 1 validation: parse sample execution plan JSONs against Pydantic schemas
and assert structural + semantic correctness.
"""

import json
import sys
from pathlib import Path

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).parent.parent))
from schemas.execution_plan import ExecutionPlan, SQLCall, RESTAPICall, ToolType, HTTPMethod

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"

results: list[tuple[str, bool, str]] = []


def check(name: str, fn):
    try:
        fn()
        results.append((name, True, ""))
        print(f"  [{PASS}] {name}")
    except Exception as e:
        results.append((name, False, str(e)))
        print(f"  [{FAIL}] {name}\n         {e}")


# ---------------------------------------------------------------------------
# Valid fixture: mixed SQL + REST plan
# ---------------------------------------------------------------------------
VALID_MIXED_PLAN = {
    "steps": [
        {
            "step_number": 1,
            "tool_type": "SQL",
            "call": {
                "query": "SELECT user_id, email, status FROM users WHERE status = 'active' LIMIT 50",
                "database_name": "enterprise_db"
            }
        },
        {
            "step_number": 2,
            "tool_type": "REST_API",
            "call": {
                "service_name": "crm_service",
                "endpoint": "/tickets",
                "method": "POST",
                "headers": {"Content-Type": "application/json"},
                "parameters": {
                    "user_id": 42,
                    "subject": "Onboarding issue",
                    "description": "User cannot complete email verification",
                    "priority": "high"
                }
            }
        },
        {
            "step_number": 3,
            "tool_type": "REST_API",
            "call": {
                "service_name": "notification_service",
                "endpoint": "/notifications/email",
                "method": "POST",
                "headers": {"Content-Type": "application/json"},
                "parameters": {
                    "to": ["user@example.com"],
                    "subject": "Your ticket has been created",
                    "template_id": "ticket_created_v2",
                    "template_vars": {"ticket_id": 9981, "priority": "high"}
                }
            }
        }
    ]
}

# ---------------------------------------------------------------------------
# Valid fixture: SQL-only plan
# ---------------------------------------------------------------------------
VALID_SQL_ONLY_PLAN = {
    "steps": [
        {
            "step_number": 1,
            "tool_type": "SQL",
            "call": {
                "query": (
                    "SELECT u.user_id, u.email, COUNT(o.order_id) AS order_count "
                    "FROM users u LEFT JOIN orders o ON u.user_id = o.user_id "
                    "WHERE u.status = 'active' GROUP BY u.user_id ORDER BY order_count DESC LIMIT 10"
                ),
                "database_name": "enterprise_db"
            }
        }
    ]
}

# ---------------------------------------------------------------------------
# Valid fixture: REST-only plan (GET with no headers)
# ---------------------------------------------------------------------------
VALID_REST_GET_PLAN = {
    "steps": [
        {
            "step_number": 1,
            "tool_type": "REST_API",
            "call": {
                "service_name": "crm_service",
                "endpoint": "/users",
                "method": "GET",
                "parameters": {"status": "suspended", "page": 1, "limit": 20}
            }
        }
    ]
}


# ---------------------------------------------------------------------------
# Tests: valid inputs
# ---------------------------------------------------------------------------
print("\n=== Valid Input Tests ===")

def test_mixed_plan_parses():
    plan = ExecutionPlan.model_validate(VALID_MIXED_PLAN)
    assert len(plan.steps) == 3
    assert plan.steps[0].tool_type == ToolType.SQL
    assert isinstance(plan.steps[0].call, SQLCall)
    assert plan.steps[1].tool_type == ToolType.REST_API
    assert isinstance(plan.steps[1].call, RESTAPICall)
    assert plan.steps[2].call.method == HTTPMethod.POST

check("Mixed SQL+REST plan parses correctly", test_mixed_plan_parses)


def test_sql_only_plan():
    plan = ExecutionPlan.model_validate(VALID_SQL_ONLY_PLAN)
    assert len(plan.steps) == 1
    sql_call = plan.steps[0].call
    assert isinstance(sql_call, SQLCall)
    assert "enterprise_db" == sql_call.database_name

check("SQL-only plan parses correctly", test_sql_only_plan)


def test_rest_get_no_headers():
    plan = ExecutionPlan.model_validate(VALID_REST_GET_PLAN)
    rest_call = plan.steps[0].call
    assert isinstance(rest_call, RESTAPICall)
    assert rest_call.headers is None
    assert rest_call.method == HTTPMethod.GET

check("REST GET plan with optional headers omitted", test_rest_get_no_headers)


def test_round_trip_json():
    plan = ExecutionPlan.model_validate(VALID_MIXED_PLAN)
    serialized = plan.model_dump_json()
    reloaded = ExecutionPlan.model_validate_json(serialized)
    assert len(reloaded.steps) == len(plan.steps)

check("Round-trip JSON serialization/deserialization", test_round_trip_json)


# ---------------------------------------------------------------------------
# Tests: invalid inputs must raise ValidationError
# ---------------------------------------------------------------------------
print("\n=== Rejection Tests (invalid inputs must be caught) ===")

def test_empty_steps_rejected():
    try:
        ExecutionPlan.model_validate({"steps": []})
        raise AssertionError("Should have raised ValidationError")
    except ValidationError:
        pass

check("Empty steps list is rejected", test_empty_steps_rejected)


def test_wrong_call_type_for_sql():
    bad = {
        "steps": [{
            "step_number": 1,
            "tool_type": "SQL",
            "call": {
                "service_name": "crm_service",
                "endpoint": "/users",
                "method": "GET",
                "parameters": {}
            }
        }]
    }
    try:
        ExecutionPlan.model_validate(bad)
        raise AssertionError("Should have raised ValidationError")
    except ValidationError:
        pass

check("REST_API call body under SQL tool_type is rejected", test_wrong_call_type_for_sql)


def test_invalid_http_method():
    bad = {
        "steps": [{
            "step_number": 1,
            "tool_type": "REST_API",
            "call": {
                "service_name": "notification_service",
                "endpoint": "/notifications/sms",
                "method": "PATCH",
                "parameters": {"to": "+15550001234", "message": "Hello"}
            }
        }]
    }
    try:
        ExecutionPlan.model_validate(bad)
        raise AssertionError("Should have raised ValidationError")
    except ValidationError:
        pass

check("Invalid HTTP method PATCH is rejected", test_invalid_http_method)


def test_missing_required_sql_fields():
    bad = {
        "steps": [{
            "step_number": 1,
            "tool_type": "SQL",
            "call": {"query": "SELECT 1"}
        }]
    }
    try:
        ExecutionPlan.model_validate(bad)
        raise AssertionError("Should have raised ValidationError")
    except ValidationError:
        pass

check("SQLCall missing database_name is rejected", test_missing_required_sql_fields)


def test_step_number_must_be_positive():
    bad = {
        "steps": [{
            "step_number": 0,
            "tool_type": "SQL",
            "call": {"query": "SELECT 1", "database_name": "enterprise_db"}
        }]
    }
    try:
        ExecutionPlan.model_validate(bad)
        raise AssertionError("Should have raised ValidationError")
    except ValidationError:
        pass

check("step_number=0 (below ge=1) is rejected", test_step_number_must_be_positive)


# ---------------------------------------------------------------------------
# Domain spec integrity check
# ---------------------------------------------------------------------------
print("\n=== Domain Spec Tests ===")

SPEC_PATH = Path(__file__).parent / "domain_specs.json"

def test_spec_file_loads():
    spec = json.loads(SPEC_PATH.read_text())
    assert "sql_schema" in spec
    assert "microservices" in spec

check("domain_specs.json loads and has top-level keys", test_spec_file_loads)


def test_spec_tables_present():
    spec = json.loads(SPEC_PATH.read_text())
    tables = spec["sql_schema"]["tables"]
    for expected in ("users", "orders", "activity_logs"):
        assert expected in tables, f"Missing table: {expected}"

check("SQL schema contains users, orders, activity_logs", test_spec_tables_present)


def test_spec_microservices_present():
    spec = json.loads(SPEC_PATH.read_text())
    svcs = spec["microservices"]
    assert "crm_service" in svcs
    assert "notification_service" in svcs
    assert len(svcs["crm_service"]["endpoints"]) >= 5
    assert len(svcs["notification_service"]["endpoints"]) >= 2

check("Microservices crm_service and notification_service are defined", test_spec_microservices_present)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
total = len(results)
passed = sum(1 for _, ok, _ in results if ok)
failed = total - passed

print(f"\n{'='*50}")
print(f"Results: {passed}/{total} passed", end="")
if failed:
    print(f"  |  {failed} FAILED")
    sys.exit(1)
else:
    print("  —  All checks passed.")
