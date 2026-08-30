import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from schemas.execution_plan import ExecutionPlan


def _inject_no_additional(node: dict) -> dict:
    """Recursively inject additionalProperties: false on every object node."""
    node = copy.deepcopy(node)

    if "properties" in node or node.get("type") == "object":
        node["additionalProperties"] = False

    if "properties" in node:
        node["properties"] = {
            k: _inject_no_additional(v) for k, v in node["properties"].items()
        }

    if "$defs" in node:
        node["$defs"] = {
            k: _inject_no_additional(v) for k, v in node["$defs"].items()
        }

    if "items" in node:
        node["items"] = _inject_no_additional(node["items"])

    for combiner in ("anyOf", "oneOf", "allOf"):
        if combiner in node:
            node[combiner] = [_inject_no_additional(s) for s in node[combiner]]

    return node


def build_strict_schema(pydantic_cls) -> dict:
    """Return strict JSON Schema with additionalProperties: false on all objects."""
    raw = copy.deepcopy(pydantic_cls.model_json_schema())
    return _inject_no_additional(raw)


def build_strict_schema_str(pydantic_cls) -> str:
    """Return JSON string of the strict schema."""
    return json.dumps(build_strict_schema(pydantic_cls))


def _walk_all_nodes(node, visited=None):
    """Yield every dict node in the schema tree."""
    if visited is None:
        visited = set()
    node_id = id(node)
    if node_id in visited:
        return
    visited.add(node_id)
    yield node
    if "properties" in node:
        for v in node["properties"].values():
            yield from _walk_all_nodes(v, visited)
    if "$defs" in node:
        for v in node["$defs"].values():
            yield from _walk_all_nodes(v, visited)
    if "items" in node:
        yield from _walk_all_nodes(node["items"], visited)
    for combiner in ("anyOf", "oneOf", "allOf"):
        if combiner in node:
            for s in node[combiner]:
                yield from _walk_all_nodes(s, visited)


if __name__ == "__main__":
    schema = build_strict_schema(ExecutionPlan)
    print(json.dumps(schema, indent=2))

    assert schema.get("additionalProperties") is False, \
        "Root must have additionalProperties: false"

    defs = schema.get("$defs", {})
    for name, defn in defs.items():
        if defn.get("type") == "object" or "properties" in defn:
            assert defn.get("additionalProperties") is False, \
                f"$defs['{name}'] is an object but lacks additionalProperties: false"

    for node in _walk_all_nodes(schema):
        if isinstance(node, dict) and (node.get("type") == "object" or "properties" in node):
            assert node.get("additionalProperties") is False, \
                f"Object node missing additionalProperties: false — {list(node.keys())}"

    print("\nAll assertions passed.")
