import copy
import json
import re
from pathlib import Path

SIMPLE_SCHEMA_PATH = Path(__file__).resolve().parent.parent / "docs" / "simple_schema.json"

DATE_KEYS = {"dateSigned", "startDate", "endDate"}
_DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:[T ].*)?$")


def _to_date(value):
    # Keep the calendar date as written: "2026-11-20T00:00:00+02:00" -> "2026-11-20".
    # Don't convert to UTC, that would shift midnight Kyiv time to the previous day.
    if isinstance(value, str):
        m = _DATE_RE.match(value.strip())
        if m:
            return m.group(1)
    return value


def _walk(obj):
    if isinstance(obj, dict):
        return {k: _to_date(v) if k in DATE_KEYS else _walk(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_walk(v) for v in obj]
    return obj


def load_schema(path=SIMPLE_SCHEMA_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _properties(node: dict, defs: dict) -> dict:
    """Collect object properties of a schema node, following $ref and allOf."""
    if "$ref" in node:
        node = defs[node["$ref"].split("/")[-1]]
    props = dict(node.get("properties", {}))
    for sub in node.get("allOf", []):
        props = {**_properties(sub, defs), **props}
    return props


def _project(obj, node: dict, defs: dict):
    if "$ref" in node:
        return _project(obj, defs[node["$ref"].split("/")[-1]], defs)
    if isinstance(obj, list):
        return [_project(v, node.get("items", {}), defs) for v in obj]
    if isinstance(obj, dict):
        props = _properties(node, defs)
        if not props:
            return obj
        return {k: _project(obj[k], sub, defs) for k, sub in props.items() if k in obj}
    return obj


def project(contract: dict, schema: dict) -> dict:
    """Keep only the fields described by the schema (nested objects and lists included)."""
    return _project(contract, schema, schema.get("$defs", {}))


_DEFAULT_SCHEMA = None


def normalize(contract: dict, schema="simple") -> dict:
    """Return a normalized copy of the contract.

    - keeps only fields from docs/simple_schema.json (pass a schema dict to use another
      one, or schema=None to keep all fields)
    - dates reduced to YYYY-MM-DD (dateSigned, period.*, items[].deliveryDate.*)
    """
    global _DEFAULT_SCHEMA
    if schema == "simple":
        if _DEFAULT_SCHEMA is None:
            _DEFAULT_SCHEMA = load_schema()
        schema = _DEFAULT_SCHEMA
    contract = copy.deepcopy(contract)
    if schema is not None:
        contract = project(contract, schema)
    return _walk(contract)
