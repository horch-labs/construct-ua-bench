import copy
import json
import re
from pathlib import Path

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

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"
ABBREVIATIONS_PATH = Path(__file__).resolve().parent / "abbreviations.txt"

def load_abbreviations(path=ABBREVIATIONS_PATH) -> list[tuple[str, str]]:
    """Read `<regex> => <short>` rules, one per line; blank lines and `#` comments are skipped.
    Order is preserved: longer phrases must come first in the file."""
    rules = []
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        pattern, sep, short = line.rpartition("=>")
        if not sep or not pattern.strip() or not short.strip():
            raise ValueError(f"{path}:{lineno}: expected '<regex> => <short>', got {line!r}")
        rules.append((pattern.strip(), short.strip()))
    return rules

def compile_abbreviations(rules) -> list[tuple[re.Pattern, str]]:
    # Whole-word match, case-insensitive; an optional trailing "." is swallowed.
    return [(re.compile(rf"(?<!\w)(?:{pattern})(?!\w)\.?", re.IGNORECASE), short) for pattern, short in rules]

_ABBREV_RE = compile_abbreviations(load_abbreviations())
_QUOTES_RE = re.compile(r"[«»\"„“”]")
_APOSTROPHES_RE = re.compile(r"[’ʼ`ʹ]")

def normalize_text(text: str) -> str:
    """Canonical form of a free-text value: lowercase, unified quotes/apostrophes,
    common Ukrainian words reduced to one abbreviation, collapsed whitespace."""
    text = text.casefold() # pretty much the same as `lower`` but is more reliable for some languages  
    text = _APOSTROPHES_RE.sub("'", text)
    text = _QUOTES_RE.sub("\"", text)
    for pattern, short in _ABBREV_RE:
        text = pattern.sub(short, text)
    return " ".join(text.split())

def _walk(obj, key=None):
    if isinstance(obj, dict):
        return {k: _walk(v, k) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_walk(v, key) for v in obj]
    if key in DATE_KEYS:
        return _to_date(obj)
    if isinstance(obj, str):
        return normalize_text(obj)
    return obj

SIMPLE_SCHEMA_PATH = DOCS_DIR / "simple_schema.json"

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

def normalize(contract: dict) -> dict:
    """Return a normalized copy of the contract.

    - keeps only fields from docs/simple_schema.json
    - dates reduced to YYYY-MM-DD (dateSigned, period.*, items[].deliveryDate.*)
    - other strings passed through normalize_text (lowercase, abbreviations, spacing)
    """
    contract = project(copy.deepcopy(contract), load_schema())
    return _walk(contract)
