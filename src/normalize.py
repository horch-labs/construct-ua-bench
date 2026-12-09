import copy
import json
import re
from pathlib import Path

from .constants import ABBREVIATIONS_PATH, FULL_SCHEMA_PATH

DATE_KEYS = {"dateSigned", "startDate", "endDate"}
# Identifiers where whitespace carries no meaning ("УГВ 249/30-23" == "УГВ249/30-23"); removed before
# normalize_text, so punctuation still separates the parts ("16/12" != "1/612").
NO_SPACE_KEYS = {"contractNumber"}
ALTERNATIVES = "_alternatives"
_DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:[T ].*)?$")

def _to_date(value):
    # Keep the calendar date as written: "2026-11-20T00:00:00+02:00" -> "2026-11-20".
    # Don't convert to UTC, that would shift midnight Kyiv time to the previous day.
    if isinstance(value, str):
        m = _DATE_RE.match(value.strip())
        if m:
            return m.group(1)
    return value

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
_APOSTROPHES_RE = re.compile(r"[’ʼ`ʹ]")
# Latin letters that look identical to Cyrillic ones -> Cyrillic. Models (and gold) mix them up
# on Ukrainian scans ("C/210-16" with Latin C vs "С/210-16" with Cyrillic Es). Applied before
# casefold: uppercase B/H/M/T/K only look alike in uppercase (b != в, h != н, ...).
_HOMOGLYPHS = str.maketrans("ABCEHIKMOPTXYaceiopxy", "АВСЕНІКМОРТХУасеіорху")
_PUNCT_RE = re.compile(r"[^\w\s']")  # everything except letters, digits, spaces, apostrophes

def normalize_text(text: str) -> str:
    """Canonical form of a free-text value: lowercase, unified apostrophes,
    Latin look-alikes mapped to Cyrillic, common Ukrainian words reduced to one abbreviation,
    punctuation (quotes included) replaced by spaces, collapsed whitespace."""
    text = text.translate(_HOMOGLYPHS)
    text = text.casefold() # pretty much the same as `lower`` but is more reliable for some languages  
    text = _APOSTROPHES_RE.sub("'", text)
    for pattern, short in _ABBREV_RE:
        text = pattern.sub(short, text)
    # after abbreviations: their patterns rely on "-" and "." ("фізична особа - підприємець")
    text = _PUNCT_RE.sub(" ", text)
    return " ".join(text.split())

def _walk(obj, key=None):
    if isinstance(obj, dict):
        return {k: _walk(v, k) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_walk(v, key) for v in obj]
    if key in DATE_KEYS:
        return _to_date(obj)
    if isinstance(obj, str):
        if key in NO_SPACE_KEYS:
            obj = "".join(obj.split())
        return normalize_text(obj)
    return obj

def load_schema(path=FULL_SCHEMA_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))

def _properties(node: dict, defs: dict) -> dict:
    """Collect object properties of a schema node, following $ref and allOf."""
    if "$ref" in node:
        node = defs[node["$ref"].split("/")[-1]]
    props = dict(node.get("properties", {}))
    for sub in node.get("allOf", []):
        props = {**_properties(sub, defs), **props}
    return props

_DROP = object()  # marks a value whose shape contradicts the schema


def _project(obj, node: dict, defs: dict):
    """Project obj onto the schema node; returns _DROP if obj has the wrong shape.

    The type the schema expects decides, not the type of the data: any value whose type
    differs from the schema (a list where an object is expected, "104.5" where a number is
    expected, etc.) is dropped. None is kept (it means "no value", not a wrong type).
    """
    if "$ref" in node:
        return _project(obj, defs[node["$ref"].split("/")[-1]], defs)
    if obj is None:
        return None
    props = _properties(node, defs)
    expected = node.get("type") or ("object" if props else "array" if "items" in node else None)

    if expected == "array":
        if not isinstance(obj, list):
            return _DROP
        projected = (_project(v, node.get("items", {}), defs) for v in obj)
        return [v for v in projected if v is not _DROP]
    if expected == "object":
        if not isinstance(obj, dict):
            return _DROP
        if not props:  # free-form object
            return obj
        projected = {k: _project(obj[k], sub, defs) for k, sub in props.items() if k in obj}
        projected = {k: v for k, v in projected.items() if v is not _DROP}
        # Gold annotation: partial patches of this object that are also correct answers
        # (see eval.gold_variants). Projected with the same node, empty ones dropped.
        if isinstance(obj.get(ALTERNATIVES), list):
            alts = [_project(a, node, defs) for a in obj[ALTERNATIVES]]
            alts = [a for a in alts if isinstance(a, dict) and a]
            if alts:
                projected[ALTERNATIVES] = alts
        return projected
    if expected is not None and not _is_type(obj, expected):
        return _DROP
    return obj

def _is_type(value, expected: str) -> bool:
    # bool is a subclass of int in Python, so it has to be excluded from the numeric types.
    if expected == "string":
        return isinstance(value, str)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    return True  # unknown type: keep

def project(contract: dict, schema: dict) -> dict:
    """Keep only the fields described by the schema (nested objects and lists included);
    values whose shape contradicts the schema are dropped."""
    projected = _project(contract, schema, schema.get("$defs", {}))
    return {} if projected is _DROP or projected is None else projected

def normalize(contract: dict, schema: dict | None = None) -> dict:
    """Return a normalized copy of the contract.

    - keeps only fields from `schema` (default: schemas/full_schema.json), plus
      `_alternatives` lists of gold objects (projected and normalized the same way)
    - dates reduced to YYYY-MM-DD (dateSigned, period.*, items[].deliveryDate.*)
    - whitespace removed from contractNumber
    - other strings passed through normalize_text (lowercase, abbreviations, punctuation, spacing)
    """
    contract = project(copy.deepcopy(contract), schema if schema is not None else load_schema())
    return _walk(contract)
