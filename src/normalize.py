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

# Full form (regex, matched case-insensitively on whole words) -> canonical short form.
# Longer phrases go first so "приватне акціонерне товариство" wins over "акціонерне товариство".
ABBREVIATIONS = [
    # legal forms
    (r"товариство з обмеженою відповідальністю", "тов"),
    (r"товариство з додатковою відповідальністю", "тдв"),
    (r"приватне акціонерне товариство", "прат"),
    (r"публічне акціонерне товариство", "пат"),
    (r"акціонерне товариство", "ат"),
    (r"фізична особа\s*-\s*підприємець", "фоп"),
    (r"комунальне некомерційне підприємство", "кнп"),
    (r"комунальне підприємство", "кп"),
    (r"державне підприємство", "дп"),
    (r"приватне підприємство", "пп"),
    # settlements and regions
    (r"селище міського типу", "смт"),
    (r"місто", "м."),
    (r"село", "с."),
    (r"селище", "с-ще"),
    (r"область", "обл."),
    (r"обл", "обл."),
    (r"район", "р-н"),
    # street types and buildings
    (r"вулиця", "вул."),
    (r"вул", "вул."),
    (r"проспект|просп|пр-т", "просп."),
    (r"провулок|пров", "пров."),
    (r"бульвар|бульв|бул", "бул."),
    (r"площа|пл", "пл."),
    (r"будинок|буд", "буд."),
    (r"корпус|корп", "корп."),
    (r"квартира|кв", "кв."),
    (r"офіс|оф", "оф."),
    # units
    (r"штука|штуки|штук|шт", "шт."),
    (r"кілограм|кілограмів|кг", "кг"),
    (r"кіловат-година|кіловат-годин|квт\s*[·*-]?\s*год", "квт·год"),
    (r"упаковка|упаковок|уп", "уп."),
    (r"комплект|комплектів|компл", "компл."),
    (r"послуга|послуги", "посл."),
]
_ABBREV_RE = [
    (re.compile(rf"(?<!\w)(?:{pattern})(?!\w)\.?", re.IGNORECASE), short) for pattern, short in ABBREVIATIONS
]
_QUOTES_RE = re.compile(r"[«»\"„“”]")
_APOSTROPHES_RE = re.compile(r"[’ʼ`ʹ]")

def normalize_text(text: str) -> str:
    """Canonical form of a free-text value: lowercase, unified quotes/apostrophes,
    common Ukrainian words reduced to one abbreviation, collapsed whitespace."""
    text = _APOSTROPHES_RE.sub("'", text.casefold())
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

SIMPLE_SCHEMA_PATH = Path(__file__).resolve().parent.parent / "docs" / "simple_schema.json"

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
