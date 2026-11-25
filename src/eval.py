"""Type-aware field-by-field comparison of an extracted contract against the API ground truth.

- numbers, booleans and dates: exact match
- other strings: normalized Levenshtein similarity, match if >= threshold
"""

import re

from rapidfuzz.distance import Levenshtein

from .normalize import DATE_KEYS

STRING_THRESHOLD = 0.8
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _is_date(key, value):
    return key in DATE_KEYS or (isinstance(value, str) and bool(_DATE_RE.match(value)))


def _to_number(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.replace(" ", "").replace(",", "."))
        except ValueError:
            return None
    return None


def _norm_str(value):
    return " ".join(str(value).split()).casefold()


def score_value(key, gold, pred, threshold=STRING_THRESHOLD):
    """Return (score, match) for a single leaf value. score is in [0, 1]."""
    if pred is None:
        return 0.0, False

    if isinstance(gold, bool):
        ok = gold == pred
        return float(ok), ok

    if isinstance(gold, (int, float)):
        ok = _to_number(pred) == float(gold)
        return float(ok), ok

    if _is_date(key, gold):
        ok = isinstance(pred, str) and pred.strip() == gold
        return float(ok), ok

    sim = Levenshtein.normalized_similarity(_norm_str(gold), _norm_str(pred))
    return sim, sim >= threshold


def _walk(gold, pred, path, key, out, threshold):
    if isinstance(gold, dict):
        pred = pred if isinstance(pred, dict) else {}
        for k, v in gold.items():
            _walk(v, pred.get(k), f"{path}.{k}" if path else k, k, out, threshold)
    elif isinstance(gold, list):
        pred = pred if isinstance(pred, list) else []
        for i, v in enumerate(gold):
            _walk(v, pred[i] if i < len(pred) else None, f"{path}[{i}]", key, out, threshold)
    elif gold is not None and gold != "":
        score, match = score_value(key, gold, pred, threshold)
        out[path] = {"gold": gold, "pred": pred, "score": score, "match": match}


def evaluate(gold: dict, pred: dict, threshold: float = STRING_THRESHOLD) -> dict:
    """Score every leaf field of the normalized ground-truth contract.

    Both contracts are expected to be already passed through `normalize`.
    Fields missing from `pred` score 0; extra fields in `pred` are ignored.
    Lists (suppliers, items) are aligned by index.

    Returns {"fields": {path: {gold, pred, score, match}}, "accuracy": share of matched fields}.
    """
    fields = {}
    _walk(gold, pred or {}, "", None, fields, threshold)
    accuracy = sum(f["match"] for f in fields.values()) / len(fields) if fields else 0.0
    return {"fields": fields, "accuracy": accuracy}
