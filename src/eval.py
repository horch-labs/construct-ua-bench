"""Field-by-field comparison of an extracted contract against the API ground truth.

Both contracts are expected to be passed through `normalize` first.

Every leaf field of simple_schema.json is mapped to a metric in FIELD_METRICS.
A metric takes (gold, pred) and returns 1 (match) or 0.

Lists (items, suppliers) are aligned greedily before comparison: the most similar
gold/pred pair (by item description / organization name) is matched first, then the
next one among the remaining, and so on.

Each leaf gets one status:
- tp:     present in gold and pred, metric returned 1
- wrong:  present in gold and pred, metric returned 0 -> counts as both FP and FN
          (the model stated something false AND did not find the true value)
- fn:     present in gold, missing in pred
- fp:     present in pred, missing in gold
"""

import re
from functools import partial

from rapidfuzz import fuzz

STRING_THRESHOLD = 0.8


# ---------- metrics: (gold, pred) -> 0 | 1 ----------

def exact(gold, pred) -> int:
    """Exact equality: dates (YYYY-MM-DD), booleans, codes and identifiers."""
    return int(gold == pred)


def number(gold, pred) -> int:
    """Numeric equality, accepts numbers returned as strings ("14 199,00")."""
    try:
        if isinstance(pred, str):
            pred = pred.replace(" ", "").replace(",", ".")
        return int(float(pred) == float(gold))
    except (TypeError, ValueError):
        return 0


def similarity(a, b) -> float:
    """Word-set similarity in [0, 1] (rapidfuzz token_set_ratio)."""
    return fuzz.token_set_ratio(str(a), str(b)) / 100


def token_set(gold, pred, threshold: float) -> int:
    return int(similarity(gold, pred) >= threshold)


fuzzy = partial(token_set, threshold=STRING_THRESHOLD)


# ---------- field -> metric ----------
# Paths use [] for list elements: "items[].description" covers items[0], items[1], ...

ADDRESS = {
    "streetAddress": fuzzy,
    "locality": fuzzy,
    "region": fuzzy,
    "postalCode": exact,
    "countryName": fuzzy,
}

ORGANIZATION = {
    "name": fuzzy,
    "identifier.scheme": exact,
    "identifier.id": exact,
    "identifier.legalName": fuzzy,
    **{f"address.{k}": m for k, m in ADDRESS.items()},
}

FIELD_METRICS = {
    "contractNumber": exact,
    "title": fuzzy,
    "dateSigned": exact,
    "period.startDate": exact,
    "period.endDate": exact,
    "value.amount": number,
    "value.amountNet": number,
    "value.currency": exact,
    "value.valueAddedTaxIncluded": exact,
    **{f"buyer.{k}": m for k, m in ORGANIZATION.items()},
    **{f"suppliers[].{k}": m for k, m in ORGANIZATION.items()},
    "items[].description": fuzzy,
    "items[].quantity": number,
    "items[].unit.code": exact,
    "items[].unit.name": fuzzy,
    "items[].unit.value.amount": number,
    "items[].unit.value.amountNet": number,
    "items[].unit.value.currency": exact,
    "items[].unit.value.valueAddedTaxIncluded": exact,
    "items[].classification.scheme": exact,
    "items[].classification.id": exact,
    "items[].classification.description": fuzzy,
    "items[].deliveryDate.startDate": exact,
    "items[].deliveryDate.endDate": exact,
    **{f"items[].deliveryAddress.{k}": m for k, m in ADDRESS.items()},
}

# Field used to pair up list elements between gold and pred.
LIST_KEYS = {"items": "description", "suppliers": "name"}


# ---------- list alignment ----------

def align(gold: list, pred: list, key: str) -> tuple:
    """Greedily pair gold and pred elements by similarity of `key`.

    Returns (pairs, unmatched_pred): pairs is a list of (gold_el, pred_el or None)
    in gold order; unmatched_pred are pred elements left without a pair.
    """
    scores = sorted(
        ((similarity(g.get(key, ""), p.get(key, "")), gi, pi)
         for gi, g in enumerate(gold) for pi, p in enumerate(pred)),
        key=lambda s: -s[0],  # most similar first; stable sort keeps earlier elements first on ties
    )
    match, used_pred = {}, set()
    for _, gi, pi in scores:
        if gi not in match and pi not in used_pred:
            match[gi] = pi
            used_pred.add(pi)
    pairs = [(g, pred[match[gi]] if gi in match else None) for gi, g in enumerate(gold)]
    unmatched = [p for pi, p in enumerate(pred) if pi not in used_pred]
    return pairs, unmatched


# ---------- walking ----------

def _is_empty(value) -> bool:
    return value is None or value == "" or value == [] or value == {}


def _leaves(obj, path=""):
    """Yield (path, value) for every non-empty leaf of obj."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _leaves(v, f"{path}.{k}" if path else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _leaves(v, f"{path}[{i}]")
    elif not _is_empty(obj):
        yield path, obj


def _metric(path: str):
    generic = re.sub(r"\[\d+\]", "[]", path)
    if generic not in FIELD_METRICS:
        raise KeyError(f"no metric for field {generic!r}, add it to FIELD_METRICS")
    return FIELD_METRICS[generic]


def _record(path, gold, pred, out):
    metric = _metric(path)
    if pred is None:
        status = "fn"
    elif gold is None:
        status = "fp"
    else:
        status = "tp" if metric(gold, pred) else "wrong"
    out.append({"field": path, "gold": gold, "pred": pred, "status": status})


def _compare(gold: dict, pred: dict, out: list) -> None:
    # plain (non-list) fields
    gold_leaves = dict(_leaves({k: v for k, v in gold.items() if k not in LIST_KEYS}))
    pred_leaves = dict(_leaves({k: v for k, v in pred.items() if k not in LIST_KEYS}))
    for path in gold_leaves.keys() | pred_leaves.keys():
        _record(path, gold_leaves.get(path), pred_leaves.get(path), out)

    # lists: align, then compare pairs; leftovers are all FN (gold) or FP (pred)
    for list_name, key in LIST_KEYS.items():
        pairs, unmatched = align(gold.get(list_name) or [], pred.get(list_name) or [], key)
        for i, (g, p) in enumerate(pairs):
            g_leaves, p_leaves = dict(_leaves(g)), dict(_leaves(p or {}))
            for sub in g_leaves.keys() | p_leaves.keys():
                _record(f"{list_name}[{i}].{sub}", g_leaves.get(sub), p_leaves.get(sub), out)
        for j, p in enumerate(unmatched, start=len(pairs)):
            for sub, value in _leaves(p):
                _record(f"{list_name}[{j}].{sub}", None, value, out)


def evaluate(gold: dict, pred: dict) -> dict:
    """Compare normalized gold and pred contracts.

    Returns {"fields": [{field, gold, pred, status}], "tp", "wrong", "fn", "fp",
             "precision", "recall", "f1"}, where wrong values count in both
    the precision and the recall denominators.
    """
    fields = []
    _compare(gold or {}, pred or {}, fields)
    fields.sort(key=lambda f: f["field"])
    counts = {s: sum(f["status"] == s for f in fields) for s in ("tp", "wrong", "fn", "fp")}
    tp, wrong, fn, fp = counts["tp"], counts["wrong"], counts["fn"], counts["fp"]
    predicted = tp + wrong + fp  # everything the model returned
    expected = tp + wrong + fn   # everything in gold
    precision = tp / predicted if predicted else 0.0
    recall = tp / expected if expected else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"fields": fields, **counts, "precision": precision, "recall": recall, "f1": f1}
