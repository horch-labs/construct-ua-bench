"""Field-by-field comparison of an extracted contract against the API ground truth.

Both contracts are expected to be passed through `normalize` first.

Every leaf field of full_schema.json is mapped to a metric in FIELD_METRICS.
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

Gold objects may carry `_alternatives`: a list of partial patches, each deep-merged
into the object gives another acceptable answer (e.g. unit {code: "PK", _alternatives:
[{code: "NMP"}]} accepts PK or NMP). For every such object the variant that scores best
against the prediction is used (resolved after list alignment, nested ones included).
"""

import re
from functools import partial

from rapidfuzz import fuzz

from .normalize import ALTERNATIVES

STRING_THRESHOLD = 0.7


# ---------- metrics: (gold, pred) -> 0 | 1 ----------

def exact(gold, pred) -> int:
    """Exact equality: dates (YYYY-MM-DD), numbers, booleans, codes and identifiers."""
    return int(gold == pred)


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
    "value.amount": exact,
    "value.amountNet": exact,
    "value.currency": exact,
    "value.valueAddedTaxIncluded": exact,
    **{f"buyer.{k}": m for k, m in ORGANIZATION.items()},
    **{f"suppliers[].{k}": m for k, m in ORGANIZATION.items()},
    "items[].description": fuzzy,
    "items[].quantity": exact,
    "items[].unit.code": exact,
    "items[].unit.name": fuzzy,
    "items[].unit.value.amount": exact,
    "items[].unit.value.amountNet": exact,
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


# ---------- gold alternatives ----------

def _merge(base, patch):
    """Deep-merge patch into base: dicts are merged key by key, anything else is replaced."""
    if not isinstance(base, dict) or not isinstance(patch, dict):
        return patch
    return {**base, **{k: _merge(base.get(k), v) for k, v in patch.items()}}


def gold_variants(obj: dict) -> list[dict]:
    """The object itself followed by each of its `_alternatives` applied to it."""
    base = {k: v for k, v in obj.items() if k != ALTERNATIVES}
    return [base] + [_merge(base, alt) for alt in obj.get(ALTERNATIVES, [])]


def strip_alternatives(obj):
    if isinstance(obj, dict):
        return {k: strip_alternatives(v) for k, v in obj.items() if k != ALTERNATIVES}
    if isinstance(obj, list):
        return [strip_alternatives(v) for v in obj]
    return obj


def _resolve(gold, pred, path: str):
    """Replace every gold object having `_alternatives` with its variant closest to pred.

    Variants are ranked by (tp, -errors) over their leaves; on ties the original wins.
    Children are resolved within each variant first, so nested alternatives combine.
    """
    if isinstance(gold, list):  # lists below the top level: no alignment, keep originals
        return [_resolve(g, None, path) for g in gold]
    if not isinstance(gold, dict):
        return gold
    pred = pred if isinstance(pred, dict) else {}
    variants = [{k: _resolve(v, pred.get(k), f"{path}.{k}" if path else k) for k, v in variant.items()}
                for variant in gold_variants(gold)]
    if len(variants) == 1:
        return variants[0]

    def rank(variant):
        statuses = [r["status"] for r in _compare_leaves(variant, pred, path)]
        tp = statuses.count("tp")
        return tp, tp - len(statuses)

    return max(variants, key=rank)  # max keeps the first (original) on ties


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


def _compare_leaves(gold, pred, prefix: str = "") -> list:
    """Records for the union of gold and pred leaves (both already alternative-free)."""
    out = []
    g_leaves, p_leaves = dict(_leaves(gold or {})), dict(_leaves(pred or {}))
    for sub in g_leaves.keys() | p_leaves.keys():
        _record(f"{prefix}.{sub}" if prefix else sub, g_leaves.get(sub), p_leaves.get(sub), out)
    return out


def _compare(gold: dict, pred: dict, out: list) -> None:
    # plain (non-list) fields
    plain_gold = _resolve({k: v for k, v in gold.items() if k not in LIST_KEYS}, pred, "")
    plain_pred = {k: v for k, v in pred.items() if k not in LIST_KEYS}
    out += _compare_leaves(plain_gold, plain_pred)

    # lists: align, then compare pairs; leftovers are all FN (gold) or FP (pred)
    for list_name, key in LIST_KEYS.items():
        pairs, unmatched = align(gold.get(list_name) or [], pred.get(list_name) or [], key)
        for i, (g, p) in enumerate(pairs):
            prefix = f"{list_name}[{i}]"
            out += _compare_leaves(_resolve(g, p, prefix), p, prefix)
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
    _compare(gold or {}, strip_alternatives(pred or {}), fields)
    fields.sort(key=lambda f: f["field"])
    counts = {s: sum(f["status"] == s for f in fields) for s in ("tp", "wrong", "fn", "fp")}
    tp, wrong, fn, fp = counts["tp"], counts["wrong"], counts["fn"], counts["fp"]
    predicted = tp + wrong + fp  # everything the model returned
    expected = tp + wrong + fn   # everything in gold
    precision = tp / predicted if predicted else 0.0
    recall = tp / expected if expected else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"fields": fields, **counts, "precision": precision, "recall": recall, "f1": f1}
