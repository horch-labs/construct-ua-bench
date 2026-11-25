import copy
import re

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


def normalize(contract: dict) -> dict:
    """Return a copy of the contract with dates reduced to YYYY-MM-DD.

    Applies to dateSigned, period.startDate/endDate and items[].deliveryDate.startDate/endDate.
    """
    return _walk(copy.deepcopy(contract))
