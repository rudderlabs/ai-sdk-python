"""Leave out what the RudderStack client would drop, before it logs the value while dropping it.

analytics-python's ``clean()`` drops a mapping key whose value it cannot encode (an exception, an object) and
warns with the value, which can carry customer content. :func:`client_safe` drops exactly those keys, at the
same level, so the event sent is unchanged and only the log line goes.
"""

from __future__ import annotations

import numbers
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import Any

_KEPT = (Decimal, str, bool, numbers.Number, datetime, date, type(None))


def _encodable(value: Any) -> bool:
    """Whether ``clean()`` keeps ``value`` rather than dropping the key that holds it."""
    if isinstance(value, (*_KEPT, dict)):
        return True
    if isinstance(value, (set, list, tuple)):
        return all(_encodable(v) for v in value)
    if isinstance(value, Enum):
        return _encodable(value.value)
    try:
        return hasattr(value, "decode")  # bytes; ``clean()`` raises TypeError for anything else
    except Exception:
        return False


def _unchanged(value: Any) -> bool:
    """Whether ``clean()`` drops nothing inside ``value``."""
    if isinstance(value, dict):
        return all(_encodable(v) and _unchanged(v) for v in value.values())
    if isinstance(value, (set, list, tuple)):
        return all(_unchanged(v) for v in value)
    if isinstance(value, Enum):
        return _unchanged(value.value)
    return True


def _strip(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _strip(v) for k, v in value.items() if _encodable(v)}
    if isinstance(value, (set, list, tuple)):
        return [_strip(v) for v in value]  # ``clean()`` sends these as lists too
    if isinstance(value, Enum):
        return _strip(value.value)
    return value


def client_safe(event: str, fields: dict[str, Any]) -> dict[str, Any]:
    """``fields`` without what the client would drop (and log); the same object when nothing goes."""
    if _unchanged(fields):
        return fields
    from ._core import _warn_emit

    _warn_emit("unencodable_value", "%s had a value with no JSON form; left it out", event)
    stripped: dict[str, Any] = _strip(fields)
    return stripped
