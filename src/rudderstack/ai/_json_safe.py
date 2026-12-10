"""Leave out what the RudderStack client would drop, before it logs the value while dropping it.

analytics-python's ``clean()`` drops a mapping key whose value it cannot encode (an exception, an object) and
warns with the value, which can carry customer content. :func:`client_safe` drops exactly those keys, at the
same level, so the event sent is unchanged and only the log line goes.
"""

from __future__ import annotations

import numbers
from collections.abc import Callable, Iterator, Mapping
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import Any

from ._call_content import _MEDIA_KEYS, _MEDIA_TYPES, MAX_DEPTH, MAX_NODES, _without_payload

_KEPT = (str, bool, numbers.Number, type(None))
# The client calls these types' own float(), isoformat() or decode(): only the built-ins pass as they
# are, so a subclass's method runs once, below, and the client gets its result.
_CALLED = (Decimal, datetime, date, bytes, bytearray)
_CONTAINERS = (dict, list, tuple, set)
# Exactly str, int, float, bool and None are kept as they are, by the walk and by ``clean()``: no call
# needed to decide. Checked by identity, inline, so an app metaclass's __eq__ or __hash__ never runs.
_NONE = type(None)
_DROP = object()
_CUT = object()


class Walked(dict[str, Any]):
    """An app map :func:`app_map` already bounded, plus SDK keys added after the bound: not walked again."""


def _bounded(value: Any, path: set[int], depth: int, left: list[int], span: bool) -> Any:
    # Each place counts, so shared references can't multiply the work past the capture node budget.
    if not left[0]:
        return _CUT
    left[0] -= 1
    if id(value) in path:
        return _CUT
    if not isinstance(value, _CONTAINERS):
        return value
    if depth >= MAX_DEPTH:
        return _CUT
    path.add(id(value))
    try:
        # The budget is checked before the iterator advances, so no value past the bound is read; the
        # rest, if any, is left out unread.
        if isinstance(value, dict):
            out: dict[Any, Any] = {}
            # A subclass is always copied, so clean() never reads its values again.
            changed = not left[0] or type(value) is not dict
            if left[0]:
                for key, item in value.items():
                    # Counted and kept without a call: a built-in scalar is never on the path.
                    t = type(item)
                    if t is str or t is int or t is float or t is bool or t is _NONE:
                        left[0] -= 1
                        out[key] = item
                    else:
                        copied = _bounded(item, path, depth + 1, left, span)
                        changed |= copied is not item
                        if copied is not _CUT:
                            out[key] = copied
                    if not left[0]:
                        changed = True
                        break
            if not changed:
                return value
            return _without_payload(out) if span and _lost_marker(value, out) else out
        items = []
        changed = not left[0] or type(value) not in _CONTAINERS
        if left[0]:
            for item in value:
                t = type(item)
                if t is str or t is int or t is float or t is bool or t is _NONE:
                    left[0] -= 1
                    items.append(item)
                else:
                    copied = _bounded(item, path, depth + 1, left, span)
                    changed |= copied is not item
                    if copied is not _CUT:
                        items.append(copied)
                if not left[0]:
                    changed = True
                    break
        if not changed:
            return value
        return tuple(items) if isinstance(value, tuple) else items
    except TypeError:
        return value  # The cleaner must still drop unencodable containers at its existing boundary.
    finally:
        path.remove(id(value))


def app_map(
    fields: Mapping[str, Any] | None,
    *,
    span: bool = False,
    skip: Callable[[Any], bool] | None = None,
    reject: Callable[[Any, Any], bool] | None = None,
    seen: set[Any] | None = None,
) -> dict[str, Any]:
    """Copy app containers without cycles, excess depth or values past :data:`MAX_NODES` reached.

    Each value is read once, only while the bound has room. Keys ``skip`` matches are left out unread;
    entries ``reject`` matches, given the value read, are left out unwalked but counted. Every key, past
    the bound too, goes into ``seen`` in the same pass. With ``span``, a map that loses its media marker to
    the walk loses its payload too: span capture strips media by the marker.
    """
    if fields is None:
        return {}
    if type(fields) is Walked:
        # Already bounded: a second walk would count the SDK's own keys against the app's values.
        return {k: v for k, v in fields.items() if skip is None or not skip(k)}
    path = {id(fields)}
    left = [MAX_NODES]
    out: dict[str, Any] = {}
    lost = False
    # Only a plain dict yields its values with its keys without running app code; any other map is read
    # by key, each value once it is reached.
    plain = type(fields) is dict
    entries: Iterator[Any] = iter(fields.items() if plain else fields)
    for entry in entries:
        key, value = entry if plain else (entry, None)
        if seen is not None:
            seen.add(key)
        if skip is not None and skip(key):
            continue
        if not plain:
            value = fields[key]
        t = type(value)
        if reject is not None and reject(key, value):
            left[0] -= 1  # read, so it counts toward the bound
        elif t is str or t is int or t is float or t is bool or t is _NONE:
            left[0] -= 1
            out[key] = value
        else:
            copied = _bounded(value, path, 1, left, span)
            if copied is _CUT:
                lost = lost or key in _MEDIA_KEYS  # a ``type`` marker is a string, never cut
            else:
                out[key] = copied
        if not left[0]:  # checked before the next read, so no value past the bound is read
            if span or seen is not None:
                # Only the rest's keys are looked at: an unread media marker takes the payload with it.
                for rest in entries:
                    k = rest[0] if plain else rest
                    if seen is not None:
                        seen.add(k)
                    lost = lost or k in _MEDIA_KEYS or (k == "type" and (not plain or _media_type(rest[1])))
            break
    return _without_payload(out) if span and lost else out


def _media_type(kind: Any) -> bool:
    """Whether a ``type`` value marks media or a serialized ``Buffer``, as span capture reads it."""
    return isinstance(kind, str) and (kind in _MEDIA_TYPES or kind == "Buffer")


def _lost_marker(value: dict[str, Any], out: dict[str, Any]) -> bool:
    """Whether ``value`` has a media marker (as span capture reads it) that ``out`` left out.

    Looked up with ``dict``'s own methods, so no app code runs for entries past the bound.
    """
    return ("type" not in out and _media_type(dict.get(value, "type"))) or any(
        k not in out and dict.__contains__(value, k) for k in _MEDIA_KEYS
    )


def _kept(value: Any) -> bool:
    """Whether ``clean()`` takes ``value`` as it is without running app code on it."""
    if type(value) is datetime and value.tzinfo is not None:
        return False  # isoformat() calls its tzinfo, which can be the app's
    return type(value) in _CALLED or (isinstance(value, _KEPT) and not isinstance(value, _CALLED))


def _plain(value: Any, path: set[int] | None = None, depth: int = 0) -> bool:
    """Whether ``clean()`` takes ``value`` as it is, reading nothing the app defined."""
    if _kept(value):
        return True  # bytes with invalid UTF-8 raise out of ``clean()``: reported by type, never logged
    if type(value) in _CONTAINERS:
        if path is None:
            path = set()
        if id(value) in path or depth >= MAX_DEPTH:
            return False
        path.add(id(value))
        try:
            for item in value.values() if type(value) is dict else value:
                t = type(item)
                if not (t is str or t is int or t is float or t is bool or t is _NONE) and not _plain(
                    item, path, depth + 1
                ):
                    return False
            return True
        finally:
            path.remove(id(value))
    # Anything else is copied by _clean, so the client reads that copy, not the app's object again.
    return False


def _clean(value: Any, dropped: list[Any]) -> Any:
    """What ``clean()`` sends for ``value``, or ``_DROP`` where it drops (and logs) the key holding it."""
    if _kept(value):
        return value
    if isinstance(value, Decimal):
        try:
            return float(value)  # as clean() does; a TypeError there drops the key
        except TypeError:
            return _DROP
    if isinstance(value, date):  # datetime too: the client's serializer would call isoformat() again
        return _clean(value.isoformat(), dropped)
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            try:
                c = _clean(v, dropped)
            except TypeError:  # clean() drops just this key on a TypeError, keeping the event
                c = _DROP
            if c is _DROP:
                dropped.append(k)
            else:
                out[k] = c
        return out
    if isinstance(value, (set, list, tuple)):
        items = [_clean(v, dropped) for v in value]
        return _DROP if any(i is _DROP for i in items) else items
    if isinstance(value, Enum):
        return _clean(value.value, dropped)
    try:
        # Decoded here, once, as ``clean()`` would: the client gets the result, never the object.
        decoded = value.decode("utf-8", "strict")
    except (AttributeError, TypeError):
        return _DROP
    # The client cleans what it is handed, so the result is cleaned too. An object that decodes to
    # itself fails to serialize in the client, which raises: reported by type, never logged.
    return decoded if decoded is value else _clean(decoded, dropped)


def client_safe(event: str, fields: dict[str, Any], *, bounded: bool = True) -> dict[str, Any]:
    """``fields`` without what the client would drop (and log); the same object when it is all plain."""
    if _plain(fields):
        return fields
    if bounded:
        # SDK envelopes already bound their app maps before adding their own nesting.
        fields = app_map(fields)
    dropped: list[Any] = []
    cleaned: dict[str, Any] = _clean(fields, dropped)
    if dropped:
        from ._core import _warn_emit

        _warn_emit("unencodable_value", "%s had a value with no JSON form; left it out", event)
    return cleaned
