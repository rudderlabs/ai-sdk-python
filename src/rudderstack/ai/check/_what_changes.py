"""The ``what-changes`` command: a redacted before/after diff of two captures of the same driven traffic.

before: AI events switched off (the app as it was); after: AI events on. Prints the event table (counts per
capture) and, per changed event, a redacted before/after JSON pair with the differing fields and values.
Equal occurrences pair first, whatever their order; the rest pair in capture order, an unmatched one with
the other capture's first; the pair shown is the first that differs. Fields that differ on every run (IDs,
timestamps, durations) count by presence and type only, inside lists too. IDs, user and account IDs,
on_behalf_of, emails, traits and timestamps are redacted; check the rest before sharing.
"""

import collections
import json
import re
from typing import Any, TextIO

from ._capture import obj, tracks
from ._events import CLIENT_COPIES, CLIENT_ONLY, SDK_NAMES

DROP = {"messageId", "timestamp", "originalTimestamp", "sentAt", "receivedAt", "_metadata"}  # envelope only
# \Z, not $: Python's $ also matches before a final newline, unlike JavaScript and Go.
ID_KEY = re.compile(r"(^|_)(id|ID)\Z|Id\Z|[a-z0-9]ID\Z|^on_behalf_of\Z|[eE]mail")
PERSONAL = {"traits"}  # identify() traits (email, name, ...) ride along in context
# Spelled out rather than \s and \w, which differ between regex engines.
EMAIL = re.compile(r'[^ \t\n\r\f\v@"]+@[^ \t\n\r\f\v@"]+\.[A-Za-z0-9_]+')
VARY = re.compile(
    r"^(interaction_id|conversation_id|parent_interaction_id|trace_id|anonymousId|anonymous_id|sessionId)\Z"
    # start_time, end_time (ai_otel_span) and OTLP's startTimeUnixNano vary on every run too
    r"|_ms\Z|[Ll]atency|[Dd]uration|At\Z|_at\Z|[Tt]imestamp|(^|_)time\Z|Time(UnixNano)?\Z"
)
_TYPE_NAMES = {
    str: "str",
    int: "int",
    float: "float",
    bool: "bool",
    type(None): "NoneType",
    dict: "dict",
    list: "list",
}


def _without_otlp(m: dict[str, Any]) -> dict[str, Any]:
    """OTLP attributes hold identities as key/value pairs (user.id) the name-based redaction misses."""
    props = m.get("properties")
    if isinstance(props, dict) and "otlp" in props:
        m = {**m, "properties": {k: v for k, v in props.items() if k != "otlp"}}
    return m


def _row_key(m: dict[str, Any]) -> str:
    """Own rows for browser AI copies, legacy events with AI names, and SDK events with customer names."""
    name: str = m["event"]
    if obj(m.get("properties")).get("source") == "client" and name in CLIENT_COPIES | CLIENT_ONLY:
        return name + " (browser)"
    sdk = obj(obj(m.get("context")).get("wrapperLibrary")).get("name") in SDK_NAMES
    reserved = name.startswith(("ai_", "mcp_"))
    if sdk and not reserved:  # a declared tool event may share a legacy event's name
        return name + " (AI SDK)"
    return name + (" (legacy)" if not sdk and reserved else "")


TIME_KEY = re.compile(r"At\Z|_at\Z|[Tt]imestamp|(^|_)time\Z|Time(UnixNano)?\Z")  # VARY's timestamp part


def _redact(value: Any, key: str = "") -> Any:
    scalar = value is not None and not isinstance(value, dict | list)
    if key in PERSONAL or (scalar and (ID_KEY.search(key) or TIME_KEY.search(key))):
        return f"<{key}>"
    if isinstance(value, dict):
        return {k: _redact(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(v, key) for v in value]
    if isinstance(value, str):
        return EMAIL.sub("<email>", value)
    return value


def _shown(message: dict[str, Any]) -> Any:  # envelope fields are per send; nested ones are payload and stay
    return _redact({k: v for k, v in message.items() if k not in DROP})


def _norm(value: Any, key: str = "", field: bool = True) -> Any:
    """Comparable form: run-varying and redacted fields keep only their type, at any depth (lists too)."""
    if VARY.search(key) or ID_KEY.search(key) or key in PERSONAL:
        return _TYPE_NAMES[type(value)]
    if isinstance(value, dict):
        return {k: _norm(v, k) for k, v in value.items()}
    if isinstance(value, list):
        items = [_norm(v, key, False) for v in value]
        # the argument_keys field is unordered (known limit argument_keys_unordered): compare it as a set;
        # lists nested inside it keep their order
        if key == "argument_keys" and field:
            return sorted(items, key=lambda v: json.dumps(v, sort_keys=True))
        return items
    return _redact(value, key)


def _fields(message: dict[str, Any], prefix: str = "") -> dict[str, str]:
    out = {}
    for k, v in message.items():
        if (
            not prefix and k in DROP
        ):  # envelope only: a payload's own messageId or timestamp is compared by type
            continue
        path = prefix + k.replace("\\", "\\\\").replace(".", "\\.")  # a literal dot is not nesting
        if isinstance(v, dict) and v and k not in PERSONAL:
            out.update(_fields(v, path + "."))
        else:
            out[path] = json.dumps(_norm(v, k), sort_keys=True)
    return out


def _diff(fb: dict[str, str], fa: dict[str, str]) -> list[str]:
    return (
        [f"+ {k}" for k in sorted(fa.keys() - fb.keys())]
        + [f"- {k}" for k in sorted(fb.keys() - fa.keys())]
        + [f"~ {k} ({fb[k]} -> {fa[k]})" for k in sorted(fb.keys() & fa.keys()) if fb[k] != fa[k]]
    )


def what_changes(before: list[dict[str, Any]], after: list[dict[str, Any]], out: TextIO) -> int:
    """Print the event table and the changed events' redacted pairs; always returns 0."""
    by_b: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    by_a: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for m in map(_without_otlp, tracks(before)):
        by_b[_row_key(m)].append(m)
    for m in map(_without_otlp, tracks(after)):
        by_a[_row_key(m)].append(m)

    print("| Event | Status | Before | After |\n|---|---|---|---|", file=out)
    changed = []
    for name in sorted(by_b.keys() | by_a.keys()):
        nb, na = len(by_b[name]), len(by_a[name])
        if not nb:
            status = "new"
        elif not na:
            status = "removed"
        else:
            # Compare every occurrence in capture order; a change in a later turn counts too.
            diff: list[str] = []
            pair = (by_b[name][0], by_a[name][0])
            # equal occurrences pair first, whatever their order (concurrent jobs finish in any order);
            # the rest pair in capture order, and unmatched ones with the other side's first occurrence
            rest_b, rest_a = list(by_b[name]), []
            for m in by_a[name]:
                twin = next((i for i, o in enumerate(rest_b) if _fields(o) == _fields(m)), None)
                if twin is None:
                    rest_a.append(m)
                else:
                    rest_b.pop(twin)
            pairs = [
                *zip(rest_b, rest_a, strict=False),
                *[(by_b[name][0], m) for m in rest_a[len(rest_b) :]],
                *[(m, by_a[name][0]) for m in rest_b[len(rest_a) :]],
            ]
            for mb, ma in pairs:
                d = _diff(_fields(mb), _fields(ma))
                if d and not diff:
                    pair = (mb, ma)  # show the first pair that actually differs
                diff += [line for line in d if line not in diff]
            status = "changed" if diff or nb != na else "unchanged"
            if status == "changed":
                changed.append((name, diff, pair))
        print(f"| `{name}` | {status} | {nb} | {na} |", file=out)

    for name, diff, (mb, ma) in changed:
        print(f"\n#### `{name}`\n\nDiffering fields: {', '.join(diff) or 'count only'}\n", file=out)
        print("Before:\n```json\n" + json.dumps(_shown(mb), indent=2, sort_keys=True) + "\n```", file=out)
        print("After:\n```json\n" + json.dumps(_shown(ma), indent=2, sort_keys=True) + "\n```", file=out)
    return 0
