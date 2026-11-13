"""OTLP/JSON encoding of a single span."""

from __future__ import annotations

import base64
from collections.abc import Callable
from typing import Any

from .._span_otlp import encode_span as encode_span
from ._content import is_content_attribute, is_never_exported

JsonDict = dict[str, Any]
Mask = Callable[[str], str | None]


def _hex(value: str) -> str:
    # The protobuf JSON mapping writes bytes as base64; OTLP/JSON requires hex trace and span ids.
    return base64.b64decode(value).hex()


def _masked(value: JsonDict, mask: Mask) -> JsonDict | None:
    """Mask strings recursively inside OTLP values; return ``None`` when any is withheld."""
    if "stringValue" in value:
        text = mask(value["stringValue"])
        return None if text is None else {"stringValue": text}
    if "arrayValue" in value:
        items = []
        for item in value["arrayValue"].get("values", []):
            masked = _masked(item, mask)
            if masked is None:
                return None
            items.append(masked)
        return {"arrayValue": {"values": items}}
    if "kvlistValue" in value:
        entries = []
        for entry in value["kvlistValue"].get("values", []):
            masked = _masked(entry["value"], mask)
            if masked is None:
                return None
            entries.append({"key": entry["key"], "value": masked})
        return {"kvlistValue": {"values": entries}}
    return value


def _attributes(holder: JsonDict, *, strip: bool, mask: Mask | None, all_content: bool = False) -> None:
    kept = []
    for kv in holder.get("attributes", []):
        key = kv["key"]
        if is_never_exported(key):
            continue
        if all_content or is_content_attribute(key):
            if strip:
                continue
            if mask is not None:
                value = _masked(kv["value"], mask)
                if value is None:  # withheld by the masking pipeline
                    continue
                kv = {"key": key, "value": value}
        kept.append(kv)
    holder["attributes"] = kept
