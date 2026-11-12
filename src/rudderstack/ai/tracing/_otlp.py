"""OTLP/JSON encoding of a single span."""

from __future__ import annotations

import base64
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from google.protobuf.json_format import MessageToDict
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans

from ._content import is_content_attribute, is_content_event, is_never_exported

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import ReadableSpan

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


def encode_span(span: ReadableSpan, *, capture_content: bool, mask: Mask | None = None) -> JsonDict:
    """Encode ``span`` as an OTLP/JSON ``ExportTraceServiceRequest`` holding only that span.

    Uses the official OTLP protobuf encoder and the protobuf JSON mapping, then applies the
    OTLP/JSON rules (integer enums, hex ids) and the field shape shared with the Node SDK:
    ``attributes``/``events``/``links`` and ``status.code`` always present, no ``flags``.
    Kept content strings go through ``mask``; a string it withholds (``None``) removes its attribute.
    """
    request: JsonDict = MessageToDict(encode_spans([span]), use_integers_for_enums=True)
    resource_spans: JsonDict = request["resourceSpans"][0]
    scope_spans: JsonDict = resource_spans["scopeSpans"][0]
    otlp_span: JsonDict = scope_spans["spans"][0]
    for key in ("traceId", "spanId", "parentSpanId"):
        if key in otlp_span:
            otlp_span[key] = _hex(otlp_span[key])
    otlp_span.pop("flags", None)

    strip = not capture_content
    _attributes(resource_spans["resource"], strip=strip, mask=mask)
    scope = scope_spans.get("scope", {})
    if "attributes" in scope:
        _attributes(scope, strip=strip, mask=mask)
    _attributes(otlp_span, strip=strip, mask=mask)
    events = otlp_span.get("events", [])
    if strip:
        events = [e for e in events if not is_content_event(e.get("name", ""))]
    for event in events:
        # A content event (kept only with capture on) is content in every attribute.
        _attributes(
            event,
            strip=strip,
            mask=mask,
            all_content=is_content_event(event.get("name", "")),
        )
    otlp_span["events"] = events
    links = otlp_span.get("links", [])
    for link in links:
        link["traceId"] = _hex(link["traceId"])
        link["spanId"] = _hex(link["spanId"])
        link.pop("flags", None)
        _attributes(link, strip=strip, mask=mask)
    otlp_span["links"] = links
    status = otlp_span.pop("status", {})
    message = status.get("message") if capture_content else None
    if message and mask is not None:
        message = mask(message)
    otlp_span["status"] = {
        "code": status.get("code", 0),
        **({"message": message} if message else {}),
    }
    return request
