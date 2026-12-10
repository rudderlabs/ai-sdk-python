"""OTel-independent OTLP/JSON encoding shared by wrapper and exported spans."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from typing import Any

from ._call_content import byte_free as strip_binary
from ._call_content import without_uri_queries
from ._capture import SpanKinds
from ._redact import mask_value
from ._span_content import (
    HTTP_URL_ATTRIBUTE_KEYS,
    TOOL_CALL_CONTENT_ATTRIBUTE_KEYS,
    is_content_attribute,
    is_content_event,
    is_never_exported,
)

JsonDict = dict[str, Any]
Mask = Callable[[str], str | None]
_TOOL_CALL_KEYS = frozenset(TOOL_CALL_CONTENT_ATTRIBUTE_KEYS)
_HTTP_KEYS = frozenset(HTTP_URL_ATTRIBUTE_KEYS)
_URL_CUT = re.compile(r"[?#]")
_TOOL_SPAN_MARKERS = (
    ("gen_ai.operation.name", "execute_tool"),
    ("openinference.span.kind", "TOOL"),
    ("traceloop.span.kind", "tool"),
    ("ai.operationId", "ai.toolCall"),
    ("langsmith.span.kind", "tool"),
)
_ERROR_KEYS = frozenset({"exception.message", "exception.stacktrace", "error.message"})
"""Error text keeps the messages kind even on a tool span."""


TOOL_SPAN_MARKER_KEYS = frozenset(key for key, _ in _TOOL_SPAN_MARKERS)


def is_tool_span(attributes: Mapping[str, Any]) -> bool:
    """A tool-execution span: its message content is the tool's arguments and result (tool_calls kind)."""
    return any(attributes.get(key) == value for key, value in _TOOL_SPAN_MARKERS)


def admits_attribute(key: str, kinds: SpanKinds, scope_name: str | None, tool_span: bool) -> bool:
    """Whether :func:`encode_span` can export a span's own attribute ``key`` under ``kinds``.

    SDK spans check it before capture, so a value the export drops never runs an app serializer.
    """
    if is_never_exported(key):
        return kinds.http and key in _HTTP_KEYS
    if not is_content_attribute(key, scope_name):
        return True
    tool_kind = key in _TOOL_CALL_KEYS or (tool_span and key not in _ERROR_KEYS)
    return kinds.tool_calls if tool_kind else kinds.messages


def span_kinds(capture_content: bool | SpanKinds) -> SpanKinds:
    """A boolean keeps (masked) or removes message and tool-call content; URLs need ``http``."""
    if isinstance(capture_content, SpanKinds):
        return capture_content
    return SpanKinds(messages=bool(capture_content), tool_calls=bool(capture_content))


def _url(key: str, value: Any, mask: Mask | None) -> Any:
    """A kept URL attribute: query string and fragment cut (not ``url.path``), then masked.

    Arrays are sanitized element by element; non-string values (or elements) are dropped.
    """
    if isinstance(value, list | tuple):
        kept = [
            v for v in (_url(key, item, mask) for item in value if isinstance(item, str)) if v is not None
        ]
        return kept or None
    if not isinstance(value, str):
        return None
    url = value if key == "url.path" else _URL_CUT.split(value, maxsplit=1)[0]
    return mask(url) if mask is not None else url


def _any_value(value: Any) -> JsonDict:
    """Encode an already normalised attribute tree."""
    if value is None:
        return {}
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, str):
        return {"stringValue": value}
    if isinstance(value, int):
        if -(2**63) <= value < 2**63:
            return {"intValue": str(value)}
        try:
            return _any_value(float(value))
        except OverflowError:
            return {"doubleValue": "Infinity" if value > 0 else "-Infinity"}
    if isinstance(value, float):
        if not math.isfinite(value):
            return {"doubleValue": "NaN" if math.isnan(value) else "Infinity" if value > 0 else "-Infinity"}
        return {"doubleValue": value}
    if isinstance(value, list | tuple):
        return {"arrayValue": {"values": [_any_value(v) for v in value]}}
    if isinstance(value, Mapping):
        return {
            "kvlistValue": {"values": [{"key": str(k), "value": _any_value(v)} for k, v in value.items()]}
        }
    return {}


def any_value(value: Any) -> JsonDict:
    """Encode a portable attribute value without following binary or cyclic edges."""
    return _any_value(strip_binary(value))


def encode_span(
    span: Any,
    *,
    capture_content: bool | SpanKinds,
    mask: Mask | None = None,
    content_masked: bool = False,
    masked_content_keys: frozenset[str] = frozenset(),
) -> JsonDict:
    """Encode a normalised span or a ReadableSpan with the same content policy."""
    scope_name = getattr(span.instrumentation_scope, "name", None) or None
    kinds = span_kinds(capture_content)
    tool_span = is_tool_span(getattr(span, "attributes", None) or {})

    def attributes(raw: Any, all_content: bool = False, tool_scope: bool = False) -> list[JsonDict]:
        out = []
        for key, value in (raw or {}).items():
            if is_never_exported(key):
                if kinds.http and key in _HTTP_KEYS:
                    kept = _url(key, value, mask)
                    if kept is not None:
                        out.append({"key": key, "value": any_value(kept)})
                continue
            content = all_content or is_content_attribute(key, scope_name)
            tool_kind = not all_content and (
                key in _TOOL_CALL_KEYS or (tool_scope and tool_span and key not in _ERROR_KEYS)
            )
            if content and not (kinds.tool_calls if tool_kind else kinds.messages):
                continue
            clean = raw = strip_binary(value)
            # Error text (exception.*, Mirascope's scoped error.message) is masked even in masked content.
            error_text = key.startswith("exception.") or (
                key == "error.message" and is_content_attribute(key, scope_name)
            )
            if (
                content
                and mask is not None
                and ((not content_masked and key not in masked_content_keys) or error_text)
            ):
                clean = mask_value(clean, mask)
                if clean is None and value is not None:
                    continue
            if clean is None and value is not None:
                continue
            if key == "gen_ai.input.messages" and not content_masked and key not in masked_content_keys:
                # Media URLs are cut after masking, as captured call content is; content masked before
                # export was cut then.
                clean = without_uri_queries(raw, clean, mask)
                if clean is None and value is not None:
                    continue
            out.append({"key": key, "value": any_value(clean)})
        return out

    ctx = span.get_span_context()
    encoded: JsonDict = {
        "traceId": f"{ctx.trace_id:032x}",
        "spanId": f"{ctx.span_id:016x}",
        "name": span.name,
        "kind": span.kind.value + 1,
        "startTimeUnixNano": str(span.start_time or 0),
        "endTimeUnixNano": str(span.end_time or span.start_time or 0),
        "attributes": attributes(span.attributes, tool_scope=True),
        "droppedAttributesCount": getattr(span, "dropped_attributes", 0),
        "events": [],
        "droppedEventsCount": getattr(span, "dropped_events", 0),
        "links": [],
        "droppedLinksCount": getattr(span, "dropped_links", 0),
    }
    trace_state = getattr(ctx, "trace_state", None)
    if trace_state and trace_state.to_header():
        encoded["traceState"] = trace_state.to_header()
    if span.parent:
        encoded["parentSpanId"] = f"{span.parent.span_id:016x}"
    for event in span.events or []:
        content = is_content_event(event.name)
        if content and not kinds.messages:
            continue
        encoded["events"].append(
            {
                "name": event.name,
                "timeUnixNano": str(event.timestamp or 0),
                # On a tool span, content inside a non-content event is tool content too.
                "attributes": attributes(event.attributes, content, tool_scope=not content),
                "droppedAttributesCount": getattr(event, "dropped_attributes", 0),
            }
        )
    for link in span.links or []:
        encoded["links"].append(
            {
                "traceId": f"{link.context.trace_id:032x}",
                "spanId": f"{link.context.span_id:016x}",
                "attributes": attributes(link.attributes),
                "droppedAttributesCount": getattr(link, "dropped_attributes", 0),
            }
        )
    message = span.status.description if kinds.messages else None
    if message and mask:
        message = mask(message)
    encoded["status"] = {"code": span.status.status_code.value, **({"message": message} if message else {})}
    scope = span.instrumentation_scope
    scope_data: JsonDict = {}
    if scope:
        if scope.name:
            scope_data["name"] = scope.name
        if scope.version:
            scope_data["version"] = scope.version
        if getattr(scope, "attributes", None):
            scope_data["attributes"] = attributes(scope.attributes)
    for link, holder in zip(span.links or [], encoded["links"], strict=True):
        state = getattr(link.context, "trace_state", None)
        if state and state.to_header():
            holder["traceState"] = state.to_header()
    for holder in [encoded, *encoded["events"], *encoded["links"]]:
        for key in ("droppedAttributesCount", "droppedEventsCount", "droppedLinksCount"):
            if not holder.get(key):
                holder.pop(key, None)
    request: JsonDict = {
        "resourceSpans": [
            {
                "resource": {"attributes": attributes(span.resource.attributes)},
                "scopeSpans": [{"scope": scope_data, "spans": [encoded]}],
            }
        ]
    }

    resource = request["resourceSpans"][0]
    if getattr(span.resource, "schema_url", None):
        resource["schemaUrl"] = span.resource.schema_url
    if getattr(scope, "schema_url", None):
        resource["scopeSpans"][0]["schemaUrl"] = scope.schema_url
    return request
