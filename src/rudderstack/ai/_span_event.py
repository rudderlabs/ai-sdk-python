"""Mapping of a finished span to the ``ai_otel_span`` track message.

Mirrors the Node SDK field for field; ``spec/fixtures/tracing-conformance-v0.1.json`` pins the output.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from ._call_content import _DATA_URI, whole_budget
from ._call_content import byte_free as strip_binary

if TYPE_CHECKING:
    from .tracing._types import Identity

JsonDict = dict[str, Any]

SCHEMA_VERSION = "0.1"
TRUNCATION_SUFFIX = "...[truncated]"
"""Appended to attribute values shortened to fit ``max_event_bytes``."""
MIN_TRUNCATED_VALUE_BYTES = 256
"""Truncation never shortens a value below this many UTF-8 bytes (before the suffix)."""
_MAX_TRUNCATION_ROUNDS = 1000
ANONYMOUS_ID_ATTRIBUTE = "rudderstack.anonymous_id"
"""Set from :func:`~rudderstack.ai.ai_context`; the event's ``anonymousId`` before ``session.id``."""
INTERACTION_ID_ATTRIBUTE = "rudderstack.interaction_id"
"""Set inside :func:`~rudderstack.ai.ai_interaction`; copied to ``properties.interaction_id``."""
CONVERSATION_ID_ATTRIBUTE = "gen_ai.conversation.id"
# Stamped by Traceloop's span processor from Traceloop.set_association_properties({"user_id", "session_id"}).
TRACELOOP_USER_ID_ATTRIBUTE = "traceloop.association.properties.user_id"
TRACELOOP_SESSION_ID_ATTRIBUTE = "traceloop.association.properties.session_id"
_STATUS = {1: "ok", 2: "error"}


def as_string(value: object) -> str | None:
    """A non-empty string from an attribute value; numbers are stringified like JavaScript does."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        return value or None
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and value == value and abs(value) != float("inf"):  # finite
        return str(int(value)) if value.is_integer() else repr(value)
    return None


def as_count(value: object) -> int | None:
    """A non-negative integer count from an attribute value."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value >= 0:
        return value
    if isinstance(value, float) and value.is_integer() and value >= 0:
        return int(value)
    return None


def span_or_resource_string(span: Any, key: str) -> str | None:
    """A string attribute from the span, falling back to its resource."""
    return as_string((span.attributes or {}).get(key)) or as_string(span.resource.attributes.get(key))


def is_ai_span(span: Any) -> bool:
    """Default export filter: GenAI, OpenInference, Traceloop tools and Vercel AI SDK spans.

    True when the span has any ``gen_ai.*`` attribute, an ``openinference.span.kind`` attribute,
    ``traceloop.span.kind = "tool"``, or a Vercel AI SDK ``ai.operationId`` attribute.
    """
    a = span.attributes or {}
    return (
        any(key.startswith("gen_ai.") or key in ("openinference.span.kind", "ai.operationId") for key in a)
        or a.get("traceloop.span.kind") == "tool"
    )


def default_resolve_identity(span: Any) -> Identity:
    """``user.id`` → ``user_id``; ``rudderstack.anonymous_id``, else ``session.id`` → ``anonymous_id``.

    Each from the span, then its resource. Traceloop's ``traceloop.association.properties.user_id`` /
    ``.session_id`` are the last fallbacks.
    """
    identity: Identity = {}
    user_id = span_or_resource_string(span, "user.id") or span_or_resource_string(
        span, TRACELOOP_USER_ID_ATTRIBUTE
    )
    anonymous_id = (
        span_or_resource_string(span, ANONYMOUS_ID_ATTRIBUTE)
        or span_or_resource_string(span, "session.id")
        or span_or_resource_string(span, TRACELOOP_SESSION_ID_ATTRIBUTE)
    )
    if user_id:
        identity["user_id"] = user_id
    if anonymous_id:
        identity["anonymous_id"] = anonymous_id
    return identity


def iso(nanos: int) -> str:
    """UTC ISO 8601 with millisecond precision (truncated), the text JavaScript's toISOString() gives."""
    seconds, rest = divmod(nanos // 1_000_000, 1000)
    return datetime.fromtimestamp(seconds, UTC).strftime("%Y-%m-%dT%H:%M:%S") + f".{rest:03d}Z"


def _string_list(value: object) -> list[str] | None:
    if isinstance(value, str):
        return [value] if value else None
    if isinstance(value, Sequence):
        strings = [item for item in value if isinstance(item, str)]
        return strings or None
    return None


_SUMMARY_KEYS = (
    "gen_ai.response.finish_reasons",
    "gen_ai.response.finish_reason",
    "gen_ai.provider.name",
    "gen_ai.system",
    "gen_ai.operation.name",
    "gen_ai.request.model",
    "gen_ai.response.model",
    "gen_ai.usage.input_tokens",
    "gen_ai.usage.prompt_tokens",
    "gen_ai.usage.output_tokens",
    "gen_ai.usage.completion_tokens",
    "gen_ai.conversation.id",
)


def _read(span: Any, keys: tuple[str, ...]) -> dict[str, Any]:
    """Just these attributes, stripped as main's copy of the whole map has them; the rest are never copied."""
    attributes = span.attributes or {}
    out: dict[str, Any] = {}
    for k in keys:
        if k not in attributes:
            continue
        value = attributes[k]
        if isinstance(value, str):
            uri = _DATA_URI.match(value)
            out[k] = f"data:{uri[1] or ''}" if uri else value
        elif value is None or isinstance(value, bool | int | float):
            out[k] = value
        else:  # main's copy of the map, for this key alone: a value it dropped leaves the key out
            one = strip_binary({k: value}, whole_budget())
            if k in one:
                out[k] = one[k]
    return out


def gen_ai_summary(span: Any) -> JsonDict:
    """``properties.gen_ai`` from OpenTelemetry GenAI semantic-convention attributes."""
    a = _read(span, _SUMMARY_KEYS)
    finish_reasons = _string_list(a.get("gen_ai.response.finish_reasons"))
    if "gen_ai.response.finish_reasons" not in a:
        singular = as_string(a.get("gen_ai.response.finish_reason"))
        if singular is not None:
            finish_reasons = [singular.rsplit(".", 1)[-1].lower()]
    fields: dict[str, object] = {
        "provider_name": as_string(a.get("gen_ai.provider.name")) or as_string(a.get("gen_ai.system")),
        "operation_name": as_string(a.get("gen_ai.operation.name")),
        "request_model": as_string(a.get("gen_ai.request.model")),
        "response_model": as_string(a.get("gen_ai.response.model")),
        "input_tokens": _first_count(a.get("gen_ai.usage.input_tokens"), a.get("gen_ai.usage.prompt_tokens")),
        "output_tokens": _first_count(
            a.get("gen_ai.usage.output_tokens"), a.get("gen_ai.usage.completion_tokens")
        ),
        "finish_reasons": finish_reasons,
        "conversation_id": as_string(a.get("gen_ai.conversation.id")),
    }
    return {key: value for key, value in fields.items() if value is not None}


def _first_count(*values: object) -> int | None:
    for value in values:
        count = as_count(value)
        if count is not None:
            return count
    return None


def summary_properties(span: Any) -> JsonDict:
    """The denormalised top-level properties, up to and including ``truncated`` (``otlp`` comes next)."""
    ctx = span.get_span_context()
    assert ctx is not None  # an SDK span always has a context
    start = span.start_time or 0
    end = span.end_time or start
    props: JsonDict = {
        "schema_version": SCHEMA_VERSION,
        "trace_id": format(ctx.trace_id, "032x"),
        "span_id": format(ctx.span_id, "016x"),
        "parent_span_id": format(span.parent.span_id, "016x") if span.parent else None,
        "span_name": span.name,
        "span_kind": span.kind.name.lower(),
        "start_time": iso(start),
        "end_time": iso(end),
        # Microsecond precision, as in the Node SDK.
        "duration_ms": (max(0, end - start) // 1000) / 1000,
        "status_code": _STATUS.get(span.status.status_code.value, "unset"),
    }
    session_id = span_or_resource_string(span, "session.id")
    if session_id:
        props["session_id"] = session_id
    attributes = _read(span, (INTERACTION_ID_ATTRIBUTE, CONVERSATION_ID_ATTRIBUTE))
    interaction_id = as_string(attributes.get(INTERACTION_ID_ATTRIBUTE))
    if interaction_id:
        props["interaction_id"] = interaction_id
    conversation_id = as_string(attributes.get(CONVERSATION_ID_ATTRIBUTE))
    if conversation_id:
        props["conversation_id"] = conversation_id
    gen_ai = gen_ai_summary(span)
    if gen_ai:
        props["gen_ai"] = gen_ai
    props["truncated"] = False
    return props


def message_size(message: JsonDict) -> int:
    """Compact UTF-8 JSON bytes, as the Node.js SDK measures, so a span keeps the same content in every SDK.

    The RudderStack Python client escapes non-ASCII text, so what it sends can be larger.
    """
    dumped = json.dumps(message, ensure_ascii=False, separators=(",", ":"))
    return len(dumped.encode(errors="backslashreplace"))  # a lone surrogate counts as its escape


def _utf8_len(value: str) -> int:
    return len(value.encode())


def _truncate_utf8(value: str, max_bytes: int) -> str:
    """At most ``max_bytes`` UTF-8 bytes of ``value`` without splitting a character."""
    return value.encode()[:max_bytes].decode(errors="ignore")


def _collect(value: JsonDict, out: list[JsonDict]) -> None:
    if "stringValue" in value:
        out.append(value)
    elif "arrayValue" in value:
        for item in value["arrayValue"].get("values", []):
            _collect(item, out)
    elif "kvlistValue" in value:
        for kv in value["kvlistValue"].get("values", []):
            _collect(kv["value"], out)


def _string_values(otlp: JsonDict) -> list[JsonDict]:
    """Every attribute ``{"stringValue": ...}`` holder in order: resource, span, events, links."""
    resource_spans = otlp["resourceSpans"][0]
    span = resource_spans["scopeSpans"][0]["spans"][0]
    groups = [resource_spans["resource"], span, *span["events"], *span["links"]]
    out: list[JsonDict] = []
    for group in groups:
        for kv in group["attributes"]:
            _collect(kv["value"], out)
    return out


def truncate_to_minimum(message: JsonDict) -> None:
    """Shorten every OTLP attribute string (in place) to delivery's floor, keeping every key and field."""
    for candidate in _string_values(message["properties"]["otlp"]):
        shortened = _truncate_utf8(candidate["stringValue"], MIN_TRUNCATED_VALUE_BYTES) + TRUNCATION_SUFFIX
        if _utf8_len(shortened) < _utf8_len(candidate["stringValue"]):
            candidate["stringValue"] = shortened
            message["properties"]["truncated"] = True  # as delivery sets it once it shortens a value


def truncate_to_fit(message: JsonDict, max_bytes: int) -> bool:
    """Shorten the longest OTLP attribute strings (in place) until ``message`` fits ``max_bytes``.

    Sets ``properties.truncated`` and returns whether the message now fits.
    """
    otlp: JsonDict = message["properties"]["otlp"]
    size = message_size(message)
    candidates = _string_values(otlp)
    suffix_bytes = _utf8_len(TRUNCATION_SUFFIX)
    truncated = False
    for _ in range(_MAX_TRUNCATION_ROUNDS):
        if size <= max_bytes or not candidates:
            break
        longest = max(candidates, key=lambda c: _utf8_len(c["stringValue"]))  # first wins ties
        longest_bytes = _utf8_len(longest["stringValue"])
        if longest_bytes <= MIN_TRUNCATED_VALUE_BYTES:
            break
        target = max(MIN_TRUNCATED_VALUE_BYTES, longest_bytes - (size - max_bytes) - suffix_bytes)
        shortened = _truncate_utf8(longest["stringValue"], target) + TRUNCATION_SUFFIX
        if _utf8_len(shortened) >= longest_bytes:
            # Already at the floor: stop considering it so the loop makes progress.
            candidates = [c for c in candidates if c is not longest]
            continue
        longest["stringValue"] = shortened
        truncated = True
        size = message_size(message)
    if truncated:  # set after sizing, as Node.js does, so both cut at the same byte
        message["properties"]["truncated"] = True
    return size <= max_bytes
