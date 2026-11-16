"""Internal counting inputs from a span; never added to event properties."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from opentelemetry.trace import StatusCode

from .._span_call_rules import SpanSource
from .._span_content import OUTPUT_ATTRIBUTE_KEYS, OUTPUT_ATTRIBUTE_PREFIXES
from ._event import as_string

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import ReadableSpan


def span_source(span: ReadableSpan, call: dict[str, Any], output: str | None) -> SpanSource:
    """Retain Node's rule inputs, including attribute presence for zero/invalid usage."""
    context = span.get_span_context()
    a = span.attributes or {}
    source: SpanSource = {
        "traceId": format(context.trace_id, "032x") if context else "",
        "spanId": format(context.span_id, "016x") if context else "",
        "start": _milliseconds(span.start_time or 0),
        "end": _milliseconds(span.end_time or 0),
        "usage": any(
            name.startswith(("gen_ai.usage.", "llm.token_count.", "ai.usage."))
            or name == "mirascope.response.usage"
            for name in a
        ),
        "output": output is not None
        or any(name in OUTPUT_ATTRIBUTE_KEYS or name.startswith(OUTPUT_ATTRIBUTE_PREFIXES) for name in a),
        "error": span.status.status_code == StatusCode.ERROR,
        "llm": (as_string(a.get("openinference.span.kind")) or "").upper() == "LLM",
        "ancestors": [],
    }
    optional = {
        "parentSpanId": format(span.parent.span_id, "016x") if span.parent else None,
        "responseId": call.get("response_id"),
        "requestModel": call.get("requested_model"),
        "responseModel": call.get("model"),
    }
    return cast("SpanSource", {**source, **{k: v for k, v in optional.items() if v is not None}})


def _milliseconds(nanoseconds: int) -> float:
    seconds, remainder = divmod(nanoseconds, 1_000_000_000)
    return seconds * 1000 + remainder / 1e6
