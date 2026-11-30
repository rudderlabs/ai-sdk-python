"""Build span track messages without importing the OpenTelemetry runtime."""

from __future__ import annotations

import logging
from typing import Any

from ._capture import SpanKinds
from ._json_safe import app_map
from ._span_budget import SPAN_COMPLETION_RESERVE_BYTES, mandatory_span_core, shed_span_attributes
from ._span_event import default_resolve_identity, message_size, summary_properties, truncate_to_fit
from ._span_otlp import encode_span
from ._version import __version__

_MAX_EVENT_BYTES = 32_000
"""``max_event_bytes`` above this is capped, as in Node.js and Go."""


def span_message(
    span: Any, *, max_event_bytes: int = 32_000, delivery_core: dict[str, Any] | None = None, **options: Any
) -> dict[str, Any] | None:
    """One normalized span through the shared encoding, masking and size policy.

    With ``delivery_core`` (an SDK span that replaced or covered an OTel span), an oversized message
    sheds optional fields instead of being dropped.
    """
    max_event_bytes = min(max_event_bytes, _MAX_EVENT_BYTES)
    message = _build_message(span, **options)
    if not truncate_to_fit(message, max_event_bytes):
        if delivery_core is not None:
            shed_span_attributes(message, delivery_core, max_event_bytes)
            return message
        logging.getLogger("rudderstack.ai.tracing").warning(
            "span %s (%s) exceeds max_event_bytes=%d after truncation; dropped",
            message["properties"]["span_id"],
            span.name,
            max_event_bytes,
        )
        return None
    return message


def span_delivery_core(span: Any, *, max_event_bytes: int = 32_000, **options: Any) -> dict[str, Any] | None:
    """The mandatory core of ``span``'s message, if it fits with room for completion; else ``None``."""
    max_event_bytes = min(max_event_bytes, _MAX_EVENT_BYTES)
    try:
        core = mandatory_span_core(_build_message(span, **options))
    except Exception:
        return None
    return core if message_size(core) + SPAN_COMPLETION_RESERVE_BYTES <= max_event_bytes else None


def _build_message(
    span: Any,
    *,
    capture_content: bool | SpanKinds,
    content_masked: bool = False,
    masked_content_keys: frozenset[str] = frozenset(),
    event_name: str = "ai_otel_span",
    identity: Any = None,
    sdk_identity: bool = False,
    track_context: Any = None,
    extra_properties: Any = None,
) -> dict[str, Any]:
    """The untruncated message: delivery and eligibility share every field they can't shorten."""
    from ._core import SYSTEM_ANONYMOUS_ID, WRAPPER_NAME, redact_text

    props = summary_properties(span)
    props["otlp"] = encode_span(
        span,
        capture_content=capture_content,
        mask=redact_text,
        content_masked=content_masked,
        masked_content_keys=masked_content_keys,
    )
    status = props["otlp"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["status"]
    if "message" in status:
        props["status_message"] = status["message"]
    if extra_properties is not None:
        kept = {key: value for key, value in extra_properties.items() if key not in props}
        props.update(app_map(kept, root=extra_properties))
    ids = identity if identity is not None else default_resolve_identity(span)
    message: dict[str, Any] = {
        "event": event_name,
        "anonymousId": ids.get("anonymous_id") or (None if sdk_identity else props["trace_id"]),
        "messageId": f"{props['trace_id']}-{props['span_id']}",
        "timestamp": props["end_time"],
        "properties": props,
        "context": {
            **(track_context or {}),
            "wrapperLibrary": {"name": WRAPPER_NAME, "version": __version__, "integration": "tracing"},
        },
    }
    if ids.get("user_id"):
        message["userId"] = ids["user_id"]
    elif sdk_identity and not ids.get("anonymous_id"):
        message["anonymousId"] = SYSTEM_ANONYMOUS_ID
    return message
