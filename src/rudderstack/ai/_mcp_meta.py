"""``_meta`` for outbound MCP ``tools/call`` requests, so the MCP server joins its events to the answer."""

from __future__ import annotations

import weakref
from collections.abc import Mapping
from typing import Any

from ._core import Interaction

INTERACTION_ID_META = "com.rudderstack/interaction_id"
"""``_meta`` key an MCP server reads into ``interaction_id``."""
TRACE_ID_META = "com.rudderstack/trace_id"
"""``_meta`` key an MCP server reads into ``trace_id`` when no ``traceparent`` is sent."""

# Interactions whose trace_id a ``link_trace_id`` span processor took from a span.
TRACE_LINKED: weakref.WeakSet[Interaction] = weakref.WeakSet()


def active_traceparent() -> str | None:
    """The active OpenTelemetry span as a W3C ``traceparent``, when the API is installed and one is active."""
    try:
        from opentelemetry import trace
    except ImportError:
        return None
    ctx = trace.get_current_span().get_span_context()
    if not ctx.trace_id or not ctx.span_id:
        return None
    return f"00-{ctx.trace_id:032x}-{ctx.span_id:016x}-{int(ctx.trace_flags) & 0xFF:02x}"


def mcp_meta(
    interaction: Interaction | None, existing: Mapping[str, Any] | None = None
) -> dict[str, Any] | None:
    """``_meta`` for a ``tools/call`` made inside ``interaction``.

    Its ID; its ``trace_id`` when it has one (set by the app or linked from spans); and the active W3C
    ``traceparent`` only when a ``link_trace_id`` span processor linked the interaction and the span is in
    that trace, so the tool call never reports another trace than the answer. Keys the caller already set
    win.
    """
    if interaction is None:
        return dict(existing) if existing is not None else None
    meta: dict[str, Any] = {INTERACTION_ID_META: interaction.id}
    trace_id = interaction.trace_id
    if trace_id:
        meta[TRACE_ID_META] = trace_id
        traceparent = active_traceparent() if interaction in TRACE_LINKED else None
        if traceparent and traceparent[3:35] == trace_id:
            meta["traceparent"] = traceparent
    return {**meta, **(existing or {})}
