"""OpenTelemetry hooks that need only the API (``opentelemetry-api``), never the tracing extra."""

from __future__ import annotations

import contextvars


def suppress_instrumentation(context: contextvars.Context) -> None:
    """Mark ``context`` so OpenTelemetry instrumentations record nothing that runs in it.

    The classifier's own model call runs there: other span processors and GenAI instrumentations must
    not record it either. A no-op without the OpenTelemetry API.
    """
    try:
        from opentelemetry import context as otel_context
    except ImportError:
        return

    def mark() -> None:
        # The key instrumentations check, plus the plain-string key older ones read.
        value = otel_context.set_value(otel_context._SUPPRESS_INSTRUMENTATION_KEY, True)
        otel_context.attach(otel_context.set_value("suppress_instrumentation", True, value))

    context.run(mark)
