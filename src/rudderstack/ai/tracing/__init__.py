"""RudderStack AI tracing: send OpenTelemetry AI spans to RudderStack as ``ai_otel_span`` events.

Needs the ``tracing`` extra (``pip install 'rudderstack-ai[tracing]'``). The RudderStack client and
content capture default to what :func:`rudderstack.ai.configure` set. Inside
:func:`~rudderstack.ai.ai_context` or :func:`~rudderstack.ai.ai_interaction`, spans carry the same
identity, and ``interaction_id`` / ``trace_id`` join them to the product events.

Quick start::

    from rudderstack.analytics import Client
    from rudderstack.ai import configure
    from rudderstack.ai.tracing import register_tracing

    configure(analytics=Client(write_key, host=data_plane_url))
    tracing = register_tracing()
    # ... instrument your LLM client with any OpenTelemetry GenAI instrumentation ...
    tracing.shutdown()

Deprecated: ``AnalyticsClient`` and ``__version__`` (use ``rudderstack.ai``), ``CONTENT_ATTRIBUTE_KEYS``,
``CONTENT_ATTRIBUTE_PREFIXES``, ``CONTENT_EVENT_NAMES``, ``CONTENT_EVENT_NAME_PATTERN``,
``is_content_attribute`` and ``is_content_event`` are internal; they keep working and are removed in 1.0.
"""

try:
    import opentelemetry.exporter.otlp.proto.common.trace_encoder
    import opentelemetry.sdk.trace  # noqa: F401
except ImportError as exc:  # pragma: no cover - covered in a subprocess without OpenTelemetry
    raise ImportError(
        "rudderstack.ai.tracing needs the `tracing` extra: pip install 'rudderstack-ai[tracing]'"
    ) from exc

from .._core import AnalyticsClient
from .._version import __version__
from ._content import (
    CONTENT_ATTRIBUTE_KEYS,
    CONTENT_ATTRIBUTE_PREFIXES,
    CONTENT_EVENT_NAME_PATTERN,
    CONTENT_EVENT_NAMES,
    is_content_attribute,
    is_content_event,
)
from ._event import SCHEMA_VERSION, default_resolve_identity, is_ai_span
from ._exporter import (
    DEFAULT_EVENT_NAME,
    DEFAULT_MAX_EVENT_BYTES,
    RudderStackSpanExporter,
)
from ._setup import (
    IDENTITY_ATTRIBUTES,
    ProcessorKind,
    RudderStackSpanProcessor,
    TracingHandle,
    create_span_processor,
    register_tracing,
)
from ._types import (
    BatchConfig,
    ExporterOptions,
    ExtraProperties,
    Identity,
    IdentityResolver,
    SpanFilter,
)

__all__ = [
    "CONTENT_ATTRIBUTE_KEYS",
    "CONTENT_ATTRIBUTE_PREFIXES",
    "CONTENT_EVENT_NAMES",
    "CONTENT_EVENT_NAME_PATTERN",
    "DEFAULT_EVENT_NAME",
    "DEFAULT_MAX_EVENT_BYTES",
    "IDENTITY_ATTRIBUTES",
    "SCHEMA_VERSION",
    "AnalyticsClient",
    "BatchConfig",
    "ExporterOptions",
    "ExtraProperties",
    "Identity",
    "IdentityResolver",
    "ProcessorKind",
    "RudderStackSpanExporter",
    "RudderStackSpanProcessor",
    "SpanFilter",
    "TracingHandle",
    "__version__",
    "create_span_processor",
    "default_resolve_identity",
    "is_ai_span",
    "is_content_attribute",
    "is_content_event",
    "register_tracing",
]
