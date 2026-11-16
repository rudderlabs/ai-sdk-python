"""Public types."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, TypedDict

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import ReadableSpan

    from .._capture import CaptureContent


class Identity(TypedDict, total=False):
    """Who a span's event is attributed to. Leave both out to fall back to the trace id."""

    user_id: str
    anonymous_id: str


SpanFilter = Callable[["ReadableSpan"], bool]
"""Decides whether a finished span is exported."""

IdentityResolver = Callable[["ReadableSpan"], Identity]
"""Maps a finished span to the ``userId`` / ``anonymousId`` of its event."""

ExtraProperties = Mapping[str, Any] | Callable[["ReadableSpan"], Mapping[str, Any]]
"""Static extra event properties, or a function computing them per span."""


class ExporterOptions(TypedDict, total=False):
    """Keyword options shared by the exporter, the processor factory and ``register_tracing``.

    See :class:`~rudderstack.ai.tracing.RudderStackSpanExporter` for each option.
    """

    capture_content: bool | CaptureContent | None
    export_all_spans: bool
    filter: SpanFilter | None
    resolve_identity: IdentityResolver | None
    max_event_bytes: int
    event_name: str
    extra_properties: ExtraProperties | None


class BatchConfig(TypedDict, total=False):
    """``BatchSpanProcessor`` tuning (``batch_config``); unset keys keep the SDK's defaults."""

    max_queue_size: int
    schedule_delay_millis: float
    max_export_batch_size: int
    export_timeout_millis: float
