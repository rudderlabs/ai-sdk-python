"""The OpenTelemetry span exporter that sends spans to RudderStack."""

from __future__ import annotations

import logging
import threading
import time
import weakref
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from .._capture import CaptureContent, SpanKinds, capture_content_of, resolve_capture
from .._core import (
    CLIENT_FLUSH_TIMEOUT,
    AnalyticsClient,
    _config,
    _drain_sync,
    _Failures,
    note_client,
)
from .._errors import report
from .._span_normalized import span_message
from ._event import (
    as_string,
    default_resolve_identity,
    is_ai_span,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from opentelemetry.sdk.trace import ReadableSpan

    from ._types import (
        ExtraProperties,
        Identity,
        IdentityResolver,
        SpanFilter,
    )

logger = logging.getLogger("rudderstack.ai.tracing")

INTEGRATION = "tracing"
DEFAULT_EVENT_NAME = "ai_otel_span"
# RudderStack rejects events over 32 KiB; the headroom covers what the RudderStack client adds
# after us (context.library, channel, integrations, sentAt, JSON whitespace).
DEFAULT_MAX_EVENT_BYTES = 32_000
_NS_PER_MS = 1_000_000


class RudderStackSpanExporter(SpanExporter):
    """OpenTelemetry ``SpanExporter`` that turns each finished span into one RudderStack track event.

    Events go through the RudderStack client the app already has. Each event carries the span as
    a complete OTLP/JSON ``ExportTraceServiceRequest`` in ``properties.otlp`` plus a denormalised
    summary for warehouse queries. Errors never reach the app: they go to ``configure(on_error=...)`` (else
    one warning per kind), and a failing RudderStack client yields a failed export.

    Args:
        analytics: A ``rudderstack.analytics.Client`` (or anything with ``track`` and ``flush``).
            Defaults to the client set with :func:`rudderstack.ai.configure`.
        capture_content: Keep prompt, completion and error text (see ``CONTENT_ATTRIBUTE_KEYS``,
            ``CONTENT_ATTRIBUTE_PREFIXES`` and ``CONTENT_EVENT_NAMES``). Defaults to the
            :func:`rudderstack.ai.configure` setting, which is off by default. Kept content is
            masked like the product events' opt-in text (``configure(redact=...)``). Per kind with
            ``{"spans": {"messages", "tool_calls", "http"}}``; unset keys follow ``configure()``. URLs
            (``url.path``, and full URLs without the query) are kept only with ``spans["http"]``.
        export_all_spans: Export every span, not only AI spans.
        filter: Custom predicate deciding which spans are exported; takes precedence over
            ``export_all_spans`` and the default :func:`is_ai_span`.
        resolve_identity: Maps a span to ``{"user_id", "anonymous_id"}``. When it returns
            neither (or raises), :func:`default_resolve_identity` is used; without any id the
            trace id is the anonymousId.
        max_event_bytes: Size limit per event, measured as the RudderStack client serialises it.
            The longest attribute strings are truncated to fit and the event gets ``truncated: true``;
            a span that still does not fit is dropped with a warning.
        event_name: Track event name.
        extra_properties: Extra event properties, static or computed per span. They never
            override the event's own properties.
    """

    def __init__(
        self,
        analytics: AnalyticsClient | None = None,
        *,
        capture_content: bool | CaptureContent | None = None,
        export_all_spans: bool = False,
        filter: SpanFilter | None = None,
        resolve_identity: IdentityResolver | None = None,
        max_event_bytes: int = DEFAULT_MAX_EVENT_BYTES,
        event_name: str = DEFAULT_EVENT_NAME,
        extra_properties: ExtraProperties | None = None,
    ) -> None:
        if analytics is None:
            analytics = _config.analytics
        if analytics is None:
            raise ValueError(
                "rudderstack.ai.tracing needs a RudderStack client: pass analytics= or call "
                "rudderstack.ai.configure(analytics=...) first"
            )
        if not callable(getattr(analytics, "track", None)):
            raise TypeError("analytics must be a RudderStack client (an object with track and flush)")
        self._analytics = analytics
        note_client(analytics)  # rudderstack.ai.flush() flushes it too
        self._capture_content = capture_content_of(capture_content)
        self._export_all_spans = export_all_spans
        self._filter = filter
        # A span processor's end-of-span decision for an owner span, reused at export: made once.
        self._decisions: weakref.WeakKeyDictionary[Any, bool] = weakref.WeakKeyDictionary()
        # Run when the exporter receives an owner span: only then is it exported.
        self._received: weakref.WeakKeyDictionary[Any, Callable[[], None]] = weakref.WeakKeyDictionary()
        self._decisions_lock = threading.Lock()
        self._resolve_identity = resolve_identity
        self._max_event_bytes = max_event_bytes
        self._event_name = event_name
        self._extra_properties = extra_properties
        self._shutdown = False

    @property
    def analytics(self) -> AnalyticsClient:
        """The RudderStack client events are sent through."""
        return self._analytics

    @property
    def capture_content(self) -> bool:
        """Whether any span content kind is kept, URLs included: per key, the option, else configure()'s."""
        kinds = self._span_kinds()
        return kinds.messages or kinds.tool_calls or kinds.http

    def _span_kinds(self) -> SpanKinds:
        # Read now so a later configure() applies.
        return resolve_capture([_config.capture_content, self._capture_content]).spans

    def should_export(self, span: ReadableSpan) -> bool:
        """Whether ``span`` passes ``filter``, ``export_all_spans`` or the default AI-span filter."""
        with self._decisions_lock:
            decided = self._decisions.get(span)
        if decided is not None:
            return decided
        if self._filter is not None:
            return self._filter(span)
        return self._export_all_spans or is_ai_span(span)

    def on_export(self, span: ReadableSpan, callback: Callable[[], None]) -> None:
        """Run ``callback`` once this exporter receives ``span`` in :meth:`export`."""
        with self._decisions_lock:
            self._received[span] = callback

    def settle_export(self, span: ReadableSpan, exported: bool) -> None:
        """Record a span processor's decision for ``span``; :meth:`should_export` returns it."""
        with self._decisions_lock:
            self._decisions[span] = exported

    def _identity(self, span: ReadableSpan) -> Identity:
        if self._resolve_identity is not None:
            try:
                custom = self._resolve_identity(span) or {}
                # Numbers are sent as strings, as the Node.js SDK does; other non-strings are ignored.
                ids = {k: v for k in ("user_id", "anonymous_id") if (v := as_string(custom.get(k)))}
                if ids:
                    return cast("Identity", ids)
            except Exception as exc:  # the default identity is used
                report("user_callback", "tracing.resolve_identity", exc)
        return default_resolve_identity(span)

    def _extras(self, span: ReadableSpan) -> Mapping[str, Any]:
        extra = self._extra_properties
        if extra is None:
            return {}
        if callable(extra):
            try:
                return extra(span)
            except Exception as exc:
                report("user_callback", "tracing.extra_properties", exc)
                return {}
        return extra

    def to_message(self, span: ReadableSpan) -> dict[str, Any] | None:
        """Build the track message for ``span`` without sending it.

        Returns the message in RudderStack's wire shape minus what the client adds (``type``,
        ``context.library``, ...), or ``None`` when it cannot fit ``max_event_bytes``.
        """
        return span_message(
            span,
            capture_content=self._span_kinds(),
            event_name=self._event_name,
            max_event_bytes=self._max_event_bytes,
            identity=self._identity(span),
            extra_properties=self._extras(span),
        )

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        """Send one track event per exportable span."""
        if self._shutdown:
            logger.warning("export called after shutdown; dropping %d spans", len(spans))
            return SpanExportResult.FAILURE
        result = SpanExportResult.SUCCESS
        for span in spans:
            with self._decisions_lock:
                received = self._received.pop(span, None)
            if received is not None:
                try:
                    received()
                except Exception as exc:
                    report("internal", "tracing.span_owner", exc)
            try:
                if not self.should_export(span):
                    continue
            except Exception as exc:  # a broken filter can't say the span qualifies
                report("user_callback", "tracing.filter", exc)
                continue
            try:
                message = self.to_message(span)
            except Exception as exc:
                report("internal", "tracing.export", exc)
                continue
            if message is None:
                continue
            try:
                self._analytics.track(
                    user_id=message.get("userId"),
                    anonymous_id=message["anonymousId"],
                    event=message["event"],
                    properties=message["properties"],
                    context=message["context"],
                    # Millisecond precision, as the Node.js SDK sends it.
                    timestamp=datetime.fromtimestamp(
                        (span.end_time or span.start_time or 0) // _NS_PER_MS / 1e3, UTC
                    ),
                    message_id=message["messageId"],
                )
            except Exception as exc:
                report("internal", "track", exc)
                result = SpanExportResult.FAILURE
        return result

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        """Drain the RudderStack client's queue, waiting at most ``timeout_millis``."""
        failures = _Failures("tracing.flush")
        try:
            drained = _drain_sync(self._analytics, time.monotonic() + max(timeout_millis, 0) / 1000, failures)
        except Exception as exc:
            failures.add(exc)
        return failures.finish() and drained

    def shutdown(self) -> None:
        """Flush the RudderStack client and stop exporting. The client itself stays open."""
        if self._shutdown:
            return
        self._shutdown = True
        self.force_flush(int(CLIENT_FLUSH_TIMEOUT * 1000))  # bounded: a hung data plane can't hang shutdown
