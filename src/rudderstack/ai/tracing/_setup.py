"""Span processor factory and one-call tracing setup."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Unpack

from opentelemetry import trace
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor

from .. import _classify
from .._core import AIContext, _default_wait, current_context, current_interaction, tracking_suppressed
from ._event import (
    ANONYMOUS_ID_ATTRIBUTE,
    CONVERSATION_ID_ATTRIBUTE,
    INTERACTION_ID_ATTRIBUTE,
    is_ai_span,
)
from ._exporter import RudderStackSpanExporter
from ._product_events import record_span

if TYPE_CHECKING:
    from opentelemetry.context import Context
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import ReadableSpan, Span

    from .._core import AnalyticsClient
    from ._types import BatchConfig, ExporterOptions

logger = logging.getLogger("rudderstack.ai.tracing")

ProcessorKind = Literal["batch", "simple"]

IDENTITY_ATTRIBUTES: tuple[str, ...] = ("user.id", "session.id")
"""Identity attributes the processor copies from parent to child spans (``propagate_identity``)."""


class RudderStackSpanProcessor(SpanProcessor):
    """Batch (or simple) span processor around a :class:`RudderStackSpanExporter`.

    Unlike the SDK processors on their own, ``force_flush`` and ``shutdown`` first wait for pending
    intent classifications and then flush the RudderStack client, so a flush means the events have
    left the process. With ``propagate_identity`` (default), a
    starting span inherits ``user.id`` / ``session.id`` from its parent when it lacks them, so every
    span of a request resolves to the same user.

    Inside :func:`~rudderstack.ai.ai_context` / :func:`~rudderstack.ai.ai_interaction`, a starting span
    also gets the context's identity (``user.id``, ``rudderstack.anonymous_id``), the conversation
    (``gen_ai.conversation.id``) and the interaction (``rudderstack.interaction_id``), and the
    interaction adopts the span's trace id as its ``trace_id`` unless one was set. These are identity,
    never stripped as content.

    With ``product_events``, a finished LLM-call span of a still-open interaction is recorded as a call
    on it (and a tool span as a tool call), so its ``ai_response_received`` is built from spans.
    """

    def __init__(
        self,
        exporter: RudderStackSpanExporter,
        *,
        processor: ProcessorKind = "batch",
        propagate_identity: bool = True,
        product_events: bool = False,
        batch_config: BatchConfig | None = None,
    ) -> None:
        self.exporter = exporter
        self._product_events = product_events
        self._identity_keys = IDENTITY_ATTRIBUTES if propagate_identity else ()
        self._inner: SpanProcessor = (
            SimpleSpanProcessor(exporter)
            if processor == "simple"
            else BatchSpanProcessor(exporter, **(batch_config or {}))
        )
        # Spans started inside suppress_tracking (the classifier's own call), skipped when they end
        # even if that is outside the suppressed block.
        self._suppressed: set[tuple[int, int]] = set()

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        if tracking_suppressed():  # the classifier's own call: not exported, not a product event
            self._suppressed.add(_key(span))
            return
        try:
            _tag_from_ai_context(span)
        except Exception:
            logger.debug("failed to tag span %r from the AI context", span.name, exc_info=True)
        if self._identity_keys:
            # Instrumentations usually set identity on the root span only. SDK spans expose their
            # attributes; other Span implementations yield nothing.
            inherited = getattr(trace.get_current_span(parent_context), "attributes", None)
            if inherited:
                own = span.attributes or {}
                for key in self._identity_keys:
                    if key not in own and inherited.get(key) is not None:
                        span.set_attribute(key, inherited[key])
        self._inner.on_start(span, parent_context=parent_context)

    def _on_ending(self, span: Span) -> None:
        on_ending = getattr(self._inner, "_on_ending", None)
        if on_ending is not None:
            on_ending(span)

    def on_end(self, span: ReadableSpan) -> None:
        key = _key(span)
        if key in self._suppressed:
            self._suppressed.discard(key)
            return
        if self._product_events:
            try:
                record_span(span, self.exporter.analytics)
            except Exception:
                logger.debug("failed to record span %r as a product event", span.name, exc_info=True)
        self._inner.on_end(span)

    def shutdown(self) -> None:
        _classify.wait(_default_wait())  # their events go out with the final flush
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        _classify.wait(min(timeout_millis / 1000, _default_wait()))
        flushed = self._inner.force_flush(timeout_millis)
        return self.exporter.force_flush(timeout_millis) and flushed


def _key(span: ReadableSpan) -> tuple[int, int]:
    context = span.get_span_context()
    return (context.trace_id, context.span_id) if context is not None else (0, 0)


def _tag_from_ai_context(span: Span) -> None:
    """Join the span to the active :func:`~rudderstack.ai.ai_context` and interaction."""
    interaction = current_interaction()
    ctx = current_context()
    if interaction is None and ctx is None:
        return
    ctx = ctx or AIContext()
    # The interaction's own values first, then the context's (same rule as the Node.js SDK).
    user_id = (interaction.user_id if interaction else None) or ctx.user_id
    anonymous_id = (interaction.anonymous_id if interaction else None) or ctx.anonymous_id
    conversation_id = (interaction.conversation_id if interaction else None) or ctx.conversation_id
    own = span.attributes or {}
    if user_id and "user.id" not in own:
        span.set_attribute("user.id", user_id)
    if anonymous_id and ANONYMOUS_ID_ATTRIBUTE not in own:
        span.set_attribute(ANONYMOUS_ID_ATTRIBUTE, anonymous_id)
    # Only on AI spans: a gen_ai.* key would make any other span (HTTP, DB) pass the default filter.
    if conversation_id and CONVERSATION_ID_ATTRIBUTE not in own and is_ai_span(span):
        span.set_attribute(CONVERSATION_ID_ATTRIBUTE, conversation_id)
    if interaction is not None:
        if INTERACTION_ID_ATTRIBUTE not in own:
            span.set_attribute(INTERACTION_ID_ATTRIBUTE, interaction.id)
        if not interaction.trace_id:
            interaction.set_trace_id(format(span.get_span_context().trace_id, "032x"))


def create_span_processor(
    analytics: AnalyticsClient | None = None,
    *,
    processor: ProcessorKind = "batch",
    propagate_identity: bool = True,
    product_events: bool = False,
    batch_config: BatchConfig | None = None,
    **options: Unpack[ExporterOptions],
) -> RudderStackSpanProcessor:
    """Create a span processor that exports to RudderStack.

    Args:
        analytics: Your RudderStack client. Defaults to the one set with :func:`rudderstack.ai.configure`.
        processor: ``"batch"`` (default) exports in the background; ``"simple"`` exports as each span
            ends, for serverless functions that may freeze before a batch is sent.
        propagate_identity: Copy ``user.id`` / ``session.id`` from parent to child spans that lack
            them, so a trace's spans share one profile.
        product_events: Build the open :func:`~rudderstack.ai.ai_interaction`'s product events from its
            LLM-call and tool spans. Spans outside an interaction produce none. Off by default.
        batch_config: ``BatchSpanProcessor`` tuning for ``processor="batch"``: ``max_queue_size``,
            ``schedule_delay_millis``, ``max_export_batch_size``, ``export_timeout_millis``.
        **options: Exporter options, see :class:`RudderStackSpanExporter`.
    """
    return RudderStackSpanProcessor(
        RudderStackSpanExporter(analytics, **options),
        processor=processor,
        propagate_identity=propagate_identity,
        product_events=product_events,
        batch_config=batch_config,
    )


@dataclass(frozen=True)
class TracingHandle:
    """What :func:`register_tracing` set up."""

    tracer_provider: TracerProvider
    span_processor: RudderStackSpanProcessor
    owns_provider: bool

    @property
    def exporter(self) -> RudderStackSpanExporter:
        """The exporter behind the processor."""
        return self.span_processor.exporter

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        """Export pending spans and flush the RudderStack client."""
        return self.span_processor.force_flush(timeout_millis)

    def shutdown(self) -> None:
        """Flush and stop. Shuts the tracer provider down only if ``register_tracing`` created it."""
        if self.owns_provider:
            self.tracer_provider.shutdown()
        else:
            self.span_processor.shutdown()


def register_tracing(
    analytics: AnalyticsClient | None = None,
    *,
    tracer_provider: TracerProvider | None = None,
    resource: Resource | None = None,
    set_global: bool = True,
    processor: ProcessorKind = "batch",
    propagate_identity: bool = True,
    product_events: bool = False,
    batch_config: BatchConfig | None = None,
    **options: Unpack[ExporterOptions],
) -> TracingHandle:
    """Send AI spans to RudderStack in one call.

    Adds a :class:`RudderStackSpanProcessor` to ``tracer_provider``; else, with ``set_global``, to
    the app's global SDK provider if one is set; else to a new ``TracerProvider`` (with
    ``resource``) that becomes the global provider when ``set_global``.

    Args:
        analytics: Your RudderStack client. Defaults to the one set with :func:`rudderstack.ai.configure`.
        tracer_provider: An existing SDK tracer provider to add the processor to.
        resource: Resource for a new tracer provider; ignored when a provider is reused.
        set_global: Use the global SDK provider if set, else make the new provider global.
        processor: ``"batch"`` or ``"simple"``, see :func:`create_span_processor`.
        propagate_identity: See :func:`create_span_processor`.
        product_events: See :func:`create_span_processor`.
        batch_config: See :func:`create_span_processor`.
        **options: Exporter options, see :class:`RudderStackSpanExporter`.

    Returns:
        A handle; call ``shutdown()`` before the process exits.

    Raises:
        ValueError: Neither ``analytics`` nor a :func:`rudderstack.ai.configure` client is set.
        RuntimeError: The provider already has a RudderStack processor, or the global provider is
            not an SDK ``TracerProvider`` (use :func:`create_span_processor` with yours).
    """
    if tracer_provider is None and set_global:
        tracer_provider = _existing_global_provider()
    owns_provider = tracer_provider is None
    if tracer_provider is not None and _has_rudderstack_processor(tracer_provider):
        raise RuntimeError(
            "RudderStack tracing is already registered on this tracer provider; reuse the first handle"
        )
    span_processor = create_span_processor(
        analytics,
        processor=processor,
        propagate_identity=propagate_identity,
        product_events=product_events,
        batch_config=batch_config,
        **options,
    )
    provider = tracer_provider if tracer_provider is not None else TracerProvider(resource=resource)
    provider.add_span_processor(span_processor)
    if owns_provider and set_global:
        trace.set_tracer_provider(provider)
    return TracingHandle(tracer_provider=provider, span_processor=span_processor, owns_provider=owns_provider)


def _existing_global_provider() -> TracerProvider | None:
    """The app's global SDK provider, if it set one; raises for a provider we cannot add a processor to."""
    current = trace.get_tracer_provider()
    if isinstance(current, trace.ProxyTracerProvider):
        return None
    if isinstance(current, TracerProvider):
        return current
    raise RuntimeError(
        f"the global tracer provider is a {type(current).__name__}, not an OpenTelemetry SDK TracerProvider, "
        "so register_tracing cannot add to it; add create_span_processor() to the provider your "
        "instrumentation uses instead"
    )


def _has_rudderstack_processor(provider: TracerProvider) -> bool:
    # The SDK keeps no public list of processors; a missing private attribute just skips the check.
    processors = getattr(getattr(provider, "_active_span_processor", None), "_span_processors", ())
    return any(isinstance(p, RudderStackSpanProcessor) for p in processors)
