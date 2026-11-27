"""Span processor factory and one-call tracing setup."""

from __future__ import annotations

import copy
import logging
import threading
import time
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Unpack

from opentelemetry import trace
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor

from .. import _classify
from .._bounded import BoundedDict, BoundedSet
from .._cookies import CookieIdentity
from .._core import (
    AIContext,
    Interaction,
    SpanPin,
    _config,
    _cookie_identity,
    _default_wait,
    call_owner,
    current_context,
    open_interaction,
    product_span_owner,
    registry_mark,
    tracking_suppressed,
)
from .._errors import guard, report
from .._mcp_meta import TRACE_LINKED
from .._span import (
    active_interaction,
    cover_otel_call,
    end_otel_call,
    register_otel_call,
    sdk_owns_call,
)
from . import _tree
from ._event import (
    ANONYMOUS_ID_ATTRIBUTE,
    CONVERSATION_ID_ATTRIBUTE,
    INTERACTION_ID_ATTRIBUTE,
    as_string,
    is_ai_span,
)
from ._exporter import RudderStackSpanExporter
from ._product_events import record_span, span_role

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


def _dedup_interaction(named: str | None, ambient: Interaction | None) -> Interaction | None:
    """The interaction whose SDK calls may cover or adopt a span that carried ``named`` before tagging.

    No ID, or the ambient interaction's own: the ambient one. Another ID: only the open, unpaused
    interaction it names; otherwise none, and the span exports as without dedup. A span routed to another
    interaction is never given to the ambient interaction's call.
    """
    if named is None or (ambient is not None and named == ambient.id):
        return ambient
    found = open_interaction(named)
    return found if found is not None and not found.ended and not found.paused else None


class _Mark:
    """The registry mark of a span that started with no ID or owner; only the span keeps it alive."""

    __slots__ = ("__weakref__", "tick")

    def __init__(self, tick: int) -> None:
        self.tick = tick


class RudderStackSpanProcessor(SpanProcessor):
    """Batch (or simple) span processor around a :class:`RudderStackSpanExporter`.

    Unlike the SDK processors on their own, ``force_flush`` and ``shutdown`` first wait for pending
    intent classifications and then flush the RudderStack client, so a flush means the events have
    left the process. With ``propagate_identity`` (default), a
    starting span inherits ``user.id`` / ``session.id`` from its parent when it lacks them, so every
    span of a request resolves to the same user.

    Inside :func:`~rudderstack.ai.ai_context` / :func:`~rudderstack.ai.ai_interaction`, a starting span
    also gets the context's identity (``user.id``, ``rudderstack.anonymous_id``), the conversation
    (``gen_ai.conversation.id``) and the interaction (``rudderstack.interaction_id``). These are identity,
    never stripped as content. With ``link_trace_id``, the interaction adopts the span's trace id as its
    ``trace_id`` unless one was set; off by default, since ``trace_id`` is the app's own tracing ID.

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
        link_trace_id: bool = False,
    ) -> None:
        self.exporter = exporter
        self._product_events = product_events
        self._lock = threading.RLock()
        self._link_trace_id = link_trace_id
        self._identity_keys = IDENTITY_ATTRIBUTES if propagate_identity else ()
        self._inner: SpanProcessor = (
            SimpleSpanProcessor(exporter)
            if processor == "simple"
            else BatchSpanProcessor(exporter, **(batch_config or {}))
        )
        # Spans started inside suppress_tracking (the classifier's own call), skipped when they end
        # even if that is outside the suppressed block.
        self._suppressed: BoundedSet[tuple[int, int]] = BoundedSet("tracing.suppressed")
        # Identity of each started span, kept in memory so children inherit it from non-AI spans too.
        self._identities: weakref.WeakKeyDictionary[Any, dict[str, Any]] = weakref.WeakKeyDictionary()
        # Tags of spans that were not AI spans when they started, applied at the end if they became one.
        self._pending: BoundedDict[tuple[int, int], dict[str, Any]] = BoundedDict("tracing.pending")
        # Ownership cannot be evicted or collected before end: a reused ID could name another tenant.
        # None pins an unresolved start-time ID; absence permits a late ID, checked against ``_marks``.
        self._owners: dict[tuple[int, int], SpanPin | None] = {}
        # Registry mark when a span with no ID or owner started: its late ID resolves only if nothing
        # with that ID ended or was collected since. The span holds its mark (``on_end`` gets a copy,
        # found by key), so a span the app never ends leaves nothing behind.
        self._mark_holders: weakref.WeakKeyDictionary[Any, _Mark] = weakref.WeakKeyDictionary()
        self._marks: weakref.WeakValueDictionary[tuple[int, int], _Mark] = weakref.WeakValueDictionary()
        self._closed = False

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        # The OTel SDK calls processors unguarded: nothing here may raise into the app's span start.
        try:
            if tracking_suppressed():  # the classifier's own call: not exported, not a product event
                with self._lock:
                    evicted = self._suppressed.add_silent(_key(span))
                self._suppressed.report_eviction(evicted)
                return
            named = as_string((span.attributes or {}).get(INTERACTION_ID_ATTRIBUTE))  # before tagging
            self._tag(span, parent_context)
            with self._lock:
                pin = self._owners.get(_key(span))
            self._record_ancestry(span, pin.resolve() if pin is not None else None)
            if _config.emit_spans:
                _tree.observe(span, trace.get_current_span(parent_context))
                self._dedup(span, named)
        except Exception as exc:
            report("internal", "tracing.on_start", exc)
        self._inner.on_start(span, parent_context=parent_context)

    def _dedup(self, span: Span, named: str | None) -> None:
        """Observe nesting once: the SDK span is the one sent when it can be sent."""
        if self._closed:  # a shut-down processor exports nothing: it observes no call
            return
        interaction = _dedup_interaction(named, call_owner() or active_interaction())
        if interaction is None or interaction.ended or span_role(span) != "llm":
            return
        owner = sdk_owns_call(interaction)
        if owner is not None:
            context = span.get_span_context()
            # An earlier processor or admission hook already sent a child under this span's IDs: keep it.
            if _tree.published(span) and (
                f"{context.trace_id:032x}" != owner.trace_id or f"{context.span_id:016x}" != owner.span_id
            ):
                return
            owner.otel_covered = True  # its completion sheds optional fields rather than dropping
            cover_otel_call(span)  # shared: every RudderStack processor drops it at its end
            _tree.cover(span, owner)  # its descendants export under the SDK call
        else:
            register_otel_call(span, interaction.id)

    def _tag(self, span: Span, parent_context: Context | None) -> None:
        """Identity, conversation and interaction on AI spans; other spans keep theirs for children only."""
        own = span.attributes or {}
        # A framework run's model call counts in that run's owner, as its wrapper and framework reports do.
        interaction = call_owner()
        # A span naming another interaction is routed there (or dropped), not to the ambient one.
        if self._product_events:
            named = as_string(own.get(INTERACTION_ID_ATTRIBUTE))
            owner = (
                interaction
                if named is None or (interaction is not None and named == interaction.id)
                else product_span_owner(named)
            )
            if named is not None or owner is not None:
                with self._lock:
                    self._owners[_key(span)] = SpanPin(owner) if owner is not None else None
                if owner is not None and owner is interaction and span_role(span) is not None:
                    interaction.resume()
            else:
                mark = _Mark(registry_mark())
                with self._lock:
                    self._mark_holders[span] = mark
                    self._marks[_key(span)] = mark
        tags = _ai_context_attributes(interaction)
        if self._identity_keys and not (interaction is not None and interaction.trigger == "system"):
            # Instrumentations usually set identity on the root span only. A background run (ai_task)
            # never inherits the requesting person's identity from the span that started it.
            parent = trace.get_current_span(parent_context)
            with self._lock:
                inherited = self._identities.get(parent) or getattr(parent, "attributes", None) or {}
            for key in self._identity_keys:
                if key not in tags and inherited.get(key) is not None:
                    tags[key] = inherited[key]
        tags = {k: v for k, v in tags.items() if k not in own}
        if self._identity_keys:
            with self._lock:
                self._identities[span] = {
                    k: v for k, v in {**tags, **own}.items() if k in self._identity_keys
                }
        # Only AI spans carry them: an HTTP or DB span stays as its instrumentation made it.
        if tags and is_ai_span(span):
            span.set_attributes(tags)
        elif tags:  # it may still become one (e.g. OpenInference sets its span kind after the start)
            with self._lock:
                evicted = self._pending.set_silent(_key(span), tags)
            self._pending.report_eviction(evicted)
        if self._link_trace_id and interaction is not None and not interaction.trace_id:
            interaction.set_trace_id(format(span.get_span_context().trace_id, "032x"))
            TRACE_LINKED.add(interaction)

    def _record_ancestry(self, span: ReadableSpan, owner: Interaction | None) -> None:
        if not self._product_events:
            return
        interaction_id = as_string((span.attributes or {}).get(INTERACTION_ID_ATTRIBUTE))
        interaction = owner if owner and interaction_id in (None, owner.id) else None
        context = span.get_span_context()
        if interaction is not None and context is not None:
            interaction.record_span_ancestry(
                format(context.trace_id, "032x"),
                format(context.span_id, "016x"),
                format(span.parent.span_id, "016x") if span.parent else None,
            )

    def _on_ending(self, span: Span) -> None:
        on_ending = getattr(self._inner, "_on_ending", None)
        if on_ending is not None:
            on_ending(span)

    def on_end(self, span: ReadableSpan) -> None:
        owner = None
        origin = None
        dropped = False
        try:
            with self._lock:
                key = _key(span)
                if key in self._suppressed:
                    self._suppressed.discard(key)
                    return
                # Inside an SDK call, or replaced by one: the SDK span is the one sent.
                pending = self._pending.pop(key, None)
                if pending and is_ai_span(span):
                    span = _with_attributes(span, pending)
                # The owner resumes a paused run only when recording accepts the span as new work.
                pinned = key in self._owners
                origin = self._owners.pop(key, None)
                mark = self._marks.pop(key, None)  # None: start not seen here, resolved as before
                # A JSON restore in this process continues a paused owner; its run is not revived beside it.
                owner = origin.resolve() if origin is not None else None
            if self._product_events and not pinned:
                interaction_id = as_string((span.attributes or {}).get(INTERACTION_ID_ATTRIBUTE))
                if interaction_id is not None:
                    owner = product_span_owner(interaction_id, since=mark.tick if mark is not None else None)
            dropped = end_otel_call(key)
        except Exception as exc:
            report("internal", "tracing.on_end", exc)
        if self._product_events and (origin is None or owner is not None):
            with guard("tracing.product_events"):
                self._record_ancestry(span, owner)
                record_span(span, self.exporter.analytics, owner, resolve_owner=False)
        if dropped or self._closed:
            return
        if _config.emit_spans:
            with guard("tracing.on_end"):
                self.exporter._deliveries[span] = _tree.delivery(span)
        self._inner.on_end(span)

    def shutdown(self) -> None:
        self._closed = True
        with guard("tracing.shutdown"):
            _classify.wait(_default_wait())  # their events go out with the final flush
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        # One deadline for classifications, the span batch and the client.
        deadline = time.monotonic() + max(timeout_millis, 0) / 1000

        def left_ms() -> int:
            return max(0, int((deadline - time.monotonic()) * 1000))

        with guard("tracing.force_flush"):
            _classify.wait(min(left_ms() / 1000, _default_wait()))
        flushed = self._inner.force_flush(left_ms())
        return self.exporter.force_flush(left_ms()) and flushed


def _key(span: ReadableSpan) -> tuple[int, int]:
    context = span.get_span_context()
    return (context.trace_id, context.span_id) if context is not None else (0, 0)


def _with_attributes(span: ReadableSpan, tags: dict[str, Any]) -> ReadableSpan:
    """A copy of an ended span with ``tags`` added (its own attributes win)."""
    clone = copy.copy(span)
    clone._attributes = {**tags, **(span.attributes or {})}
    return clone


def _ai_context_attributes(interaction: Interaction | None) -> dict[str, Any]:
    """Identity and join attributes from the active interaction, else the ``ai_context`` and its cookies."""
    ctx = current_context()
    if interaction is None and ctx is None:
        return {}
    ctx = ctx or AIContext()
    if interaction is not None:  # it already resolved explicit > context > cookies
        values = {
            "user.id": interaction.user_id,
            ANONYMOUS_ID_ATTRIBUTE: interaction.anonymous_id,
            "session.id": interaction.session_id,
            CONVERSATION_ID_ATTRIBUTE: interaction.conversation_id,
            INTERACTION_ID_ATTRIBUTE: interaction.id,
        }
    else:
        cookie = _context_cookies(ctx)
        # A cookie userId never joins an identity the app set, not even an anonymous one.
        explicit = ctx.user_id or ctx.anonymous_id
        values = {
            "user.id": ctx.user_id or (None if explicit else cookie.user_id),
            ANONYMOUS_ID_ATTRIBUTE: ctx.anonymous_id or cookie.anonymous_id,
            "session.id": cookie.session_id,
            CONVERSATION_ID_ATTRIBUTE: ctx.conversation_id,
        }
    return {k: v for k, v in values.items() if v}


# Each context's cookies are decoded once, however many spans start in it.
_cookie_cache: BoundedDict[int, tuple[weakref.ref[AIContext], CookieIdentity]] = BoundedDict(
    "tracing.cookies"
)
# Reentrant, and its weakref callback takes no lock: a collection can run app code on the holding thread.
_cookie_lock = threading.RLock()


def _context_cookies(ctx: AIContext) -> CookieIdentity:
    if not ctx.cookies:
        return CookieIdentity()
    key = id(ctx)
    with _cookie_lock:
        cached = _cookie_cache.get(key)
        if cached is not None and cached[0]() is ctx:
            return cached[1]
    identity = _cookie_identity(ctx.cookies, ctx.identity_from_cookies)
    with _cookie_lock:
        _cookie_cache[key] = (weakref.ref(ctx, lambda _: _cookie_cache.pop(key, None)), identity)
    return identity


def create_span_processor(
    analytics: AnalyticsClient | None = None,
    *,
    processor: ProcessorKind = "batch",
    propagate_identity: bool = True,
    product_events: bool = False,
    batch_config: BatchConfig | None = None,
    link_trace_id: bool = False,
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
        link_trace_id: Set the interaction's ``trace_id`` from the first span started inside it, when the
            app passed none. Off by default: ``trace_id`` is the app's own tracing ID, never set for it.
        **options: Exporter options, see :class:`RudderStackSpanExporter`.
    """
    return RudderStackSpanProcessor(
        RudderStackSpanExporter(analytics, **options),
        processor=processor,
        propagate_identity=propagate_identity,
        product_events=product_events,
        batch_config=batch_config,
        link_trace_id=link_trace_id,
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
    link_trace_id: bool = False,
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
        link_trace_id: See :func:`create_span_processor`.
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
        link_trace_id=link_trace_id,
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
