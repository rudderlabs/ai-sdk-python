"""Span processor factory and one-call tracing setup."""

from __future__ import annotations

import collections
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
from .._bounded import BoundedDict, BoundedSet, limits
from .._cookies import CookieIdentity
from .._core import (
    AIContext,
    Interaction,
    _config,
    _cookie_identity,
    _default_wait,
    current_context,
    current_interaction,
    open_interaction,
    tracking_suppressed,
)
from .._errors import guard, report, report_sdk
from .._mcp_meta import TRACE_LINKED
from .._span import OtelCallOwner, active_interaction, register_otel_call, sdk_owns_call, settle_otel_owner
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
        # Every product span retains its owner, even if that owner pauses before the span ends.
        self._owners: BoundedDict[tuple[int, int], weakref.ref[Interaction]] = BoundedDict("tracing.owners")
        # Model-call spans inside a call an SDK span already sends: recorded, never exported.
        self._covered: BoundedSet[tuple[int, int]] = BoundedSet("tracing.covered")
        # Spans that can own SDK calls, settled when they end.
        self._call_owners: BoundedDict[tuple[int, int], OtelCallOwner] = BoundedDict("tracing.callOwners")
        # Owners this processor exports, settled once the exporter receives them (or the queue drops them).
        self._awaiting: dict[tuple[int, int], OtelCallOwner] = {}
        self._closed = False

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        # The OTel SDK calls processors unguarded: nothing here may raise into the app's span start.
        try:
            if tracking_suppressed():  # the classifier's own call: not exported, not a product event
                with self._lock:
                    evicted = self._suppressed.add_silent(_key(span))
                self._suppressed.report_eviction(evicted)
                return
            self._tag(span, parent_context)
            with self._lock:
                origin = self._owners.get(_key(span))
            self._record_ancestry(span, origin() if origin else current_interaction())
            if _config.emit_spans:
                self._dedup(span)
        except Exception as exc:
            report("internal", "tracing.on_start", exc)
        self._inner.on_start(span, parent_context=parent_context)

    def _dedup(self, span: Span) -> None:
        """One span per call: the outer of an SDK call span and an OTel model-call span owns it."""
        if self._closed:  # a shut-down processor exports nothing: it can neither cover nor own a call
            return
        interaction = current_interaction() or active_interaction()
        if interaction is None or interaction.ended or span_role(span) != "llm":
            return
        if sdk_owns_call(interaction):
            with self._lock:
                evicted = self._covered.add_silent(_key(span))
            self._covered.report_eviction(evicted)
        # Every processor that sees it settles it; it owns calls only if one accepted it at start.
        elif span.get_span_context().trace_flags.sampled:
            cap = limits().max_map_entries
            with self._lock:
                full = len(self._call_owners) >= cap
            if full:
                # Never drop an owner in use: past the cap, new spans don't own calls (the SDK sends its own).
                report_sdk(
                    "limit_reached",
                    "tracing.callOwners",
                    f"tracing.callOwners reached limits.max_map_entries ({cap}); "
                    "new OpenTelemetry model spans don't own calls",
                )
                return
            owner = register_otel_call(span, interaction.id, self._exports(span))
            with self._lock:
                self._call_owners[_key(span)] = owner

    def _exports(self, span: ReadableSpan) -> bool:
        """This processor's export filter on ``span``; a throwing filter means no."""
        try:
            return bool(self.exporter.should_export(span))
        except Exception as exc:  # a broken filter can't say the span qualifies
            report("user_callback", "tracing.filter", exc)
            return False

    def _settle_owner(self, span: ReadableSpan, owner: OtelCallOwner, exported: bool | None = None) -> None:
        """Decide once whether this processor exports an owner span (a throwing filter means no).

        Its exporter reuses the decision. Once every processor that registered the span has decided
        and none exports it, the SDK spans that joined it are sent in its place.
        """
        if exported is None:
            exported = self._exports(span)
        with guard("tracing.span_owner"):
            self.exporter.settle_export(span, exported)
        if not exported:
            settle_otel_owner(owner, False)
            return
        # Exported only once the exporter receives it: a full batch queue can still drop it.
        key = _key(span)
        with self._lock:
            self._awaiting[key] = owner
        self.exporter.on_export(span, lambda: self._settle_awaiting(key, True))

    def _settle_awaiting(self, key: tuple[int, int], exported: bool) -> None:
        with self._lock:
            owner = self._awaiting.pop(key, None)
        if owner is not None:
            settle_otel_owner(owner, exported)

    def _settle_evicted(self) -> None:
        """The batch queue drops its oldest span when it is full: an owner dropped there was not exported."""
        processor = getattr(self._inner, "_batch_processor", None)
        queue = (
            getattr(processor, "_queue", None)
            if processor is not None
            else getattr(self._inner, "queue", None)
        )
        if not isinstance(queue, collections.deque) or not queue.maxlen or len(queue) < queue.maxlen:
            return
        try:
            victim = queue[-1]
        except IndexError:
            return
        self._settle_awaiting(_key(victim), False)

    def _tag(self, span: Span, parent_context: Context | None) -> None:
        """Identity, conversation and interaction on AI spans; other spans keep theirs for children only."""
        own = span.attributes or {}
        interaction = current_interaction()
        # A span naming another interaction is routed there (or dropped), not to the ambient one.
        if (
            self._product_events
            and interaction is not None
            and as_string(own.get(INTERACTION_ID_ATTRIBUTE)) in (None, interaction.id)
        ):
            with self._lock:
                evicted = self._owners.set_silent(_key(span), weakref.ref(interaction))
            self._owners.report_eviction(evicted)
            if span_role(span) is not None:
                interaction.resume()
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
        if interaction is None and interaction_id:
            interaction = open_interaction(interaction_id)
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
        covered = False
        call_owner: OtelCallOwner | None = None
        try:
            with self._lock:
                key = _key(span)
                if key in self._suppressed:
                    self._suppressed.discard(key)
                    return
                covered = key in self._covered
                self._covered.discard(key)
                call_owner = self._call_owners.pop(key, None) if self._call_owners else None
                pending = self._pending.pop(key, None)
                if pending and is_ai_span(span):
                    span = _with_attributes(span, pending)
                # The owner resumes a paused run only when recording accepts the span as new work.
                origin = self._owners.pop(key, None)
                owner = origin() if origin is not None else None
        except Exception as exc:
            report("internal", "tracing.on_end", exc)
        if self._product_events:
            with guard("tracing.product_events"):
                self._record_ancestry(span, owner)
                record_span(span, self.exporter.analytics, owner)
        if call_owner is not None:
            self._settle_owner(span, call_owner)
        if not covered:
            if self._awaiting:
                with guard("tracing.span_owner"):
                    self._settle_evicted()
            self._inner.on_end(span)

    def shutdown(self) -> None:
        # Owners still open never reach this exporter: their joined SDK spans go out instead.
        with self._lock:
            self._closed = True
            owners = list(self._call_owners.values())
            self._call_owners.clear()
        for owner in owners:
            with guard("tracing.span_owner"):
                settle_otel_owner(owner, False)
        with guard("tracing.shutdown"):
            _classify.wait(_default_wait())  # their events go out with the final flush
        self._inner.shutdown()
        # Exported owners the queue never handed to the exporter: their joined SDK spans go out instead.
        with self._lock:
            unexported = list(self._awaiting)
        for key in unexported:
            self._settle_awaiting(key, False)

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
_cookie_lock = threading.Lock()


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
