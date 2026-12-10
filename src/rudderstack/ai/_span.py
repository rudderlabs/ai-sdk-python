"""Wrapper and manual spans, independent of the OpenTelemetry SDK."""

from __future__ import annotations

import contextlib
import contextvars
import copy
import functools
import importlib
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import Enum
from types import SimpleNamespace
from typing import Any, Literal, cast

from . import _span_registry
from ._call_content import _Pass, byte_free, capture_attributes, capture_value
from ._capture import SpanKinds, resolve_capture
from ._span_normalized import span_delivery_core, span_message
from ._span_otlp import TOOL_SPAN_MARKER_KEYS, admits_attribute, is_tool_span, span_kinds
from ._version import __version__

Operation = Literal["execute_tool", "retrieval", "invoke_agent"]
_SCOPE_NAME = "rudderstack-ai"  # the instrumentation scope of every SDK span
_resolving: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "rudderstack_ai_resolving_span", default=False
)
_integration_resolvers: set[Callable[[], SpanHandle | None]] = set()
_pending_wrappers: dict[str, SpanHandle] = {}
_pending_lock = threading.RLock()
_active: contextvars.ContextVar[SpanHandle | None] = contextvars.ContextVar(
    "rudderstack_ai_span", default=None
)


_completing: contextvars.ContextVar[SpanHandle | None] = contextvars.ContextVar(
    "rudderstack_ai_completing_span", default=None
)
# What follows is shared by every loaded copy of this package (see _span_registry for the lock's rules).
_shared = _span_registry.shared()
# Start order of SDK spans and of the OTel model-call spans a span processor saw, to tell nesting.
_seq: Any = _shared["seq"]


@dataclass(eq=False)
class OtelCallOwner:
    """A model-call span a span processor saw start outside any SDK call, shared across processors.

    ``replaced`` and ``ended`` are read and written together under the registry lock: adoption and the
    end decision exclude each other, and whichever comes first is final.
    """

    interaction_id: str
    seq: int
    replaced: bool = False
    """An SDK call took its IDs: every RudderStack processor drops it at its end."""
    ended: bool = False
    """A RudderStack processor reached its end: what it decided then holds, and nothing adopts it."""


# OTel model-call spans a span processor saw start outside any SDK call, by span and by span key (the
# end hook gets another object). Entries live as long as the span does: none is evicted while in use.
_otel_calls: Any = _shared["calls"]
_otel_calls_by_key: dict[tuple[int, int], Any] = _shared["calls_by_key"]
_otel_calls_lock = _span_registry.lock
# Inner model-call spans an SDK call covers, by span key, shared by every RudderStack processor.
_covered_otel_calls: set[tuple[int, int]] = _shared["covered"]


class _Kind(Enum):
    INTERNAL = 0
    CLIENT = 2


class _Status(Enum):
    OK = 1
    ERROR = 2


def _random_id(size: int) -> str:
    value = "0" * (size * 2)
    while not int(value, 16):
        value = secrets.token_hex(size)
    return value


def new_trace_id() -> str:
    """Allocate a nonzero W3C trace ID."""
    return _random_id(16)


def new_span_id() -> str:
    """Allocate a nonzero W3C span ID."""
    return _random_id(8)


def valid_trace_id(value: Any) -> bool:
    """Whether a persisted ID is a nonzero lowercase W3C trace ID."""
    return (
        isinstance(value, str)
        and len(value) == 32
        and all(c in "0123456789abcdef" for c in value)
        and int(value, 16) != 0
    )


def _otel_parent() -> Any:
    try:
        api = importlib.import_module("opentelemetry.trace")
        ctx = api.get_current_span().get_span_context()
        if ctx.is_valid:
            return SimpleNamespace(trace_id=f"{ctx.trace_id:032x}", span_id=f"{ctx.span_id:016x}")
    except Exception:
        return None
    return None


def _idle_event() -> threading.Event:
    event = threading.Event()
    event.set()
    return event


@dataclass
class SpanHandle:
    """Manual span handle; IDs are empty when emission is disabled.

    ``set_attributes`` updates unfinished spans. ``end`` is idempotent, including
    when the enclosing sync or async context exits later.
    """

    trace_id: str = ""
    span_id: str = ""
    started_ns: int = 0
    parent_span_id: str | None = None
    parent: SpanHandle | None = None
    ended: bool = False
    interaction: Any = None
    identity: Any = None
    analytics: Any = None
    track_context: Any = None
    capture_content: bool = False
    """Whether message or tool-call content is put on this span."""
    capture_kinds: SpanKinds = field(default_factory=SpanKinds)
    """Span content kinds kept (masked) when this span is sent."""
    interaction_id: str | None = None
    conversation_id: str | None = None
    name: str = ""
    attributes: Any = None
    content: Any = None
    content_captured: bool = False
    error_type: str | None = None
    error: BaseException | None = None
    pending_completion: Callable[[], None] | None = None
    completion_lock: Any = field(default_factory=threading.RLock, repr=False, compare=False)
    completion_depth: int = 0
    _completion_idle: threading.Event | None = field(default=None, repr=False, compare=False)
    sending: bool = False
    integration_span: SpanHandle | None = None
    finished_ns: int | None = None
    completed: tuple[Any, int] | None = None
    """Framework work done but still being reported: (error, ended_ns), which cancellation sends instead."""
    masked_content_keys: set[str] = field(default_factory=set)
    seq: int = 0
    """Start order, compared with OTel model-call spans to tell which one is nested."""
    call: bool = False
    """A provider wrapper's model call."""
    otel_replaced: bool = False
    """This call took an enclosing OTel model-call span's IDs."""
    otel_replacement: OtelCallOwner | None = None
    otel_covered: bool = False
    """This call covers an inner OTel model-call span that every RudderStack processor drops."""
    delivery_core: dict[str, Any] | None = None
    """The message core admitted before suppression; an oversized completion sheds around it."""

    @property
    def done(self) -> bool:
        """Ended, or framework work whose outcome is set and only waits to be sent: nothing joins it."""
        return self.ended or self.completed is not None

    @property
    def completion_idle(self) -> threading.Event:
        """Allocate completion coordination when used; disabled spans never need it."""
        with self.completion_lock:
            if self._completion_idle is None:
                self._completion_idle = _idle_event()
            return self._completion_idle

    def set_attributes(self, attributes: dict[str, Any]) -> None:
        """Add attributes while retaining the operation and source chosen at entry."""
        from ._core import safe_call

        safe_call(self._set_attributes, attributes)

    def _set_attributes(self, attributes: dict[str, Any]) -> None:
        if self.span_id and not self.ended:
            operation = self.attributes["gen_ai.operation.name"]
            source = self.attributes["rudderstack.span_source"]
            updates = {**attributes}
            if source == "integration":
                updates = {k: v for k, v in updates.items() if v is not None}
            self.masked_content_keys.difference_update(updates)
            self.attributes = {
                **self.attributes,
                **updates,
                "gen_ai.operation.name": operation,
                "rudderstack.span_source": source,
            }

    def finish_cancelled(self) -> None:
        """Settle unfinished framework work when its interaction ends."""
        if self.completed is not None:
            finish_integration(self, *self.completed)
        else:
            self._end("cancelled", failed=True)

    def detach_from_interaction(self) -> None:
        """Keep framework work open across an owned interaction's conclusion."""
        if self.interaction is not None:
            self.interaction.untrack_stream(self)

    def end(self) -> None:
        """Finish once; a later context exit does not emit again."""
        self._end()

    def _end(self, error: Any = None, *, failed: bool = False, content_masked: bool = False) -> None:
        from ._core import safe_call

        with self.completion_lock:
            if not self.span_id or self.ended or self.sending:
                return
            self.sending = True
            self.completion_idle.clear()
            self.pending_completion = None
        try:
            if self.integration_span is not None:
                self.integration_span.set_attributes(self.attributes or {})
                if content_masked:
                    self.integration_span.masked_content_keys.update(
                        k
                        for k in ("gen_ai.input.messages", "gen_ai.output.messages")
                        if k in (self.attributes or {})
                    )
            else:
                safe_call(_send, self, error, failed, content_masked)
        finally:
            with self.completion_lock:
                self.ended = True
                self.sending = False
                if not self.completion_depth:
                    self.completion_idle.set()
            if (
                self.interaction
                and (self.attributes or {}).get("rudderstack.span_source") == "integration"
                and self.integration_span is None
            ):
                safe_call(self.interaction.untrack_stream, self)
            with _pending_lock:
                _pending_wrappers.pop(self.span_id, None)


def _capture_context(interaction: Any, value: Any, project: Callable[[Any], Any] | None = None) -> Any:
    with interaction._sdk_scope() if interaction is not None else contextlib.nullcontext():
        return capture_value(value, project)


def _destination(interaction: Any) -> Any:
    """Identity, analytics client and message context a span started now would be sent with."""
    from ._core import AIContext, _config, _cookie_identity, _cookie_user, _current_context, current_context

    scope = current_context() or AIContext()
    cookie = _cookie_identity(scope.cookies, scope.identity_from_cookies)
    return SimpleNamespace(
        identity={
            "user_id": interaction.user_id
            if interaction
            else scope.user_id or _cookie_user(cookie, scope.anonymous_id),
            "anonymous_id": interaction.anonymous_id
            if interaction
            else scope.anonymous_id or cookie.anonymous_id,
        },
        analytics=interaction.analytics if interaction else scope.analytics or _config.analytics,
        # An interaction's spans carry its session like its other events.
        track_context=_span_context(interaction)
        if interaction
        else _capture_context(None, _current_context(scope.context, span=True)),
    )


def _span_context(interaction: Any) -> Any:
    """The run's context, captured as without a cookie session; then that session, unless the app set one."""
    from ._core import _sets_key

    context = _captured_context(interaction, interaction._track_context)
    if interaction.session_id is None or _sets_key(interaction._track_context, "sessionId"):
        return context
    return {**(context if isinstance(context, dict) else {}), "sessionId": interaction.session_id}


def _captured_context(interaction: Any, context: Any) -> Any:
    """Span capture of a context: a restored run's live map as is, then the saved keys it lacks.

    Merged before payloads are stripped, so a media marker on either side covers the merged map.
    """
    from ._call_content import _MEDIA_KEYS, _without_payload
    from ._core import _key_test, _RestoredContext
    from ._json_safe import Walked, _media_type

    saved: list[dict[str, Any]] = []  # outermost first
    live_has: Callable[[Any], bool] | None = None  # the innermost live map's keys, once saved keys are merged
    while isinstance(context, _RestoredContext):
        live_has = _key_test(context._live)
        saved.append({k: v for k, v in context._stored.items() if not live_has(k)})
        context = context._live

    def merged(live: Any) -> Any:
        if live_has is None:
            return live
        out = dict(live) if isinstance(live, dict) else {}
        # A live media marker that capture cut still marks the merged map, by key: an unread ``type`` counts
        # unless a plain dict's own value says otherwise.
        cut = any(k not in out and live_has(k) for k in _MEDIA_KEYS) or (
            "type" not in out
            and live_has("type")
            and (type(context) not in (dict, Walked) or _media_type(dict.get(context, "type")))
        )
        for keys in reversed(saved):
            out.update(keys)
        return _without_payload(out) if cut else out

    return _capture_context(interaction, context, merged)


def _can_send(handle: SpanHandle) -> bool:
    """An SDK span can replace or cover an OTel span only with a client and an admitted message core.

    The core (envelope, identity, context, IDs, timing, status, mandatory attributes and summary, as
    known now) must fit with room for completion; it is kept for shedding at delivery.
    """
    if handle.analytics is None:
        return False
    if handle.delivery_core is None:
        error = handle.error or handle.error_type
        normalized, _ = _normalized(handle, error, error is not None)
        handle.delivery_core = span_delivery_core(
            normalized, **_message_options(handle, content_masked=False)
        )
    return handle.delivery_core is not None


def _begin(
    interaction: Any,
    started_ns: int,
    *,
    wrapper: bool,
    allow_ended_interaction: bool = False,
    owner: Any = None,
    innermost: bool = False,
    destination: dict[str, Any] | None = None,
) -> SpanHandle:
    from ._core import _config, tracking_suppressed

    ended_owner = interaction is not None and interaction.ended
    if ended_owner and not wrapper and not allow_ended_interaction:
        interaction = None
    if (
        not _config.emit_spans
        or tracking_suppressed()
        or (interaction is not None and interaction._untracked)
        or (wrapper and interaction is None and not ended_owner)
    ):
        return SpanHandle()
    # Wrapper and manual spans: the innermost active SDK span, ambient or framework, is the parent.
    # A framework root keeps the ambient parent first: the framework's current span may be a sibling.
    active = _innermost(interaction) if innermost and interaction is not None else active_parent(interaction)
    if active is not None and active.interaction is not interaction:
        active = None
    if owner is not None:
        # Inside an OTel model-call span: its IDs (first call) or a child of it (later calls).
        trace_id, parent = owner.trace_id, None
    else:
        parent = active or _otel_parent()
        if interaction is not None:
            with interaction._lock:
                if interaction._sdk_trace_id is None:
                    interaction._sdk_trace_id = parent.trace_id if parent else new_trace_id()
                trace_id = interaction._sdk_trace_id
        else:
            trace_id = parent.trace_id if parent else new_trace_id()
        if parent and parent.trace_id != trace_id:
            parent = None
            active = None
    return SpanHandle(
        trace_id=trace_id,
        span_id=owner.span_id if owner is not None else new_span_id(),
        seq=next(_seq),
        otel_replaced=owner is not None and owner.owner is not None,
        otel_replacement=owner.owner if owner is not None else None,
        delivery_core=owner.delivery_core if owner is not None else None,
        started_ns=started_ns,
        parent_span_id=owner.parent_span_id if owner is not None else parent.span_id if parent else None,
        parent=active,
        attributes={},
        **(destination or _destination_fields(interaction)),
    )


def _destination_fields(interaction: Any) -> dict[str, Any]:
    """Where and how a span started now is sent: identity, client, context and content capture."""
    from ._core import _config

    destination = _destination(interaction)
    kinds = interaction.capture.spans if interaction else resolve_capture([_config.capture_content]).spans
    return {
        "interaction": interaction,
        "identity": destination.identity,
        "analytics": destination.analytics,
        "track_context": destination.track_context,
        "capture_content": kinds.messages or kinds.tool_calls,
        "capture_kinds": kinds,
        "interaction_id": interaction.id if interaction else None,
        "conversation_id": interaction.conversation_id if interaction else None,
    }


def _admit(
    interaction: Any,
    started_ns: int,
    name: str,
    attributes: dict[str, Any],
    destination: dict[str, Any],
) -> Callable[[str, str, str | None], dict[str, Any] | None]:
    """The admitted core of the SDK span about to start under the given trace, span and parent IDs."""

    def admit(trace_id: str, span_id: str, parent_span_id: str | None) -> dict[str, Any] | None:
        # Admission can retry with new IDs. Its context belongs to this span-start report.
        if not destination:
            destination.update(_destination_fields(interaction))
        probe = SpanHandle(
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            started_ns=started_ns,
            name=name,
            attributes=attributes,
            **destination,
        )
        return probe.delivery_core if _can_send(probe) else None

    return admit


def begin_wrapper(
    interaction: Any, started_ns: int, *, provider: str | None = None, model: str | None = None
) -> SpanHandle:
    """Allocate one invocation span before calling the provider."""
    from ._core import _config, safe_call

    # A framework model run owns the call only when it is the innermost active SDK span.
    newest: SpanHandle | None = safe_call(_innermost, interaction)
    active = (newest.integration_span or newest) if newest is not None else None
    if active is not None and _is_integration_chat(active):
        return replace(
            active,
            integration_span=active,
            completion_lock=threading.RLock(),
            _completion_idle=None,
            completion_depth=0,
        )
    name = f"chat {model}" if model else "chat"
    attributes = {
        "gen_ai.operation.name": "chat",
        "rudderstack.span_source": "wrapper",
        **({"gen_ai.provider.name": provider} if provider else {}),
        **({"gen_ai.request.model": model} if model else {}),
    }
    # The first SDK call takes the enclosing model-call span's IDs; the app's span is never touched.
    destination: dict[str, Any] = {}
    owner = (
        safe_call(
            otel_call_context,
            interaction,
            None,
            _admit(interaction, started_ns, name, attributes, destination),
        )
        if _config.emit_spans
        else None
    )
    handle = (
        safe_call(
            _begin,
            interaction,
            started_ns,
            wrapper=True,
            owner=owner,
            innermost=True,
            destination=destination,
        )
        or SpanHandle()
    )
    if handle.span_id:
        handle.call = True
        handle.name = name
        handle.attributes = attributes
        # Flush also finishes unread streams with adopted IDs.
        with _pending_lock:
            _pending_wrappers[handle.span_id] = handle
    return handle


def _innermost(interaction: Any, extra: SpanHandle | None = None) -> SpanHandle | None:
    """The most recently started of the active SDK spans (ambient, framework or ``extra``).

    Nested spans start later. Start time first, as a framework span can be resolved lazily; start
    order breaks ties.
    """
    found = [h for h in (active_parent(interaction), integration_parent(interaction), extra) if h is not None]
    return max(found, key=lambda h: (h.started_ns, h.seq)) if found else None


def _is_integration_chat(handle: SpanHandle) -> bool:
    attributes = handle.attributes or {}
    return (
        not handle.done
        and attributes.get("rudderstack.span_source") == "integration"
        and attributes.get("gen_ai.operation.name") == "chat"
    )


def _call_ancestor(handle: SpanHandle) -> SpanHandle | None:
    """The sendable call span a handle is or belongs to, if it is active."""
    if handle.ended:
        return None
    call = handle.integration_span or handle
    if call.ended:
        return None
    return call if (handle.call or _is_integration_chat(call)) and _can_send(call) else None


def sdk_owns_call(interaction: Any) -> SpanHandle | None:
    """The active, sendable SDK call a model-call span starting now belongs to, if any.

    A manual span between does not hide the call. The walk stops at the interaction boundary.
    """
    handle = _innermost(interaction)
    while handle is not None and handle.interaction is interaction:
        call = _call_ancestor(handle)
        # Admission hooks can end the call or the interaction.
        if call is not None and not call.ended and not interaction.ended:
            return call
        handle = handle.parent
    return None


def active_interaction() -> Any:
    """The interaction of the active SDK span, for spans outside the interaction context."""
    active = _active.get()
    return active.interaction if active is not None else None


def register_otel_call(span: Any, interaction_id: str) -> None:
    """Observe an OTel model-call span a processor saw start outside any SDK call, once for all processors."""
    context = span.get_span_context()
    key = (context.trace_id, context.span_id)
    with _otel_calls_lock:
        _span_registry.drain()
        if span in _otel_calls:
            return
        owner = _otel_calls[span] = OtelCallOwner(interaction_id, next(_seq))
        _otel_calls_by_key[key] = owner
    # Dropped with the span itself, after every processor's end hook has run.
    _span_registry.release_with(span, _otel_calls_by_key, key, owner)


def cover_otel_call(span: Any) -> None:
    """Mark an inner model-call span covered by a sendable SDK call: every processor drops it at its end."""
    context = span.get_span_context()
    key = (context.trace_id, context.span_id)
    with _otel_calls_lock:
        _span_registry.drain()
        if key in _covered_otel_calls:
            return
        _covered_otel_calls.add(key)
    _span_registry.release_with(span, _covered_otel_calls, key)


def end_otel_call(key: tuple[int, int]) -> bool:
    """A RudderStack processor reached this span's end: whether an SDK span is sent in its place.

    The answer is final and the same for every processor, of every loaded copy. It shares the lock and
    the span's entry with adoption: a span this lets through is never adopted afterwards.
    """
    if not _otel_calls_by_key and not _covered_otel_calls:  # nothing observed (spans off): no lock
        return False
    with _otel_calls_lock:
        _span_registry.drain()
        owner = _otel_calls_by_key.get(key)
        if owner is not None:
            owner.ended = True
        return key in _covered_otel_calls or (owner is not None and owner.replaced)


def release_otel_call(owner: Any) -> bool:
    """Give an adopted OTel span its IDs back, unless a processor already dropped it at its end."""
    if owner is None:
        return True
    with _otel_calls_lock:
        if owner.ended:
            return False
        owner.replaced = False
        return True


def otel_call_context(
    interaction: Any,
    extra: SpanHandle | None = None,
    admit: Callable[[str, str, str | None], dict[str, Any] | None] | None = None,
) -> Any:
    """IDs for an SDK call starting directly inside an observed OTel model-call span of this interaction.

    The first such call takes the span's trace, span and parent IDs and fixes the interaction's SDK
    trace; later ones are its children. ``None`` when no such span is the innermost active one.
    """
    if interaction is None or interaction.ended or admit is None:
        return None
    try:
        current = importlib.import_module("opentelemetry.trace").get_current_span()
        with _otel_calls_lock:
            _span_registry.drain()
            seen = _otel_calls.get(current)
        if seen is None or seen.interaction_id != interaction.id or seen.ended or not current.is_recording():
            return None
        newest = _innermost(interaction, extra)
        if newest is not None and newest.seq > seen.seq:
            return None
        ctx = current.get_span_context()
        trace_id, span_id = f"{ctx.trace_id:032x}", f"{ctx.span_id:016x}"
        parent = getattr(current, "parent", None)
        otel_parent = f"{parent.span_id:016x}" if parent is not None and parent.span_id else None
        child_id = new_span_id()
        # The SDK span must be sendable under the IDs it would take, or the OTel span stays. Measured
        # outside the lock, so the role is re-checked before it is claimed.
        for _ in range(3):
            with _otel_calls_lock:
                first = not seen.replaced
            ids = (trace_id, span_id, otel_parent) if first else (trace_id, child_id, span_id)
            core = admit(*ids)
            # Admission runs capture/redaction hooks, which can end the span or interaction. Never
            # adopt IDs whose OTel representation may already have been delivered.
            if core is None or interaction.ended or not current.is_recording():
                return None
            with _otel_calls_lock:
                # is_recording() can be stale: another thread may have ended the span since. The
                # processors' end decision takes this lock and this entry, so exactly one side wins:
                # an end that came first exported the span, and this call keeps its own ID.
                if first and seen.ended:
                    return None
                if seen.replaced != first:
                    seen.replaced = True
                    break
        else:
            return None
        if not first:
            return SimpleNamespace(
                trace_id=trace_id, span_id=child_id, parent_span_id=span_id, owner=None, delivery_core=None
            )
        # Fixes the interaction's SDK trace as a child span would, so a pause snapshot carries it.
        with interaction._lock:
            interaction._sdk_trace_id = trace_id
        return SimpleNamespace(
            trace_id=trace_id, span_id=span_id, parent_span_id=otel_parent, owner=seen, delivery_core=core
        )
    except Exception:
        return None


def finish_pending_wrappers(*, wait: bool = False) -> None:
    """Settle every still-pending invocation as unread/cancelled without touching its body."""
    with _pending_lock:
        pending = list(_pending_wrappers.values())
    from ._core import safe_call

    for handle in pending:
        if wait:
            handle.completion_idle.wait()
        with handle.completion_lock:
            # Another thread's completion has finished before this lock is acquired.
            # A callback reentering on this thread must leave its own completion alone.
            if handle.ended or handle.completion_depth:
                continue
            pending_completion = handle.pending_completion
        if pending_completion is not None:
            safe_call(pending_completion)
        handle._end("cancelled", failed=True)


@contextlib.contextmanager
def activate(handle: SpanHandle | None) -> Any:
    """Activate only for provider execution, never across a caller's stream yield."""
    token = _active.set(handle) if handle and handle.span_id else None
    try:
        yield
    finally:
        if token is not None:
            _active.reset(token)


@contextlib.contextmanager
def wrapper_details(details: dict[str, Any] | None, *, completion: bool = False) -> Any:
    """Scope invocation metadata and activate its span only during provider execution."""
    from ._core import call_details

    handle = (details or {}).get("wrapper_span") or (details or {}).get("invocation_span")
    effective = dict(details or {})
    if not completion:
        effective["invocation_span"] = handle
        effective.pop("wrapper_span", None)
    with completion_scope(handle if completion else None), call_details(effective), activate(handle):
        yield


@contextlib.contextmanager
def completion_scope(handle: SpanHandle | None) -> Any:
    """Mark active completion so flush cannot cancel it; callbacks run without a lock."""
    if handle is None or not handle.span_id:
        yield
        return
    with handle.completion_lock:
        handle.completion_depth += 1
        handle.completion_idle.clear()
    try:
        yield
    finally:
        with handle.completion_lock:
            handle.completion_depth -= 1
            if not handle.completion_depth and not handle.sending:
                handle.completion_idle.set()


def finish_wrapper(
    handle: SpanHandle | None,
    interaction: Any,
    call: Any,
    content: Any = None,
    http_status: int | None = None,
) -> None:
    """Contain capture/normalization failures and settle the invocation once."""
    from ._core import safe_call

    with completion_scope(handle):
        safe_call(_finish_wrapper, handle, interaction, call, content, http_status)
        if handle is not None and handle.interaction is interaction and not handle.ended:
            handle._end("span_capture_error", failed=True)


def _finish_wrapper(
    handle: SpanHandle | None,
    interaction: Any,
    call: Any,
    content: Any = None,
    http_status: int | None = None,
) -> None:
    """Complete independently of product-call admission and retention."""
    if handle is None or handle.interaction is not interaction or handle.ended or not handle.span_id:
        return
    from ._call_content import capture_call_content
    from ._core import redact_text

    def get(key: str, default: Any = None) -> Any:
        return call.get(key, default) if isinstance(call, dict) else getattr(call, key, default)

    model = get("raw_model") or get("model")
    if handle.integration_span is None:
        handle.name = f"chat {get('requested_model') or model or ''}".strip()
    handle.attributes = {
        k: v
        for k, v in {
            "gen_ai.operation.name": "chat",
            "rudderstack.span_source": "integration" if handle.integration_span else "wrapper",
            "gen_ai.provider.name": get("provider"),
            "gen_ai.request.model": get("requested_model") or model,
            "gen_ai.response.model": model,
            "gen_ai.response.id": get("response_id"),
            "gen_ai.usage.input_tokens": get("input_tokens", 0) if get("usage_known", True) else None,
            "gen_ai.usage.output_tokens": get("output_tokens", 0) if get("usage_known", True) else None,
            "gen_ai.response.finish_reasons": [get("finish_reason")]
            if get("finish_reason") and handle.integration_span is None
            else None,
            "http.response.status_code": http_status,
        }.items()
        if v is not None
    }
    if content is None and not handle.content_captured and handle.capture_content:
        content = capture_call_content(
            get("input_messages"), get("output_text"), get("output_tool_calls"), redact_text
        )
    content = content or handle.content
    if content:
        if content.get("input_messages"):
            handle.attributes["gen_ai.input.messages"] = content["input_messages"]
        if content.get("output_text") is not None or content.get("output_tool_calls"):
            parts = []
            if content.get("output_text") is not None:
                parts.append({"type": "text", "content": content["output_text"]})
            parts.extend({"type": "tool_call", **t} for t in content.get("output_tool_calls", []))
            handle.attributes["gen_ai.output.messages"] = [{"role": "assistant", "parts": parts}]
    error = get("error_type") or handle.error_type
    handle._end(handle.error or error, failed=error is not None, content_masked=True)


def _captured(handle: SpanHandle) -> dict[str, Any]:
    """Capture admitted attributes once; dropped values never reach serializers.

    Serialize tool markers first so admission and export classify by the same values.
    """
    attributes = handle.attributes or {}
    capture = _Pass()
    markers = capture_attributes({k: v for k, v in attributes.items() if k in TOOL_SPAN_MARKER_KEYS}, capture)
    kinds, tool_span = span_kinds(handle.capture_kinds), is_tool_span(markers)
    rest = {
        k: v
        for k, v in attributes.items()
        if k not in TOOL_SPAN_MARKER_KEYS and admits_attribute(k, kinds, _SCOPE_NAME, tool_span)
    }
    captured = {**markers, **capture_attributes(rest, capture)}
    return {k: captured[k] for k in attributes if k in captured}


def _send(handle: SpanHandle, error: Any, failed: bool, content_masked: bool) -> None:
    from ._core import note_client

    analytics = handle.analytics
    if analytics is None:
        return
    suppressed = _suppressed(handle)
    end = max(handle.started_ns, handle.finished_ns if handle.finished_ns is not None else time.time_ns())
    try:
        with handle.interaction._sdk_scope() if handle.interaction is not None else contextlib.nullcontext():
            handle.attributes = _captured(handle)
        normalized, end = _normalized(handle, error, failed)
        message = span_message(
            normalized,
            delivery_core=handle.delivery_core if suppressed else None,
            **_message_options(handle, content_masked),
        )
    except Exception:
        # The OTel span is gone: the call still goes out as its admitted core.
        if not suppressed:
            raise
        message = None
    if message is None and suppressed:
        message = _completion_core(handle, failed, end)
    if message:
        from ._core import report_if_refused

        note_client(analytics)
        queued = analytics.track(
            user_id=message.get("userId"),
            anonymous_id=message.get("anonymousId"),
            event=message["event"],
            properties=message["properties"],
            context=message["context"],
            message_id=message["messageId"],
            timestamp=datetime.fromtimestamp(end // 1_000_000 / 1000, UTC),
        )
        report_if_refused(queued)


def _suppressed(handle: SpanHandle) -> bool:
    """This SDK span covered or replaced an OTel span: it must go out, at least as its admitted core."""
    return (handle.otel_covered or handle.otel_replaced) and handle.delivery_core is not None


def _read(read: Callable[[], Any]) -> Any:
    """A caller-owned value, or ``None`` when reading it raises: one field never discards the others."""
    try:
        return read()
    except Exception:
        return None


def _completion_attributes(attributes: dict[str, Any]) -> dict[str, Any]:
    """Each attribute read and made portable on its own; one that raises is left out."""
    out = {}
    for key, value in attributes.items():
        plain = _read(functools.partial(byte_free, value))
        out[key] = plain
    return out


def _decode(value: dict[str, Any]) -> Any:
    if "arrayValue" in value:
        return [_decode(v) for v in value["arrayValue"].get("values", [])]
    if "kvlistValue" in value:
        return {kv["key"]: _decode(kv["value"]) for kv in value["kvlistValue"].get("values", [])}
    if "intValue" in value:
        return int(value["intValue"])
    return next(iter(value.values()), None)


def _admitted_attributes(core: dict[str, Any]) -> dict[str, Any]:
    """The span attributes admitted with the core: no caller-owned objects or capture hooks."""
    span = core["properties"]["otlp"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    return {a["key"]: _decode(a["value"]) for a in span["attributes"]}


def _completion_core(handle: SpanHandle, failed: bool, end: int) -> dict[str, Any]:
    """The admitted core with the final IDs, timing and status."""
    from ._span_event import iso

    core = copy.deepcopy(handle.delivery_core)
    assert core is not None
    start = handle.started_ns
    properties = core["properties"]
    properties.update(
        {
            "trace_id": handle.trace_id,
            "span_id": handle.span_id,
            "parent_span_id": handle.parent_span_id,
            "start_time": iso(start),
            "end_time": iso(end),
            "duration_ms": (max(0, end - start) // 1000) / 1000,
            "status_code": "error" if failed else "ok",
            "truncated": True,
        }
    )
    span = properties["otlp"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    span.update(
        {
            "traceId": handle.trace_id,
            "spanId": handle.span_id,
            "startTimeUnixNano": str(start),
            "endTimeUnixNano": str(end),
            "status": {"code": 2 if failed else 1},
        }
    )
    if handle.parent_span_id:
        span["parentSpanId"] = handle.parent_span_id
    else:
        span.pop("parentSpanId", None)
    core["messageId"] = f"{handle.trace_id}-{handle.span_id}"
    core["timestamp"] = properties["end_time"]
    return core


def _message_options(handle: SpanHandle, content_masked: bool) -> dict[str, Any]:
    return {
        "capture_content": handle.capture_kinds,
        "content_masked": content_masked,
        "masked_content_keys": frozenset(handle.masked_content_keys),
        "identity": handle.identity,
        "sdk_identity": True,
        "track_context": handle.track_context,
    }


def _normalized(handle: SpanHandle, error: Any, failed: bool) -> tuple[Any, int]:
    """The SDK span as a normalized span, and its end time."""
    i = handle.interaction
    suppressed = _suppressed(handle)
    attributes = (
        {
            **_admitted_attributes(handle.delivery_core or {}),
            **_completion_attributes(dict(handle.attributes or {})),
        }
        if suppressed
        else dict(handle.attributes or {})
    )
    if i:
        attributes["rudderstack.interaction_id"] = handle.interaction_id
        if handle.conversation_id:
            attributes["gen_ai.conversation.id"] = handle.conversation_id
    for key, value in (
        ("user.id", handle.identity.get("user_id")),
        ("rudderstack.anonymous_id", handle.identity.get("anonymous_id")),
    ):
        if value:
            attributes[key] = value
        else:
            attributes.pop(key, None)
    end = max(handle.started_ns, handle.finished_ns if handle.finished_ns is not None else time.time_ns())
    error_message = (
        (_read(lambda: str(error)) if suppressed else str(error))
        if isinstance(error, BaseException | str)
        else None
    )
    error_type = (
        type(error).__name__
        if isinstance(error, BaseException)
        else "string"
        if isinstance(error, str)
        else type(error).__name__
    )
    ctx = SimpleNamespace(trace_id=int(handle.trace_id, 16), span_id=int(handle.span_id, 16))
    normalized = SimpleNamespace(
        name=handle.name,
        kind=_Kind.CLIENT if attributes.get("gen_ai.operation.name") == "chat" else _Kind.INTERNAL,
        get_span_context=lambda: ctx,
        parent=SimpleNamespace(span_id=int(handle.parent_span_id, 16)) if handle.parent_span_id else None,
        start_time=handle.started_ns,
        end_time=end,
        attributes=attributes,
        status=SimpleNamespace(
            status_code=_Status.ERROR if failed else _Status.OK, description=error_message
        ),
        events=[
            SimpleNamespace(
                name="exception",
                timestamp=end,
                attributes={
                    "exception.type": error_type,
                    **({"exception.message": error_message} if error_message else {}),
                },
            )
        ]
        if failed
        else [],
        links=[],
        resource=SimpleNamespace(attributes={}),
        instrumentation_scope=SimpleNamespace(
            name=_SCOPE_NAME,
            version=__version__,
        ),
    )
    return normalized, end


class _SpanScope:
    def __init__(self, name: str, operation: Operation, attributes: dict[str, Any] | None) -> None:
        self.name, self.operation, self.attributes = name, operation, attributes
        self.handle = SpanHandle()
        self.token: contextvars.Token[SpanHandle | None] | None = None

    def __enter__(self) -> SpanHandle:
        from ._core import current_interaction, safe_call

        interaction = current_interaction()
        if interaction is None:
            active = safe_call(active_parent)
            interaction = active.interaction if active else None
        self.handle = (
            safe_call(_begin, interaction, time.time_ns(), wrapper=False, innermost=True) or SpanHandle()
        )
        self.handle.name = self.name
        self.handle.attributes = {
            "gen_ai.operation.name": self.operation,
            "rudderstack.span_source": "manual",
        }
        self.handle.set_attributes(self.attributes or {})
        if self.handle.span_id:
            self.token = _active.set(self.handle)
        return self.handle

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            self.handle._end(exc, failed=exc_type is not None)
        finally:
            if self.token is not None:
                _active.reset(self.token)
                self.token = None

    async def __aenter__(self) -> SpanHandle:
        return self.__enter__()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.__exit__(exc_type, exc, tb)


def span(*, name: str, operation: Operation, attributes: dict[str, Any] | None = None) -> _SpanScope:
    """Time a tool, retrieval or agent operation using ``with`` or ``async with``.

    Errors are recorded and propagate unchanged. Emission requires ``emit_spans=True``;
    content follows ``capture_content``. No OpenTelemetry installation is required.
    """
    return _SpanScope(name, operation, attributes)


def complete_wrapper_call[F: Callable[..., Any]](fn: F) -> F:
    """Finish late/duplicate wrapper reports while preserving the public signature."""
    from typing import cast

    @functools.wraps(fn)
    def run(interaction: Any, **call: Any) -> Any:
        from ._core import _call_details

        handle = (_call_details.get() or {}).get("wrapper_span")
        with completion_scope(handle):
            return complete(interaction, **call)

    def complete(interaction: Any, **call: Any) -> Any:
        from ._core import _call_details, _text_or_none, call_details, safe_call
        from ._providers import routed_model, router_vendor

        details = dict(_call_details.get() or {})
        wrapper = "wrapper_span" in details  # a wrapper reporting its own call
        handle = details.pop("wrapper_span", None)
        if handle is not None and handle.ended:
            handle = None
        token = _completing.set(handle)
        try:
            framework = details.get("framework_call") if wrapper else None
            if framework is not None and call.get("agent_name") is None:
                # The framework's agent making the call: named and priced for it from the first report.
                call["agent_name"] = safe_call(framework.agent_name)
            with call_details(details):
                recorded = fn(interaction, **call)
            if framework is not None:
                # A framework records this model call too: it counts it here, where the wrapper did, once.
                safe_call(
                    framework.recorded,
                    interaction,
                    call.get("provider"),
                    call.get("model"),
                    call.get("response_id"),
                )
            return recorded
        finally:
            _completing.reset(token)

            def finish() -> None:
                model = _text_or_none(call.get("model"))
                normalized = {
                    **call,
                    "provider": router_vendor(_text_or_none(call.get("provider")), model),
                    "model": model,
                    "requested_model": routed_model(_text_or_none(call.get("requested_model")), model),
                }
                finish_wrapper(handle, interaction, normalized)

            safe_call(finish)

    return cast(F, run)


def active_parent(interaction: Any = None) -> SpanHandle | None:
    """Nearest unfinished SDK span belonging to this interaction."""
    active = _active.get()
    while active is not None and (active.done or (active.integration_span and active.integration_span.done)):
        active = active.parent
    if active is not None and (interaction is None or active.interaction is interaction):
        return active
    return integration_parent(interaction)


def integration_parent(interaction: Any = None) -> SpanHandle | None:
    """Resolve framework context lazily, containing third-party failures."""
    from ._core import safe_call

    if not _resolving.get():
        token = _resolving.set(True)
        try:
            for resolve in tuple(_integration_resolvers):
                ctx: SpanHandle | None = safe_call(resolve)
                if ctx and not ctx.done and (interaction is None or ctx.interaction is interaction):
                    return ctx
        finally:
            _resolving.reset(token)
    active = _active.get()
    if active is not None and active.integration_span is not None:
        active = active.integration_span
    if (
        active
        and not active.done
        and (active.attributes or {}).get("rudderstack.span_source") == "integration"
        and (interaction is None or active.interaction is interaction)
    ):
        return active
    return None


def begin_integration(
    interaction: Any,
    name: str,
    operation: str,
    parent: SpanHandle | None = None,
    attributes: dict[str, Any] | None = None,
    started_ns: int | None = None,
    *,
    root: bool = False,
    allow_ended_interaction: bool = False,
) -> SpanHandle | None:
    """Start framework-owned work; an explicit parent may belong to an earlier turn."""
    from ._core import _config, safe_call, tracking_suppressed

    if not _config.emit_spans or tracking_suppressed() or (interaction.ended and not allow_ended_interaction):
        return None

    def begin() -> SpanHandle | None:
        # A model run inside an OTel model-call span takes its IDs, like a wrapper.
        started = started_ns if started_ns is not None else time.time_ns()
        initial = {
            **{k: v for k, v in (attributes or {}).items() if v is not None},
            "gen_ai.operation.name": operation,
            "rudderstack.span_source": "integration",
        }
        destination: dict[str, Any] = {}
        owner = (
            otel_call_context(
                interaction,
                None if root else parent,
                _admit(interaction, started, name, initial, destination),
            )
            if operation == "chat"
            else None
        )
        with activate(None if root else parent or active_parent(interaction)):
            handle = _begin(
                interaction,
                started,
                wrapper=False,
                allow_ended_interaction=allow_ended_interaction,
                owner=owner,
                destination=destination,
            )
        if not handle.span_id:
            return None
        if parent and owner is None:
            handle.trace_id, handle.parent_span_id, handle.parent = parent.trace_id, parent.span_id, parent
        handle.name = name
        handle.attributes = {"gen_ai.operation.name": operation, "rudderstack.span_source": "integration"}
        handle.set_attributes(attributes or {})
        interaction.track_stream(handle)
        return handle

    return cast(SpanHandle | None, safe_call(begin))


@dataclass(eq=False)
class _IntegrationFinalizer:
    """Interaction cleanup whose outcome is resolved from framework state."""

    callback: Callable[[], None]

    def finish_cancelled(self) -> None:
        self.callback()


def before_interaction_end(interaction: Any, callback: Callable[[], None]) -> Callable[[], None]:
    """Register framework cleanup separately from an individual span's lifetime."""
    finalizer = _IntegrationFinalizer(callback)
    interaction.track_stream(finalizer)
    return lambda: interaction.untrack_stream(finalizer)


def finish_integration(handle: SpanHandle | None, error: Any = None, ended_ns: int | None = None) -> None:
    """Settle framework work without raising into application code."""
    from ._core import safe_call

    if handle:
        handle.finished_ns = ended_ns
        safe_call(handle._end, error, failed=error is not None)
