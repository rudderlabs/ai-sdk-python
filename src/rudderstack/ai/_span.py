"""Wrapper and manual spans, independent of the OpenTelemetry SDK."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import importlib
import itertools
import secrets
import threading
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import Enum
from types import SimpleNamespace
from typing import Any, Literal, cast

from ._call_content import strip_binary
from ._capture import SpanKinds, resolve_capture
from ._span_normalized import span_message
from ._version import __version__

Operation = Literal["execute_tool", "retrieval", "invoke_agent"]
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
# Start order of SDK spans and of the OTel model-call spans a span processor saw, to tell nesting.
_seq = itertools.count(1)


@dataclass(eq=False)
class OtelCallOwner:
    """An OTel model-call span that can own SDK calls, and the SDK spans to send if it is not exported."""

    interaction_id: str
    seq: int
    registered: int = 0
    """Span processors that registered the span."""
    eligible: bool = False
    """At least one of them accepted it at its start: only then can it own calls."""
    settled: int = 0
    """How many of them have decided, at the span's end."""
    exported: bool = False
    """Whether any of them exports it."""
    done: bool = False
    """Every registered processor has decided."""
    fallbacks: list[Callable[[], None]] | None = None


# OTel model-call spans a span processor saw start outside any SDK call.
_otel_calls: weakref.WeakKeyDictionary[Any, OtelCallOwner] = weakref.WeakKeyDictionary()
_otel_calls_lock = threading.Lock()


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
    sending: bool = False
    integration_span: SpanHandle | None = None
    finished_ns: int | None = None
    masked_content_keys: set[str] = field(default_factory=set)
    seq: int = 0
    """Start order, compared with OTel model-call spans to tell which one is nested."""
    call: bool = False
    """A provider wrapper's model call."""
    otel_owned: bool = False
    """The call joined an enclosing OTel model-call span: its IDs, sent only if that span is not exported."""
    otel_owner: OtelCallOwner | None = None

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
            try:
                if self.integration_span is not None:
                    self.integration_span.set_attributes(self.attributes or {})
                    if content_masked:
                        self.integration_span.masked_content_keys.update(
                            k
                            for k in ("gen_ai.input.messages", "gen_ai.output.messages")
                            if k in (self.attributes or {})
                        )
                elif self.otel_owned:
                    if self.finished_ns is None:
                        self.finished_ns = time.time_ns()
                    _defer_to_owner(self, lambda: safe_call(_send, self, error, failed, content_masked))
                else:
                    safe_call(_send, self, error, failed, content_masked)
            finally:
                self.ended = True
                self.sending = False
                self.pending_completion = None
                if (
                    self.interaction
                    and (self.attributes or {}).get("rudderstack.span_source") == "integration"
                    and self.integration_span is None
                ):
                    safe_call(self.interaction.untrack_stream, self)
                with _pending_lock:
                    _pending_wrappers.pop(_pending_key(self), None)


def _begin(
    interaction: Any,
    started_ns: int,
    *,
    wrapper: bool,
    allow_ended_interaction: bool = False,
    owner: Any = None,
    innermost: bool = False,
) -> SpanHandle:
    from ._core import (
        AIContext,
        _config,
        _cookie_identity,
        _cookie_user,
        current_context,
        tracking_suppressed,
    )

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
        # Joined to an OTel model-call span: its IDs. Its trace becomes the interaction's SDK trace when it
        # has none yet, so a pause snapshot carries it and a JSON restore stays on one trace.
        trace_id, parent = owner.trace_id, None
        if interaction is not None:
            with interaction._lock:
                if interaction._sdk_trace_id is None:
                    interaction._sdk_trace_id = owner.trace_id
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
    scope = current_context() or AIContext()
    cookie = _cookie_identity(scope.cookies, scope.identity_from_cookies)
    kinds = interaction.capture.spans if interaction else resolve_capture([_config.capture_content]).spans
    return SpanHandle(
        trace_id=trace_id,
        span_id=owner.span_id if owner is not None else new_span_id(),
        seq=next(_seq),
        otel_owned=owner is not None,
        otel_owner=owner.owner if owner is not None else None,
        started_ns=started_ns,
        parent_span_id=owner.parent_span_id if owner is not None else parent.span_id if parent else None,
        parent=active,
        interaction=interaction,
        identity={
            "user_id": interaction.user_id
            if interaction
            else scope.user_id or _cookie_user(cookie, scope.anonymous_id),
            "anonymous_id": interaction.anonymous_id
            if interaction
            else scope.anonymous_id or cookie.anonymous_id,
        },
        analytics=interaction.analytics if interaction else scope.analytics or _config.analytics,
        track_context=strip_binary(interaction._track_context if interaction else scope.context),
        capture_content=kinds.messages or kinds.tool_calls,
        capture_kinds=kinds,
        interaction_id=interaction.id if interaction else None,
        conversation_id=interaction.conversation_id if interaction else None,
        attributes={},
    )


def begin_wrapper(
    interaction: Any, started_ns: int, *, provider: str | None = None, model: str | None = None
) -> SpanHandle:
    """Allocate one invocation span before calling the provider."""
    from ._core import _config, safe_call

    # A framework model run owns the call only when it is the innermost active SDK span.
    newest: SpanHandle | None = safe_call(_innermost, interaction)
    active = (newest.integration_span or newest) if newest is not None else None
    if active is not None and _is_integration_chat(active):
        return replace(active, integration_span=active, completion_lock=threading.RLock())
    # An enclosing OTel model-call span owns the call too: join its ID, never touch the app's span.
    # Spans off: no lookup and no OpenTelemetry import, as on main.
    owner = safe_call(otel_call_owner, interaction) if _config.emit_spans else None
    handle = (
        safe_call(_begin, interaction, started_ns, wrapper=True, owner=owner, innermost=True) or SpanHandle()
    )
    if handle.span_id:
        handle.call = True
        handle.name = f"chat {model}" if model else "chat"
        handle.attributes = {
            "gen_ai.operation.name": "chat",
            "rudderstack.span_source": "wrapper",
            **({"gen_ai.provider.name": provider} if provider else {}),
            **({"gen_ai.request.model": model} if model else {}),
        }
        # Joined calls too: flush and shutdown finish them, and their owner decides what is sent.
        with _pending_lock:
            _pending_wrappers[_pending_key(handle)] = handle
    return handle


def _pending_key(handle: SpanHandle) -> str:
    # Calls joined to one OTel owner share its span ID.
    return f"{handle.span_id}/{id(handle):x}" if handle.otel_owned else handle.span_id


def _innermost(interaction: Any, extra: SpanHandle | None = None) -> SpanHandle | None:
    """The most recently started of the active SDK spans (ambient, framework or ``extra``)."""
    found = [h for h in (active_parent(interaction), integration_parent(interaction), extra) if h is not None]
    return max(found, key=lambda h: h.seq) if found else None


def _is_integration_chat(handle: SpanHandle) -> bool:
    attributes = handle.attributes or {}
    return (
        not handle.ended
        and attributes.get("rudderstack.span_source") == "integration"
        and attributes.get("gen_ai.operation.name") == "chat"
    )


def _owns_call(handle: SpanHandle | None) -> bool:
    if handle is None:
        return False
    return handle.call or _is_integration_chat(handle.integration_span or handle)


def sdk_owns_call(interaction: Any) -> bool:
    """Whether a model-call span starting now belongs to a call an SDK span already owns."""
    return _owns_call(_innermost(interaction))


def active_interaction() -> Any:
    """The interaction of the active SDK span, for spans outside the interaction context."""
    active = _active.get()
    return active.interaction if active is not None else None


def register_otel_call(span: Any, interaction_id: str, accepted: bool) -> OtelCallOwner:
    """Register a processor with an OTel model-call span it saw start outside any SDK call.

    Every processor that sees it settles it at its end; ``accepted``: its filter took it at start.
    """
    with _otel_calls_lock:
        owner = _otel_calls.get(span)
        if owner is None:
            owner = _otel_calls[span] = OtelCallOwner(interaction_id, next(_seq))
        owner.registered += 1
        owner.eligible = owner.eligible or accepted
    return owner


def _defer_to_owner(handle: SpanHandle, send: Callable[[], None]) -> None:
    """Send a joined SDK span in its OTel owner's place, only if the processor does not export the owner."""
    from ._bounded import limits
    from ._errors import report_sdk

    owner = handle.otel_owner
    if owner is None:
        return
    cap = limits().max_map_entries
    with _otel_calls_lock:
        held = not owner.done
        full = held and len(owner.fallbacks or []) >= cap
        if held and not full:
            owner.fallbacks = [*(owner.fallbacks or []), send]
        exported = owner.exported
    if full:  # past the cap this call has no span if the owner is not exported
        report_sdk(
            "limit_reached", "tracing.heldSpans", f"tracing.heldSpans reached limits.max_map_entries ({cap})"
        )
    elif not held and not exported:
        send()


def settle_otel_owner(owner: OtelCallOwner, exported: bool) -> None:
    """One registered processor decided; once all have and none exports it, its joined SDK spans send."""
    with _otel_calls_lock:
        owner.exported = owner.exported or exported
        owner.settled += 1
        if owner.settled < owner.registered:
            return
        owner.done = True
        fallbacks, owner.fallbacks = owner.fallbacks or [], None
        exported = owner.exported
    if not exported:
        from ._core import safe_call

        for send in fallbacks:
            safe_call(send)


def otel_call_owner(interaction: Any, extra: SpanHandle | None = None) -> Any:
    """The active OTel model-call span of this interaction nested inside every active SDK span."""
    if interaction is None or interaction.ended:
        return None
    try:
        current = importlib.import_module("opentelemetry.trace").get_current_span()
        with _otel_calls_lock:
            seen = _otel_calls.get(current)
        if (
            seen is None
            or not seen.eligible
            or seen.interaction_id != interaction.id
            or not current.is_recording()
        ):
            return None
        newest = _innermost(interaction, extra)
        if newest is not None and newest.seq > seen.seq:
            return None
        ctx = current.get_span_context()
        parent = getattr(current, "parent", None)
        return SimpleNamespace(
            trace_id=f"{ctx.trace_id:032x}",
            span_id=f"{ctx.span_id:016x}",
            parent_span_id=f"{parent.span_id:016x}" if parent is not None and parent.span_id else None,
            owner=seen,
        )
    except Exception:
        return None


def finish_pending_wrappers() -> None:
    """Settle every still-pending invocation as unread/cancelled without touching its body."""
    with _pending_lock:
        pending = list(_pending_wrappers.values())
    from ._core import safe_call

    for handle in pending:
        with handle.completion_lock:
            # Another thread's completion has finished before this lock is acquired.
            # A callback reentering on this thread must leave its own completion alone.
            if handle.ended or handle.completion_depth:
                continue
            if handle.pending_completion is not None:
                safe_call(handle.pending_completion)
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
    """Serialize reporting, span mutation and flush settlement for one invocation."""
    if handle is None:
        yield
        return
    with handle.completion_lock:
        handle.completion_depth += 1
        try:
            yield
        finally:
            handle.completion_depth -= 1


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


def _send(handle: SpanHandle, error: Any, failed: bool, content_masked: bool) -> None:
    from ._core import note_client

    i = handle.interaction
    analytics = handle.analytics
    if analytics is None:
        return
    attributes = dict(handle.attributes)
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
    error_message = str(error) if isinstance(error, BaseException | str) else None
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
            name="rudderstack-ai",
            version=__version__,
        ),
    )
    message = span_message(
        normalized,
        capture_content=handle.capture_kinds,
        content_masked=content_masked,
        masked_content_keys=frozenset(handle.masked_content_keys),
        identity=handle.identity,
        sdk_identity=True,
        track_context=handle.track_context,
    )
    if message:
        note_client(analytics)
        analytics.track(
            user_id=message.get("userId"),
            anonymous_id=message.get("anonymousId"),
            event=message["event"],
            properties=message["properties"],
            context=message["context"],
            message_id=message["messageId"],
            timestamp=datetime.fromtimestamp(end // 1_000_000 / 1000, UTC),
        )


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
        from ._core import _call_details, _text_or_none, call_details
        from ._providers import routed_model, router_vendor

        details = dict(_call_details.get() or {})
        handle = details.pop("wrapper_span", None)
        if handle is not None and handle.ended:
            handle = None
        token = _completing.set(handle)
        try:
            with call_details(details):
                return fn(interaction, **call)
        finally:
            _completing.reset(token)
            from ._core import safe_call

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
    while active is not None and (
        active.ended or (active.integration_span and active.integration_span.ended)
    ):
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
                if ctx and not ctx.ended and (interaction is None or ctx.interaction is interaction):
                    return ctx
        finally:
            _resolving.reset(token)
    active = _active.get()
    if active is not None and active.integration_span is not None:
        active = active.integration_span
    if (
        active
        and not active.ended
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
        # A model run inside an OTel model-call span joins that span, like a wrapper.
        owner = otel_call_owner(interaction, None if root else parent) if operation == "chat" else None
        with activate(None if root else parent or active_parent(interaction)):
            handle = _begin(
                interaction,
                started_ns if started_ns is not None else time.time_ns(),
                wrapper=False,
                allow_ended_interaction=allow_ended_interaction,
                owner=owner,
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
