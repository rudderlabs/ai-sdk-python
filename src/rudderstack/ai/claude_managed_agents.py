"""Claude Managed Agents integration: ``rudderstack.ai.claude_managed_agents``.

Anthropic runs the agent loop on its servers; the session's event stream reports each model
request's usage (``span.model_request_end``) and each tool call. This adapter reads those events
and passes them through unchanged. Only the session's primary thread is on that stream.
"""

from __future__ import annotations

import contextlib
import contextvars
import inspect
import math
import re
import time
import uuid
from collections.abc import AsyncIterable, AsyncIterator, Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from . import _core
from ._bounded import BoundedDict, BoundedSet, limits
from ._capture import capture_content_of
from ._classify import warn_once
from ._cookies import cookie_header
from ._core import (
    AnalyticsClient,
    Interaction,
    current_context,
    current_interaction,
    safe_call,
    start_interaction,
)
from ._intercept import tool_result_value
from ._tool_results import tool_result_outcome

__all__ = ["atrack_session_events", "track_session_events"]

INTEGRATION = "claude-managed-agents"
GRADER = "outcome_grader"  # agent_name of outcome grader cycles
_LOCAL_KEY = "span:"  # the core's prefix for a private tool key: never read as a provider ID

# ``session.error`` types -> spec ``error_type``; any other is ``api_error``.
_SESSION_ERRORS = {
    "model_rate_limited_error": "rate_limit",
    "billing_error": "rate_limit",
    "model_overloaded_error": "api_error",
    "model_request_failed_error": "api_error",
    "mcp_authentication_failed_error": "auth_error",
    "repository_authentication_error": "auth_error",
    "repository_forbidden_error": "auth_error",
    "mcp_connection_failed_error": "connection_error",
    "credential_host_unreachable_error": "connection_error",
    "repository_not_found_error": "invalid_request",
    "repository_checkout_error": "invalid_request",
    "repository_clone_error": "invalid_request",
}

# Events that settle work already in progress: a turn they open continues an earlier one.
_SETTLE_EVENTS = frozenset(
    {"user.custom_tool_result", "user.tool_confirmation", "user.tool_result", "user.interrupt"}
)


def _answered_call(event: Mapping[str, Any], kind: str) -> str | None:
    """Blocking answers in the SDK session event union, keyed by the call they answer."""
    if kind == "user.custom_tool_result":
        return _str(event.get("custom_tool_use_id"))
    if kind in ("user.tool_confirmation", "user.tool_result"):
        return _str(event.get("tool_use_id"))
    return None


# Events only a turn in progress sends: the first one read starts the turn.
_TURN_EVENTS = frozenset(
    {
        "agent.thinking",
        "agent.thread_message_received",
        "agent.thread_message_sent",
        "span.outcome_evaluation_ongoing",
    }
)

# Events that start a new user turn.
_PROMPT_EVENTS = frozenset({"user.message", "user.define_outcome"})

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MS = datetime(1970, 1, 1, 0, 0, 0, 1000, tzinfo=UTC) - _EPOCH
_FRACTION = re.compile(r"(\.\d{6})\d+")


def _obj(value: Any) -> dict[str, Any] | None:
    return value if isinstance(value, dict) else None


def _str(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _num(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return 0
    return int(value)


def _event_dict(event: Any) -> dict[str, Any] | None:
    """An SDK event model or a plain dict, as JSON-shaped data."""
    if isinstance(event, dict):
        return event
    dump = getattr(event, "model_dump", None)
    if callable(dump):
        data = dump(mode="json")
        return data if isinstance(data, dict) else None
    return None


def _time_of(event: Mapping[str, Any]) -> int | None:
    """Server time of an event in whole epoch milliseconds (as JavaScript's ``Date.parse``)."""
    value = event.get("processed_at")
    if not isinstance(value, str):
        return None
    try:
        at = datetime.fromisoformat(_FRACTION.sub(r"\1", value.replace("Z", "+00:00")))
    except ValueError:
        return None
    if at.tzinfo is None:
        at = at.replace(tzinfo=UTC)
    return (at - _EPOCH) // _MS


def _text_of(content: Any) -> str | None:
    """The text blocks of event content, joined; ``None`` when there are none."""
    if not isinstance(content, list):
        return None
    text = "".join(
        b["text"]
        for b in content
        if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
    )
    return text or None


@dataclass
class _Call:
    model: str | None
    agent_name: str | None
    input_tokens: int = 0  # including cache reads and writes
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    service_tier: str | None = None
    error_type: str | None = None
    output_text: str | None = None
    start_at: int | None = None
    end_at: int | None = None


def _with_usage(call: _Call, usage: Mapping[str, Any]) -> _Call:
    """Sets the tokens of a ``model_usage`` (or grader ``usage``): input includes cache reads and writes."""
    read = _num(usage.get("cache_read_input_tokens"))
    write = _num(usage.get("cache_creation_input_tokens"))
    call.input_tokens = _num(usage.get("input_tokens")) + read + write
    call.output_tokens = _num(usage.get("output_tokens"))
    call.cached_input_tokens, call.cache_write_tokens = read, write
    return call


@dataclass
class _Tool:
    id: str | None  # None: the event had no ID
    name: str | None
    mcp_server: str | None
    args: Any
    at: int | None
    agent_name: str | None
    error: bool | None = None
    error_type: str | None = None
    duration_ms: float | None = None
    result: Any = None
    output_error: bool = False
    settled: bool = False


def _result_outcome(event: dict[str, Any]) -> dict[str, Any]:
    """A tool result event's outcome as the Anthropic wrapper reads a ``tool_result``."""
    return tool_result_outcome(
        result_parsed=True,
        error=event.get("is_error") is True,
        result=tool_result_value(event.get("content")),
    )


def _bounded(where: str) -> Callable[[], BoundedDict[str, Any]]:
    return lambda: BoundedDict(where)


@dataclass
class _RequestStart:
    at: int | None
    model: str | None
    agent_name: str | None


@dataclass
class _TurnState:
    """All work and decisions that survive a stream boundary. New fields belong here by default."""

    continuation: bool
    prompted: bool = False
    prompt_text: str | None = None
    starts: BoundedDict[str, _RequestStart] = field(default_factory=_bounded("claude-managed-agents.starts"))
    model_error: str | None = None
    request_text: str | None = None
    calls: list[_Call] = field(default_factory=list)
    tools: BoundedDict[str, _Tool] = field(default_factory=_bounded("claude-managed-agents.tool-drafts"))
    recorded: BoundedDict[str, int | None] = field(default_factory=_bounded("claude-managed-agents.tools"))
    waiting: str | None = None  # the session is idle waiting on the app (requires_action)
    # Blocking call ID -> pause reason, retained until its answer or resumption evidence.
    outstanding: BoundedDict[str, str] = field(default_factory=_bounded("claude-managed-agents.outstanding"))
    # Calls the app answered: an idle that lists one afterwards does not wait on it.
    answered: BoundedSet[str] = field(default_factory=lambda: BoundedSet("claude-managed-agents.answered"))
    blocking: BoundedDict[str, str] = field(default_factory=_bounded("claude-managed-agents.blocking"))
    answer: str | None = None
    interrupted: bool = False
    error_type: str | None = None
    compactions: int = 0
    prompt_sent: bool = False
    last_model: str | None = None
    has_grader: bool = False
    request_seen: bool = False


@dataclass
class _Turn:
    """Only the current stream segment's clock and reporting handles."""

    state: _TurnState
    start_at: int | None
    borrowed: Interaction | None
    context: contextvars.Context
    backdated: bool = False
    last_at: int | None = None
    resumed: Interaction | None = None
    interaction: Interaction | None = None
    abandoned: bool = False


# Explicit exceptions to whole-state carry, checked against the dataclasses in tests.
_STREAM_LOCAL_TURN_KEYS = (
    "start_at",
    "last_at",
    "borrowed",
    "backdated",
    "context",
    "resumed",
    "interaction",
    "abandoned",
)


@dataclass
class _PausedTurn:
    """A turn paused at requires_action: its answer and its whole state."""

    interaction: Interaction
    state: _TurnState


# Turns paused at requires_action, by session ID: a later stream of the session resumes them.
_paused_turns: BoundedDict[str, _PausedTurn] = BoundedDict("claude-managed-agents.paused")


@dataclass
class _OpenBorrowedTurn:
    """A turn in the caller's interaction whose stream ended before its tools settled."""

    interaction: Interaction
    state: _TurnState


# By session ID: a later stream in the same caller's interaction settles those tools.
_borrowed_turns: BoundedDict[str, _OpenBorrowedTurn] = BoundedDict("claude-managed-agents.borrowed")

# Event IDs already read, by session: a reconnect that reads history again counts each event once.
# One set for every session, so the whole process keeps at most limits.max_map_entries of them.
_seen_events: BoundedSet[str] = BoundedSet("claude-managed-agents.events")

# Subagent threads each session started, keyed like _seen_events.
_child_threads: BoundedSet[str] = BoundedSet("claude-managed-agents.threads")

# Tool uses of subagent threads, keyed like _seen_events: the app's answers to them.
_child_tools: BoundedSet[str] = BoundedSet("claude-managed-agents.child-tools")


class _SessionTracker:
    def __init__(
        self,
        *,
        session: Any,
        model: str | None,
        agent_name: str | None,
        analytics: AnalyticsClient | None,
        interaction: Interaction | None,
        conversation_id: str | None,
        options: dict[str, Any],
    ) -> None:
        session_data = _event_dict(session) or {}
        self._session_id = _str(session_data.get("id"))
        agent = _obj(session_data.get("agent")) or {}
        agent_model = agent.get("model")
        self._model = _str(model) or (
            _str(agent_model) if isinstance(agent_model, str) else _str((_obj(agent_model) or {}).get("id"))
        )
        self._agent_name = agent_name
        self._analytics = analytics
        self._interaction = interaction
        self._conversation_id = conversation_id
        self._options = options
        # Key prefix in _seen_events and _child_threads: the session, else this stream.
        self._scope = f"{self._session_id or f'stream:{uuid.uuid4()}'}\x00"
        self._turn: _Turn | None = None
        self._running_at: int | None = None  # the latest session.status_running outside a turn
        # Who owns the turn that running event starts, fixed when it is read (see _owner).
        self._running_owner: tuple[Interaction | None, contextvars.Context] | None = None
        # The answer that running event started, created then so every setting resolves at the start.
        self._running_answer: Interaction | None = None
        self._last_error: str | None = None
        self._observing = False  # an event is being read: a close asked for meanwhile waits for it
        self._close_after: tuple[BaseException | None] | None = None

    def observe(self, event: dict[str, Any]) -> None:
        self._observing = True
        try:
            self._observe(event)
        finally:
            self._observing = False
            after, self._close_after = self._close_after, None
            if after is not None:
                self.close(after[0])

    def _observe(self, event: dict[str, Any]) -> None:
        kind = _str(event.get("type"))
        if kind is None:
            return
        # Previews repeat the buffered event's ID: marking it read would discard that message.
        if kind in ("event_start", "event_delta"):
            self._preview(event, kind)
            return
        event_id = _str(event.get("id"))
        if event_id is not None:
            # The consolidation pattern (stream + history) repeats events.
            if self._scope + event_id in _seen_events:
                return
            _seen_events.add(self._scope + event_id)
        at = _time_of(event)
        thread = _str(event.get("session_thread_id"))
        # Creation and cross-posted agent events identify children. Thread statuses also
        # name the primary thread, so unknown threads belong to this turn until identified.
        if thread and (kind.startswith("agent.") or kind == "session.thread_created"):
            _child_threads.add(self._scope + thread)
        # The app's answer to a subagent's tool, by the tool's ID: the docs say to "answer with the
        # tool_use_id or custom_tool_use_id alone", so answers need not name the thread.
        answered = _answered_call(event, kind)
        child = bool(thread) and self._scope + (thread or "") in _child_threads
        if (thread and (kind.startswith("agent.") or (child and kind.startswith(("user.", "span."))))) or (
            kind.startswith("user.") and answered and self._scope + answered in _child_tools
        ):
            # Cross-posted child tools do not count here, but the primary session can wait on them.
            # Child work advances the session and its clock, without recording that work here.
            call = event_id if kind.startswith("agent.") and kind.endswith("tool_use") else None
            turn = (
                self._open(kind, at, call)
                if self._turn is not None or self._has_carried_state() or self._running_owner is not None
                else None
            )
            if answered and turn is not None:
                self._answered(turn, answered)
                turn.state.blocking.pop(answered, None)
            # Cross-posted from a subagent thread (agent events, a known child's requests), or aimed
            # at one: not this thread's work. An unknown thread's request counts here, once.
            if call is not None:
                _child_tools.add(self._scope + call)
            if event_id is not None and (
                kind == "agent.custom_tool_use" or event.get("evaluated_permission") == "ask"
            ):
                if self._turn is None and (self._has_carried_state() or self._running_owner is not None):
                    self._open(kind, at, call)
                if self._turn is not None:
                    self._blocks(
                        self._turn,
                        event_id,
                        "deferred_tool" if kind == "agent.custom_tool_use" else "approval",
                    )
            return
        if kind == "session.thread_created":
            if thread:
                _child_threads.add(self._scope + thread)
        elif kind in ("session.status_running", "session.status_rescheduled"):
            if self._turn is not None:
                self._resuming(self._turn)
                if at is not None:
                    self._turn.last_at = at  # the turn runs at least to this event, even if it is the last
            elif self._running_owner is None:
                self._running(at)
        elif kind in ("session.thread_status_running", "session.thread_status_rescheduled"):
            # A thread running again resumes a waiting turn as the session's status does (a reconnect can
            # miss that one), but opens none: the turn opens with its next event, such as its prompt.
            if self._turn is not None:
                self._resuming(self._turn)
                if at is not None:
                    self._turn.last_at = at
            elif self._running_owner is None and self._has_carried_state():
                self._running(at)
        elif kind in _TURN_EVENTS:
            self._open(kind, at)  # only a turn in progress sends these: they start it
        elif kind == "system.message":
            # System context goes with the turn it is sent with and reaches the stream before that
            # turn's prompt: it advances an open turn but opens none.
            if self._turn is not None:
                self._open(kind, at)
        elif kind == "span.outcome_evaluation_start":
            turn = self._open(kind, at)
            if event_id is not None:
                turn.state.starts[event_id] = _RequestStart(at, self._model, self._agent_name)
        elif kind in _PROMPT_EVENTS:
            turn = self._open(kind, at)
            if not turn.state.prompted:
                turn.state.prompted = True
                turn.state.prompt_text = (
                    _text_of(event.get("content"))
                    if kind == "user.message"
                    else _str(event.get("description"))
                )
                self._send_prompt(turn)
        elif kind == "user.custom_tool_result":
            turn = self._open(kind, at)
            tool_id = _str(event.get("custom_tool_use_id"))
            self._answered(turn, tool_id)
            self._settle(turn, tool_id, event, at)
        elif kind == "user.tool_result":
            turn = self._open(kind, at)
            tool_id = _str(event.get("tool_use_id"))
            self._answered(turn, tool_id)
            self._settle(turn, tool_id, event, at)
        elif kind == "user.tool_confirmation":
            turn = self._open(kind, at)
            tool_id = _str(event.get("tool_use_id"))
            self._answered(turn, tool_id)
            if event.get("result") == "deny":
                self._settle(turn, tool_id, event, at, "denied")
            else:
                turn.state.blocking.pop(tool_id or "", None)
        elif kind == "user.interrupt":
            self._open(kind, at).state.interrupted = True
        elif kind == "span.model_request_start":
            turn = self._open(kind, at)
            if event_id is not None:
                turn.state.starts[event_id] = _RequestStart(at, self._model, self._agent_name)
            turn.state.request_seen = True
            turn.state.model_error = turn.state.request_text = None
        elif kind == "span.model_request_end":
            self._call(self._open(kind, at), event, at)
        elif kind == "span.outcome_evaluation_end":
            turn = self._open(kind, at)
            turn.state.has_grader = True
            start_id = _str(event.get("outcome_evaluation_start_id"))
            start = turn.state.starts.pop(start_id, None) if start_id else None
            grader = _Call(
                model=None,
                agent_name=GRADER,
                start_at=start.at if start is not None else None,
                end_at=at,
            )
            self._push(turn, _with_usage(grader, _obj(event.get("usage")) or {}))
        elif kind == "agent.message":
            turn = self._open(kind, at)
            text = _text_of(event.get("content"))
            if text:
                turn.state.answer = text
                turn.state.request_text = (turn.state.request_text or "") + text
        elif kind in ("agent.tool_use", "agent.mcp_tool_use", "agent.custom_tool_use"):
            self._tool(self._open(kind, at, event_id), kind, event, event_id, at)
        elif kind == "agent.tool_result":
            self._settle(self._open(kind, at), _str(event.get("tool_use_id")), event, at)
        elif kind == "agent.mcp_tool_result":
            self._settle(self._open(kind, at), _str(event.get("mcp_tool_use_id")), event, at)
        elif kind == "agent.thread_context_compacted":
            self._open(kind, at).state.compactions += 1
        elif kind == "session.error":
            # An error while the session runs (a repository that cannot be cloned), or that ends a
            # carried session, belongs to a turn.
            if self._turn is None and (self._has_carried_state() or self._running_owner is not None):
                self._open(kind, at)
            errored = self._turn
            if errored is not None and at is not None:
                errored.last_at = at
            self._error(errored, event)
        elif kind == "session.status_idle":
            self._idle(event, at)
        elif kind == "session.status_terminated":
            ending = self._ending(kind, at)
            if ending is not None:
                if ending.state.error_type:
                    self._finish("error", ending.state.error_type, None, at)
                elif ending.state.interrupted or ending.abandoned:
                    self._finish("cancelled", "cancelled", None, at)
                else:
                    self._finish("success", None, None, at)
        elif kind == "session.deleted" and self._ending(kind, at) is not None:
            self._finish("cancelled", "cancelled", None, at)

    def _preview(self, event: dict[str, Any], kind: str) -> None:
        """Opens primary-thread preview work without retaining its text."""
        start = _obj(event.get("event")) or {}
        event_id = _str(start.get("id") if kind == "event_start" else event.get("event_id"))
        if not event_id or self._scope + event_id in _seen_events:
            return
        if kind == "event_start":
            event_kind = _str(start.get("type"))
            if event_kind not in ("agent.message", "agent.thinking"):
                return
            thread = _str(start.get("session_thread_id"))
            if thread:
                _child_threads.add(self._scope + thread)
                if self._turn is not None or self._has_carried_state() or self._running_owner is not None:
                    self._open(event_kind, _time_of(start or event))
                return
            self._open(event_kind, _time_of(start or event))
            return
        delta = _obj(event.get("delta")) or {}
        content = _obj(delta.get("content")) or {}
        if delta.get("type") != "content_delta" or content.get("type") != "text":
            return
        if not isinstance(content.get("text"), str):
            return
        self._open("agent.message", _time_of(event))

    def close(self, error: BaseException | None = None) -> None:
        """The stream ended or failed: a turn still open is paused, failed or cancelled."""
        if self._observing:
            if self._close_after is None:
                self._close_after = (error,)
            return
        turn = self._turn
        # A running session whose stream stopped before any other event still had a turn.
        if turn is None and self._running_owner is not None:
            turn = self._open("session.status_running", self._running_at)
        if turn is None:
            return
        if turn.state.waiting is not None:
            # Waiting on the app survives every stream end, including failures.
            self._finish("paused", None, turn.state.waiting, None, unfinished=True)
        elif error is not None:
            # Ends as an exception ends an answer: the app's own is app_error, a timeout is timeout.
            status = _core.status_for_exception(error)
            self._finish(status, _core.answer_error_type_for_exception(error), None, None, unfinished=True)
        elif turn.state.error_type:
            # A terminal session.error read before the stream ended: the session will not go on.
            self._finish("error", turn.state.error_type, None, None)
        else:
            self._finish("cancelled", "cancelled", None, None, unfinished=True)

    def _has_carried_state(self) -> bool:
        """Whether this stream can continue this session's paused or caller-owned turn."""
        if self._session_id is None:
            return False
        if self._session_id in _paused_turns:
            return True
        borrowed = _borrowed_turns.get(self._session_id)
        owner, _ = self._running_owner or self._owner()
        return borrowed is not None and borrowed.interaction is owner

    def _ending(self, kind: str, at: int | None) -> _Turn | None:
        """The turn an ending event ends: the open one, else this session's carried one."""
        if self._turn is not None:
            return self._turn
        paused = self._session_id is not None and self._session_id in _paused_turns
        # A running session that ends before any other event (an agent stopped before its first
        # request) still has a turn.
        if not self._has_carried_state() and self._running_owner is None:
            return None
        turn = self._open(kind, at)
        if paused:
            turn.abandoned = True
        return turn

    def _open(self, kind: str, at: int | None, call: str | None = None) -> _Turn:
        """Opens or continues the turn an event belongs to; ``call`` is the ID of a tool call event."""
        turn = self._turn
        running = self._running_owner is not None
        if turn is None:
            running_at = self._running_at
            start = min(running_at, at) if running_at is not None and at is not None else at
            # Per the Managed Agents docs, "while the session is idle with requires_action, a
            # user.message returns 400, so answer the calls first": a prompt after a pause means the
            # paused turn was answered and ended off this stream. Its answer ends; the prompt's is new.
            if kind in _PROMPT_EVENTS:
                self._end_paused()
                if self._session_id is not None:
                    _borrowed_turns.pop(self._session_id, None)
            # A turn that settles earlier work continues it, also when the settling event was sent
            # before this stream opened (the paused turn is then the only trace of it).
            continuation = kind in _SETTLE_EVENTS or (
                kind not in _PROMPT_EVENTS
                and self._session_id is not None
                and self._session_id in _paused_turns
            )
            # Whose answer the turn is in is fixed when it starts, wherever its later events are read.
            borrowed, context = self._running_owner or self._owner()
            turn = self._turn = _Turn(
                state=_TurnState(continuation=continuation),
                start_at=start,
                borrowed=borrowed,
                context=context,
            )
            started, self._running_answer = self._running_answer, None
            self._running_at = self._running_owner = None
            # A paused answer continues as itself wherever the rest is read: another request's
            # interaction never takes over its tools, identity or client.
            if continuation and self._session_id is not None and self._session_id in _paused_turns:
                borrowed = turn.borrowed = None
            if borrowed is not None:
                self._adopt_borrowed(turn)
            elif continuation:
                self._resume(turn)
            # A new answer starts with the turn, so every setting (identity, capture) resolves now.
            if borrowed is None and turn.resumed is None:
                turn.interaction = started or safe_call(self._create, context)
            elif started is not None:
                safe_call(started.end, status="cancelled", error_type="cancelled")
            # A turn whose prompt was sent before this stream (initial_events) still has its prompt event.
            if kind not in _PROMPT_EVENTS:
                self._send_prompt(turn)
        # App replies settle only their own ID; agent work is evidence the session resumed, but a call
        # the session waits on is not: its event can arrive after the idle that lists it.
        awaited = call is not None and call in turn.state.outstanding
        if (
            running
            or kind in ("session.status_running", "session.status_rescheduled")
            or (kind.startswith("agent.") and not awaited)
            or kind == "span.model_request_start"
        ):
            self._resuming(turn)
        if at is not None:
            turn.last_at = at
        return turn

    def _blocks(self, turn: _Turn, tool_id: str, reason: str) -> None:
        """A call that waits on the app; one an idle already listed (its event came late) sets the reason."""
        turn.state.blocking[tool_id] = reason
        if tool_id not in turn.state.outstanding:
            return
        turn.state.outstanding[tool_id] = reason
        self._waiting_reason(turn)

    def _answered(self, turn: _Turn, tool_id: str | None) -> None:
        """The app's reply releases only its own call, also one an idle lists after the reply."""
        if not tool_id:
            return
        turn.state.answered.add(tool_id)
        if tool_id in turn.state.outstanding:
            del turn.state.outstanding[tool_id]
            self._waiting_reason(turn)

    def _waiting_reason(self, turn: _Turn) -> None:
        """Approval takes precedence only while an approval call is still outstanding."""
        reasons = list(turn.state.outstanding.values())
        if "approval" in reasons:
            turn.state.waiting = "approval"
        elif "deferred_tool" in reasons:
            turn.state.waiting = "deferred_tool"
        else:
            turn.state.waiting = reasons[0] if reasons else None

    def _resuming(self, turn: _Turn) -> None:
        """Evidence of resumed agent work supersedes the session's outstanding app requests."""
        turn.state.waiting = None
        turn.state.outstanding.clear()

    def _adopt_borrowed(self, turn: _Turn) -> None:
        """Takes over the tools an earlier stream of this session left open in the same interaction."""
        if self._session_id is None:
            return
        open_turn = _borrowed_turns.get(self._session_id)
        if open_turn is None or open_turn.interaction is not turn.borrowed:
            return
        del _borrowed_turns[self._session_id]
        turn.state = open_turn.state

    def _end_paused(self) -> None:
        """Ends this session's paused answer, which can no longer continue, through the core's end path.

        The core decides how a tool the pause left waiting counts.
        """
        if self._session_id is None:
            return
        paused = _paused_turns.pop(self._session_id, None)
        if paused is None:
            return
        paused.state.waiting = None
        paused.state.outstanding.clear()
        if paused.interaction.ended:
            return
        tools = list(paused.state.tools.values())
        interaction = paused.interaction

        def end() -> None:
            for tool in tools:
                interaction.record_tool_call(
                    1,
                    tool_call_ids=[tool.id],
                    tool_names=[tool.name],
                    tool_args=[tool.args],
                    mcp_servers=[tool.mcp_server],
                    agent_name=tool.agent_name,
                )
            interaction.end(status="cancelled", error_type="cancelled")

        safe_call(end)

    def _resume(self, turn: _Turn) -> None:
        """Resumes this session's paused answer now, with the tools it was waiting on."""
        if self._session_id is None:
            return
        paused = _paused_turns.pop(self._session_id, None)
        if paused is None or paused.interaction.ended:
            return
        paused.interaction.resume()
        turn.resumed = turn.interaction = paused.interaction
        turn.state = paused.state

    def _call(self, turn: _Turn, event: dict[str, Any], at: int | None) -> None:
        usage = _obj(event.get("model_usage")) or {}
        failed = event.get("is_error") is True
        start_id = _str(event.get("model_request_start_id"))
        speed = usage.get("speed")
        start = turn.state.starts.get(start_id) if start_id else None
        model = start.model if start is not None else self._model
        turn.state.request_seen = True
        if not model:
            warn_once(
                "claude-managed-agents-model",
                "claude-managed-agents: pass `session` or `model` to track_session_events; "
                "calls are unpriced without a model",
            )
        if not failed and model:
            turn.state.last_model = model
        call = _Call(
            model=model,
            agent_name=start.agent_name if start is not None else self._agent_name,
            service_tier=speed if speed in ("fast", "standard") else None,
            error_type=(turn.state.model_error or "api_error") if failed else None,
            output_text=turn.state.request_text,
            start_at=start.at if start is not None else None,
            end_at=at,
        )
        self._push(turn, _with_usage(call, usage))
        if start_id:
            turn.state.starts.pop(start_id, None)
        turn.state.model_error = turn.state.request_text = None

    def _push(self, turn: _Turn, call: _Call) -> None:
        """Buffers a call; past the call cap the turn's buffered calls and tools go to its answer."""
        turn.state.calls.append(call)
        if self._report(turn, call.end_at):
            return
        self._spill_if_full(turn)

    def _report(self, turn: _Turn, at: int | None) -> bool:
        """In the caller's interaction, records what the turn holds as it arrives, so its pause holds it."""
        if turn.borrowed is None:
            return False
        if turn.borrowed.ended:
            # The caller ended its answer mid-turn: the rest of the turn has nowhere to go.
            turn.state.calls.clear()
            turn.state.tools.clear()
            return True
        safe_call(self._flush, turn, self._clock(at), False, frozenset())
        # The caller may pause or end its answer before the turn ends: correct it now.
        if turn.state.has_grader and turn.state.last_model:
            safe_call(turn.borrowed.set_primary_model, turn.state.last_model, "anthropic")
        return True

    def _tool(
        self, turn: _Turn, kind: str, event: dict[str, Any], event_id: str | None, at: int | None
    ) -> None:
        tool = _Tool(
            id=event_id,
            name=_str(event.get("name")),
            mcp_server=_str(event.get("mcp_server_name")) if kind == "agent.mcp_tool_use" else None,
            args=event.get("input"),
            at=at,
            agent_name=self._agent_name,
        )
        if event.get("evaluated_permission") == "deny":
            tool.error, tool.error_type, tool.settled = True, "denied", True
        elif event_id and kind == "agent.custom_tool_use":
            self._blocks(turn, event_id, "deferred_tool")
        elif event_id and event.get("evaluated_permission") == "ask":
            self._blocks(turn, event_id, "approval")
        key = event_id or f"{_LOCAL_KEY}{uuid.uuid4()}"
        # Flush before the bounded draft map would discard unrecorded work.
        if key not in turn.state.tools and len(turn.state.tools) >= limits().max_map_entries:
            self._flush(turn, self._clock(at), False, frozenset())
        turn.state.tools[key] = tool
        if self._report(turn, at):
            return
        self._spill_if_full(turn)

    def _settle(
        self,
        turn: _Turn,
        tool_id: str | None,
        event: dict[str, Any],
        at: int | None,
        error_type: str | None = None,
    ) -> None:
        if not tool_id:
            return
        turn.state.blocking.pop(tool_id, None)
        tool = turn.state.tools.get(tool_id)
        if tool is not None:
            if tool.settled:
                return
            tool.settled = True
            if tool.at is not None and at is not None:
                tool.duration_ms = max(0, at - tool.at)
            if error_type:
                tool.error, tool.error_type = True, error_type
                return
            outcome = _result_outcome(event)
            tool.result, tool.error = outcome["result"], outcome["error"]
            tool.error_type = outcome.get("error_type")
            tool.output_error = outcome.get("_tool_output_error", False)
            return
        # A tool already recorded into the answer (past the call cap, or in the caller's interaction).
        interaction = turn.interaction if turn.interaction is not None else turn.borrowed
        if interaction is None:
            return
        if tool_id not in turn.state.recorded:
            # The caller's interaction can hold it without this turn's record (restored from its JSON
            # snapshot): the core settles a tool it holds under that ID and ignores any other.
            if turn.borrowed is not None:
                if error_type:
                    turn.borrowed.record_tool_result(tool_id, error=True, error_type=error_type)
                else:
                    turn.borrowed.record_tool_result(tool_id, **_result_outcome(event))
            return
        started = turn.state.recorded.pop(tool_id, None)
        duration = max(0, at - started) if started is not None and at is not None else None
        if error_type:
            interaction.record_tool_result(tool_id, error=True, error_type=error_type, duration_ms=duration)
        else:
            interaction.record_tool_result(tool_id, duration_ms=duration, **_result_outcome(event))

    def _error(self, turn: _Turn | None, event: dict[str, Any]) -> None:
        error = _obj(event.get("error")) or {}
        kind = _str(error.get("type")) or ""
        error_type = _SESSION_ERRORS.get(kind, "api_error")
        if turn is not None:
            turn.state.model_error = error_type
        # A retried error is not the turn's outcome unless it recurs as exhausted or terminal.
        if _str((_obj(error.get("retry_status")) or {}).get("type")) == "retrying":
            return
        self._last_error = error_type
        if turn is not None:
            # A terminal session error ends the turn even if the app still owed tool replies.
            self._resuming(turn)
            turn.state.error_type = error_type

    def _idle(self, event: dict[str, Any], at: int | None) -> None:
        stop = _obj(event.get("stop_reason")) or {}
        reason = _str(stop.get("type"))
        # A carried turn or pending running event can pause before any other primary event.
        if reason != "requires_action":
            turn = self._ending("session.status_idle", at)
        elif self._turn is None and (self._has_carried_state() or self._running_owner is not None):
            turn = self._open("session.status_idle", at)
        else:
            turn = self._turn
        if turn is None:
            return
        if reason == "requires_action":
            listed = stop.get("event_ids")
            ids = listed if isinstance(listed, list) else []
            # A tool the session waits on is the app's to run or answer (a sandbox tool on a self-hosted
            # sandbox too): its result settles it after the pause.
            for i in ids:
                key = str(i)
                # The app can answer a call before the idle lists it: nothing to wait on then.
                if key in turn.state.answered:
                    continue
                if (key in turn.state.tools or key in turn.state.recorded) and key not in turn.state.blocking:
                    turn.state.blocking[key] = "deferred_tool"
                turn.state.outstanding[key] = turn.state.blocking.get(key, "other")
            self._waiting_reason(turn)
            # An idle without listed calls still waits on the app until resumption evidence.
            if not ids and turn.state.waiting is None:
                turn.state.waiting = "other"
            if at is not None:
                turn.last_at = at
        elif reason == "refusal":
            self._finish("error", "content_filter", None, at)
        elif reason == "retries_exhausted":
            self._finish(
                "error",
                turn.state.error_type or turn.state.model_error or self._last_error or "api_error",
                None,
                at,
            )
        elif reason == "budget_reached":
            self._finish("incomplete", "max_budget_usd", None, at)
        elif turn.state.interrupted:
            self._finish("cancelled", "cancelled", None, at)
        else:
            self._finish("success", None, None, at)

    def _owner(self) -> tuple[Interaction | None, contextvars.Context]:
        """The caller's interaction and context where an event is read now."""
        ambient = self._interaction or current_interaction()
        return ambient if ambient is not None and not ambient.ended else None, contextvars.copy_context()

    def _finish(
        self,
        status: str,
        error_type: str | None,
        pause_reason: str | None,
        at: int | None,
        unfinished: bool = False,
    ) -> None:
        turn = self._turn
        self._turn = None
        self._running_at = self._running_owner = self._running_answer = None
        if turn is not None:
            safe_call(
                self._end,
                turn,
                status,
                error_type,
                pause_reason,
                at if at is not None else turn.last_at,
                unfinished,
            )

    def _spill_if_full(self, turn: _Turn) -> None:
        """Past the call cap, records what the turn holds so far, so it never grows past the cap.

        Tools waiting on their result stay with the turn: a pause carries them to the next segment.
        """
        # Tools still waiting on their result stay, so a pause that names one (the app runs it) still
        # carries it; up to limits.max_map_entries of them.
        waiting: set[str] = set()
        for key, tool in turn.state.tools.items():
            if not tool.settled and tool.id is not None and len(waiting) < limits().max_map_entries:
                waiting.add(key)
        if len(turn.state.calls) + len(turn.state.tools) - len(waiting) >= limits().max_calls_per_interaction:
            safe_call(self._flush, turn, self._clock(turn.last_at), False, frozenset(waiting))

    @staticmethod
    def _clock(end_at: int | None) -> Callable[[int | None], int | None]:
        """Maps server times onto the local clock so that ``end_at`` is now."""
        now_ns = time.time_ns()

        def local(t: int | None) -> int | None:
            return None if t is None or end_at is None else now_ns - max(0, end_at - t) * 1_000_000

        return local

    def _interaction_for(self, turn: _Turn, local: Callable[[int | None], int | None]) -> Interaction:
        """The answer the turn reports into: the caller's, the resumed one, else its own."""
        if turn.borrowed is not None:
            interaction = turn.interaction = turn.borrowed  # the caller's, also once the caller ended it
        elif turn.resumed is not None:
            interaction = turn.resumed
            started_ns = local(turn.start_at)
            if not turn.backdated and started_ns is not None:
                # Read after the fact (history): the resumed segment keeps its own latency.
                interaction._backdate(started_ns)
            turn.backdated = True
        else:
            interaction = turn.interaction = turn.interaction or self._create(turn.context)
        interaction.adopt_analytics(self._analytics)
        interaction.note_integration(INTEGRATION)
        return interaction

    def _create(self, context: contextvars.Context) -> Interaction:
        """A new answer for a turn, in the context the turn started in; its prompt event comes later."""
        options = dict(self._options)
        options["emit_prompt"] = False
        # Wherever the turn is read on, it belongs to the context it started in: a later one
        # (another request's identity and client) never receives it.
        interaction: Interaction = context.run(self._start, options)
        interaction.adopt_analytics(self._analytics)
        interaction.note_integration(INTEGRATION)
        return interaction

    def _running(self, at: int | None) -> None:
        """A running event outside a turn: the next turn starts here, and so does its answer."""
        self._running_at = at
        owner = self._running_owner = self._owner()
        # A paused answer may continue with the next event instead: that event decides.
        paused = self._session_id is not None and self._session_id in _paused_turns
        if owner[0] is None and not paused:
            self._running_answer = safe_call(self._create, owner[1])

    def _send_prompt(self, turn: _Turn) -> None:
        """Sends the turn's prompt event once, as ``start_interaction`` would: never for a continuation.

        Not for a resumed answer or the caller's own either.
        """
        interaction = turn.interaction
        if (
            turn.state.prompt_sent
            or interaction is None
            or interaction is turn.borrowed
            or turn.resumed is not None
        ):
            return
        turn.state.prompt_sent = True
        options = self._options
        text = options.get("prompt_text")
        if text is None:
            text = turn.state.prompt_text
        if (
            options.get("emit_prompt", True)
            and not turn.state.continuation
            and interaction.trigger == "user"
            and not interaction._resumed
        ):
            safe_call(
                interaction.emit_prompt,
                input_method=options.get("input_method"),
                prompt_text=text,
                attachment_count=options.get("attachment_count"),
                attachment_types=options.get("attachment_types"),
            )
        else:
            safe_call(interaction._note_prompt, text)  # the classifier still reads it

    def _flush(
        self, turn: _Turn, local: Callable[[int | None], int | None], final: bool, keep: frozenset[str]
    ) -> Interaction:
        """Records the turn's buffered calls and tools into its answer.

        Tools in ``keep`` (waiting on the app) stay, for a pause to carry them to the next segment.
        """
        interaction = self._interaction_for(turn, local)
        calls, turn.state.calls = turn.state.calls, []
        for call in calls:
            interaction.record_call(
                provider="anthropic",
                model=call.model,
                agent_name=call.agent_name,
                input_tokens=call.input_tokens,
                output_tokens=call.output_tokens,
                cached_input_tokens=call.cached_input_tokens,
                cache_write_tokens=call.cache_write_tokens,
                service_tier=call.service_tier,
                error_type=call.error_type,
                usage_known=call.error_type is None,
                output_text=call.output_text,
                started_ns=local(call.start_at),
                ended_ns=local(call.end_at),
                integration=INTEGRATION,
            )
        flushed = [(key, tool) for key, tool in turn.state.tools.items() if key not in keep]
        tools = [tool for _, tool in flushed]
        for key, _ in flushed:
            del turn.state.tools[key]
        if tools:
            # An ID-less tool is counted under its private key, so a known outcome (a denial) settles it.
            for key, tool in flushed:
                interaction.record_tool_call(
                    1,
                    tool_call_ids=[tool.id or (key if tool.settled else None)],
                    tool_names=[tool.name],
                    tool_args=[tool.args],
                    mcp_servers=[tool.mcp_server],
                    agent_name=tool.agent_name,
                )
            for key, t in flushed:
                if t.id is None and not t.settled:
                    continue
                if t.settled:
                    interaction.record_tool_result(
                        t.id or key,
                        error=t.error,
                        error_type=t.error_type,
                        duration_ms=t.duration_ms,
                        result=t.result,
                        _tool_output_error=t.output_error,
                    )
                elif not final and t.id is not None:
                    # Recorded before its result: the result settles it in the answer later.
                    turn.state.recorded[t.id] = t.at
        return interaction

    def _end(
        self,
        turn: _Turn,
        status: str,
        error_type: str | None,
        pause_reason: str | None,
        end_at: int | None,
        unfinished: bool = False,
    ) -> None:
        if status != "paused":
            self._resuming(turn)
        # Tools still waiting on the app or on their result (an approved call runs after the pause)
        # carry over to the segment that resumes the pause, where that result settles them.
        carry: set[str] = set()
        if status == "paused" and turn.borrowed is None:
            for key, tool in turn.state.tools.items():
                if not tool.settled and tool.id is not None:
                    carry.add(key)
        local = self._clock(end_at)
        interaction = self._flush(turn, local, True, frozenset(carry))
        # Read after the fact (history), the answer started at the turn's first event, also after a spill.
        started_ns = local(turn.start_at)
        if started_ns is not None and interaction is not turn.borrowed:
            interaction._backdate(started_ns)
        # The grader's model is unknown: it never becomes primary_model.
        if turn.state.has_grader and turn.state.last_model:
            interaction.set_primary_model(turn.state.last_model, "anthropic")
        if turn.state.compactions:
            interaction.record_compaction(turn.state.compactions)
        turn.state.compactions = 0
        if turn.borrowed is not None and interaction is turn.borrowed:
            interaction._note_answer(turn.state.answer)
            interaction.note_outcome(status, error_type, pause_reason)  # type: ignore[arg-type]
            # Every unfinished turn carries whole state, even an interrupt or blocking alone.
            if self._session_id is not None:
                if unfinished or status == "paused":
                    _borrowed_turns[self._session_id] = _OpenBorrowedTurn(interaction, turn.state)
                else:
                    _borrowed_turns.pop(self._session_id, None)
            return
        if status == "paused":
            interaction.pause(reason=pause_reason, response_text=turn.state.answer)  # type: ignore[arg-type]
            if self._session_id is not None:
                _paused_turns[self._session_id] = _PausedTurn(interaction, turn.state)
            return
        interaction.end(status=status, error_type=error_type, response_text=turn.state.answer)  # type: ignore[arg-type]

    def _start(self, options: dict[str, Any]) -> Interaction:
        return start_interaction(
            analytics=self._analytics,
            conversation_id=self._conversation(),
            **{"integration": INTEGRATION, **options},  # a caller's own integration wins
        )

    def _conversation(self) -> str:
        """One conversation for every turn of this stream."""
        if self._conversation_id is None:
            ctx = current_context()
            self._conversation_id = (
                (ctx.conversation_id if ctx is not None and ctx.conversation_id else None)
                or self._session_id
                or str(uuid.uuid4())
            )
        return self._conversation_id


_LIVE = frozenset({"interaction", "analytics", "session"})  # the caller's own objects, not settings


def _plain_copy(value: Any, seen: dict[int, Any]) -> Any:
    """Copies plain data (mappings, lists, sets); anything else is kept, as deepcopy would fail on it."""
    if id(value) in seen:
        return seen[id(value)]
    if isinstance(value, Mapping):
        mapping: dict[Any, Any] = {}
        seen[id(value)] = mapping
        for key, item in value.items():
            mapping[key] = _plain_copy(item, seen)
        return mapping
    if isinstance(value, list):
        items: list[Any] = []
        seen[id(value)] = items
        items.extend(_plain_copy(item, seen) for item in value)
        return items
    if isinstance(value, tuple):
        # Element-wise, so a mutable dict inside a tuple is not shared; the cycle is not reachable
        # through an immutable tuple, so no placeholder is needed.
        return tuple(_plain_copy(item, seen) for item in value)
    if isinstance(value, set):
        return set(value)
    return value


def _tracker(
    session: Any,
    model: str | None,
    agent_name: str | None,
    analytics: AnalyticsClient | None,
    interaction: Interaction | None,
    interaction_kwargs: dict[str, Any],
) -> _SessionTracker | None:
    capture_content_of(interaction_kwargs.get("capture_content"))  # invalid values raise at the call site
    if _core.tracking_suppressed():
        return None  # the SDK's own work (a classifier or evaluator call) is never tracked
    conversation_id = interaction_kwargs.pop("conversation_id", None)
    # Each turn's answer is its own: a resume snapshot would merge every turn into one.
    interaction_kwargs.pop("resume", None)
    # The options as given now: the caller changing a mapping later does not change a turn.
    interaction_kwargs = {
        key: value if key in _LIVE else _plain_copy(value, {}) for key, value in interaction_kwargs.items()
    }
    if interaction_kwargs.get("cookies") is None and interaction_kwargs.get("request") is not None:
        # The core reads only the request's cookies: kept as sent, like the other options.
        with contextlib.suppress(Exception):  # unreadable now: the core reads it at the turn, as before
            interaction_kwargs["cookies"] = cookie_header(interaction_kwargs["request"])
    # Options that fail to read (a throwing getter) leave the events untracked.
    tracker: _SessionTracker | None = safe_call(
        _SessionTracker,
        session=session,
        model=model,
        agent_name=agent_name,
        analytics=analytics,
        interaction=interaction,
        conversation_id=conversation_id or None,
        options=interaction_kwargs,
    )
    return tracker


def _observe(tracker: _SessionTracker | None, event: Any, is_open: Callable[[], bool]) -> None:
    if tracker is not None:
        data = safe_call(_event_dict, event)
        # A close during the conversion (a blocked model_dump) ended the turn: observing would open another.
        if data is not None and is_open():
            safe_call(tracker.observe, data)


class _TrackedEvents[T]:
    """A tracked event stream: the source's events, unchanged. ``close()`` also closes the source."""

    def __init__(self, source: Iterable[T], tracker: _SessionTracker | None) -> None:
        self._source = source
        self._tracker = tracker
        self._iterator: Iterator[T] | None = None
        self._done = False
        self._pending = 0  # reads waiting on the source
        self._source_closed = False  # close() took the sources; once is enough
        self._iterator_open = False  # close() came while a read ran: the iterator is still to close

    def __iter__(self) -> _TrackedEvents[T]:
        return self

    def __next__(self) -> T:
        if self._done:
            raise StopIteration
        if self._iterator is None:
            self._iterator = iter(self._source)
        self._pending += 1
        try:
            event = next(self._iterator)
        except StopIteration:
            self._finish(None)
            raise
        except BaseException as exc:
            if not self._done:
                self._finish(exc)
            raise
        finally:
            self._pending -= 1
        # Closed while the read waited: pass the event on, but its turn has ended.
        if not self._done:
            _observe(self._tracker, event, lambda: not self._done)
        return event

    def __enter__(self) -> _TrackedEvents[T]:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Stops reading: ends tracking and closes the source, also before the first read."""
        if not self._done:
            self._finish(None)
        # Also after the source ended or failed: its own close may release resources.
        failure: Exception | None = None
        for source in _closables(self):
            close = getattr(source, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as exc:  # the source's own cleanup failure is the caller's
                    failure = failure or exc
        if failure is not None:
            raise failure

    def __del__(self) -> None:
        if not getattr(self, "_done", True):
            safe_call(self._finish, None)

    def _finish(self, error: BaseException | None) -> None:
        self._done = True
        if self._tracker is not None:
            safe_call(self._tracker.close, error)


class _AsyncTrackedEvents[T]:
    """Async :class:`_TrackedEvents`: ``aclose()`` also closes the source."""

    def __init__(self, source: AsyncIterable[T], tracker: _SessionTracker | None) -> None:
        self._source = source
        self._tracker = tracker
        self._iterator: AsyncIterator[T] | None = None
        self._done = False
        self._pending = 0  # reads waiting on the source
        self._source_closed = False  # close() took the sources; once is enough
        self._iterator_open = False  # close() came while a read ran: the iterator is still to close

    def __aiter__(self) -> _AsyncTrackedEvents[T]:
        return self

    async def __anext__(self) -> T:
        if self._done:
            raise StopAsyncIteration
        if self._iterator is None:
            self._iterator = aiter(self._source)
        self._pending += 1
        try:
            event = await anext(self._iterator)
        except StopAsyncIteration:
            self._finish(None)
            raise
        except BaseException as exc:
            if not self._done:
                self._finish(exc)
            raise
        finally:
            self._pending -= 1
        # Closed while the read waited: pass the event on, but its turn has ended.
        if not self._done:
            _observe(self._tracker, event, lambda: not self._done)
        return event

    async def __aenter__(self) -> _AsyncTrackedEvents[T]:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Stops reading: ends tracking and closes the source, also before the first read."""
        if not self._done:
            self._finish(None)
        # Also after the source ended or failed: its own close may release resources.
        failure: Exception | None = None
        for source in _closables(self):
            try:
                await _aclose(source)
            except Exception as exc:  # the source's own cleanup failure is the caller's
                failure = failure or exc
        if failure is not None:
            raise failure

    def __del__(self) -> None:
        if not getattr(self, "_done", True):
            safe_call(self._finish, None)

    def _finish(self, error: BaseException | None) -> None:
        self._done = True
        if self._tracker is not None:
            safe_call(self._tracker.close, error)


def _closables(tracked: Any) -> list[Any]:
    """The sources a close call must close now, each at most once, the iterator first."""
    iterator = tracked._iterator
    sources: list[Any] = []
    if not tracked._source_closed:
        tracked._source_closed = True
        # A read still waiting runs the iterator, which cannot close then: closing an SDK stream ends
        # that read instead, and a later close call closes the iterator.
        if iterator is not None:
            if tracked._pending:
                tracked._iterator_open = True
            else:
                sources.append(iterator)
        if iterator is not tracked._source:
            sources.append(tracked._source)
    elif tracked._iterator_open and not tracked._pending:
        tracked._iterator_open = False
        sources.append(iterator)
    return sources


async def _aclose(source: Any) -> None:
    """Closes an async source: ``aclose()`` (async generators), else ``close()`` (SDK streams)."""
    close = getattr(source, "aclose", None) or getattr(source, "close", None)
    if not callable(close):
        return
    result = close()
    if inspect.isawaitable(result):
        await result


def track_session_events[T](
    events: Iterable[T],
    *,
    session: Any = None,
    model: str | None = None,
    agent_name: str | None = None,
    analytics: AnalyticsClient | None = None,
    interaction: Interaction | None = None,
    **interaction_kwargs: Any,
) -> Iterator[T]:
    """Pass a Claude Managed Agents session's events through unchanged, emitting the spec events.

    One ``ai_user_prompt_created`` and one ``ai_response_received`` per turn (a ``user.message`` until
    the session goes idle for any reason but ``requires_action``). Each ``span.model_request_end`` is
    one model call; built-in, MCP and custom tool calls are counted with their outcomes.

    Works on ``client.beta.sessions.events.stream()`` and on ``events.list()`` (or both, de-duplicated
    by event ID). Pass the ``session`` that ``sessions.create()`` returned: its agent's model prices
    the calls and its ID is the ``conversation_id``. Inside :func:`~rudderstack.ai.ai_interaction`
    it reports into that interaction. A stream that ends while the session waits on the app
    (``requires_action``) pauses the turn; a later stream of the same session in this process
    resumes it. Only the primary thread is recorded: subagent and workflow threads report their calls
    on their own streams. ``close()`` on the result (or ``contextlib.closing``) closes the source.

    Args:
        events: The session's event stream or event list.
        session: The session (``sessions.create()`` / ``retrieve()``), an SDK model or a dict.
        model: Model of the session's agent. Defaults to ``session.agent.model``.
        agent_name: ``agent_name`` of the calls and tools.
        analytics: RudderStack client used when no interaction or context names one.
        interaction: Report into this interaction instead of the active one.
        **interaction_kwargs: :func:`~rudderstack.ai.start_interaction` options (``user_id=``...).
    """
    return _TrackedEvents(
        events, _tracker(session, model, agent_name, analytics, interaction, interaction_kwargs)
    )


def atrack_session_events[T](
    events: AsyncIterable[T],
    *,
    session: Any = None,
    model: str | None = None,
    agent_name: str | None = None,
    analytics: AnalyticsClient | None = None,
    interaction: Interaction | None = None,
    **interaction_kwargs: Any,
) -> AsyncIterator[T]:
    """Async :func:`track_session_events`, for ``AsyncAnthropic`` streams and event lists."""
    return _AsyncTrackedEvents(
        events, _tracker(session, model, agent_name, analytics, interaction, interaction_kwargs)
    )
