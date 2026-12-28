"""Configuration, request-scoped context and the interaction accumulator.

One :class:`Interaction` is one user prompt and one final answer. Adapters report every
model call into the active interaction; it emits a response for each pause and one final answer.

Rule zero: nothing in here may break or slow down the customer's LLM call. Every
emission is wrapped in a catch-all and goes through the RudderStack client's queue.
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import contextvars
import functools
import inspect
import json
import logging
import math
import re
import sys
import threading
import time
import uuid
import weakref
from collections import Counter, OrderedDict, deque
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, fields, replace
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any, Literal, Protocol, TypeVar, cast, overload, runtime_checkable

from . import _classify, _debug
from ._bounded import BoundedDict, Limits, limits_of, set_limits
from ._bounded import limits as _limits
from ._call_content import (
    CallContent,
    _ArgumentSeeds,
    capture_call_content,
    holds_payload,
    trim_input_messages,
)
from ._callbacks import callback_sequence, caller, in_error_handler, sdk_callback, sdk_pricing
from ._capture import (
    NO_CAPTURE,
    CaptureContent,
    ResolvedCapture,
    capture_content_of,
    captures_field,
    resolve_capture,
)
from ._classify import Classifier
from ._cookies import CookieIdentity, CookieSource, cookie_header, read_identity, rudderstack_cookies
from ._errors import (
    OnError,
    RudderStackAIError,
    defer_reports,
    guard,
    guarded,
    report,
    report_sdk,
    set_handler,
)
from ._json_safe import Walked, app_map, client_safe
from ._pricing import (
    CostSource,
    CreditCall,
    CreditsFn,
    Price,
    credits_of,
    price_call,
    register_prices,
    round_cost,
    round_half_up,
    set_azure_deployment_models,
    validate_azure_deployment_models,
)
from ._providers import _same, canonical_model, normalize_service_tier, routed_model, router_vendor
from ._redact import mask_builtin
from ._sample import sample, sample_rates_of
from ._span import complete_wrapper_call
from ._span_call_rules import SpanCall, SpanSource, skipped_span_calls, valid_span_source
from ._version import __version__

logger = logging.getLogger("rudderstack.ai")

_PAUSE_PRICING_WAIT_S = 5.0
"""Private bound for pause waiting on pricing, in seconds."""

_STREAM_FINISH_WAIT_S = 5.0
"""Private bound for end and pause waiting on streams other threads are reporting, in seconds."""

SPEC_VERSION = "0.4.0"
"""Version of the AI events spec the emitted events follow."""

WRAPPER_NAME = "rudderstack-ai"
SYSTEM_ANONYMOUS_ID = "ai_system"
ACTION_TYPES = frozenset(
    {
        "feedback_given",
        "feedback_retracted",
        "feedback_dismissed",
        "copied_response",
        "shared",
        "exported",
        "reported",
        "regenerated",
        "accepted",
        "rejected",
        "edited",
        "reverted",
        "clicked_through",
    }
)

ResponseStatus = Literal["success", "error", "timeout", "cancelled", "paused", "incomplete", "blocked"]
PauseReason = Literal["approval", "human_input", "deferred_tool", "auth_required", "other"]
Surface = Literal[
    "web", "mobile", "slack", "teams", "email", "chatgpt_app", "claude_app", "ide", "api", "other"
]
AttachmentType = Literal["image", "audio", "video", "pdf", "file"]
Evaluator = Literal["model", "code", "human"]
Trigger = Literal["user", "system"]
ActionType = Literal[
    "feedback_given",
    "feedback_retracted",
    "feedback_dismissed",
    "copied_response",
    "shared",
    "exported",
    "reported",
    "regenerated",
    "accepted",
    "rejected",
    "edited",
    "reverted",
    "clicked_through",
]
Integration = Literal[
    "openai",
    "anthropic",
    "bedrock",
    "google-genai",
    "langchain",
    "claude-agent-sdk",
    "openai-agents",
    "litellm",
    "crewai",
    "mcp",
    "manual",
    "tracing",
]

_RESPONSE_STATUSES = frozenset(
    {"success", "error", "timeout", "cancelled", "paused", "incomplete", "blocked"}
)
BlockReason = Literal["guardrail", "policy", "unsupported", "skipped", "other"]
Confidence = Literal["low", "medium", "high"]
_BLOCK_REASONS = frozenset({"guardrail", "policy", "unsupported", "skipped", "other"})
_CONFIDENCES = frozenset({"low", "medium", "high"})
_PAUSE_REASONS = frozenset({"approval", "human_input", "deferred_tool", "auth_required", "other"})
_SURFACES = frozenset(
    {"web", "mobile", "slack", "teams", "email", "chatgpt_app", "claude_app", "ide", "api", "other"}
)
_ATTACHMENT_TYPES = ("image", "audio", "video", "pdf", "file")
_EVALUATORS = frozenset({"model", "code", "human"})
# error_types of a run stopped at a cap: its response_status is incomplete.
_CAP_ERRORS = frozenset({"length", "max_turns", "max_budget_usd"})
# A last call that finished like this decides the status, though the call itself succeeded (and is billed).
_FINISH_OUTCOMES: dict[str, tuple[ResponseStatus, str]] = {
    "length": ("incomplete", "length"),
    "max_tokens": ("incomplete", "length"),  # Anthropic, Claude Agent SDK: one value for the token cap
    "content_filter": ("error", "content_filter"),
}
EXPLANATION_CHARS = 280
MANUAL: Integration = "manual"  # integration tag when no adapter recorded anything

T = TypeVar("T")
_F = TypeVar("_F", bound=Callable[..., Any])


@runtime_checkable
class AnalyticsClient(Protocol):
    """Anything with the RudderStack Python SDK's ``track()``.

    Both the ``rudderstack.analytics`` module (configured as usual) and a
    ``rudderstack.analytics.client.Client`` instance qualify.
    """

    def track(self, *args: Any, **kwargs: Any) -> Any:
        """Queue one track call."""
        ...


class _OpenStream(Protocol):
    def finish_cancelled(self) -> None: ...


def _finish_streams(streams: list[_OpenStream], where: str, *, wait: bool = True) -> None:
    """Report open streams as cancelled, then wait (bounded; skipped without ``wait``) for any reporting."""
    # The ending thread may be inside another call's details (a wrapper ending its own interaction runs
    # the TTL sweep there): a stream reports with only its own.
    with call_details(None):
        for stream in streams:
            try:
                stream.finish_cancelled()
            except Exception as exc:
                report("internal", where, exc)
    if not wait:
        return
    deadline = time.monotonic() + _STREAM_FINISH_WAIT_S
    for stream in streams:
        wait_for_finish = getattr(stream, "wait_for_finish", None)
        if wait_for_finish is not None:
            try:
                wait_for_finish(max(0.0, deadline - time.monotonic()))
            except Exception as exc:
                report("internal", where, exc)


def _utf16_units(value: str) -> tuple[int, ...]:
    """Compare JavaScript code units, including unpaired surrogates, without encoding."""
    units: list[int] = []
    for char in value:
        point = ord(char)
        if point >= 0x10000:
            point -= 0x10000
            units.extend((0xD800 + (point >> 10), 0xDC00 + (point & 0x3FF)))
        else:
            units.append(point)
    return tuple(units)


def wrapper_context(integration: str | None, context: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Build the ``context`` of a track call, tagged for adoption measurement.

    ``context.library`` is left to the core SDK. An outer library's ``wrapperLibrary``
    is kept, nested inside ours.
    """
    out = app_map(context)
    tag: dict[str, Any] = {
        "name": WRAPPER_NAME,
        "version": __version__,
        "integration": integration or MANUAL,
        "specVersion": SPEC_VERSION,  # on our level only: an outer tag below is kept as given
    }
    if out.get("wrapperLibrary"):
        tag["wrapperLibrary"] = out["wrapperLibrary"]
    out["wrapperLibrary"] = tag
    return out


# --------------------------------------------------------------------------- configuration


@dataclass
class _Config:
    analytics: AnalyticsClient | None = None
    capture_content: bool | CaptureContent = False
    """As configured; resolve with ``resolve_capture``."""
    emit_spans: bool = False
    emit_llm_calls: bool = False
    emit_task_started: bool = False
    tool_breakdown: bool = False
    identity_from_cookies: bool = True
    default_prices: bool = True
    prefer_registered_prices: bool = False
    redact: Callable[[str], str] | bool = True
    tool_rules: dict[str, ToolRule] | None = None
    classifier: Classifier | None = None
    evaluator: _classify.EvaluateFn | None = None
    server_feedback: bool = True
    flush_on_exit: bool = True
    credits: CreditsFn | None = None
    sample_rates: dict[str, float] = field(default_factory=dict)

    @property
    def limits(self) -> Limits:
        return _limits()


@dataclass(frozen=True)
class ToolRule:
    """A declared tool event: calls of one tool become ``event`` (see ``configure(event_rules=...)``)."""

    event: str
    properties: Callable[[Any, Any], Mapping[str, Any] | None] | None = None
    when: Callable[[Any, Any], Any] | None = None


_RULE_KEYS = frozenset({"event", "properties", "when"})


def _tool_rules(event_rules: Mapping[str, Any] | None) -> dict[str, ToolRule] | None:
    """Validate ``event_rules``; a bad rule raises here, at configure time, not at the first tool call."""
    if event_rules is None:
        return None
    if not isinstance(event_rules, Mapping) or set(event_rules) - {"tools"}:
        raise ValueError('event_rules takes {"tools": {tool_name: rule}}')
    tools = event_rules.get("tools") or {}
    if not isinstance(tools, Mapping):
        raise TypeError("event_rules['tools'] must be a mapping of tool name to rule")
    out: dict[str, ToolRule] = {}
    for name, rule in tools.items():
        if isinstance(rule, str):
            rule = ToolRule(rule)
        elif isinstance(rule, Mapping):
            if set(rule) - _RULE_KEYS:
                raise ValueError(f"tool rule {name!r}: unknown keys {sorted(set(rule) - _RULE_KEYS)}")
            rule = ToolRule(rule.get("event"), rule.get("properties"), rule.get("when"))  # type: ignore[arg-type]
        elif not isinstance(rule, ToolRule):
            raise TypeError(f"tool rule {name!r} must be an event name, a mapping or a ToolRule")
        if not isinstance(rule.event, str) or not rule.event.strip():
            raise ValueError(f"tool rule {name!r} needs an event name")
        if rule.event.startswith(("ai_", "mcp_")):
            raise ValueError(
                f"tool rule {name!r}: event names starting with ai_ or mcp_ are reserved for the spec"
            )
        for key in ("properties", "when"):
            if getattr(rule, key) is not None and not callable(getattr(rule, key)):
                raise TypeError(f"tool rule {name!r}: {key} must be callable")
        out[str(name)] = rule
    return out or None


_config = _Config()


class _Unset:
    def __repr__(self) -> str:
        return "<unset>"


_UNSET: Any = _Unset()


def configure(
    *,
    analytics: AnalyticsClient | None = _UNSET,
    prices: Mapping[str, Mapping[str, Any] | Price] | None = None,
    default_prices: bool | None = _UNSET,
    prefer_registered_prices: bool | None = _UNSET,
    credits: CreditsFn | None = _UNSET,
    azure_deployment_models: Mapping[str, str] | None = _UNSET,
    capture_content: bool | CaptureContent = _UNSET,
    emit_spans: bool = _UNSET,
    emit_llm_calls: bool = _UNSET,
    emit_task_started: bool = _UNSET,
    tool_breakdown: bool = _UNSET,
    identity_from_cookies: bool = _UNSET,
    redact: Callable[[str], str] | bool | None = _UNSET,
    event_rules: Mapping[str, Any] | None = _UNSET,
    classifier: Classifier | Mapping[str, Any] | None = _UNSET,
    evaluator: _classify.EvaluateFn | None = _UNSET,
    server_feedback: bool = _UNSET,
    on_error: OnError | None = _UNSET,
    limits: Limits | Mapping[str, Any] | None = _UNSET,
    flush_on_exit: bool = _UNSET,
    sample_rates: Mapping[str, float] | None = _UNSET,
) -> None:
    """Set process-wide defaults. Only the arguments you pass change.

    Args:
        analytics: Your existing RudderStack client (the ``rudderstack.analytics`` module or a
            ``Client``). The global fallback: a client passed to an interaction, context or
            adapter wins over it. Pass ``None`` to clear it.
        credits: Price successful calls in app credits after USD pricing; None clears the hook.
            Must be side-effect free and idempotent: re-entrant enrichment inside the hook or
            concurrent enrichment from another thread can change usage/pricing metadata and run
            it more than once per call. Each unsettled pricing episode has 3 attempts; a twin
            shares that budget only if it merges before the episode settles.
            If the latest basis cannot be priced within that budget, credits are omitted and on_error
            receives kind ``credits_unstable``, where ``credits``.
        prices: ``{model: {"input_per_mtok": ..., "output_per_mtok": ..., "cached_input_per_mtok": ...,
            "cache_write_per_mtok": ..., "provider": ...}}``, added to the registry and used before defaults.
        default_prices: Use bundled list prices when no registered price matches. On by default;
            ``None`` restores the default.
        prefer_registered_prices: Use a matching registered price over a reported cost when token
            usage is known. Off by default; ``None`` restores the default.
        azure_deployment_models: ``{deployment_name: model}`` for Azure OpenAI deployments, whose names
            are arbitrary: a call with provider ``azure.ai.openai`` and that deployment as its model is
            priced as ``model``. Events keep the deployment name. Replaces the previous mapping;
            ``None`` or ``{}`` clears it. :func:`clear_prices` leaves it in place.
        capture_content: Send agent and user text: ``True`` for every kind, or per kind
            (``{"default": False, "call_reason": True}``; see :class:`CaptureContent`). Off by default:
            treat it as personal data. Masking and length caps always apply.
        emit_spans: Send wrapper and manual ``ai_otel_span`` events. Off by default.
        emit_llm_calls: Also send one ``ai_llm_response_received`` per model call. Off by default.
            Retained, timed span or unknown-usage reports wait for a twin or End/Pause, so the
            event includes merged usage and cost. Later call events wait behind them to keep
            call order; otherwise known wrapper reports emit immediately.
        emit_task_started: Also send ``ai_task_started`` when an :func:`ai_task` run starts (never when
            it resumes), so runs still in flight or abandoned show up. Off by default.
        tool_breakdown: Add ``tool_breakdown`` (calls, errors and durations per agent, MCP server,
            tool and parent tool) to ``ai_response_received``. Off by default.
        identity_from_cookies: Read ``anonymousId``, ``context.sessionId`` and a fallback ``userId``
            from the RudderStack JavaScript SDK's cookies on a request. On by default.
        redact: Masking of the opt-in text fields (prompt, response and feedback text). By default
            emails, phone numbers, payment cards, IP addresses and API keys or tokens are replaced
            with ``[email]``, ``[phone]``, ``[card]``, ``[ip]`` and ``[secret]``. A callable
            ``(text) -> str`` runs after them (e.g. NER-based masking of names); when it raises,
            the field is dropped. ``False`` turns masking off; ``None`` restores the default.
        event_rules: Declared tool events, ``{"tools": {tool_name: rule}}``. A rule is an event name
            (``"memory_captured"``) or ``{"event": ..., "properties": fn, "when": fn}``, where
            ``properties(args, result)`` returns the event's custom properties and ``when(args, result)``
            filters calls. Every call of the tool sends the event once, when its result is known or
            when the interaction ends. Names starting with ``ai_`` or ``mcp_`` are reserved. ``None``
            clears them.
        classifier: Intent classification: a :class:`Classifier` or a mapping with ``client``, ``model``,
            ``intents`` and optional ``outcomes``, ``intent_summary`` and ``timeout_ms``; or with your own
            ``classify`` function (``(turn) -> {"intent", "outcome", "intent_summary"?}``, sync or async)
            and optional ``intents``, ``outcomes`` and ``timeout_ms``. Each explicit interaction
            (:func:`ai_interaction`, :func:`start_interaction`; an ``ai_task`` only when it opts in) that
            succeeds is labelled in the background and sends one ``ai_interaction_classified``. An invalid
            value logs a warning and leaves classification off. ``None`` turns it off.
        evaluator: Production evaluation: your function ``(turn) -> score | [score, ...] | None``, sync or
            async, given an :class:`EvaluationTurn`. A score is a mapping with ``evaluation_name``,
            ``evaluator`` (``model``, ``code`` or ``human``), ``score_value`` and/or ``score_label``, and
            optional ``sampled`` and ``explanation``. Every answer that succeeds is scored in the background
            after it is sent, one ``ai_interaction_scored`` per score; an invalid score is dropped with a
            warning. Its own model calls are never tracked. ``None`` turns it off.
        server_feedback: Send ``ai_user_action`` from :func:`track_action`. ``False`` when the browser
            sends its own copy (``source: client``) and you want no server copy. On by default.
        on_error: Told about every failure the SDK contained (it never raises into your code), as
            ``(error, {"kind", "where"})``; at most one call per kind per minute, and one that raises is
            ignored. Without it, the SDK logs one warning per kind, never the error's message. ``None``
            restores the warnings.
        limits: Memory limits, a :class:`Limits` or a mapping of some of its fields merged into the
            current ones; ``None`` restores the defaults (10,000 open interactions, a 1 h interaction TTL,
            1,000 stored calls per interaction, 10,000 entries per integration map). Reaching one is
            reported as ``limit_reached``.
        flush_on_exit: On by default: at interpreter exit (``atexit``), when events were sent since the last
            flush, flush for at most 2 s, so a script that just ends still delivers. No signal handlers:
            call :func:`shutdown` from your own SIGTERM handler.
        sample_rates: Share of each event to send, by event name, from 0 to 1:
            ``{"ai_llm_response_received": 0.1, "mcp_tool_called": 0.05}``. The draw is keyed on
            ``interaction_id``, so the sampled events of one interaction are kept or dropped together (at
            random for events without one); kept events carry ``sample_rate``. Events not listed are all
            sent: leave ``ai_response_received`` out, as cost totals need every answer. Replaces the previous
            rates; ``None`` clears them.

    Raises:
        TypeError: ``redact``, ``azure_deployment_models``, ``evaluator``, ``on_error``, ``limits``,
            ``sample_rates`` or a tool rule has the wrong type, a limit is not a positive integer, or a
            ``capture_content`` mapping has an unknown key or a non-boolean value.
        ValueError: A tool rule is invalid, e.g. its event name starts with ``ai_`` or ``mcp_``, or a sample
            rate is outside 0 to 1 or has an empty event name.
    """
    if credits is not _UNSET and credits is not None and not callable(credits):
        raise TypeError("credits must be a function (call) -> amount or None")
    deployments = (
        validate_azure_deployment_models(azure_deployment_models)
        if azure_deployment_models is not _UNSET
        else None
    )
    rules = _tool_rules(event_rules) if event_rules is not _UNSET else None
    new_limits = limits_of(limits) if limits is not _UNSET else None
    new_sample_rates = sample_rates_of(sample_rates) if sample_rates is not _UNSET else None
    policy = capture_content_of(capture_content) if capture_content is not _UNSET else None
    if evaluator is not _UNSET and evaluator is not None and not callable(evaluator):
        raise TypeError("evaluator must be a function (turn) -> score(s)")
    if redact is not _UNSET and not (redact is None or isinstance(redact, bool) or callable(redact)):
        raise TypeError("redact must be a callable, a bool or None")
    if on_error is not _UNSET and on_error is not None and not callable(on_error):
        raise TypeError("on_error must be a function (error, info) -> None")
    if on_error is not _UNSET:
        set_handler(on_error)
    if new_limits is not None:
        set_limits(new_limits)
    if analytics is not _UNSET:
        _config.analytics = analytics
        note_client(analytics)
        _emit_warnings.clear()
    if credits is not _UNSET:
        _config.credits = credits
    if prices:
        register_prices(prices)
    if default_prices is not _UNSET:
        _config.default_prices = True if default_prices is None else default_prices
    if prefer_registered_prices is not _UNSET:
        _config.prefer_registered_prices = (
            False if prefer_registered_prices is None else prefer_registered_prices
        )
    if deployments is not None:
        set_azure_deployment_models(deployments)
    if capture_content is not _UNSET:
        _config.capture_content = False if policy is None else policy
    if emit_spans is not _UNSET:
        _config.emit_spans = bool(emit_spans)
    if emit_llm_calls is not _UNSET:
        _config.emit_llm_calls = bool(emit_llm_calls)
    if emit_task_started is not _UNSET:
        _config.emit_task_started = bool(emit_task_started)
    if tool_breakdown is not _UNSET:
        _config.tool_breakdown = bool(tool_breakdown)
    if identity_from_cookies is not _UNSET:
        _config.identity_from_cookies = bool(identity_from_cookies)
    if redact is not _UNSET:
        _config.redact = True if redact is None else redact
    if event_rules is not _UNSET:
        _config.tool_rules = rules
    if classifier is not _UNSET:
        _classify.reset_warnings()
        try:
            _config.classifier = _classify.classifier_from(classifier)
        except (ValueError, TypeError) as exc:
            _config.classifier = None
            logger.warning(
                "rudderstack.ai: classifier %s; intent classification is off",
                _debug.exception_type_name(type(exc)),
            )
    if evaluator is not _UNSET:
        _config.evaluator = evaluator
    if server_feedback is not _UNSET:
        _config.server_feedback = bool(server_feedback)
    if flush_on_exit is not _UNSET:
        _config.flush_on_exit = True if flush_on_exit is None else bool(flush_on_exit)
    if new_sample_rates is not None:
        _config.sample_rates = new_sample_rates


def flush(timeout: float | None = None) -> bool:
    """Wait for pending classifications and evaluations, then drain every RudderStack client the SDK used.

    That is the :func:`configure` client and any client passed to :func:`ai_context`, an interaction, a
    wrapper or tracing; each is flushed until its queue is empty. Call it before a script, worker or
    serverless handler exits. Inside an event loop, use :func:`aflush`. Does not end open interactions
    (see :func:`shutdown`). Never raises.

    Args:
        timeout: One deadline in seconds for the classifications and every client together (default
            :data:`CLIENT_FLUSH_TIMEOUT`, 10 s). Work still running then goes on in the background.

    Returns:
        ``True`` when everything finished in time and no client's ``flush()`` raised. ``False`` otherwise:
        a timeout is reported as ``flush_timeout``; a client's ``flush()`` error is passed, unchanged, to
        ``on_error`` as ``flush_failed`` (once per minute; a warning without ``on_error``), because your own
        later ``flush()`` then finds an empty queue and could not report it.
    """
    try:
        seconds = _seconds(timeout, CLIENT_FLUSH_TIMEOUT)
        deadline = time.monotonic() + seconds
        from .mcp import _drain_held_captures

        _drain_held_captures(orphaned_only=True)
        _mark_flushed()
        from ._span import finish_pending_wrappers

        settled = (
            _finish_by_deadline(functools.partial(finish_pending_wrappers, wait=True), deadline)
            if _config.emit_spans
            else True
        )
        done = _classify.wait(
            min(max(0, deadline - time.monotonic()), _default_wait())
        )  # later results are dropped anyway
        failures = _Failures("flush")
        drained = _drain_clients(remembered_clients(), deadline, failures)
        in_time = _flushed(drained and done and settled, seconds)
        return failures.finish() and in_time  # both reported, whichever happened
    except Exception as exc:
        report("internal", "flush", exc)
        return False


async def aflush(timeout: float | None = None) -> bool:  # noqa: ASYNC109 - same signature as flush()
    """Async :func:`flush`: await pending classifications, then drain every client, within one deadline."""
    try:
        seconds = _seconds(timeout, CLIENT_FLUSH_TIMEOUT)
        deadline = time.monotonic() + seconds
        from .mcp import _drain_held_captures

        _drain_held_captures(orphaned_only=True)
        _mark_flushed()
        from ._span import finish_pending_wrappers

        settled = (
            await asyncio.to_thread(
                _finish_by_deadline, functools.partial(finish_pending_wrappers, wait=True), deadline
            )
            if _config.emit_spans
            else True
        )
        done = await _classify.await_pending(min(max(0, deadline - time.monotonic()), _default_wait()))
        failures = _Failures("flush")
        try:
            drained = await asyncio.to_thread(_drain_clients, remembered_clients(), deadline, failures)
        except BaseException:  # cancelled: still pass on errors collected so far, and later ones as they come
            failures.finish()
            raise
        in_time = _flushed(drained and done and settled, seconds)
        return failures.finish() and in_time  # both reported, whichever happened
    except Exception as exc:
        report("internal", "flush", exc)
        return False


def shutdown(timeout: float | None = None) -> bool:
    """For a process about to stop (e.g. a SIGTERM handler): end open interactions, then :func:`flush`.

    From then on no new classification or evaluation starts; events are still tracked. Every open
    interaction is ended as ``response_status: incomplete`` with ``end_reason: shutdown``; its own end
    afterwards sends nothing. Never closes your RudderStack client, never raises, and is safe to call more
    than once. Inside an event loop, use :func:`ashutdown`.

    Args:
        timeout: One deadline in seconds for the flush (default 10 s).

    Returns:
        What :func:`flush` returns.
    """
    if _config.emit_spans:
        seconds = _seconds(timeout, CLIENT_FLUSH_TIMEOUT)
        deadline = time.monotonic() + seconds
        ended = _finish_by_deadline(_end_open_interactions, deadline)
        drained = flush(max(0, deadline - time.monotonic()))
        return ended and drained
    _end_open_interactions()
    return flush(timeout)


async def ashutdown(timeout: float | None = None) -> bool:  # noqa: ASYNC109 - same signature as shutdown()
    """Async :func:`shutdown`: end open interactions, then :func:`aflush`."""
    if _config.emit_spans:
        seconds = _seconds(timeout, CLIENT_FLUSH_TIMEOUT)
        deadline = time.monotonic() + seconds
        ended = await asyncio.to_thread(_finish_by_deadline, _end_open_interactions, deadline)
        drained = await aflush(max(0, deadline - time.monotonic()))
        return ended and drained
    _end_open_interactions()
    return await aflush(timeout)


def _finish_by_deadline(work: Callable[[], None], deadline: float) -> bool:
    """Hand off SDK completion so a blocking analytics enqueue cannot consume the deadline."""
    context = contextvars.copy_context()
    worker = _flush_in_thread(lambda: context.run(work))
    worker.join(max(0, deadline - time.monotonic()))
    return not worker.is_alive()


def _end_open_interactions() -> None:
    from .mcp import _drain_held_captures

    try:
        _drain_held_captures()
    except Exception as exc:
        report("internal", "shutdown", exc)
    _classify.stopped = True
    with _registry_lock:
        interactions = list(_open_interactions.values())
    for interaction in interactions:
        if not interaction.ended:
            try:
                interaction._end_by_sdk("shutdown")
            except Exception as exc:
                report("internal", "shutdown", exc)


def _seconds(timeout: Any, default: float) -> float:
    """A valid timeout in seconds, else ``default``."""
    ok = isinstance(timeout, int | float) and not isinstance(timeout, bool) and math.isfinite(timeout)
    return float(timeout) if ok and timeout >= 0 else default


def _task_flush_timeout(seconds: float) -> None:
    report_sdk(
        "flush_timeout", "ai_task", f"ai_task's flush did not finish within {seconds:g} s; not waiting"
    )


class _Failures:
    """Collect flush errors; report late failures from the worker after collection closes."""

    def __init__(self, where: str) -> None:
        self.where = where
        self._items: list[BaseException] = []
        self._closed = False
        self._lock = threading.Lock()

    def add(self, error: BaseException) -> None:
        with self._lock:
            if not self._closed:
                self._items.append(error)
                return
        report("flush_failed", self.where, error)

    def finish(self) -> bool:
        """Stop collecting and report the first error collected; ``False`` when there was one.

        Detach the collected errors before reporting; callbacks can re-enter the collector.
        """
        with self._lock:
            self._closed = True
            failures, self._items = self._items, []
        return _no_failure(failures, self.where)


def _no_failure(failures: list[BaseException], where: str) -> bool:
    """Hand the first error a client's ``flush()`` raised to ``on_error``; ``False`` when there was one.

    The SDK's flush already sent (or dropped) what the client held, so the app's own later ``flush()`` finds
    an empty queue: without this, the client's error would be lost to the app.
    """
    if not failures:
        return True
    report("flush_failed", where, failures[0])
    return False


def _flushed(ok: bool, seconds: float) -> bool:
    if not ok:
        report_sdk(
            "flush_timeout",
            "flush",
            f"flush did not finish within {seconds:g} s; events still queued are sent later",
        )
    return ok


def _running_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _default_wait() -> float:
    """The classifier's timeout plus one second, in seconds."""
    classifier = _config.classifier
    timeout = classifier.timeout_ms if classifier is not None else _classify.DEFAULT_TIMEOUT_MS
    if _config.evaluator is not None:
        timeout = max(timeout, _classify.EVALUATE_TIMEOUT_MS)
    return timeout / 1000 + 1


# Remember clients for flush, weakly when possible; re-note evicted clients on use.
_clients: BoundedDict[int, Callable[[], Any]] = BoundedDict("clients")
_clients_lock = threading.Lock()


def note_client(analytics: Any) -> None:
    """Remember a RudderStack client for :func:`flush` (internal)."""
    if analytics is None:
        return
    with _clients_lock:
        ref = _clients.get(id(analytics))
        if ref is not None and ref() is analytics:
            return
        if len(_clients) >= _limits().max_map_entries:  # forget collected clients before evicting live ones
            for key in [k for k, r in _clients.items() if r() is None]:
                del _clients[key]
        client_ref: Callable[[], Any]
        try:
            client_ref = weakref.ref(analytics)
        except TypeError:
            client_ref = functools.partial(lambda client: client, analytics)
        cap = _clients.set_silent(id(analytics), client_ref)
    _clients.report_eviction(cap)
    _arm_exit_flush()


def remembered_clients() -> list[Any]:
    """The clients :func:`flush` flushes, oldest first (internal)."""
    with _clients_lock:
        return [c for c in (ref() for ref in _clients.values()) if c is not None]


# Longest wait for client flushes, in seconds. rudder-sdk-python's flush() waits for its queue with no
# overall limit, so a hung data plane would never let flush() / ai_task return; the flush itself goes on.
CLIENT_FLUSH_TIMEOUT = 10.0


def _flush_in_thread(
    client_flush: Callable[[], Any], on_done: Callable[[Any], None] | None = None
) -> threading.Thread:
    """Run a client's ``flush()`` on a daemon thread, so waiting for it can stop at a deadline."""

    def run() -> None:
        result = None
        try:
            result = client_flush()
        except Exception as exc:
            logger.debug("rudderstack.ai: flush failed (%s)", type(exc).__name__)
        if on_done is not None:
            on_done(result)

    worker = threading.Thread(target=run, name="rudderstack-ai-flush", daemon=True)
    worker.start()
    return worker


TASK_FLUSH_TIMEOUT = 2.0
"""Longest an :func:`ai_task` waits on its classification and client flush together, in seconds."""

EXIT_FLUSH_TIMEOUT = 2.0
"""Longest the exit flush (``flush_on_exit``) delays the process exit, in seconds."""

_RETRY_DELAY = 0.05  # pause before flushing again when a flush left the queue as it was


def _queued(client: Any) -> int | None:
    """Events a client still holds: its queue's unfinished items, when it has a queue."""
    q = getattr(client, "queue", None)
    unfinished = getattr(q, "unfinished_tasks", None)
    if isinstance(unfinished, int):
        return unfinished
    if isinstance(q, list):
        return len(q)
    return None


def _upload_stopped(client: Any) -> bool:
    """rudder-sdk-python with events queued but no live upload thread (a forked child): it never drains."""
    consumers = getattr(client, "consumers", None)
    if not isinstance(consumers, list) or any(getattr(c, "is_alive", lambda: True)() for c in consumers):
        return False
    return bool(_queued(client))


def _drain_client(client: Any, deadline: float, failures: _Failures | None = None) -> bool | Awaitable[Any]:
    """Flush ``client`` until its queue is empty, by ``deadline`` (``time.monotonic()``).

    Each ``flush()`` runs on a daemon thread, so a hung data plane can't hold the caller past the deadline
    (the flush itself goes on). ``False`` when the deadline came first; an async ``flush()``'s awaitable
    is returned for the caller to await or drop. A ``flush()`` that raises ends the drain; its error goes to
    ``failures`` (see :class:`_Failures`), reported as ``flush_failed`` even when raised after the deadline.
    """
    client_flush = getattr(client, "flush", None)
    if not callable(client_flush):
        return True
    raised: list[BaseException] = []

    def attempt() -> Any:
        try:
            return client_flush()
        except Exception as exc:
            if failures is not None:  # before the marker, so a finished drain has its failure collected
                failures.add(exc)
            raised.append(exc)
            raise

    while True:
        if _upload_stopped(client):
            return False
        before = _queued(client)
        result: list[Any] = []
        worker = _flush_in_thread(attempt, result.append)
        worker.join(max(0.0, deadline - time.monotonic()))
        if worker.is_alive() and not raised:
            return False
        if raised:
            return True
        if result and inspect.isawaitable(result[0]):
            return result[0]
        left = _queued(client)
        if not left:
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        if before is not None and left >= before:
            time.sleep(min(_RETRY_DELAY, remaining))


def _drop_awaitable(pending: Awaitable[Any]) -> None:
    if inspect.iscoroutine(pending):
        pending.close()
    _warn_emit("async_flush", "the client's flush() is async; use `async with ai_task(...)` or aflush()")


def _drain_sync(client: Any, deadline: float, failures: _Failures | None = None) -> bool:
    """:func:`_drain_client` where nothing can be awaited."""
    drained = _drain_client(client, deadline, failures)
    if isinstance(drained, bool):
        return drained
    _drop_awaitable(drained)
    return True


def _drain_clients(clients: list[Any], deadline: float, failures: _Failures | None = None) -> bool:
    """Drain every client at once, by one deadline; ``False`` when one did not finish."""
    results: list[bool] = []
    workers = [
        threading.Thread(
            target=lambda c=c: results.append(_drain_sync(c, deadline, failures)),
            name="rudderstack-ai-drain",
            daemon=True,
        )
        for c in clients
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(max(0.0, deadline - time.monotonic()))
    return len(results) == len(workers) and all(results)


_unflushed = False  # events were sent since the last flush: the exit flush has something to do


def _mark_flushed() -> None:
    global _unflushed
    _unflushed = False


def _exit_flush() -> None:
    """``atexit``: flush for at most :data:`EXIT_FLUSH_TIMEOUT` when events were sent since the last flush."""
    if not _config.flush_on_exit:
        return
    try:
        from .mcp import _drain_held_captures

        _drain_held_captures()
        if _unflushed:
            flush(EXIT_FLUSH_TIMEOUT)
    except Exception as exc:
        report("internal", "flush_on_exit", exc)


def _arm_exit_flush() -> None:
    """Register the exit flush again, so it runs before the ``atexit`` join of every client noted so far.

    ``atexit`` runs handlers last-registered first; rudder-sdk-python registers its consumer join when the
    client is created, and that join stops uploading after the current batch.
    """
    atexit.unregister(_exit_flush)
    atexit.register(_exit_flush)


_suppressed: contextvars.ContextVar[bool] = contextvars.ContextVar("rudderstack_ai_suppressed", default=False)


def tracking_suppressed() -> bool:
    """Whether the current code runs inside :func:`suppress_tracking` (internal)."""
    return _suppressed.get()


@contextlib.contextmanager
def suppress_tracking() -> Iterator[None]:
    """Track no model call inside the block (the classifier's own calls)."""
    token = _suppressed.set(True)
    try:
        yield
    finally:
        _suppressed.reset(token)


def mask_text(text: str) -> str | None:
    """Mask text with the built-in patterns used to mask captured text.

    Emails, phone numbers, cards, IPs, SSNs, IBANs and secrets become ``[email]``,
    ``[phone]``, ``[card]``, ``[ip]``, ``[ssn]``, ``[iban]`` and ``[secret]``. Use it
    on free text you send yourself, such as what a :class:`ToolRule`'s ``properties``
    returns: the SDK sends those properties as returned. It ignores
    ``configure(redact=...)`` and the redact hooks. Returns ``None`` when the text
    is over 32,000 code points: do not send it.
    """
    return mask_builtin(text)


def redact_text(text: str) -> str | None:
    """Mask one opt-in text field per ``configure(redact=...)``; ``None`` means drop the field."""
    redact = _config.redact
    if redact is False:
        return text
    masked = mask_builtin(text)
    if redact is True or masked is None:  # None: too long to mask, so withheld
        return masked
    try:
        result: Any = redact(masked)
    except Exception as exc:
        report("user_callback", "redact", exc)
        return None
    if isinstance(result, str):
        return result
    report_sdk("user_callback", "redact", "your redact function returned a non-string; the field was dropped")
    return None


_emit_warnings: set[str] = set()


def _warn_emit(kind: str, message: str, *args: Any) -> None:
    """A delivery problem: a WARNING the first time (per configure), then DEBUG."""
    level = logging.DEBUG if kind in _emit_warnings else logging.WARNING
    _emit_warnings.add(kind)
    logger.log(level, "rudderstack.ai: " + message, *args)


MAX_PROPERTIES_BYTES = 30_000
"""Byte budget for an event's serialized ``properties``, leaving the rest of the message (identity, context,
timestamps) about 2.7 KB. Identical in the Node.js SDK."""

MAX_MESSAGE_BYTES = 32 * 1024 - 512
"""32 KiB is the Node.js and Go clients' per-message limit, applied here so every SDK sends the same content.
Measured as Node does (compact UTF-8 JSON); 512 bytes are kept for the fields rudder-sdk-python adds after us
(type, messageId, timestamp, channel, integrations, context.library: about 220 bytes)."""


def _sized_form(value: Any) -> Any:
    """Built-in bytes, Decimal and set as the client sends them (no app code runs); ``str()`` for the rest."""
    if type(value) in (bytes, bytearray):
        try:
            return value.decode()
        except UnicodeDecodeError:
            pass
    if type(value) is Decimal:
        return float(value)
    if type(value) is set:
        return list(value)  # the client sends a list, its items sized as above
    return str(value)


def _properties_bytes(properties: Mapping[str, Any]) -> int:
    try:
        # backslashreplace: a lone surrogate counts as its 6-byte escape, as in Node, instead of raising
        dumped = json.dumps(properties, ensure_ascii=False, separators=(",", ":"), default=_sized_form)
        return len(dumped.encode(errors="backslashreplace"))
    except (TypeError, ValueError):
        return 0  # not serializable here (a cycle): left to the client, as before


def fit_properties(
    event: str, properties: dict[str, Any], budget: int = MAX_PROPERTIES_BYTES, *, warn: bool = True
) -> dict[str, Any]:
    """``properties`` within ``budget`` bytes, :data:`MAX_PROPERTIES_BYTES` by default (internal).

    An oversized event keeps its metrics rather than being dropped whole: a call's ``input_messages``
    shrink first (oldest after the system prompt, then the longest strings), then captured text goes
    (``output_text``, ``output_tool_calls``, ``response_text``, ``prompt_text``, an elicitation's
    ``requested_fields``, ``action_details.feedback_text``), then ``tool_breakdown`` and
    ``usage_breakdown`` entries from the end.
    """
    if _properties_bytes(properties) <= budget:
        return properties
    p = dict(properties)

    def fits() -> bool:
        return _properties_bytes(p) <= budget

    def trimmed() -> dict[str, Any]:
        # A smaller budget is the room the rest of the message leaves: the limit hit is the message's.
        if not warn:
            pass
        elif budget == MAX_PROPERTIES_BYTES:
            _warn_emit("event_too_large", "%s was over %d bytes; trimmed it", event, budget)
        else:
            _warn_emit("event_too_large", "%s was over 32 KiB; trimmed it", event)
        return p

    if isinstance(p.get("input_messages"), list):
        # Output that overflows on its own goes first, so the input is not shortened for nothing.
        rest = {k: v for k, v in p.items() if k != "input_messages"}
        for key in ("output_text", "output_tool_calls"):
            if _properties_bytes(rest) <= budget:
                break
            rest.pop(key, None)
            p.pop(key, None)
        if fits():
            return trimmed()
        # Oldest messages after the system prompt go first, then the longest strings are shortened.
        p["input_truncated"] = True
        fitted = trim_input_messages(p["input_messages"], _properties_bytes(p) - budget)
        if fitted is not None:
            p["input_messages"] = fitted
        else:
            del p["input_messages"]
            del p["input_truncated"]
        if fits():
            return trimmed()
    text = ("output_text", "output_tool_calls", "response_text", "prompt_text")
    # Only the SDK's own requested_fields: an app's custom property of that name stays.
    for key in (*text, "requested_fields") if event == "mcp_elicitation_completed" else text:
        if key in p:
            del p[key]
            if fits():
                return trimmed()
    details = p.get("action_details")
    if isinstance(details, Mapping) and "feedback_text" in details:
        p["action_details"] = {k: v for k, v in details.items() if k != "feedback_text"}
        if fits():
            return trimmed()
    for key in ("tool_breakdown", "usage_breakdown"):
        entries = p.get(key)
        if not isinstance(entries, list):
            continue
        kept = list(entries)
        p[key] = kept
        while kept and not fits():
            kept.pop()
        if not kept:
            del p[key]
        if fits():
            return trimmed()
    return trimmed()


def _client_form(value: Any) -> Any:
    """What rudder-sdk-python sends for a value ``client_safe`` leaves in place; anything else raises."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, (set, frozenset)):
        return list(value)
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8")
    raise TypeError(type(value).__name__)


def _message_bytes(message: Mapping[str, Any]) -> int:
    dumped = json.dumps(message, ensure_ascii=False, separators=(",", ":"), default=_client_form)
    return len(dumped.encode(errors="backslashreplace"))  # a lone surrogate counts as its escape, as in Node


def fit_message(event: str, message: dict[str, Any], properties_fit: bool, integration: str | None) -> bool:
    """Keep ``message`` under :data:`MAX_MESSAGE_BYTES` (internal), as Node.js does.

    ``properties`` shrink into the room the rest leaves, then the app's ``context`` goes (our
    ``wrapperLibrary`` stays), then an outer ``wrapperLibrary`` nested in ours, else the event is dropped
    (``False``). A message that can't be measured is left to the client, as before; one known to be over
    whose trimming fails is dropped.
    """
    properties, context = message["properties"], message["context"]
    try:
        rest = _message_bytes({**message, "properties": {}}) - 2
        # The common case: properties within their own budget leave room, with no second serialization.
        if properties_fit and rest + MAX_PROPERTIES_BYTES < MAX_MESSAGE_BYTES:
            return True
        if _message_bytes(message) < MAX_MESSAGE_BYTES:
            return True
    except (TypeError, ValueError, RecursionError):
        return True
    try:
        message["properties"] = fit_properties(event, properties, MAX_MESSAGE_BYTES - 1 - rest)
        if _message_bytes(message) < MAX_MESSAGE_BYTES:
            return True
        # The context's room may fit what was trimmed for it.
        for fallback in ({"wrapperLibrary": context["wrapperLibrary"]}, wrapper_context(integration)):
            message["context"] = fallback
            message["properties"] = properties
            rest = _message_bytes({**message, "properties": {}}) - 2
            message["properties"] = fit_properties(event, properties, MAX_MESSAGE_BYTES - 1 - rest)
            if _message_bytes(message) < MAX_MESSAGE_BYTES:
                return True
    except (TypeError, ValueError, RecursionError):
        pass  # trimming failed on a message known to be over: dropped, never sent oversized
    _warn_emit("event_dropped_too_large", "%s was over 32 KiB after trimming; dropped it", event)
    return False


def fit_tool_event_properties(
    event: str, properties: dict[str, Any], custom: Iterable[str]
) -> dict[str, Any]:
    """Drop rule properties, as on callback failure, when the stamped event exceeds its byte budget."""
    properties = {k: v for k, v in properties.items() if k != "sample_rate"}
    rate = _config.sample_rates.get(event)
    if rate is not None and 0 < rate < 1:
        properties["sample_rate"] = rate
    if _properties_bytes(properties) <= MAX_PROPERTIES_BYTES:
        return properties
    p = {k: v for k, v in properties.items() if k not in set(custom) or k == "sample_rate"}
    _warn_emit(
        "tool_event_too_large",
        "%s was over %d bytes; sent without its properties() output",
        event,
        MAX_PROPERTIES_BYTES,
    )
    return p


def fit_response_properties(properties: dict[str, Any], custom: Iterable[str]) -> dict[str, Any]:
    """Trim a sampling-stamped response; over budget, discard only app extras."""
    stamped = {k: v for k, v in properties.items() if k != "sample_rate"}
    rate = _config.sample_rates.get("ai_response_received")
    if rate is not None and 0 < rate < 1:
        stamped["sample_rate"] = rate
    fitted = fit_properties("ai_response_received", stamped)
    if _properties_bytes(fitted) <= MAX_PROPERTIES_BYTES:
        return fitted
    return {k: v for k, v in fitted.items() if k not in set(custom) or k == "sample_rate"}


def report_if_refused(queued: Any) -> bool:
    """Report an event the client refused (rudder-sdk-python returns ``(False, msg)`` on a full queue)."""
    global _unflushed
    if isinstance(queued, tuple) and queued and queued[0] is False:
        _unflushed = True  # a full queue still holds events for the exit flush
        report_sdk("limit_reached", "track", "the RudderStack client's queue is full; events are dropped")
        return True
    return False


def _emit(
    analytics: AnalyticsClient | None,
    event: str,
    user_id: str | None,
    anonymous_id: str | None,
    properties: dict[str, Any],
    *,
    integration: str | None,
    context: Mapping[str, Any] | None,
    timestamp: datetime | None = None,
) -> None:
    """Send one track call, unless ``sample_rates`` samples it out. Never raises."""
    if analytics is None:
        _warn_emit("no_client", "no RudderStack client (configure(analytics=...)); dropping %s", event)
        return
    note_client(analytics)
    sampled = sample(event, properties, _config.sample_rates)
    if sampled is None:
        return
    if not user_id and not anonymous_id:
        anonymous_id = SYSTEM_ANONYMOUS_ID
    kwargs: dict[str, Any] = {}
    if timestamp is not None:
        kwargs["timestamp"] = timestamp
    try:
        fitted = fit_properties(event, sampled)
        properties = client_safe(event, fitted, bounded=False)
        message = {
            "event": event,
            "userId": user_id,
            "anonymousId": anonymous_id,
            "properties": properties,
            "context": client_safe(event, wrapper_context(integration, context), bounded=False),
        }
        # Sized before client_safe: only properties it left as they were are known to fit.
        if not fit_message(event, message, fitted is sampled and properties is fitted, integration):
            return
        queued = analytics.track(
            user_id=user_id,
            anonymous_id=anonymous_id,
            event=event,
            properties=message["properties"],
            context=message["context"],
            **kwargs,
        )
    except Exception as exc:
        report("internal", "track", exc)
        return
    if report_if_refused(queued):
        return
    global _unflushed
    _unflushed = True


# --------------------------------------------------------------------------- request-scoped context


@dataclass(frozen=True)
class AIContext:
    """Identity and defaults shared by every event in a request (see :func:`ai_context`)."""

    user_id: str | None = None
    anonymous_id: str | None = None
    conversation_id: str | None = None
    feature: str | None = None
    analytics: AnalyticsClient | None = None
    context: Mapping[str, Any] | None = None
    account_id: str | None = None
    agent_version: str | None = None
    variant: str | None = None
    on_behalf_of: str | None = None
    cookies: CookieSource | None = None
    """The request's RudderStack cookies, read by each interaction (see ``identity_from_cookies``)."""
    identity_from_cookies: bool | None = None
    """Set inside an interaction that overrides the global ``identity_from_cookies``."""
    surface: str | None = None
    """Where the user met the AI (``web``, ``slack``...), on every event."""
    request_state: RequestState | None = None
    """Set by the request middleware: whether the client went away."""
    session_id: int | None = None
    """Set inside a restored run's body: the snapshot's session, for helpers (the cookies are not read)."""


class RequestState:
    """What the request middleware observed about the request (internal)."""

    def __init__(self) -> None:
        self.disconnected = False


def valid_surface(surface: Any) -> str | None:
    """``surface`` when it is a spec value; otherwise ``None``, with a warning for a set one."""
    if surface is None or surface == "" or (isinstance(surface, str) and surface in _SURFACES):
        return cast("str | None", surface or None)
    _warn_emit("invalid_surface", "invalid surface of type %s; not sent", _debug.value_type_name(surface))
    return None


def _cookie_source(request: Any, cookies: CookieSource | None) -> CookieSource | None:
    """The RudderStack cookies of ``cookies`` or the request (other cookies are never kept)."""
    try:
        if cookies is None and request is not None:
            cookies = cookie_header(request)
        return None if cookies is None else rudderstack_cookies(cookies)
    except Exception:
        logger.debug("rudderstack.ai: could not read the request's Cookie header", exc_info=True)
        return None


def _cookie_identity(source: CookieSource | None, enabled: bool | None = None) -> CookieIdentity:
    """Identity from the JavaScript SDK's cookies, unless ``identity_from_cookies`` is off."""
    if not source:
        return CookieIdentity()
    if not (_config.identity_from_cookies if enabled is None else enabled):
        logger.debug("rudderstack.ai: identity_from_cookies is off; cookies ignored")
        return CookieIdentity()
    return read_identity(source) or CookieIdentity()


def _cookie_user(cookie: CookieIdentity, anonymous_id: str | None) -> str | None:
    """``rl_user_id`` only when the app named no visitor: a stale cookie never relabels an explicit one."""
    return None if anonymous_id else cookie.user_id


def _with_session(context: Mapping[str, Any] | None, session_id: Any) -> Mapping[str, Any] | None:
    """``context.sessionId`` from the cookies, unless the app set its own."""
    current = _current_context(context)
    if session_id is None:
        return current
    # Walked here, so a later walk can't count the cookie session against the app's values.
    out = Walked(app_map(current))
    if not _sets_key(context, "sessionId"):
        out["sessionId"] = session_id
    return out


def _sets_key(context: Mapping[str, Any] | None, key: str) -> bool:
    """Whether the app's map sets ``key``, looked up by key alone: no value is read."""
    if context is None:
        return False
    if isinstance(context, _RestoredContext):
        return context.has_key(key)
    if type(context) is dict or type(context) is Walked:
        return key in context
    return any(k == key for k in context)


def _key_test(context: Mapping[str, Any] | None) -> Callable[[Any], bool]:
    """Whether the app's map sets a key, looked up by key alone: no value is read."""
    if context is None:
        return lambda _: False
    if isinstance(context, _RestoredContext):
        return context.has_key
    if type(context) is dict or type(context) is Walked:
        return context.__contains__
    return set(context).__contains__  # any other map runs app code on a membership test


def _helper_session(ctx: AIContext, cookie: CookieIdentity) -> int | None:
    """The session a helper sends: a restored run's, else the request cookies'."""
    return ctx.session_id if ctx.session_id is not None else cookie.session_id


_ctx_var: contextvars.ContextVar[AIContext | None] = contextvars.ContextVar(
    "rudderstack_ai_context", default=None
)
_interaction_var: contextvars.ContextVar[Interaction | None] = contextvars.ContextVar(
    "rudderstack_ai_interaction", default=None
)
# The innermost join_interaction scope: the joined interaction, and the one it was entered from.
# Framework runs started in it count for the joined one; their trace keeps its owner.
_join_var: contextvars.ContextVar[tuple[Interaction, Interaction | None] | None] = contextvars.ContextVar(
    "rudderstack_ai_join", default=None
)
# The innermost interaction made current by activation (activate(), ai_interaction, ai_task, bind), never
# by join_interaction. A tracked framework run activates its own; one activated inside it owns the work
# started there, under its own capture policy.
_activated_var: contextvars.ContextVar[Interaction | None] = contextvars.ContextVar(
    "rudderstack_ai_activated", default=None
)


@contextlib.contextmanager
def ai_context(
    *,
    user_id: str | None = None,
    anonymous_id: str | None = None,
    conversation_id: str | None = None,
    feature: str | None = None,
    analytics: AnalyticsClient | None = None,
    context: Mapping[str, Any] | None = None,
    account_id: str | None = None,
    agent_version: str | None = None,
    variant: str | None = None,
    on_behalf_of: str | None = None,
    request: Any = None,
    cookies: CookieSource | None = None,
    surface: Surface | None = None,
) -> Iterator[AIContext]:
    """Set identity and conversation once, at the top of a request handler.

    Nested contexts inherit the fields they don't set. Safe across concurrent requests
    (``contextvars``), including asyncio tasks.

    Args:
        user_id: RudderStack ``userId`` for every event.
        anonymous_id: RudderStack ``anonymousId`` for every event.
        conversation_id: Conversation (chat thread) the events belong to.
        feature: Name of the AI feature, e.g. ``support_bot``.
        analytics: RudderStack client for events in this context.
        context: Merged into every track call's ``context``. An outer library's
            ``wrapperLibrary`` set here is nested inside ours.
        account_id: Customer, workspace or tenant the work is for.
        agent_version: App release or configuration version; falls back to ai_context.
        variant: App experiment arm or rollout variant; falls back to ai_context.
        on_behalf_of: The human who requested or owns the work (not the actor: see :func:`ai_task`).
        request: The incoming request (Starlette, Django, Flask/Werkzeug, an ASGI scope or a header
            mapping). Interactions take ``anonymousId``, ``context.sessionId`` and a fallback ``userId``
            from its RudderStack JavaScript SDK cookies; explicit values win.
        cookies: The same cookies as a raw ``Cookie`` header or a name → value map, instead of ``request``.
        surface: Where the user met the AI: ``web``, ``mobile``, ``slack``, ``teams``, ``email``,
            ``chatgpt_app``, ``claude_app``, ``ide``, ``api`` or ``other``. Sent on every event.

    Yields:
        The effective :class:`AIContext`.
    """
    parent = _ctx_var.get() or AIContext()
    updates: dict[str, Any] = {
        k: v
        for k, v in {
            "user_id": user_id,
            "anonymous_id": anonymous_id,
            "conversation_id": conversation_id,
            "feature": feature,
            "analytics": analytics,
            "context": context,
            "account_id": account_id,
            "on_behalf_of": on_behalf_of,
            "agent_version": agent_version,
            "variant": variant,
            "cookies": _cookie_source(request, cookies),
            "surface": surface,  # validated where it is read
        }.items()
        if v is not None
    }
    current = replace(parent, **updates)
    token = _ctx_var.set(current)
    try:
        yield current
    finally:
        _ctx_var.reset(token)


@contextlib.contextmanager
def request_state(state: RequestState) -> Iterator[None]:
    """Let interactions in the block see whether the request's client went away (internal, middleware)."""
    token = _ctx_var.set(replace(_ctx_var.get() or AIContext(), request_state=state))
    try:
        yield
    finally:
        _ctx_var.reset(token)


def current_context() -> AIContext | None:
    """Return the active :class:`AIContext`, if any."""
    return _ctx_var.get()


def current_interaction() -> Interaction | None:
    """Return the active :class:`Interaction`, if any."""
    return continued_interaction(_interaction_var.get())


class FrameworkCall(Protocol):
    """A provider call starting inside a model call that a framework integration records too (internal)."""

    top_level: bool
    """The framework run executes this model call's requested tools itself."""

    owner: Interaction | None
    """Where both report it: the framework run's owner there (an ended one: nowhere)."""

    def requested_model(self, model: str | None) -> None:
        """The raw provider request's model, used when a custom framework model has no name."""

    def agent_name(self) -> str | None:
        """The framework agent making this call, when known before the framework reports it."""

    def recorded(
        self, interaction: Interaction, provider: str | None, model: str | None, response_id: str | None
    ) -> None:
        """A wrapper recorded the call into ``interaction``: the framework counts it there, once."""


# Set by the OpenAI Agents integration when imported: the model call of a tracked run a provider call
# starting here belongs to, if any (its own, or a nested run's).
framework_call: Callable[[], FrameworkCall | None] | None = None
# A framework model consumes a parsed raw HTTP stream rather than create(stream=True).
framework_stream: Callable[[], bool] | None = None


def current_framework_call() -> FrameworkCall | None:
    """The framework model call a provider call starting here belongs to, if any (internal)."""
    find = framework_call
    return safe_call(find) if find is not None else None


def call_owner() -> Interaction | None:
    """The interaction a provider call starting here reports into (internal).

    A model call of a tracked framework run counts where the framework counts it: the run's own
    interaction, or one the app activated inside the run, never a ``join_interaction`` entered there,
    so wrapper, framework and OpenTelemetry reports of one call meet in one interaction. Otherwise the
    current interaction, which a join replaces.
    """
    found = current_framework_call()
    return continued_interaction(found.owner) if found is not None else current_interaction()


def _framework_owns_tools() -> bool:
    """Provider tool requests of a tracked run's own model are counted by its execution hooks."""
    details = _call_details.get() or {}
    framework = details.get("framework_call")
    return "wrapper_span" in details and framework is not None and framework.top_level


def propagate[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """Run ``fn`` with the current interaction and :func:`ai_context`, wherever it is called.

    ``ThreadPoolExecutor.submit`` / ``map`` and ``loop.run_in_executor`` don't copy context variables, so
    a wrapped model call made there would not see the interaction (``asyncio.to_thread`` does copy them).
    Wrap the function: ``pool.map(propagate(fn), items)``.
    """
    context = contextvars.copy_context()

    @functools.wraps(fn)
    def run(*args: P.args, **kwargs: P.kwargs) -> R:
        return context.copy().run(fn, *args, **kwargs)  # a copy per call: calls may run in parallel

    return run


# --------------------------------------------------------------------------- the accumulator


@dataclass
class _Call:
    provider: str | None
    model: str | None
    requested_model: str | None
    agent_name: str | None
    call_count: int
    error_count: int
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int | None
    cached_input_tokens: int
    cache_write_tokens: int
    cost_usd: float | None
    finish_reason: str | None
    error_type: str | None
    cost_explicit: bool = False  # USD supplied by the report, not usage pricing
    reported_cost: tuple[float, Literal["reported"]] | None = None
    cost_source: CostSource | None = None
    raw_model: str | None = None  # deployed ID of the authoritative usage, before event canonicalization
    response_id: str | None = None
    cache_write_1h_tokens: int = 0
    service_tier: str | None = None
    server_tool_call_count: int = 0
    server_tool_calls: Mapping[str, int] | None = None
    server_tool_cost_usd: float | None = None  # fees of its server-tool calls, when priced; part of cost_usd
    # Wall-clock window, to match one call reported by both a wrapper and a span (tracing product_events).
    from_span: bool = False
    started_ns: int = 0
    ended_ns: int = 0
    matched: bool = False
    usage_known: bool = True
    span_source: SpanSource | None = None
    call_event_emitted: bool = False
    answer_text: str | None = None
    answer_filtered: bool = False
    call_event_pending: bool = False
    pricing_revision: int = 0
    pricing_active: int | None = None
    pricing_attempts: int = 0
    pricing_twin: bool = False
    report_sequence: int = -1
    order: int = 0  # its stamp in the segment's order of model and tool calls
    credits: float | None = None
    credits_explicit: bool = False
    call_purpose: str | None = None
    fallback_used: bool | None = None
    byok: bool | None = None
    latency_ms: int | None = None
    time_to_first_token_ms: int | None = None
    answer_first_token_ns: int | None = None  # also the answer's, while the call's outcome is success
    fold: _Fold | None = None  # set on a group of calls folded past max_calls_per_interaction
    call_index: int | None = (
        None  # 1-based order in the interaction (the first call a folded group stands for)
    )
    span_id: str | None = None
    content: CallContent | None = None  # masked input and output, until the call event is sent

    def credit_basis(self) -> CreditCall:
        return CreditCall(
            provider=self.provider,
            model=self.raw_model or self.model,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            reasoning_tokens=self.reasoning_tokens,
            cached_input_tokens=self.cached_input_tokens,
            cache_write_tokens=self.cache_write_tokens,
            service_tier=self.service_tier,
            cost_usd=self.cost_usd,
            cost_source=self.cost_source,
            call_count=self.call_count,
            agent_name=self.agent_name,
            call_purpose=self.call_purpose,
            fallback_used=self.fallback_used,
            byok=self.byok,
        )

    def _apply_estimated_cost(self, model: str | None, *, registered_only: bool = False) -> bool:
        priced = price_call(
            self.provider,
            model,
            self.input_tokens,
            self.output_tokens,
            self.cached_input_tokens,
            self.cache_write_tokens,
            self.cache_write_1h_tokens,
            service_tier=self.service_tier,
            server_tool_calls=self.server_tool_calls,
            registered_only=registered_only,
        )
        if priced is None:
            return False
        self.cost_usd, self.server_tool_cost_usd, self.cost_source = priced
        self.cost_explicit = False
        return True

    def _apply_reported_cost(self, model: str | None) -> None:
        if (
            self.reported_cost is not None
            and _config.prefer_registered_prices
            and self.usage_known
            and self.input_tokens + self.output_tokens > 0
            and self.error_type != "cancelled"
            and self._apply_estimated_cost(model, registered_only=True)
        ):
            return
        self.cost_usd, self.cost_source = self.reported_cost or (None, None)
        self.cost_explicit = self.reported_cost is not None
        self.server_tool_cost_usd = None

    def merge_twin(self, later: _Call) -> None:
        """Absorb the same call reported by the other source (a wrapper and a span)."""
        adapter = self if later.from_span else later
        span = later if later.from_span else self
        self.pricing_revision += 1
        self.pricing_active = None
        self.pricing_twin = True
        self.matched = True
        self.span_id = self.span_id or later.span_id
        self.span_source = self.span_source or later.span_source
        self.answer_text = later.answer_text if later.answer_text is not None else self.answer_text
        # The adapter's view of the call wins; a span fills in what it lacks.
        self.content = (self.content or later.content) if later.from_span else (later.content or self.content)
        self.call_count = max(self.call_count, later.call_count)
        takes_usage = later.usage_known and (
            (adapter is later and later.error_type is None) or not self.usage_known
        )
        usage_owner, discarded = (later, self) if takes_usage else (self, later)
        cost_owner = usage_owner
        discarded_tier = discarded.service_tier
        usage_model = usage_owner.raw_model or usage_owner.model or discarded.raw_model or discarded.model
        if takes_usage:
            self._take_usage(later)
        if self.cost_usd is None and self.error_type is None and not self.usage_known:
            self.cost_usd, self.cost_explicit = later.cost_usd, later.cost_explicit
            self.cost_source = later.cost_source
            cost_owner = later
        # Provider classification may change; missing or less specific finish reasons cannot erase a cap.
        if later.error_type is not None or not later.from_span:
            self.error_type, self.error_count = later.error_type, later.error_count
        if later.finish_reason and self.finish_reason not in {"length", "max_tokens"}:
            self.finish_reason = later.finish_reason
        if self.error_type is not None:
            credit_owner = adapter
            self.reported_cost = adapter.reported_cost or span.reported_cost
        else:
            credit_owner = later if takes_usage else self
            self.reported_cost = cost_owner.reported_cost or later.reported_cost or self.reported_cost
        other = self if credit_owner is later else later
        self.credits = next((c.credits for c in (credit_owner, other) if c.credits_explicit), None)
        self.credits_explicit = self.credits is not None
        self.model = self.model or later.model
        if _config.prefer_registered_prices:
            self.raw_model = usage_model
        if self.error_type is not None or (
            self.reported_cost is not None
            and (_config.prefer_registered_prices or self.cost_source != "reported")
        ):
            self._apply_reported_cost(self.raw_model or self.model)
        self.service_tier = self.service_tier or discarded_tier
        self.requested_model = self.requested_model or later.requested_model
        self.agent_name = self.agent_name or later.agent_name
        self.response_id = self.response_id or later.response_id
        for name in (
            "call_purpose",
            "fallback_used",
            "byok",
            "latency_ms",
            "time_to_first_token_ms",
        ):
            if getattr(self, name) is None:
                setattr(self, name, getattr(later, name))
        # Either report may hold the first token; the merged outcome decides whether the answer uses it.
        tokens = [t for t in (self.answer_first_token_ns, later.answer_first_token_ns) if t is not None]
        self.answer_first_token_ns = min(tokens, default=None)

    def _take_usage(self, other: _Call) -> None:
        self.cost_explicit = other.cost_explicit
        self.cost_source = other.cost_source
        self.raw_model = other.raw_model or other.model
        self.input_tokens, self.output_tokens = other.input_tokens, other.output_tokens
        self.reasoning_tokens = other.reasoning_tokens
        self.cached_input_tokens = other.cached_input_tokens
        self.cache_write_tokens = other.cache_write_tokens
        self.cost_usd, self.usage_known = other.cost_usd, True
        self.cache_write_1h_tokens = other.cache_write_1h_tokens
        self.service_tier = other.service_tier
        self.server_tool_call_count = other.server_tool_call_count
        self.server_tool_calls = other.server_tool_calls
        self.server_tool_cost_usd = other.server_tool_cost_usd

    def twin_distance(self, later: _Call) -> int | None:
        """How far apart two reports of possibly one call are; ``None`` when they can't be one call."""
        if (
            self.from_span == later.from_span
            or self.matched
            or (self.provider or "") != (later.provider or "")
            or (self.response_id and later.response_id)
            or (self.agent_name and later.agent_name and self.agent_name != later.agent_name)
            or not _same_model(self.model, later.model)
            or self.started_ns > later.ended_ns + _TWIN_SLACK_NS
            or later.started_ns > self.ended_ns + _TWIN_SLACK_NS
        ):
            return None
        return abs(self.started_ns - later.started_ns) + abs(self.ended_ns - later.ended_ns)


@dataclass
class _Fold:
    ok: bool  # a call of the group succeeded
    unpriced_ok: bool  # a successful call of the group was not priced
    unpriced_server_tools: bool
    uncredited_ok: bool = False


def _fold_call(into: _Call, call: _Call) -> None:
    """Add ``call`` to a folded group: totals summed; cost and fees known only when every call's is."""
    fold = into.fold or _Fold(False, False, False)
    into.fold = fold
    fold.ok = fold.ok or call.error_type is None
    fold.uncredited_ok = fold.uncredited_ok or (call.error_type is None and call.credits is None)
    fold.unpriced_ok = fold.unpriced_ok or (call.error_type is None and call.cost_usd is None)
    fold.unpriced_server_tools = fold.unpriced_server_tools or bool(
        call.server_tool_call_count and call.server_tool_cost_usd is None
    )
    into.call_count += call.call_count
    into.error_count += call.error_count
    into.input_tokens += call.input_tokens
    into.output_tokens += call.output_tokens
    if call.reasoning_tokens is not None:
        into.reasoning_tokens = (into.reasoning_tokens or 0) + call.reasoning_tokens
    into.cached_input_tokens += call.cached_input_tokens
    into.cache_write_tokens += call.cache_write_tokens
    into.cache_write_1h_tokens += call.cache_write_1h_tokens
    into.server_tool_call_count += call.server_tool_call_count
    into.server_tool_cost_usd = (
        None
        if fold.unpriced_server_tools
        else (into.server_tool_cost_usd or 0.0) + (call.server_tool_cost_usd or 0.0)
    )
    if fold.unpriced_ok:
        into.cost_usd = None
        into.cost_source = None
    elif into.cost_usd is not None or call.cost_usd is not None:
        into.cost_source = _least_certain_source((into, call))
        into.cost_usd = (into.cost_usd or 0.0) + (call.cost_usd or 0.0)
    if fold.uncredited_ok:
        into.credits = None
    elif into.credits is not None or call.credits is not None:
        into.credits = (into.credits or 0.0) + (call.credits or 0.0)
    # Read as one call by the totals: successful when any was.
    into.error_type = None if fold.ok else (into.error_type or call.error_type)


_TWIN_SLACK_NS = 1_000_000  # 1 ms on both ends, as the Node.js SDK (its clock has millisecond precision)


def _same_model(a: str | None, b: str | None) -> bool:
    """Model names of one call: equal, or one extends the other (``gpt-4o-2024-08-06``)."""
    if not a or not b:
        return True
    x, y = (canonical_model(a) or a).lower(), (canonical_model(b) or b).lower()
    if "claude" in x or "claude" in y:
        return x == y
    # A version suffix only: gpt-4o-mini is another model, not a dated gpt-4o.
    return _same(x, y) or _same(y, x)


@dataclass
class _ToolCall:
    name: str | None = None
    raw_name: str | None = None
    error: bool | None = None  # None: outcome unknown
    duration_ms: float | None = None  # None: not measured
    call_id: str | None = None
    args: Any = None  # only read by a declared tool event's callbacks, never sent
    captured_args: Any = None  # detached output of the argument report, never used by rules
    argument_ruled: bool = False  # a properties rule named the call at call start
    opaque_args: _ArgumentSeeds | None = None
    projected_args: bool = False
    captured_result: Any = _UNSET  # detached result and size, for a rule waiting for its tool name
    result: Any = None
    has_result: bool = False  # explicit None is a JSON null result
    agent_name: str | None = None
    mcp_server: str | None = None
    parent_tool: str | None = None
    error_type: str | None = None
    resolved: bool = False  # its outcome or result was reported
    fired: bool = False  # its declared tool event was sent
    span_matched: bool = False  # a tool span already reported this call's execution
    calls: int = 1  # more than one: calls folded past max_calls_per_interaction (count only)
    rule_outcome: dict[str, Any] | None = None  # portable, evaluated before pause returns
    structured_candidate: bool | None = None
    result_seen: bool | None = None
    tool_event_emitted: bool | None = None
    output_error: bool = False  # the output convention was classified before recording
    # Its own agent, else the latest model call's: that agent's next call settles the wait.
    agent_key: str | None = None
    order: int = 0  # in its segment; a carried tool starts the next segment at 0, before every new call
    # Stamp of the model call whose agent it took, so a merge that names that agent re-keys it.
    key_call: int | None = None
    # Recorded past the cap but possibly waiting on an approval: kept so a pause can carry it. Until
    # then it counts by identity only, with its outcome but no event, as folded tools do.
    capped: bool = False


@dataclass
class _ToolGroup(_ToolCall):
    """Tool calls folded past the cap under one breakdown identity; its own outcome fields stay None."""

    error_count: int | None = None  # failures among the calls with a known outcome; None: none known
    error_types: dict[str, int] | None = None
    measured_count: int | None = None
    total_ms: float | None = None
    max_ms: float | None = None


@dataclass(slots=True)
class _FoldedCall:
    """A tool call folded past the cap whose ID routes a later outcome to its group."""

    group: _ToolGroup
    error: bool | None = None
    measured: bool = False


_PENDING_CALL_FIELDS = (
    ("span_id", "span_id", "s"),
    ("provider", "provider", "s"),
    ("model", "model", "s"),
    ("raw_model", "raw_model", "s"),
    ("requested_model", "requested_model", "s"),
    ("agent_name", "agent_name", "s"),
    ("call_count", "call_count", "i"),
    ("error_count", "error_count", "i"),
    ("input_tokens", "input_tokens", "i"),
    ("output_tokens", "output_tokens", "i"),
    ("reasoning_tokens", "reasoning_tokens", "pi"),
    ("cached_input_tokens", "cached_input_tokens", "i"),
    ("cache_write_tokens", "cache_write_tokens", "i"),
    ("cache_write_1h_tokens", "cache_write_1h_tokens", "i"),
    ("cost_usd", "cost_usd", "pf"),
    ("cost_explicit", "cost_explicit", "pb"),
    ("cost_source", "cost_source", "s"),
    ("finish_reason", "finish_reason", "s"),
    ("error_type", "error_type", "s"),
    ("response_id", "response_id", "s"),
    ("service_tier", "service_tier", "s"),
    ("server_tool_call_count", "server_tool_call_count", "i"),
    ("server_tool_cost_usd", "server_tool_cost_usd", "pf"),
    ("from_span", "from_span", "b"),
    ("matched", "matched", "b"),
    ("call_event_pending", "call_event_pending", "b"),
    ("call_event_emitted", "call_event_emitted", "b"),
    ("usage_known", "usage_known", "pb"),
    ("credits", "credits", "pf"),
    ("credits_explicit", "credits_explicit", "b"),
    ("call_purpose", "call_purpose", "s"),
    ("fallback_used", "fallback_used", "pb"),
    ("byok", "byok", "pb"),
    ("latency_ms", "latency_ms", "pi"),
    ("time_to_first_token_ms", "time_to_first_token_ms", "pi"),
    ("call_index", "call_index", "pi"),
)

_PENDING_TOOL_FIELDS = (
    ("tool_name", "name", "s"),
    ("raw_name", "raw_name", "s"),
    ("tool_call_id", "call_id", "s"),
    ("agent_name", "agent_name", "s"),
    ("agent_key", "agent_key", "s"),
    ("mcp_server", "mcp_server", "s"),
    ("parent_tool", "parent_tool", "s"),
    ("call_count", "calls", "i"),
    ("error", "error", "pb"),
    ("error_type", "error_type", "s"),
    ("duration_ms", "duration_ms", "pf"),
    ("settled", "resolved", "b"),
    ("fired", "fired", "b"),
    ("span_matched", "span_matched", "b"),
    ("structured_candidate", "structured_candidate", "pb"),
    ("result_seen", "result_seen", "pb"),
    ("tool_event_emitted", "tool_event_emitted", "pb"),
)

# A folded group's outcome totals (with error_types); its own error, error_type and duration_ms stay absent.
_PENDING_GROUP_FIELDS = (
    ("error_count", "error_count", "pi"),
    ("measured_count", "measured_count", "pi"),
    ("total_duration_ms", "total_ms", "pf"),
    ("max_duration_ms", "max_ms", "pf"),
)


def _vendor_failure_merged(call: _ToolCall) -> bool:
    """A vendor failure merged into the call, also after its rule outcome froze at pause."""
    return call.output_error and call.error_type == "api_error"


def _pending_record(value: _Call | _ToolCall, fields: tuple[tuple[str, str, str], ...]) -> dict[str, Any]:
    record = {key: v for key, field, _ in fields if (v := getattr(value, field)) is not None and v != ""}
    if isinstance(value, _Call):
        if not value.cost_explicit:
            record.pop("cost_explicit", None)
        record["report_sequence"] = value.report_sequence + 1
        # Epoch milliseconds, the encoding shared with Node.js and Go.
        for key, ns in (("started_at", value.started_ns), ("ended_at", value.ended_ns)):
            ms = ns / 1e6
            record[key] = int(ms) if ms.is_integer() else ms
        if value.fold is not None:
            if value.fold.unpriced_ok:
                record["unpriced"] = True
            if value.fold.unpriced_server_tools:
                record["fees_unknown"] = True
    return record


def _pending_time_ns(record: Mapping[str, Any], edge: str) -> int:
    """A pending call's start or end in epoch ms, legacy Go RFC 3339, or legacy Python ns."""
    at = record.get(f"{edge}_at") if f"{edge}_at" in record else record.get(f"{edge}_ns")
    try:
        if isinstance(at, str):
            return max(0, round(datetime.fromisoformat(at.upper()).timestamp() * 1e9))
        if isinstance(at, int | float) and not isinstance(at, bool) and math.isfinite(at) and at >= 0:
            return round(at * 1e6) if f"{edge}_at" in record else int(at)
    except (ValueError, OverflowError):
        pass
    return 0


def _restore_pending_record(
    value: Mapping[str, Any], fields: tuple[tuple[str, str, str], ...]
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, attr, kind in fields:
        v = value.get(key)
        if kind == "s":
            v = _text_or_none(v)
        elif kind.endswith("b"):
            v = v if isinstance(v, bool) else (False if kind == "b" else None)
        else:
            valid = isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) and v >= 0
            v = v if valid else (1 if key == "call_count" else 0) if kind == "i" else None
            if v is not None and kind in ("i", "pi"):
                v = round_half_up(v) if key in ("latency_ms", "time_to_first_token_ms") else int(v)
        result[attr] = v
    return result


# Reserve SDK fields so custom properties cannot bypass content capture or computed costs and metrics.
_RESERVED_PROPERTIES = frozenset(
    {
        "spec_version",
        "conversation_id",
        "interaction_id",
        "feature",
        "response_status",
        "trigger",
        "primary_model",
        "primary_provider",
        "latency_ms",
        "time_to_first_token_ms",
        "llm_call_count",
        "tool_call_count",
        "total_input_tokens",
        "total_output_tokens",
        "total_reasoning_tokens",
        "total_tokens",
        "total_cached_input_tokens",
        "total_cache_write_tokens",
        "total_cost_usd",
        "total_cost_source",
        "finish_reason",
        "error_type",
        "intent",
        "outcome",
        "usage_breakdown",
        "tool_breakdown",
        "response_text",
        "prompt_text",
        "input_method",
        "trace_id",
        "account_id",
        "on_behalf_of",
        "trigger_source",
        "task_name",
        "parent_interaction_id",
        "source",
        "surface",
        "pause_reason",
        "client_disconnected",
        "end_reason",
        "pause_count",
        "total_paused_ms",
        "attachment_count",
        "attachment_types",
        "trigger_event_id",
    }
)

_CONTENT_FIELDS = frozenset(
    {
        "prompt_text",
        "response_text",
        "feedback_text",
        "intent_summary",
        "explanation",
        "call_reason",
        "capability_detail",
        "error_message",
        # Per-call content (llm_calls); input_truncated is a boolean marker, not content.
        "input_messages",
        "output_text",
        "output_tool_calls",
    }
)


def _property_name(name: str) -> str:
    """Warehouse-style snake case for content and SDK-owned property checks."""
    value = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", str(name))
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", value)
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _current_capture() -> ResolvedCapture:
    """The policy for code running now: the current interaction's, else the global setting."""
    active = _interaction_var.get()
    return active.capture if active is not None else resolve_capture([_config.capture_content])


def _content_dropped(capture: bool | ResolvedCapture) -> Callable[[Any], bool]:
    """Whether a custom property is content whose kind of capture is off, warning once per name."""

    def dropped(name: str) -> bool:
        field = _property_name(name)
        if field not in _CONTENT_FIELDS:
            return False
        if capture if isinstance(capture, bool) else captures_field(capture, field):
            return False
        _classify.warn_once(
            f"content_property:{name}",
            "custom property %s was dropped because content capture is off",
            name,
        )
        return True

    return dropped


def _drop_custom_content(properties: Mapping[str, Any], capture: bool | ResolvedCapture) -> dict[str, Any]:
    """Drops custom content properties whose kind of capture is off, warning once per name."""
    dropped = _content_dropped(capture)
    return {k: v for k, v in properties.items() if not dropped(k)}


# ``action_details`` keys the spec types as non-empty strings.
_ACTION_TEXT_KEYS = ("feedback_type", "feedback_text", "card_kind", "target_type")


def _wrong_action_type(key: Any, value: Any) -> bool:
    """A wrong-typed spec string, dropped unwalked (with a warning) rather than sent in an invalid event."""
    if key in _ACTION_TEXT_KEYS and not (isinstance(value, str) and value):
        logger.warning("rudderstack.ai: action_details.%s must be a string; dropped", key)
        return True
    return False


# Snapshot keys that are interaction fields of the same name, restored by ``resume``.
_RESUMED_FIELDS = (
    "user_id",
    "anonymous_id",
    "feature",
    "surface",
    "account_id",
    "on_behalf_of",
    "trigger_source",
    "task_name",
    "trigger_event_id",
    "parent_interaction_id",
    "intent",
    "trace_id",
    "outcome",
    "integration",
    "agent_version",
    "variant",
    "confidence",
)

# The client sets ``library`` on every event, so it is never written to or read from a snapshot. An app-set
# ``wrapperLibrary`` (an outer layer's) is app data: it nests inside this SDK's own on each event.
_SDK_CONTEXT_KEYS = ("library",)
# The Node.js and Go clients' per-message limit, measured as compact UTF-8 JSON.
_MAX_SNAPSHOT_CONTEXT_BYTES = 32 * 1024
# A pending call's stored content, under its call event's keys.
_PENDING_CONTENT_KEYS = ("input_messages", "input_truncated", "output_text", "output_tool_calls")


def _detached(value: Any) -> Any:
    """A deep copy of a plain JSON value in strict JSON form: NaN and Infinity become ``None``."""
    return json.loads(json.dumps(value), parse_constant=lambda _: None)


class _RestoredContext(Mapping[str, Any]):
    """A restored run's message context: the restoring call's live object over the snapshot's.

    Read at each send (:meth:`merged`), so later changes to the live object reach the run's events as they
    would in process.
    """

    __slots__ = ("_live", "_stored")

    def __init__(self, stored: Mapping[str, Any], live: Mapping[str, Any]) -> None:
        self._stored = stored
        self._live = live

    def merged(self, *, span: bool = False) -> dict[str, Any]:
        """One pass over the live context, then the stored keys it lacks."""
        return Walked(self._merged(span)[0])

    def _merged(self, span: bool) -> tuple[dict[str, Any], Callable[[Any], bool]]:
        """Merge by key, reading values only while their map has budget; and whether either map sets a key."""
        live = self._live
        if isinstance(live, _RestoredContext):
            out, live_has = live._merged(span)
        elif type(live) is dict or type(live) is Walked:
            out, live_has = app_map(live, span=span), live.__contains__
        else:
            keys: set[Any] = set()  # any other map runs app code on a membership test
            out, live_has = app_map(live, span=span, seen=keys), keys.__contains__
        stored = self._stored
        out.update(app_map(stored, span=span, skip=live_has))
        return out, lambda key: live_has(key) or key in stored

    def has_key(self, key: str) -> bool:
        """Whether a supplying map sets the key, even when its value is omitted."""
        return _sets_key(self._live, key) or key in self._stored

    def __getitem__(self, key: str) -> Any:
        return self.merged()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.merged())

    def __len__(self) -> int:
        return len(self.merged())


def _current_context(context: Mapping[str, Any] | None, *, span: bool = False) -> Mapping[str, Any] | None:
    """The context as it is now: a restored one merged once."""
    return context.merged(span=span) if isinstance(context, _RestoredContext) else context


def _restored_body_context(interaction: Interaction, body: AIContext) -> Mapping[str, Any] | None:
    """What the helpers in a restored run's body send: the run's own app context, merged at each send.

    ``None`` when the body's own context is the same. The cookie session is not in it: it travels in the
    body's ``session_id``, so a nested task never sees it.
    """
    context = interaction._track_context
    return None if context is body.context else context


def _resume_snapshot(resume: Any) -> Mapping[str, Any] | None:
    """The ``resume`` snapshot when it is one; ``None`` (with a warning) when it is not."""
    if resume is None:
        return None
    try:
        if (
            not isinstance(resume, Mapping)
            or not _text_or_none(resume.get("interaction_id"))
            or not _text_or_none(resume.get("conversation_id"))
            or resume.get("trigger") not in ("user", "system")
            or any(
                not isinstance(resume.get(key), int)
                or isinstance(resume.get(key), bool)
                or not minimum <= resume[key] <= 9007199254740991
                for key, minimum in (("pause_count", 1), ("total_paused_ms", 0), ("paused_at", 0))
            )
            or not _snapshot_extensions_valid(resume)
        ):
            _warn_emit(
                "invalid_resume", "resume: not a paused interaction snapshot; starting a new interaction"
            )
            return None
        return resume
    except Exception:
        _warn_emit("invalid_resume", "resume: not a paused interaction snapshot; starting a new interaction")
        return None


def _snapshot_integer(value: Any) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and 0 <= value <= 9007199254740991
        and int(value) == value
    )


def _messages_valid(messages: Any) -> bool:
    """``input_messages`` as the event schema has it: a string role and parts with a string type."""
    return isinstance(messages, list) and all(
        isinstance(m, Mapping)
        and isinstance(m.get("role"), str)
        and isinstance(m.get("parts"), list)
        and all(isinstance(part, Mapping) and isinstance(part.get("type"), str) for part in m["parts"])
        for m in messages
    )


def _pending_snapshot_valid(
    value: Any, fields: tuple[tuple[str, str, str], ...], flags: tuple[str, ...]
) -> bool:
    """Validate the portable fields with Node's validPending rule before restoring defaults."""
    if not isinstance(value, list):
        return False
    for record in value:
        if not isinstance(record, Mapping):
            return False
        p = dict(record)
        if fields is _PENDING_CALL_FIELDS:
            if "matched" not in p and "twin_matched" in p:
                p["matched"] = p["twin_matched"]
            if "usage_known" not in p and isinstance(p.get("usage_unknown"), bool):
                p["usage_known"] = not p["usage_unknown"]
            for edge in ("started", "ended"):
                key = f"{edge}_at"
                if key not in p:
                    ns = p.get(f"{edge}_ns")
                    if isinstance(ns, int | float) and not isinstance(ns, bool):
                        p[key] = ns / 1e6
                elif isinstance(p[key], str):
                    try:
                        if not re.fullmatch(
                            r"\d{4}-\d{2}-\d{2}[Tt]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[Zz]|[+-]\d{2}:\d{2})",
                            p[key],
                        ):
                            return False
                        p[key] = datetime.fromisoformat(p[key].upper()).timestamp() * 1000
                    except (ValueError, OverflowError):
                        return False
            portable_fields = (
                *(
                    (key, attr, "pf" if key in ("latency_ms", "time_to_first_token_ms") else kind)
                    for key, attr, kind in fields
                ),
                ("report_sequence", "", "pi"),
                ("started_at", "", "pf"),
                ("ended_at", "", "pf"),
            )
        else:
            # span_matched is a Python extension, not a field consumed by Node.
            portable_fields = (
                *(field for field in fields if field[0] != "span_matched"),
                *_PENDING_GROUP_FIELDS,
            )
        for key, _, kind in portable_fields:
            if key not in p:
                continue
            v = p[key]
            if kind == "s":
                valid = isinstance(v, str)
            elif kind.endswith("b"):
                valid = isinstance(v, bool)
            elif kind.endswith("i"):
                valid = _snapshot_integer(v)
            else:
                valid = isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) and v >= 0
            if not valid:
                return False
        if "span_source" in p and not valid_span_source(p["span_source"]):
            return False
        if fields is _PENDING_TOOL_FIELDS and "error_types" in p and not _valid_counts(p["error_types"]):
            return False
        if any(key in p and not isinstance(p[key], bool) for key in flags):
            return False
        # Stored call content keeps its call event's types; JSON null is malformed, as for other fields.
        if fields is _PENDING_CALL_FIELDS and not (
            ("output_text" not in p or isinstance(p["output_text"], str))
            and ("input_truncated" not in p or isinstance(p["input_truncated"], bool))
            and ("input_messages" not in p or _messages_valid(p["input_messages"]))
            and (
                "output_tool_calls" not in p
                or (
                    isinstance(p["output_tool_calls"], list)
                    and all(
                        isinstance(v, Mapping) and isinstance(v.get("name"), str)
                        for v in p["output_tool_calls"]
                    )
                )
            )
        ):
            return False
        if "rule_outcome" in p:
            outcome = p["rule_outcome"]
            if (
                not isinstance(outcome, Mapping)
                or not isinstance(outcome.get("suppressed"), bool)
                or not isinstance(outcome.get("properties"), Mapping)
                or ("error_type" in outcome and outcome["error_type"] != "api_error")
                or ("result_size_bytes" in outcome and not _snapshot_integer(outcome["result_size_bytes"]))
            ):
                return False
    return True


def _snapshot_extensions_valid(snapshot: Mapping[str, Any]) -> bool:
    for key in ("report_count", "successful_call_sequence", "pending_compactions", "call_sequence"):
        if key in snapshot and not _snapshot_integer(snapshot[key]):
            return False
    if "context" in snapshot and not isinstance(snapshot["context"], Mapping):
        return False
    if "session_id" in snapshot and not (
        _snapshot_integer(snapshot["session_id"]) and snapshot["session_id"] > 0
    ):
        return False
    counted = snapshot.get("counted_tool_ids", ())
    if "counted_tool_ids" in snapshot and not (
        isinstance(counted, list) and all(isinstance(i, str) and i for i in counted)
    ):
        return False
    return (
        "pending_calls" not in snapshot
        or _pending_snapshot_valid(
            snapshot["pending_calls"],
            _PENDING_CALL_FIELDS,
            ("last", "last_ok", "history_only", "unpriced", "fees_unknown"),
        )
    ) and (
        "pending_tools" not in snapshot
        or _pending_snapshot_valid(snapshot["pending_tools"], _PENDING_TOOL_FIELDS, ("overflow",))
    )


def _non_negative(value: Any) -> float:
    positive = isinstance(value, int | float) and not isinstance(value, bool) and value > 0
    return float(value) if positive else 0.0


# Customer properties on a declared tool event never override these either.
_TOOL_EVENT_RESERVED = _RESERVED_PROPERTIES | {
    "agent_name",
    "tool_name",
    "tool_call_id",
    "tool_status",
    "tool_duration_ms",
    "mcp_server",
    "result_size_bytes",
}


def _count(value: Any) -> int:
    """A token or call count: a finite positive number, rounded; anything else is 0."""
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value <= 0
    ):
        return 0
    return round_half_up(value)


def _new_id() -> str:
    return str(uuid.uuid4())


def _text_or_none(value: Any) -> str | None:
    """A string field of the public API: anything else is unknown."""
    return value if isinstance(value, str) else None


def _text_parts(parts: Any) -> str:
    """The text of a captured message's parts, for a classifier or evaluator; anything else is skipped."""
    if not isinstance(parts, list):
        return ""
    return "".join(
        p["content"]
        for p in parts
        if isinstance(p, Mapping) and p.get("type") == "text" and isinstance(p.get("content"), str)
    )


# Each object owns its entries, even when applications reuse an interaction ID.
# Values remain weak; active product spans separately retain their start-time owner.
_registry_lock = threading.RLock()
_open_interactions: weakref.WeakValueDictionary[int, Interaction] = weakref.WeakValueDictionary()
_paused_interactions: weakref.WeakValueDictionary[int, Interaction] = weakref.WeakValueDictionary()
_next_owner_order = 0
# Paused originals a token restore took over while the app still holds them: uncounted, and seen only
# by product lookup, so a same-ID tenant never inherits their detached spans.
_superseded: weakref.WeakValueDictionary[int, Interaction] = weakref.WeakValueDictionary()
# Runs refused at max_open_interactions (untracked): no slot and never an owner, but while they run a
# detached span naming their ID could be their work, so it reaches no tracked same-ID run either.
_refused: weakref.WeakValueDictionary[int, Interaction] = weakref.WeakValueDictionary()
# Tick of each ID's latest retirement (an end, or a collection), oldest first, for spans that get their
# ID late. Past max_map_entries a missing ID may have retired up to the floor.
_retire_tick = 0
_retired: dict[str, int] = {}
_retired_floor = 0
# Until the first late-ID span starts, no retirement can affect an owner lookup. Start watches then,
# including already-live runs, rather than allocating one for every run in apps without such spans.
_watching = False


def _collected_run(ref: weakref.ReferenceType[Interaction]) -> None:
    # Takes no lock (a collection can run on a thread holding it): it only queues.
    if isinstance(ref, _RunRef):
        _collected.append((ref.key, ref.interaction_id, ref))


class _RunRef(weakref.ref["Interaction"]):
    """Collection metadata on the weak reference, without a callback closure per run."""

    __slots__ = ("interaction_id", "key")

    def __new__(cls, interaction: Interaction) -> _RunRef:
        return super().__new__(cls, interaction, _collected_run)

    def __init__(self, interaction: Interaction) -> None:
        self.key = id(interaction)
        self.interaction_id = interaction.id


class _Watch:
    """A lookup-visible object, held weakly so its collection counts as a retirement."""

    __slots__ = ("binding", "id", "ref")

    def __init__(self, interaction: Interaction) -> None:
        self.id = interaction.id
        self.ref: weakref.ReferenceType[Interaction] = _RunRef(interaction)
        # While a restore supersedes the object: the run's binding, whose current object carries on.
        self.binding: weakref.ReferenceType[_Continuation] | None = None


_watched: dict[int, _Watch] = {}
_collected: deque[tuple[int, str, weakref.ReferenceType[Interaction]]] = deque()


def _retire_locked(interaction_id: str, binding: weakref.ReferenceType[_Continuation] | None) -> int | None:
    """Tick a retirement, except a superseded original leaving while its restored run goes on."""
    global _retire_tick, _retired_floor
    run = binding() if binding is not None else None
    current = run.current() if run is not None else None
    if current is not None and not current.ended:
        return None
    _retire_tick += 1
    _retired.pop(interaction_id, None)
    _retired[interaction_id] = _retire_tick
    cap = _limits().max_map_entries
    evicted = len(_retired) > cap
    while len(_retired) > cap:
        _retired_floor = _retired.pop(next(iter(_retired)))
    return cap if evicted else None


def _report_retired_eviction(cap: int | None) -> None:
    if cap is not None:
        report_sdk(
            "limit_reached",
            "interaction.retired",
            f"interaction.retired reached limits.max_map_entries ({cap}); dropped its oldest",
        )


def _drain_collected_locked() -> int | None:
    evicted = None
    while _collected:
        key, interaction_id, ref = _collected.popleft()
        watch = _watched.get(key)
        if watch is not None and watch.ref is ref:
            del _watched[key]
            cap = _retire_locked(interaction_id, watch.binding)
        else:
            cap = _retire_locked(interaction_id, None)
        if cap is not None:
            evicted = cap
    return evicted


def _watch_locked(interaction: Interaction) -> int | None:
    if not _watching:
        return None
    evicted = _drain_collected_locked()  # a reused id() must not hide the collected object's retirement
    _watched[id(interaction)] = _Watch(interaction)
    return evicted


@dataclass
class _Paused:
    """What a pause leaves for a restore by its token, without retaining its interaction or its work."""

    interaction_id: str
    identity: tuple[str, str | None, str | None, str | None]
    interaction: weakref.ReferenceType[Interaction]
    binding: weakref.ReferenceType[_Continuation]
    owner_order: int


# Token to pause, oldest first. A live paused object counts toward admission through
# ``_paused_interactions`` and its own restore always succeeds. Once it is collected the entry only lets a
# restore find the work saved under the pause (alive while that work holds the binding); it counts
# nowhere and is dropped when the work is gone or past ``max_open_interactions`` entries.
_pause_slots: dict[str, _Paused] = {}


def _prune_pause_slots_locked(cap: int) -> None:
    """Drop collected pauses whose saved work is gone, then the oldest beyond ``cap``."""
    collected = []
    for token, slot in list(_pause_slots.items()):
        if slot.interaction() is not None:
            continue
        if slot.binding() is None:
            del _pause_slots[token]
        else:
            collected.append(token)
    for token in collected[: max(0, len(collected) - cap)]:
        del _pause_slots[token]


class _Continuation:
    """The latest object continuing a run restored from a JSON snapshot in this process."""

    __slots__ = ("__weakref__", "current")

    def __init__(self, current: Interaction) -> None:
        self.current = weakref.ref(current)


# Every object of a restored run, the superseded ones included, shares one binding. Weak both ways:
# a binding never keeps a run alive.
_continuations: weakref.WeakKeyDictionary[Interaction, _Continuation] = weakref.WeakKeyDictionary()


def continuation(interaction: Interaction) -> _Continuation:
    """A stable, content-free binding for saved framework contexts (internal)."""
    binding = _continuations.get(interaction)
    if binding is None:
        # A span start racing a pause or restore (which binds under this lock) must get the same binding.
        with _registry_lock:
            binding = _continuations.get(interaction)
            if binding is None:
                binding = _continuations[interaction] = _Continuation(interaction)
    return binding


class SpanPin:
    """A product span's owner from its start (internal).

    Held strongly while the owner runs, so a reused ID never names another tenant; once the owner pauses
    only weakly, with its continuation binding, so a dropped paused run is still collectable.
    """

    __slots__ = ("__weakref__", "binding", "strong", "weak")

    def __init__(self, owner: Interaction) -> None:
        self.strong: Interaction | None = owner
        self.weak = weakref.ref(owner)
        self.binding = continuation(owner)
        with owner._lock:
            if owner._pins is None:  # made on the first pin: most runs own no OpenTelemetry span
                owner._pins = weakref.WeakSet()
            owner._pins.add(self)

    def resolve(self) -> Interaction | None:
        owner = self.strong or self.weak()
        return continued_interaction(owner) if owner is not None else self.binding.current()


def continued_interaction(interaction: Interaction | None) -> Interaction | None:
    """The object now carrying ``interaction``'s run: its latest JSON restore here, else itself (internal).

    For owners kept across a pause (a framework's finished runs): the paused object a restore
    superseded must not be revived next to its continuation.
    """
    binding = _continuations.get(interaction) if interaction is not None else None
    current = binding.current() if binding is not None else None
    return current if binding is not None else interaction


_next_sweep = 0.0
SWEEP_EVERY_S = 1.0
"""At most one TTL sweep per second, piggy-backed on interaction starts (no timer thread)."""
_sweeping = threading.local()


def _sweep_open(force: bool = False) -> None:
    """End interactions open past ``limits.interaction_ttl_ms`` as ``incomplete`` (``ttl_expired``)."""
    global _next_sweep
    now = time.monotonic()
    if (not force and now < _next_sweep) or getattr(_sweeping, "active", False):
        return
    _next_sweep = now + SWEEP_EVERY_S
    cutoff = now - _limits().interaction_ttl_ms / 1000
    with _registry_lock:
        stale = [i for i in list(_open_interactions.values()) if not i.ended and i._started < cutoff]
    if not stale:
        return
    _sweeping.active = True  # ending one never starts another sweep
    try:
        for interaction in stale:
            interaction._end_by_sdk("ttl_expired")
    finally:
        _sweeping.active = False
    report_sdk(
        "limit_reached",
        "interactionTtlMs",
        f"{len(stale)} interaction(s) stayed open past limits.interaction_ttl_ms; ended as incomplete",
    )


def _identity(interaction: Interaction) -> tuple[str, str | None, str | None, str | None]:
    return (interaction.id, interaction.conversation_id, interaction.user_id, interaction.anonymous_id)


def _register_interaction(interaction: Interaction, *, restored: bool, token: str | None = None) -> bool:
    """Admit atomically; a restore takes its own live paused slot, else is admitted normally."""
    global _next_owner_order
    try:
        # Sweeps end interactions and emit events, so they must run outside the registry lock.
        _sweep_open()
        cap = _limits().max_open_interactions
        with _registry_lock:
            full = len(_open_interactions) + len(_paused_interactions) >= cap
        if full:
            _sweep_open(force=True)
        with _registry_lock:
            slot = _pause_slots.get(token) if restored and token else None
            if slot is not None and slot.identity != _identity(interaction):
                slot = None  # another tenant's snapshot never takes a pause's registration
            previous = slot.interaction() if slot is not None else None
            if previous is not None and (not previous.paused or previous.ended):
                slot, previous = None, None
            if previous is not None:
                _paused_interactions.pop(id(previous), None)
                _superseded[id(previous)] = previous
                watch = _watched.get(id(previous))
                if watch is not None and slot is not None:
                    watch.binding = slot.binding
                interaction._owner_order = previous._owner_order
                admitted = True
            elif len(_open_interactions) + len(_paused_interactions) < cap:
                _next_owner_order += 1
                interaction._owner_order = _next_owner_order
                admitted = True
            else:
                admitted = False
                _refused[id(interaction)] = interaction
                evicted = _watch_locked(interaction)
            if admitted:
                if slot is not None and token is not None:
                    _pause_slots.pop(token, None)
                    binding = slot.binding()
                    if binding is not None:  # its saved work continues in the restored run
                        binding.current = weakref.ref(interaction)
                        _continuations[interaction] = binding
                _open_interactions[id(interaction)] = interaction
                evicted = _watch_locked(interaction)
        _report_retired_eviction(evicted)
        if admitted:
            return True
        report_sdk(
            "limit_reached",
            "maxOpenInteractions",
            f"limits.max_open_interactions ({cap}) interactions are open; "
            "new ones run untracked until some end",
        )
    except Exception as exc:
        report("internal", "interaction.start", exc)
        return True
    return False


def registry_mark() -> int:
    """The retirement tick now, for a span that starts with no interaction ID (internal)."""
    global _watching
    with defer_reports(), _registry_lock:
        if not _watching:
            _watching = True
            for registry in (_open_interactions, _paused_interactions, _superseded, _refused):
                for interaction in list(registry.values()):
                    watch = _Watch(interaction)
                    if registry is _superseded:
                        binding = _continuations.get(interaction)
                        watch.binding = weakref.ref(binding) if binding is not None else None
                    _watched[id(interaction)] = watch
        _report_retired_eviction(_drain_collected_locked())
        return _retire_tick


def product_span_owner(interaction_id: str, since: int | None = None) -> Interaction | None:
    """Resolve an ID only when exactly one live run owns it.

    A paused original the app still holds after a restore took it over belongs to its restored run
    while that run is the owner, and otherwise owns the ID too. An object still registered after it
    ended is mid-end: it keeps the ID ambiguous until it leaves. With ``since`` (``registry_mark()``
    when a span with no ID started), nothing with the ID may have retired since.
    """
    with defer_reports(), _registry_lock:
        if since is not None:
            _report_retired_eviction(_drain_collected_locked())
            if _retired.get(interaction_id, _retired_floor) > since:
                return None
            # Collected, its callback not run yet (the collector clears weakrefs first): it left.
            if any(w.id == interaction_id and w.ref() is None for w in _watched.values()):
                return None
        owners = [
            i
            for i in list(_open_interactions.values()) + list(_paused_interactions.values())
            if i.id == interaction_id
        ]
        if len(owners) != 1 or owners[0].ended:
            return None
        for held in list(_superseded.values()):
            if held.id == interaction_id and continued_interaction(held) is not owners[0]:
                return None
        if any(i.id == interaction_id for i in list(_refused.values())):
            return None
        return owners[0]


def open_interaction(interaction_id: str, *, include_paused: bool = False) -> Interaction | None:
    """Resolve the newest owner, declining indistinguishable paused identities."""
    with _registry_lock:
        owners = list(_open_interactions.values())
        owners.extend(_paused_interactions.values())
        owner = max(
            (i for i in owners if i.id == interaction_id and not i.ended),
            key=lambda i: i._owner_order,
            default=None,
        )
        # An ID-only detached span cannot distinguish these paused snapshot producers either.
        if (
            owner is not None
            and owner.paused
            and include_paused
            and any(
                i is not owner
                and i.paused
                and not i.ended
                and (i.id, i.conversation_id, i.user_id, i.anonymous_id)
                == (owner.id, owner.conversation_id, owner.user_id, owner.anonymous_id)
                for i in owners
            )
        ):
            return None
        return owner if owner is None or include_paused or not owner.paused else None


@dataclass(slots=True)
class _CallbackScope:
    """One callback entry; pricing reservations live on their owning scope."""

    interaction: Interaction
    pricing: bool = False
    key: tuple[int, Any] | None = None
    previous: _CallbackScope | None = None
    entry: int = 0
    active_pricing: bool = False

    def __enter__(self) -> None:
        owner = self.interaction
        self.key = caller()
        with owner._lock:
            if owner._callback_scopes is None:
                owner._callback_scopes = {}
            self.previous = owner._callback_scopes.get(self.key)
            self.entry = next(callback_sequence)
            owner._callback_scopes[self.key] = self
            self.pricing = self.pricing and _config.credits is not None
            self.active_pricing = self.pricing
            if self.active_pricing:
                owner._pricing_count += 1

    def __exit__(self, *_exc: Any) -> None:
        owner = self.interaction
        with owner._lock:
            assert owner._callback_scopes is not None
            assert self.key is not None
            if self.previous is None:
                del owner._callback_scopes[self.key]
            else:
                owner._callback_scopes[self.key] = self.previous
            if self.active_pricing:
                owner._pricing_count -= 1
                if owner._pricing_condition is not None:
                    owner._pricing_condition.notify_all()


@dataclass(slots=True)
class _PricingLock:
    """Release pricing before notices; allocate a notice buffer only on instability."""

    interaction: Interaction
    notices: list[Exception] | None = None

    def __enter__(self) -> _PricingLock:
        self.interaction._lock.acquire()
        return self

    def append(self, notice: Exception) -> None:
        if self.notices is None:
            self.notices = []
        self.notices.append(notice)

    def __exit__(self, *_exc: Any) -> None:
        self.interaction._lock.release()
        self.interaction._settle_pricing()
        if self.notices is not None:
            for notice in self.notices:
                report("credits_unstable", "credits", notice)


@dataclass(frozen=True)
class InteractionUsageEntry:
    """Completed model calls grouped by agent, purpose, provider, model and tier."""

    provider: str | None
    model: str | None
    call_count: int
    error_count: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cached_input_tokens: int
    cache_write_tokens: int
    agent_name: str | None = None
    call_purpose: str | None = None
    requested_model: str | None = None
    service_tier: str | None = None
    reasoning_tokens: int | None = None
    cache_write_1h_tokens: int | None = None
    server_tool_call_count: int | None = None
    server_tool_cost_usd: float | None = None
    cost_usd: float | None = None
    cost_source: CostSource | None = None
    credits: float | None = None


@dataclass(frozen=True)
class InteractionUsage:
    """Usage and cost for one interaction segment, with unknown values set to ``None``."""

    call_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int | None = None
    total_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float | None = None
    cost_source: CostSource | None = None
    credits: float | None = None
    breakdown: tuple[InteractionUsageEntry, ...] = ()


class Interaction:
    """One user prompt and one final answer, however many model calls it takes.

    Create one with :func:`ai_interaction` (or :func:`start_interaction` for frameworks
    with their own lifecycle). Adapters report into the active interaction; for
    hand-instrumented calls use :meth:`record_call`.

    Attributes:
        id: The ``interaction_id`` shared by every event of this answer. Return it to the
            client so feedback can reference it.
        conversation_id: Conversation the interaction belongs to. Minted when unknown,
            because the spec requires it on every event.
        user_id: RudderStack ``userId``.
        anonymous_id: RudderStack ``anonymousId``.
        session_id: ``context.sessionId`` of every event, from the JavaScript SDK's ``rl_session`` cookie.
        feature: Name of the AI feature.
        intent: App-set intent, e.g. ``refund_request``.
        outcome: App-set outcome, e.g. ``resolved``.
        trace_id: ID of the same interaction in a tracing tool.
            MCP servers keep it from ``com.rudderstack/trace_id`` only as a UUID or 32 hex digits.
        trigger: ``user`` or ``system``.
        account_id: Customer, workspace or tenant the work is for.
        agent_version: App release or configuration version; falls back to ai_context.
        variant: App experiment arm or rollout variant; falls back to ai_context.
        on_behalf_of: The human who requested or owns the work.
        trigger_source: Why the run started (``schedule``, ``webhook``, ``agent``...).
        task_name: The job or task being run.
        parent_interaction_id: The interaction that started this one.
        trigger_event_id: The ID of the update that started the run (e.g. an MCP Events ``event_id``).
        surface: Where the user met the AI (``web``, ``slack``...).
        capture_content: Whether any kind of content is sent (the boolean ``capture_content`` meaning).
        capture: The content capture policy in force, resolved when the interaction started (internal).
        tool_breakdown: Whether ``tool_breakdown`` is sent.
        integration: The first adapter that reported into this interaction.
    """

    # Set only by a pause or a first pinned span. Class-level defaults keep them out of every
    # instance's __dict__, which sits one attribute under a size step that doubles its memory.
    _pause_token: str | None = None
    _pause_context: Any = _UNSET  # the snapshot context's JSON form, taken at the pause that pauses
    _pause_hides_session = False  # the app's own sessionId has no form in the snapshot
    _pins: weakref.WeakSet[SpanPin] | None = None
    _start_context: AIContext | None = None

    # IDs earlier segments counted, oldest first (at most max_calls_per_interaction): a report of one
    # again after a pause finds no record, so without this it would count a second time. Set on the
    # instance at the first ID, so runs that never pause add no instance attribute.
    _counted_tool_ids: OrderedDict[str, None] | None = None
    # IDs of this segment's tool calls folded past the cap, oldest first (at most
    # max_calls_per_interaction), so a later outcome reaches its group. Set on the instance at the first.
    _folded_by_id: OrderedDict[str, _FoldedCall] | None = None
    # A tool call held a payload: every rule run from now on sends the copies taken at report time.
    _held_payload = False

    def __init__(
        self,
        *,
        user_id: str | None = None,
        anonymous_id: str | None = None,
        conversation_id: str | None = None,
        one_shot: bool = False,
        interaction_id: str | None = None,
        feature: str | None = None,
        intent: str | None = None,
        trace_id: str | None = None,
        trigger: Trigger = "user",
        analytics: AnalyticsClient | None = None,
        capture_content: bool | CaptureContent | None = None,
        integration: str | None = None,
        context: Mapping[str, Any] | None = None,
        account_id: str | None = None,
        agent_version: str | None = None,
        variant: str | None = None,
        on_behalf_of: str | None = None,
        trigger_source: str | None = None,
        task_name: str | None = None,
        parent_interaction_id: str | None = None,
        tool_breakdown: bool | None = None,
        request: Any = None,
        cookies: CookieSource | None = None,
        identity_from_cookies: bool | None = None,
        classify: bool | None = None,
        surface: Surface | None = None,
        trigger_event_id: str | None = None,
        resume: Mapping[str, Any] | None = None,
    ) -> None:
        fresh_options = None
        if resume is not None:
            fresh_options = dict(locals())
            fresh_options.pop("self")
            fresh_options.pop("fresh_options")
            fresh_options["resume"] = None
        # Outside the startup guard: an invalid capture_content mapping raises to the caller.
        capture_content = capture_content_of(capture_content)
        # Safe values first: when reading the arguments fails, the interaction runs untracked.
        self._untracked = False
        self._owner_order = 0
        self.user_id: str | None = None
        self.anonymous_id: str | None = None
        self.session_id: int | None = None
        self.id: str = interaction_id if isinstance(interaction_id, str) and interaction_id else _new_id()
        self.conversation_id: str = self.id if one_shot else _new_id()
        self.feature: str | None = None
        self.intent: str | None = None
        self.outcome: str | None = None
        self._sdk_trace_id: str | None = None
        self.trace_id: str | None = None
        self.trigger: Trigger = "system"
        self.account_id: str | None = None
        self.on_behalf_of: str | None = None
        self.agent_version: str | None = None
        self.variant: str | None = None
        self.confidence: Confidence | None = None
        self._compactions = 0
        self.trigger_source: str | None = None
        self.task_name: str | None = None
        self.parent_interaction_id: str | None = None
        self.trigger_event_id: str | None = None
        self.surface: str | None = None
        self.capture = NO_CAPTURE
        self.capture_content = False
        self.tool_breakdown = False
        self.classify = False
        self.integration: str | None = None
        self._analytics: AnalyticsClient | None = None
        self._adapter_analytics: AnalyticsClient | None = None
        self._track_context: Mapping[str, Any] | None = None
        self._request_state: RequestState | None = None
        self._init_state()
        try:
            snapshot = _resume_snapshot(resume)
            if snapshot:
                from ._span import valid_trace_id

                if valid_trace_id(snapshot.get("sdk_trace_id")):
                    self._sdk_trace_id = snapshot["sdk_trace_id"]
            if snapshot is not None:
                # The paused run's own values win over the arguments.
                f = {k: _text_or_none(snapshot.get(k)) or None for k in _RESUMED_FIELDS}
                user_id, anonymous_id, feature = f["user_id"], f["anonymous_id"], f["feature"]
                surface = cast("Surface | None", f["surface"])
                account_id, on_behalf_of, intent = f["account_id"], f["on_behalf_of"], f["intent"]
                trace_id, trigger_source, task_name = f["trace_id"], f["trigger_source"], f["task_name"]
                trigger_event_id, parent_interaction_id = f["trigger_event_id"], f["parent_interaction_id"]
                conversation_id = snapshot["conversation_id"]
                trigger = "system" if snapshot.get("trigger") == "system" else "user"
                self.id = snapshot["interaction_id"]
                self._resumed = True
                self._pause_count = int(_non_negative(snapshot.get("pause_count")))
                for pair in snapshot.get("seen_response_ids", []) or []:
                    if len(self._seen_response_ids) >= _limits().max_calls_per_interaction:
                        break
                    if (
                        isinstance(pair, list | tuple)
                        and len(pair) == 2
                        and all(isinstance(v, str) for v in pair)
                    ):
                        self._seen_response_ids.add((pair[0], pair[1]))
                waited = max(0.0, time.time() - _non_negative(snapshot.get("paused_at")) / 1000)
                self._paused_ms = _non_negative(snapshot.get("total_paused_ms")) + waited * 1000
            started_in = _ctx_var.get()
            ctx = started_in or AIContext()
            # Restored by join_interaction. A run resumed from a snapshot keeps only its own fields. With
            # no context set at the start nothing is kept (a fresh empty one would sit on every run).
            if snapshot is not None:
                self._start_context = AIContext(identity_from_cookies=False)
            elif started_in is not None:
                self._start_context = started_in
            # Explicit values > the context's > JavaScript SDK cookies (the interaction's, else context's).
            if identity_from_cookies is None:
                identity_from_cookies = ctx.identity_from_cookies
            source = _cookie_source(request, cookies)
            cookie = _cookie_identity(ctx.cookies if source is None else source, identity_from_cookies)
            self.user_id = user_id or ctx.user_id or _cookie_user(cookie, anonymous_id or ctx.anonymous_id)
            self.anonymous_id = anonymous_id or ctx.anonymous_id or cookie.anonymous_id
            self.session_id = cookie.session_id
            self.conversation_id = conversation_id or ctx.conversation_id or self.conversation_id
            self.feature = feature or ctx.feature
            self.intent = intent
            self.trace_id = trace_id
            self.trigger = trigger
            self.account_id = account_id or ctx.account_id
            self.on_behalf_of = on_behalf_of or ctx.on_behalf_of
            self.agent_version = _text_or_none(agent_version) or _text_or_none(ctx.agent_version)
            self.variant = _text_or_none(variant) or _text_or_none(ctx.variant)
            self.trigger_source = trigger_source
            self.task_name = task_name
            self.parent_interaction_id = parent_interaction_id
            self.trigger_event_id = trigger_event_id
            # An explicit value wins, even an invalid one (then none is sent), as the interaction's context.
            self.surface = valid_surface(surface if surface is not None else ctx.surface)
            self.capture = resolve_capture([_config.capture_content, capture_content_of(capture_content)])
            self.capture_content = self.capture.any
            self.tool_breakdown = _config.tool_breakdown if tool_breakdown is None else tool_breakdown
            # Classified by default when a person asked (trigger "user"), never for background runs.
            self.classify = trigger == "user" if classify is None else classify
            self.integration = integration
            # Resolution order: explicit > context > adapter (adopt_analytics) > global.
            self._analytics = analytics or ctx.analytics
            self._track_context = context if context is not None else ctx.context
            if snapshot is not None:
                # Absent snapshot fields must not inherit a different request's actor or tenant.
                for key in _RESUMED_FIELDS:
                    setattr(self, key, _text_or_none(snapshot.get(key)))
                self.confidence = cast(
                    "Confidence | None", self.confidence if self.confidence in _CONFIDENCES else None
                )
                # The restoring call's context wins per key; the snapshot's fills the rest, never SDK keys.
                stored = snapshot.get("context")
                kept = _detached(app_map(stored, skip=_SDK_CONTEXT_KEYS.__contains__)) if stored else {}
                if kept:
                    # Merged at every use, not now: the restoring call's context object can change.
                    self._track_context = (
                        _RestoredContext(kept, self._track_context)
                        if self._track_context is not None
                        else kept
                    )
                session = snapshot.get("session_id")
                # A cut app session still shadows the saved cookie, even when no context keys survive.
                if _sets_key(stored, "sessionId") and "sessionId" not in kept:
                    session = None
                self.session_id = None if session is None else int(session)
            self._request_state = ctx.request_state
            if snapshot is not None:
                self._restore_pending(snapshot)
        except Exception as exc:
            if fresh_options is not None:
                _warn_emit(
                    "invalid_resume", "resume: not a paused interaction snapshot; starting a new interaction"
                )
                self._counted_tool_ids = None  # the rejected snapshot's IDs must not carry over
                Interaction.__init__(self, **fresh_options)
                return
            self._untracked = True
            if "_start_context" not in vars(self):
                self._start_context = AIContext(identity_from_cookies=False)
            report("internal", "interaction.start", exc)
            return
        pause_token = _text_or_none(snapshot.get("pause_token")) if snapshot is not None else None
        if not _register_interaction(self, restored=snapshot is not None, token=pause_token):
            self._untracked = True
            return

    def _init_state(self) -> None:
        self._started = time.monotonic()
        self._started_ns = time.time_ns()  # spans carry wall-clock times
        self._first_token: float | None = None
        self._span_response_text: str | None = None
        self._span_response_source: _Call | None = None
        self._answer_source: _Call | None = None
        self._calls: list[_Call] = []  # at most max_calls_per_interaction, then folded into _overflow
        self._unadmitted_calls: dict[int, _Call] = {}
        self._overflow: dict[tuple[str | None, ...], _Call] = {}
        self._pending_overflow: dict[tuple[str | None, ...], _Call] = {}
        self._call_count = 0  # every call recorded, stored or folded
        self._call_seq = 0  # calls reported so far, across pauses: the base of call_index
        self._last_call: _Call | None = None
        self._accepted_call: _Call | None = None  # accept_output: its length cap is ignored
        self._last_ok: tuple[_Call, int] | None = None  # the last successful call and its sequence number
        self._tool_overflow: dict[tuple[str | None, str | None, str, str | None], _ToolGroup] = {}
        self._end_reason: str | None = None
        self._seen_response_ids: set[tuple[str, str]] = set()
        self._tool_calls: list[_ToolCall] = []
        self._tool_calls_by_id: dict[str, _ToolCall] = {}
        # Order of the latest model or tool call in this segment, and of each agent's latest model call.
        self._order = 0
        self._agent_calls: dict[str, int] = {}
        self._last_agent = ""  # agent of the latest model call in this segment; "" when it had none
        self._outcome_hint: tuple[ResponseStatus, str | None, int, str | None] | None = None
        self._client_disconnected = False
        self._primary: tuple[str | None, str | None, int, bool] | None = None
        self._pending_prompt: dict[str, Any] | None = None
        self._prompt_time: datetime | None = None
        self._prompt_sent = False
        self._open_streams: list[_OpenStream] = []
        self._span_parents: OrderedDict[tuple[str, str], str | None] = OrderedDict()
        self._tool_events_closed = False  # set once end() has sent the remaining tool events
        self._deferred = False
        self._ending = False
        self._ended = False
        self._lock = threading.RLock()
        self._pricing_condition: threading.Condition | None = None
        self._pricing_count = 0
        self._callback_scopes: dict[tuple[int, Any], _CallbackScope] | None = None
        self._pause_pricing_wait_s = _PAUSE_PRICING_WAIT_S
        self._pending_cap: int | None = None
        # Turn content for intent classification only: kept in memory, never sent.
        self._prompt_text: str | None = None
        self._request_messages: Any = None
        self._answer_text: str | None = None
        self._classification: _classify.Handle | None = None
        self._evaluation: _classify.Handle | None = None
        self._paused_at: float | None = None  # wall clock (s) when the current pause started
        self._pausing = False
        self._paused_properties: dict[str, Any] | None = None
        self._pause_count = 0
        self._paused_ms = 0.0
        self._resumed = False  # continued from a ``resume`` snapshot

    def __repr__(self) -> str:
        return f"<Interaction {self.id} conversation={self.conversation_id} ended={self._ended}>"

    # ---------------------------------------------------------------- identity / client

    @property
    def interaction_id(self) -> str:
        """Alias of :attr:`id`."""
        return self.id

    @property
    def analytics(self) -> AnalyticsClient | None:
        """The RudderStack client events of this interaction go to."""
        return self._analytics or self._adapter_analytics or _config.analytics

    @property
    def ended(self) -> bool:
        """Whether ``ai_response_received`` was already emitted."""
        return self._ended

    def usage(self) -> InteractionUsage:
        """Usage and cost of the model calls finished so far: what ``ai_response_received`` would report now.

        Covers the current segment, so a pause starts it again from zero. Sends and changes nothing,
        and never waits for pricing. Never raises.
        """
        try:
            with self._lock:
                calls = self._all_calls()
                if self._tool_events_closed:  # end() already removed the redundant span calls
                    return _usage_snapshot(_usage_properties(calls))
                span_calls = [
                    replace(call, span_source=call.span_source.copy()) if call.span_source else call
                    for call in self._calls
                ]
                skipped = self._skipped_span_calls(span_calls)
                if skipped:
                    calls = [call for index, call in enumerate(calls) if index not in skipped]
                # Merged reports past the cap wait for their credits; end() counts them as they are.
                # A sequence means end() already admitted the call.
                calls += [
                    call
                    for call in self._unadmitted_calls.values()
                    if call.matched and call.report_sequence < 0
                ]
                return _usage_snapshot(_usage_properties(calls))
        except Exception:
            return InteractionUsage()

    @sdk_callback
    def _custom_properties(
        self, props: Mapping[str, Any], computed: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        dropped = _content_dropped(self.capture)
        return app_map(
            props,
            skip=lambda k: (
                dropped(k)
                or _property_name(k) in _RESERVED_PROPERTIES
                or (computed is not None and _property_name(k) in computed)
            ),
        )

    def _sdk_scope(self, pricing: bool = False) -> _CallbackScope:
        return _CallbackScope(self, pricing)

    def _settle_pricing(self) -> None:
        """Release this report's wait reservation after publication, before delivery/notices."""
        if not self._pricing_count:
            return
        with self._lock:
            scope = self._callback_scopes.get(caller()) if self._callback_scopes else None
            while scope is not None and not scope.pricing:
                scope = scope.previous
            if scope is not None and scope.active_pricing:
                scope.active_pricing = False
                self._pricing_count -= 1
                if self._pricing_condition is not None:
                    self._pricing_condition.notify_all()

    @property
    def paused(self) -> bool:
        """Whether the run is paused (:meth:`pause`) and not resumed or ended yet."""
        return self._pausing or self._paused_at is not None

    @guarded("interaction.adopt_analytics")
    def adopt_analytics(self, analytics: AnalyticsClient | None) -> None:
        """Offer an adapter's client. Used only without an explicit or context client; first wins.

        Deprecated: internal (adapters only), removed in 1.0.
        """
        if analytics is None or self._analytics is not None:
            return
        with self._lock:
            if self._adapter_analytics is None:
                self._adapter_analytics = analytics

    @guarded("interaction.note_integration")
    def note_integration(self, integration: str | None) -> None:
        """Record the reporting adapter for ``context.wrapperLibrary.integration``; first wins.

        Deprecated: internal (adapters only), removed in 1.0.
        """
        if integration and self.integration is None:
            self.integration = integration

    @guarded("interaction.send")
    @sdk_callback
    def _send(self, event: str, props: dict[str, Any], timestamp: datetime | None = None) -> None:
        if self._untracked:
            return
        _emit(
            self.analytics,
            event,
            self.user_id,
            self.anonymous_id,
            props,
            integration=self.integration,
            context=self._message_context,
            timestamp=timestamp,
        )

    @property
    def _message_context(self) -> Mapping[str, Any] | None:
        """The message ``context`` of every event of this run: its own, with the cookie session."""
        return _with_session(self._track_context, self.session_id)

    def _base_properties(self) -> dict[str, Any]:
        props: dict[str, Any] = {
            "conversation_id": self.conversation_id,
            "interaction_id": self.id,
        }
        if self.feature:
            props["feature"] = self.feature
        run = {
            "surface": self.surface,
            "account_id": self.account_id,
            "on_behalf_of": self.on_behalf_of,
            "agent_version": self.agent_version,
            "variant": self.variant,
            "trigger_source": self.trigger_source,
            "trigger_event_id": self.trigger_event_id,
            "task_name": self.task_name,
            "parent_interaction_id": self.parent_interaction_id,
        }
        props.update({k: v for k, v in run.items() if v})
        return props

    # ---------------------------------------------------------------- app-set fields

    def set_intent(self, intent: str) -> None:
        """Set the intent. Goes on ``ai_response_received``, and on the prompt event if not yet sent."""
        self.intent = intent

    def set_outcome(self, outcome: str) -> None:
        """Set the outcome (``resolved``, ``escalated``...). Goes on ``ai_response_received``."""
        self.outcome = outcome

    @guarded("interaction.accept_output")
    def accept_output(self) -> None:
        """Mark the latest call's output as accepted although it stopped at the output token cap.

        That cap then no longer makes the answer ``incomplete`` or turns a later ``app_error``
        into ``length``. The call keeps its ``finish_reason``. A later call that hits the cap
        counts again.
        """
        with self._lock:
            self._accepted_call = self._last_call
            # An adapter may have reported the same cap as a hint for this call.
            hint = self._outcome_hint
            if hint is not None and hint[1] == "length" and hint[2] == self._call_count:
                self._outcome_hint = None

    def _finish_outcome(self, call: _Call) -> tuple[ResponseStatus, str] | None:
        """What the call's finish reason makes of the answer; an accepted length cap makes nothing."""
        outcome = _FINISH_OUTCOMES.get(call.finish_reason or "")
        return (
            None
            if outcome is not None and outcome[1] == "length" and call is self._accepted_call
            else outcome
        )

    def set_confidence(self, confidence: Confidence | None) -> None:
        """Set app confidence: low, medium or high; invalid values are ignored."""
        if confidence is not None and not (isinstance(confidence, str) and confidence in _CONFIDENCES):
            _warn_emit(
                "invalid_confidence",
                "invalid confidence of type %s; not sent",
                _debug.value_type_name(confidence),
            )
            return
        self.confidence = confidence

    def record_compaction(self, count: int = 1) -> None:
        """Count context compactions, sent as compaction_count when positive."""
        with self._lock:
            if not self._ended:
                self._compactions += _count(count)

    def set_trace_id(self, trace_id: str) -> None:
        """Link the interaction to a tracing tool (Langfuse, LangSmith, OTel)."""
        self.trace_id = trace_id

    @guarded("interaction.set_primary_model")
    def set_primary_model(
        self, model: str | None, provider: str | None = None, *, persistent: bool = False
    ) -> None:
        """Override which model produced the answer (default: the last successful call).

        Applies to the calls recorded so far; persistent selections survive later calls.
        """
        with self._lock:
            if self._primary is not None and self._primary[3] and not persistent:
                return
            self._primary = (provider, model, self._call_count, persistent)

    # ---------------------------------------------------------------- reporting API

    @guarded("interaction.emit_prompt")
    def emit_prompt(
        self,
        *,
        input_method: str | None = None,
        prompt_text: str | None = None,
        attachment_count: int | None = None,
        attachment_types: Iterable[AttachmentType | str] | None = None,
    ) -> None:
        """Queue ``ai_user_prompt_created``.

        It is held until the first model call starts (or the interaction ends), so it goes
        through the same client and carries the same integration tag as the response
        event. It is sent with its original timestamp.

        Args:
            input_method: How the prompt was entered, e.g. ``text`` or ``voice``.
            prompt_text: The prompt. Sent only with content capture on.
            attachment_count: Files the user attached to the prompt.
            attachment_types: Kinds attached: ``image``, ``audio``, ``video``, ``pdf`` or ``file`` (any
                other document), each sent once. Never file names or content.
        """
        if self._untracked:
            return
        props = self._base_properties()
        self._note_prompt(prompt_text)
        if input_method:
            props["input_method"] = input_method
        props.update(_attachments(attachment_count, attachment_types))
        if prompt_text is not None and self.capture.answer_text:
            masked = redact_text(prompt_text)
            if masked is not None:
                props["prompt_text"] = masked
        with self._lock:
            self._pending_prompt = props
            self._prompt_time = datetime.now(UTC)

    @sdk_pricing
    def _add_agent(
        self, provider: str | None, model: str | None, response_id: str, agent_name: str | None
    ) -> None:
        """Name the agent of a call already reported under this response ID; never reports one (internal)."""
        if not agent_name:
            return
        key = (router_vendor(_text_or_none(provider), _text_or_none(model)) or "", response_id)
        with self._pricing_lock() as notices:
            for seen in self._calls:
                if (seen.provider or "", seen.response_id) == key:
                    # As a repeat report would: restamped and repriced for its agent.
                    self._enrich_repeat(seen, notices, agent_name, None, None, None, None)
                    return

    @guarded("interaction.flush_prompt")
    def flush_prompt(self) -> None:
        """Send the held prompt event now. Adapters call this when a model call starts.

        Deprecated: internal (adapters only), removed in 1.0.
        """
        with self._lock:
            props, self._pending_prompt = self._pending_prompt, None
            if props is None or self._prompt_sent:
                return
            self._prompt_sent = True
        if self.intent:
            props["intent"] = self.intent
        # A held prompt is sent late but must keep the time the user asked.
        self._send("ai_user_prompt_created", props, timestamp=self._prompt_time)

    @guarded("interaction.record_call", default=False)
    @complete_wrapper_call
    def record_call(
        self,
        *,
        provider: str | None,
        model: str | None,
        requested_model: str | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        reasoning_tokens: int | None = None,
        cached_input_tokens: int = 0,
        cache_write_tokens: int = 0,
        cache_write_1h_tokens: int = 0,
        cost_usd: float | None = None,
        call_count: int = 1,
        error_count: int | None = None,
        agent_name: str | None = None,
        response_id: str | None = None,
        finish_reason: str | None = None,
        error_type: str | None = None,
        usage_known: bool = True,
        started_ns: int | None = None,
        ended_ns: int | None = None,
        output_text: Any = None,
        integration: str | None = None,
        service_tier: str | None = None,
        server_tool_calls: Mapping[str, int] | None = None,
        credits: float | None = None,
        call_purpose: str | None = None,
        fallback_used: bool | None = None,
        byok: bool | None = None,
        first_token_ns: int | None = None,
        input_messages: Any = None,
        output_tool_calls: Any = None,
    ) -> bool:
        """Report one model call, or ``call_count`` calls aggregated.

        Args:
            provider: OTel ``gen_ai.provider.name`` style value (``openai``, ``anthropic``...).
            model: Model that served the call.
            requested_model: Model the application requested. Sent only when a router or fallback served
                another model (not for a dated version of the same model).
            input_tokens: All input tokens, INCLUDING cached and cache-write tokens.
            output_tokens: Output tokens, including reasoning tokens when the provider reports them that way.
            reasoning_tokens: Reasoning or thinking tokens (part of ``output_tokens``), or ``None`` when the
                provider does not report them. An explicit zero is preserved.
            cached_input_tokens: Cache-read tokens (part of ``input_tokens``).
            cache_write_tokens: Cache-write tokens (part of ``input_tokens``).
            cache_write_1h_tokens: One-hour cache-write tokens (part of ``cache_write_tokens``), priced
                at ``cache_write_1h_per_mtok``.
            cost_usd: Cost reported by the framework. Wins over estimated costs unless
                ``prefer_registered_prices`` applies. A failed call without one stays unpriced.
            call_count: Number of calls this record stands for.
            error_count: Failed calls this aggregate represents. Defaults to ``call_count`` when
                ``error_type`` is set, otherwise zero.
            agent_name: Agent or subagent that made the call.
            response_id: Provider response ID, used to de-duplicate reports.
            finish_reason: Provider finish/stop reason.
            error_type: Set when the call failed (``rate_limit``, ``timeout``...).
            usage_known: ``False`` when token counts are unavailable (e.g. a stream cut off before
                its usage arrived), so the call is left unpriced instead of priced at $0.
            started_ns: When the call started (``time.time_ns()``). With tracing ``product_events``, a
                span of the same provider overlapping the call is taken as the same call when either
                lacks a response ID, so it is counted once.
            ended_ns: When the call ended (``time.time_ns()``); default: now.
            output_text: The call's answer text, given to a configured classifier. With ``emit_llm_calls``
                and ``capture_content`` it is also sent, masked, as the call event's ``output_text``.
            input_messages: What was sent on this call, as GenAI messages
                (``[{"role": "user", "parts": [{"type": "text", "content": "..."}]}]``). Sent as
                ``input_messages`` (with ``input_truncated`` when the size cap cut it) under the same rule.
            output_tool_calls: Tool calls the model requested (``{"id", "name", "arguments"}``; ``id`` is
                the call's ``tool_call_id``, JSON-string arguments are parsed), sent as ``output_tool_calls``
                under the same rule.
            integration: Your adapter's name for ``context.wrapperLibrary.integration`` (first wins).
            service_tier: The tier the provider reports (``default``, ``flex``, ``priority``, ``batch``...),
                normalised to ``batch``, ``flex``, ``standard``, ``fast`` or ``other``. Estimated costs
                apply its multiplier.
            credits: App credits for this call; overrides the configured credit hook.
            call_purpose: App-set purpose; included in the usage grouping.
            fallback_used: Whether the app selected a fallback model or provider.
            byok: Whether the call used the end customer's provider key.
            first_token_ns: Observed first streamed output timestamp in time.time_ns() units. On a
                successful call with valid call timing (``started_ns`` supplied and the token within
                the call's start/end boundaries), it also sets the answer's ``time_to_first_token_ms``
                (earliest wins).
            server_tool_calls: Provider-hosted tool calls billed per call, by kind: ``{"web_search": 2}``.

        Returns:
            ``True`` for a new call or an accepted twin merge; ``False`` for a replay or ended interaction.
        """
        self.note_integration(integration)

        def publish(source: _Call | None, text: Any = output_text) -> None:  # called with the lock held
            if error_type is None:
                self._note_answer(text, source)

        recorded = self._record(
            publish=publish,
            provider=provider,
            model=model,
            requested_model=requested_model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            cached_input_tokens=cached_input_tokens,
            cache_write_tokens=cache_write_tokens,
            cache_write_1h_tokens=cache_write_1h_tokens,
            cost_usd=cost_usd,
            call_count=call_count,
            error_count=error_count,
            agent_name=agent_name,
            response_id=response_id,
            finish_reason=finish_reason,
            error_type=error_type,
            usage_known=usage_known,
            started_ns=started_ns,
            ended_ns=ended_ns,
            service_tier=service_tier,
            server_tool_calls=server_tool_calls,
            credits=credits,
            call_purpose=call_purpose,
            fallback_used=fallback_used,
            byok=byok,
            first_token_ns=first_token_ns,
            input_messages=input_messages,
            output_text=output_text,
            output_tool_calls=output_tool_calls,
        )
        if not recorded:  # rejected reports may still supply answer text
            with self._lock:
                publish(None)
        return recorded

    @guarded("interaction.record_span_call", default=False)
    def record_span_call(
        self,
        *,
        started_ns: int,
        ended_ns: int,
        output_text: Any = None,
        first_token_ns: int | None = None,
        **call: Any,
    ) -> bool:
        """Report a call built from an OpenTelemetry LLM span (internal, tracing ``product_events``).

        ``call`` takes :meth:`record_call`'s arguments; see ``started_ns`` there for how it is matched
        against the same call reported by a wrapper.

        Deprecated: internal (adapters only), removed in 1.0.
        """

        def publish(source: _Call | None, text: Any = output_text) -> None:  # called with the lock held
            if self._untracked or not self.accepts_span_calls or self._paused_at is not None:
                return
            if call.get("error_type") is None:
                if self.capture.answer_text:
                    self._span_response_text = text if isinstance(text, str) else None
                    # Publication uses detached text even when the call slot was folded.
                    self._span_response_source = source
                self._note_answer(text, source)
            if first_token_ns is not None:
                mark = self._started + (first_token_ns - self._started_ns) / 1e9
                # The earliest mark wins; one before the interaction started is not its first token.
                if mark >= self._started and (self._first_token is None or mark < self._first_token):
                    self._first_token = mark

        recorded = self._record(
            started_ns=started_ns,
            ended_ns=ended_ns,
            first_token_ns=first_token_ns,
            from_span=True,
            output_text=output_text,
            publish=publish,
            **call,
        )
        if not recorded:  # rejected reports may still supply span text or first-token timing
            with self._lock:
                publish(None)
        return recorded

    def _enrich_repeat(
        self,
        seen: _Call,
        notices: _PricingLock,
        agent_name: str | None,
        call_purpose: str | None,
        fallback_used: bool | None,
        byok: bool | None,
        credits: float | None,
    ) -> None:
        """Enrich and reprice a retained response without replacing its usage. Lock held."""
        details = _call_details.get() or {}
        purpose = _text_or_none(call_purpose) or _text_or_none(details.get("call_purpose"))
        fallback = fallback_used if isinstance(fallback_used, bool) else details.get("fallback_used")
        own_byok = byok if isinstance(byok, bool) else details.get("byok")
        enriches = any(
            old is None and new is not None
            for old, new in (
                (seen.agent_name, agent_name),
                (seen.call_purpose, purpose),
            )
        )
        enriches = enriches or any(
            isinstance(new, bool) and old != new
            for old, new in ((seen.fallback_used, fallback), (seen.byok, own_byok))
        )
        priced = None if seen.error_type == "cancelled" else credits_of(credits)
        explicit = priced is not None
        if not enriches and not (
            explicit and seen.matched and not seen.credits_explicit and seen.pricing_active is not None
        ):
            return
        agent = seen.agent_name if seen.agent_name is not None else agent_name
        purpose = seen.call_purpose if seen.call_purpose is not None else purpose
        fallback = fallback if isinstance(fallback, bool) else seen.fallback_used
        own_byok = own_byok if isinstance(own_byok, bool) else seen.byok
        if (
            priced is None
            and seen.error_type is not None
            and (seen.error_type != "cancelled" or seen.credits_explicit)
        ):
            priced = seen.credits
        metadata = (agent, purpose, fallback, own_byok)
        seen.pricing_revision += 1
        # Nested repeats must see this enrichment and price the combined metadata.
        named = not seen.agent_name and bool(agent)
        seen.agent_name, seen.call_purpose, seen.fallback_used, seen.byok = metadata
        if named:
            self._restamp_call(seen)
        if not seen.credits_explicit:
            seen.credits, seen.credits_explicit = priced, explicit
            self._price_credits(seen, notices)
        if (
            self._ended
            or self._paused_at is not None
            or self._pausing
            or not any(call is seen for call in self._calls)
        ):
            return
        self._settle_pricing()
        self._lock.release()
        try:
            self._emit_pending_calls(ready_only=True)
        finally:
            self._lock.acquire()

    def _pricing_lock(self) -> _PricingLock:
        return _PricingLock(self)

    def _price_credits(self, call: _Call, notices: _PricingLock, *, unadmitted: bool = False) -> None:
        """Price the current basis with the lock held between hook invocations."""
        hook = _config.credits
        if call.pricing_active is not None:
            return
        revision = call.pricing_active = call.pricing_revision
        try:
            if not hook:
                return
            while call.error_type is None and call.usage_known and not call.credits_explicit:
                call.credits = None
                if call.pricing_attempts >= 3:
                    notices.append(RuntimeError("pricing basis changed during three credits attempts"))
                    return
                revision = call.pricing_active = call.pricing_revision
                basis = call.credit_basis()
                ended = self._ended
                retained = self._calls
                call.pricing_attempts += 1
                self._lock.release()
                try:
                    raw = hook(basis)
                    priced = credits_of(raw)
                    if raw is not None and priced is None:
                        raise ValueError("credits hook must return a finite nonnegative amount or None")
                except Exception as exc:
                    report("user_callback", "credits", exc)
                    return
                finally:
                    self._lock.acquire()
                if call.pricing_active != revision or (
                    not unadmitted
                    and (
                        ended != self._ended
                        or (self._ended and not self.accepts_span_calls)
                        or (retained is not self._calls and not any(seen is call for seen in self._calls))
                    )
                ):
                    return
                if revision == call.pricing_revision:
                    call.credits = priced
                    return
        finally:
            if call.pricing_active == revision:
                call.pricing_active = None
                call.pricing_attempts = 0
                call.pricing_twin = False

    def _price_unadmitted(self, call: _Call, notices: _PricingLock, *, report_identity: int) -> None:
        """Expose reports awaiting admission to twin matching, not to interaction accounting."""
        self._unadmitted_calls[report_identity] = call
        try:
            self._price_credits(call, notices, unadmitted=True)
        finally:
            self._unadmitted_calls.pop(report_identity, None)

    @staticmethod
    def _closest_twin(call: _Call, candidates: Iterable[_Call]) -> _Call | None:
        twins = (
            (distance, candidate)
            for candidate in candidates
            if (distance := candidate.twin_distance(call)) is not None
        )
        return min(twins, key=lambda twin: twin[0], default=(0, None))[1]

    @sdk_pricing
    def _record(
        self,
        *,
        provider: str | None,
        model: str | None,
        requested_model: str | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        reasoning_tokens: int | None = None,
        cached_input_tokens: int = 0,
        cache_write_tokens: int = 0,
        cache_write_1h_tokens: int = 0,
        cost_usd: float | None = None,
        call_count: int = 1,
        error_count: int | None = None,
        agent_name: str | None = None,
        response_id: str | None = None,
        finish_reason: str | None = None,
        error_type: str | None = None,
        usage_known: bool = True,
        started_ns: int | None = None,
        ended_ns: int | None = None,
        from_span: bool = False,
        span_source: SpanSource | None = None,
        service_tier: str | None = None,
        server_tool_calls: Mapping[str, int] | None = None,
        credits: float | None = None,
        call_purpose: str | None = None,
        fallback_used: bool | None = None,
        byok: bool | None = None,
        first_token_ns: int | None = None,
        input_messages: Any = None,
        output_text: Any = None,
        output_tool_calls: Any = None,
        publish: Callable[[_Call | None, Any], None] | None = None,
    ) -> bool:
        from ._span import _completing

        handle = _completing.get() if not from_span else None
        _completing.set(None)
        if self._untracked:
            return False
        # Bad input is dropped, never raised: a non-string field is left out, the call still counts.
        provider, model, requested_model = map(_text_or_none, (provider, model, requested_model))
        agent_name, response_id, service_tier = map(_text_or_none, (agent_name, response_id, service_tier))
        finish_reason = _text_or_none(finish_reason)
        raw_error: Any = error_type
        if raw_error is not None and not isinstance(raw_error, str):
            error_type = "api_error"  # still a failed call
        self.flush_prompt()  # a call recorded by hand counts as the first call too
        tier = normalize_service_tier(provider, service_tier)
        provider = router_vendor(provider, model)
        requested_model = routed_model(requested_model, model)
        agent_name, finish_reason = agent_name or None, finish_reason or None  # "" is absent
        # Masked here, outside the lock (the hook is the app's), so an event never holds unmasked content.
        store = (
            (self.captures_wrapper_content and not from_span)
            or self.captures_call_content
            or (from_span and self.captures_span_call_content)
        )
        from ._call_content import Projection

        def resolved_content(messages: Any, text: Any) -> None:
            nonlocal output_text
            projected_output = isinstance(output_text, Projection)
            if self._wants_text and projected_output:
                self._answer_text = text if isinstance(text, str) else None
            # An empty list too: the serializers left no message content.
            if self._wants_text and isinstance(messages, list):
                # A failed serializer leaves a null marker: skip it, never fail the call.
                self._request_messages = [
                    {"role": m.get("role"), "content": _text_parts(m.get("parts"))}
                    for m in messages
                    if isinstance(m, Mapping)
                ]

            output_text = text if isinstance(text, str) else None

        content = (
            capture_call_content(
                input_messages
                if input_messages is not None
                else (_call_details.get() or {}).get("input_messages"),
                output_text,
                output_tool_calls,
                redact_text,
                resolved_content=resolved_content,
                whole_inputs=self._wants_text,
                store=store,
            )
            if store or self._wants_text or self.capture.answer_text
            else None
        )
        if handle is not None and handle.interaction is not self:
            handle = None
        if handle is not None:
            handle.content = content
            handle.content_captured = True
        with self._pricing_lock() as notices:
            if self._ended and not (from_span and self.accepts_span_calls):
                logger.debug("rudderstack.ai: call reported after interaction %s ended", self.id)
                return False
            timing_known = (
                started_ns is not None
                and math.isfinite(started_ns)
                and (ended_ns is None or math.isfinite(ended_ns))
            )
            ended = ended_ns if ended_ns is not None and math.isfinite(ended_ns) else time.time_ns()
            started = min(started_ns, ended) if timing_known and started_ns is not None else ended
            key = None
            duplicate = None
            if response_id:
                key = (provider or "", response_id)  # response IDs are unique per provider only
                if key in self._seen_response_ids:
                    # Already reported (e.g. by a provider wrapper); a framework may add the agent.
                    for seen in self._calls:
                        if (seen.provider or "", seen.response_id) == key:
                            if seen.from_span != from_span and not seen.matched:
                                if seen.agent_name is None and agent_name is not None:
                                    seen.agent_name = agent_name
                                    seen.pricing_revision += 1
                                    self._restamp_call(seen)
                                duplicate = seen
                            else:
                                self._enrich_repeat(
                                    seen,
                                    notices,
                                    agent_name,
                                    call_purpose,
                                    fallback_used,
                                    byok,
                                    credits,
                                )
                            break
                    if duplicate is None:
                        return False
            if cost_usd is not None and not (
                isinstance(cost_usd, int | float)
                and not isinstance(cost_usd, bool)
                and math.isfinite(cost_usd)
                and cost_usd >= 0
            ):
                cost_usd = None
            if cost_usd is not None:
                cost_usd = float(cost_usd)  # a framework's JSON 0 is an int; the first value types the column
            input_tokens = _count(input_tokens)
            output_tokens = _count(output_tokens)
            # Unknown stays absent; a reported 0 is kept. Never more than output, which already holds it,
            # unless output is 0: a call with reasoning has output, so 0 means its total is unknown.
            if reasoning_tokens is not None:
                reasoning_tokens = _count(reasoning_tokens)
                if output_tokens > 0:
                    reasoning_tokens = min(reasoning_tokens, output_tokens)
            cached_input_tokens = _count(cached_input_tokens)
            cache_write_tokens = _count(cache_write_tokens)
            cache_write_1h_tokens = min(_count(cache_write_1h_tokens), cache_write_tokens)
            server_tools = {str(k): n for k, v in (server_tool_calls or {}).items() if (n := _count(v))}
            call_count = max(_count(call_count), 1)
            error_count = min(
                _count(call_count if error_count is None and error_type else error_count or 0), call_count
            )
            details = _call_details.get() or {}
            call_purpose = _text_or_none(call_purpose) or _text_or_none(details.get("call_purpose"))
            fallback_used = fallback_used if isinstance(fallback_used, bool) else details.get("fallback_used")
            byok = byok if isinstance(byok, bool) else details.get("byok")
            first_token_ns = first_token_ns if first_token_ns is not None else details.get("first_token_ns")
            credits = credits_of(credits)
            call = _Call(
                provider=provider,
                model=canonical_model(model),
                raw_model=model,
                requested_model=requested_model,
                agent_name=agent_name,
                call_count=call_count,
                error_count=error_count,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                reasoning_tokens=reasoning_tokens,
                cached_input_tokens=cached_input_tokens,
                cache_write_tokens=cache_write_tokens,
                cost_usd=None,
                reported_cost=(cost_usd, "reported") if cost_usd is not None else None,
                finish_reason=finish_reason,
                error_type=error_type,
                response_id=response_id,
                cache_write_1h_tokens=cache_write_1h_tokens,
                service_tier=tier,
                server_tool_call_count=sum(server_tools.values()),
                server_tool_calls=server_tools or None,
                from_span=from_span,
                span_source=span_source,
                answer_text=output_text if self._wants_text or self.capture.answer_text else None,
                content=content
                if self.captures_call_content or (from_span and self.captures_span_call_content)
                else None,
                span_id=handle.span_id
                if handle is not None and handle.span_id and not handle.ended
                else None,
                started_ns=started,
                ended_ns=ended,
                usage_known=usage_known,
                credits=credits,
                credits_explicit=credits is not None,
                call_purpose=call_purpose,
                fallback_used=fallback_used if isinstance(fallback_used, bool) else None,
                byok=byok if isinstance(byok, bool) else None,
                latency_ms=round_half_up((ended - started) / 1e6) if timing_known else None,
                time_to_first_token_ms=(
                    round_half_up((first_token_ns - started) / 1e6)
                    if timing_known and first_token_ns is not None and started <= first_token_ns <= ended
                    else None
                ),
            )
            if call.reported_cost is not None:
                call._apply_reported_cost(model)
            elif usage_known and error_type is None:
                call._apply_estimated_cost(model)
            # The answer's first token, as a wrapper marks it; a failed attempt's is not the answer's.
            # Kept on the call, since a twin report can still correct the call to a failure.
            if (
                call.time_to_first_token_ms is not None
                and first_token_ns is not None
                and started_ns is not None
                # The call's window was clamped when it ends before it starts; such timing is not valid.
                and started_ns <= first_token_ns
                # One before the segment start is not the answer's, and kept it would hide a twin's valid one.
                and first_token_ns >= self._started_ns
                and error_type is None
                and not self._ended
                and self._paused_at is None
            ):
                call.answer_first_token_ns = first_token_ns
            # Match an unmatched counterpart by provider, compatible model, and closest overlapping window.
            cap = _limits().max_calls_per_interaction
            if duplicate is None:
                duplicate = self._closest_twin(call, self._calls)
            report_call = call
            reported_call_count = call_count
            price_target = None
            consumed = False
            if duplicate is None:
                unadmitted = self._unadmitted_calls.values()
                provisional = next(
                    (
                        seen
                        for seen in unadmitted
                        if key == (seen.provider or "", seen.response_id)
                        and seen.from_span != from_span
                        and not seen.matched
                    ),
                    None,
                ) or self._closest_twin(call, unadmitted)
                if provisional is not None:
                    self._unadmitted_calls.pop(id(provisional))
                    provisional.merge_twin(call)
                    call = provisional
                    if len(self._calls) < cap:
                        price_target = call
                if price_target is None:
                    segment_calls = self._calls
                    self._price_unadmitted(call, notices, report_identity=id(report_call))
                    consumed = call.matched and (provisional is None or call.report_sequence >= 0)
                    if not consumed:
                        if self._ended and not (from_span and self.accepts_span_calls):
                            return False
                        if key is not None and key in self._seen_response_ids:
                            retained_match = next(
                                (
                                    seen
                                    for seen in self._calls
                                    if (seen.provider or "", seen.response_id) == key
                                ),
                                None,
                            )
                            if (
                                retained_match is not None
                                and retained_match.from_span != from_span
                                and not retained_match.matched
                                and not call.matched
                            ):
                                duplicate = retained_match
                            elif retained_match is not None or segment_calls is self._calls:
                                if (
                                    retained_match is not None
                                    and agent_name
                                    and retained_match.agent_name is None
                                ):
                                    retained_match.agent_name = agent_name
                                    self._restamp_call(retained_match)
                                return False
                        if duplicate is None and not call.matched:
                            duplicate = self._closest_twin(call, self._calls)
            if duplicate is not None:
                # A twin standing for more calls moves the sequence on by the extra.
                self._call_seq += max(0, reported_call_count - duplicate.call_count)
                named = not duplicate.agent_name
                duplicate.merge_twin(call)
                if named and duplicate.agent_name:
                    self._restamp_call(duplicate)
                # Merging does not advance the sequence that invalidates a generic app hint.
                hint = self._outcome_hint
                if (
                    hint is not None
                    and duplicate is self._last_call
                    and hint[1] == "app_error"
                    and (duplicate.error_type or self._finish_outcome(duplicate))
                ):
                    self._outcome_hint = None
                self._note_call_outcome(duplicate, merged=True)
                price_target = duplicate
                if duplicate.response_id and len(self._seen_response_ids) < cap:
                    self._seen_response_ids.add((duplicate.provider or "", duplicate.response_id))
            elif not consumed:
                # Only a new call resumes; a counterpart merged above adds nothing.
                self._resume_span(started) if from_span else self.resume()
                self._admit_call(call, cap)
            if publish is not None:  # before any callback below can pause or end
                publish(duplicate if duplicate is not None else call, output_text)
            if price_target is not None:
                self._price_credits(price_target, notices)
        from ._span import finish_wrapper

        finish_wrapper(handle, self, report_call, content)
        self._emit_pending_calls(ready_only=True)
        self._report_cap()
        return True

    def _admit_call(self, call: _Call, cap: int) -> None:
        if call.response_id and len(self._seen_response_ids) < cap:
            self._seen_response_ids.add((call.provider or "", call.response_id))
        self._call_count += 1
        self._stamp_call(call)
        call.report_sequence = self._call_count - 1
        call.call_index = self._call_seq + 1
        self._call_seq += call.call_count
        self._note_call_outcome(call)
        if len(self._calls) < cap:
            self._calls.append(call)
        else:
            if call.answer_first_token_ns is not None:
                # A call past the cap is never merged again: its first token is settled now.
                self._first_token = self._earlier_token(self._first_token, call.answer_first_token_ns)
                call.answer_first_token_ns = None
            call.span_id = None
            call.answer_text = None
            call.content = None  # calls past the cap only keep totals
            self._fold(call, cap)
            if _config.emit_llm_calls:
                overflow_key = _breakdown_key(call)
                pending = self._pending_overflow.get(overflow_key)
                if pending is None:
                    self._pending_overflow[overflow_key] = replace(
                        call,
                        matched=True,
                        call_event_pending=True,
                        span_source=None,
                        answer_text=None,
                        fold=_Fold(
                            call.error_type is None,
                            call.error_type is None and call.cost_usd is None,
                            bool(call.server_tool_call_count and call.server_tool_cost_usd is None),
                            call.error_type is None and call.credits is None,
                        ),
                    )
                else:
                    _fold_call(pending, call)
        call.call_event_pending = _config.emit_llm_calls

    def _earlier_token(self, earliest: float | None, first_token_ns: int) -> float | None:
        """``earliest`` or a call's first token, whichever is first; one before the segment is not its own."""
        mark = self._started + (first_token_ns - self._started_ns) / 1e9
        return mark if mark >= self._started and (earliest is None or mark < earliest) else earliest

    def _stamp_call(self, call: _Call) -> None:
        """A model call by an agent settles the wait on that agent's earlier tool calls."""
        self._last_agent = call.agent_name or ""
        self._order += 1
        call.order = self._order
        self._agent_calls[self._last_agent] = self._order

    def _restamp_call(self, call: _Call) -> None:
        """Re-key an unnamed call and its tools to the merged agent without moving their order (lock held)."""
        agent = call.agent_name
        # A folded call keeps only totals, under the agent it was folded with.
        if not agent or not call.order or not any(c is call for c in self._calls):
            return
        if self._agent_calls.get(self._last_agent) == call.order:
            self._last_agent = agent
        latest = max((c.order for c in self._all_calls() if not c.agent_name), default=0)
        if latest:
            self._agent_calls[""] = latest
        else:
            self._agent_calls.pop("", None)
        self._agent_calls[agent] = max(self._agent_calls.get(agent, 0), call.order)
        for tool in self._tool_calls:
            if tool.key_call == call.order:
                tool.agent_key = agent

    def _note_call_outcome(self, call: _Call, *, merged: bool = False) -> None:
        """Reconcile outcomes in first-report order, without promoting an older twin (lock held)."""
        if not merged:
            self._last_call = call
        if call.error_type is None:
            if self._last_ok is None or call.report_sequence >= self._last_ok[1]:
                self._last_ok = (call, call.report_sequence)
        elif self._last_ok is not None and self._last_ok[0] is call:
            self._last_ok = None
            for prior in reversed(self._calls):
                if prior is not call and prior.error_type is None:
                    self._last_ok = (prior, prior.report_sequence)
                    break

    def record_span_ancestry(self, trace_id: str, span_id: str, parent_span_id: str | None = None) -> None:
        """Keep bounded non-model ancestry without spans or user callbacks under the lock."""
        with self._lock:
            if not self.accepts_span_calls:
                return
            key = (trace_id, span_id)
            self._span_parents[key] = parent_span_id
            self._span_parents.move_to_end(key)
            cap = _limits().max_map_entries
            evicted = len(self._span_parents) > cap
            while len(self._span_parents) > cap:
                self._span_parents.popitem(last=False)
        if evicted:
            report_sdk(
                "limit_reached",
                "interaction.spanParents",
                f"interaction.spanParents reached limits.max_map_entries ({cap}); dropped its oldest",
            )

    def _complete_span_ancestry(self, calls: list[_Call]) -> None:
        """Resolve bridges before counting or snapshotting (interaction lock held)."""
        parents = dict(self._span_parents)
        for call in calls:
            source = call.span_source
            if source is not None:
                parents[(source["traceId"], source["spanId"])] = source.get("parentSpanId")
        for call in calls:
            source = call.span_source
            if source is None:
                continue
            ancestors = dict.fromkeys(source["ancestors"])
            visited = {source["spanId"]}
            parent = source.get("parentSpanId")
            while parent and parent not in visited:
                ancestors[parent] = None
                visited.add(parent)
                key = (source["traceId"], parent)
                if key not in parents:
                    break
                parent = parents[key]
            source["ancestors"] = list(ancestors)
            source["ancestorsComplete"] = source.get("ancestorsComplete") is True or parent is None

    def _skipped_span_calls(self, calls: list[_Call]) -> set[int]:
        self._complete_span_ancestry(calls)
        return skipped_span_calls(cast("list[SpanCall]", calls), time.time_ns() // 1_000_000)

    def _filter_span_calls(self) -> None:
        """Idempotently filter calls, retaining answer and ancestry evidence until capture finishes."""
        before = self._calls
        skipped = self._skipped_span_calls(before)
        if not skipped:
            return

        def removed_before(n: int) -> int:
            return sum(i in skipped for i in range(min(n, len(before))))

        if self._primary is not None:
            provider, model, count, explicit = self._primary
            self._primary = (provider, model, count - removed_before(count), explicit)
        if self._outcome_hint is not None:
            status, error, count, reason = self._outcome_hint
            self._outcome_hint = (status, error, count - removed_before(count), reason)
        removed = sum(before[i].call_count for i in skipped)
        self._call_seq -= removed
        self._call_count -= len(skipped)
        self._calls = [call for i, call in enumerate(before) if i not in skipped]
        # Preserve surviving and folded call orders so filtered reports cannot settle approval waits.
        self._agent_calls.clear()
        self._last_agent = ""
        latest_order = 0
        for call in self._all_calls():
            agent = call.agent_name or ""
            self._agent_calls[agent] = max(self._agent_calls.get(agent, 0), call.order)
            if call.order > latest_order:
                latest_order = call.order
                self._last_agent = agent
        index = before[0].call_index or 1
        for call in self._calls:
            if not call.call_event_emitted:
                call.call_index = index
            index = (call.call_index or index) + call.call_count
            call.report_sequence -= removed_before(call.report_sequence + 1)
        if any(before[i] is self._last_call for i in skipped):
            self._last_call = self._calls[-1] if self._calls else None
        if self._last_ok is not None:
            if any(before[i] is self._last_ok[0] for i in skipped):
                self._last_ok = next(
                    ((c, c.report_sequence) for c in reversed(self._calls) if c.error_type is None), None
                )
            else:
                self._last_ok = (self._last_ok[0], self._last_ok[1] - removed_before(self._last_ok[1] + 1))
        for call in self._pending_overflow.values():
            if not call.call_event_emitted and call.call_index:
                call.call_index -= removed
        if any(before[i] is self._span_response_source for i in skipped):
            kept_span = next((c for c in reversed(self._calls) if c.span_source and not c.error_type), None)
            self._span_response_text = (
                kept_span.answer_text if kept_span and self.capture.answer_text else None
            )
            self._span_response_source = kept_span
        if any(before[i] is self._answer_source for i in skipped):
            kept_answer = next((c for c in reversed(self._calls) if not c.error_type and c.answer_text), None)
            self._answer_text = kept_answer.answer_text if kept_answer else None
            self._answer_source = kept_answer
        for i, call in enumerate(before):
            if i in skipped:
                call.answer_filtered = True
                call.answer_text = None
                call.content = None
                call.call_event_pending = False

    @sdk_callback
    def _capture_response(
        self, response_text: str | None, before_capture: Callable[[], None], *, freeze: bool = False
    ) -> str | None:
        """Redact the surviving answer and settle calls added by capture callbacks before emission."""
        with self._lock:
            selected = response_text if response_text is not None else self._span_response_text
            source = self._span_response_source if response_text is None else None
        while True:
            masked = redact_text(selected) if selected is not None and self.capture.answer_text else None
            before_capture()
            with self._lock:
                self._filter_span_calls()
                # Filtering the frozen answer's own call permits pause-time replacement.
                filtered = source is not None and source.answer_filtered
                current = (
                    selected
                    if freeze and not filtered
                    else (response_text if response_text is not None else self._span_response_text)
                )
                if filtered:
                    source = self._span_response_source
                if current == selected:
                    self._span_parents.clear()
                    for call in self._calls:
                        call.answer_text = None
                    return masked
                selected = current

    def _emit_pending_calls(self, *, ready_only: bool = False) -> None:
        """Emit each retained call once, preserving order and running delivery outside the lock."""
        while True:
            with self._lock:
                # Filter new spans between passes; every call pending at this pass's start emits.
                if not ready_only:
                    self._filter_span_calls()
                pending = []
                overflow = None
                for call in self._calls:
                    if not call.call_event_pending:
                        continue
                    if ready_only and (
                        call.pricing_active is not None
                        or (
                            not call.matched
                            and (call.from_span or not call.usage_known)
                            and call.started_ns
                            and call.ended_ns
                            and call.latency_ms is not None
                        )
                    ):
                        break
                    pending.append(call)
                else:
                    if self._pending_overflow:
                        overflow, self._pending_overflow = self._pending_overflow, {}
                        pending.extend(overflow.values())
                if not pending:
                    return
            for call in pending:
                with self._lock:
                    if not call.call_event_pending:
                        continue
                    if ready_only and call.pricing_twin and call.pricing_active is not None:
                        if overflow is not None:
                            for key, later in self._pending_overflow.items():
                                if key in overflow:
                                    _fold_call(overflow[key], later)
                                else:
                                    overflow[key] = later
                            self._pending_overflow = overflow
                        return
                    call.call_event_pending = False
                    call.call_event_emitted = True
                    props = self._llm_call_properties(call, call.response_id)
                    content, call.content = call.content, None
                if content:
                    props.update(content)
                self._send("ai_llm_response_received", props)

    def _fold(self, call: _Call, cap: int) -> None:
        """A call past ``max_calls_per_interaction``: only its totals are kept, in its breakdown group."""
        if self._under_cap():
            self._cap_reached(cap)
        key = _breakdown_key(call)
        folded = self._overflow.get(key)
        if folded is not None:
            _fold_call(folded, call)
            folded.order = call.order
        else:
            unpriced_tools = bool(call.server_tool_call_count and call.server_tool_cost_usd is None)
            fold = _Fold(
                call.error_type is None,
                call.error_type is None and call.cost_usd is None,
                unpriced_tools,
                call.error_type is None and call.credits is None,
            )
            self._overflow[key] = replace(call, matched=True, fold=fold, span_source=None, answer_text=None)

    def _cap_reached(self, cap: int) -> None:
        self._pending_cap = cap

    def _report_cap(self) -> None:
        # Detach the notice with the state settled; on_error may pause, end or record usage.
        with self._lock:
            cap, self._pending_cap = self._pending_cap, None
        if cap is None:
            return
        report_sdk(
            "limit_reached",
            "maxCallsPerInteraction",
            f"an interaction recorded more than limits.max_calls_per_interaction ({cap}) calls; "
            "only its totals grow",
        )

    def _all_calls(self) -> list[_Call]:
        """Stored calls, then the groups folded past the cap."""
        return [*self._calls, *self._overflow.values()] if self._overflow else list(self._calls)

    def _all_tools(self) -> list[_ToolCall]:
        return (
            [*self._tool_calls, *self._tool_overflow.values()]
            if self._tool_overflow
            else list(self._tool_calls)
        )

    def _end_by_sdk(self, reason: str) -> None:
        """End an interaction the app left open (TTL, shutdown): ``incomplete`` with ``end_reason``."""
        self._end_safely("incomplete", sdk_reason=reason)

    def _llm_call_properties(self, call: _Call, response_id: str | None) -> dict[str, Any]:
        """The call event's properties without its content; reads the call, changes nothing."""
        props = self._base_properties()
        props.update(
            {
                "provider": call.provider,
                "model": canonical_model(call.model),
                "input_tokens": call.input_tokens,
                "output_tokens": call.output_tokens,
                "total_tokens": call.input_tokens + call.output_tokens,
                "cached_input_tokens": call.cached_input_tokens,
                "cache_write_tokens": call.cache_write_tokens,
            }
        )
        optional = {
            "reasoning_tokens": call.reasoning_tokens,
            "requested_model": call.requested_model,
            "cache_write_1h_tokens": call.cache_write_1h_tokens or None,
            "service_tier": call.service_tier,
            "server_tool_call_count": call.server_tool_call_count or None,
            "server_tool_cost_usd": call.server_tool_cost_usd,
            "cost_usd": call.cost_usd,
            "cost_source": (call.cost_source or "registered") if call.cost_usd is not None else None,
            "credits": call.credits,
            "call_purpose": call.call_purpose,
            "fallback_used": call.fallback_used,
            "byok": call.byok,
            "latency_ms": call.latency_ms,
            "time_to_first_token_ms": call.time_to_first_token_ms,
            "response_id": response_id,
            "span_id": call.span_id if call.fold is None else None,
            "finish_reason": call.finish_reason,
            "error_type": call.error_type,
            "agent_name": call.agent_name,
        }
        props.update({k: v for k, v in optional.items() if v is not None})
        if call.call_index is not None:
            props["call_index"] = call.call_index
        return props

    @guarded("interaction.note_outcome")
    def note_outcome(
        self, status: ResponseStatus, error_type: str | None = None, pause_reason: PauseReason | None = None
    ) -> None:
        """Record how the work so far ended, for an interaction someone else will end.

        Used by adapters that run inside a caller's interaction (e.g. a failed Claude Agent SDK
        run). It sets the status of :meth:`end` unless a call is recorded afterwards, so the
        last step still decides. ``pause_reason`` says what a ``paused`` run waits for.
        A generic ``error`` / ``app_error`` marker preserves the latest provider failure's
        status and error type. More specific error markers and non-error statuses still override it.

        Deprecated: internal (adapters only), removed in 1.0.
        """
        with self._lock:
            if status == "error" and error_type == "app_error" and self._classified_failure() is not None:
                return
            self._outcome_hint = (status, error_type, self._call_count, pause_reason)

    def _classified_failure(self) -> tuple[str, str] | None:
        """Latest unresolved failure, without letting stale hints override later calls."""
        hint = self._outcome_hint
        if hint is not None and hint[2] == self._call_count:
            if hint[0] != "success" and hint[1] not in (
                None,
                "app_error",
            ):
                return hint[0], hint[1]
            return None
        last = self._last_call
        finished = self._finish_outcome(last) if last is not None else None
        kind = last.error_type if last is not None else None
        if kind is None and finished is not None:
            kind = finished[1]
        if kind not in (None, "app_error"):
            status = kind if kind in {"timeout", "cancelled"} else "error"
            return ("incomplete" if kind in _CAP_ERRORS else status), kind
        return None

    @guarded("interaction.note_client_disconnected")
    def note_client_disconnected(self) -> None:
        """Record that the request closed or the stream was aborted before the answer finished.

        Deprecated: internal (adapters and middleware only), removed in 1.0.
        """
        if not self._ending:
            self._client_disconnected = True

    @guarded("interaction.record_tool_call")
    @sdk_callback
    def record_tool_call(
        self,
        count: int = 1,
        *,
        tool_call_ids: Iterable[str | None] | None = None,
        tool_names: Iterable[str | None] | None = None,
        tool_args: Iterable[Any] | None = None,
        agent_name: str | None = None,
        mcp_servers: Iterable[str | None] | None = None,
        parent_tools: Iterable[str | None] | None = None,
        parent_tool: str | None = None,
        span: bool = False,
        started_ns: int | None = None,
        _replace_args: bool = False,
        _capture_args: Any = None,
        _structured_tool_name: str | None = None,
    ) -> None:
        """Count tool calls made while producing the answer.

        Args:
            count: Number of calls, used when neither ``tool_call_ids`` nor ``tool_names`` is given.
            tool_call_ids: Provider tool call IDs. A call already counted under the same ID (e.g.
                by a provider wrapper and then by a framework callback) is not counted again;
                ``None`` entries always count.
            tool_names: Name of each tool called, in the order of ``tool_call_ids`` (or one per
                call without IDs). Used by ``tool_breakdown`` and declared tool events.
            tool_args: Arguments of each call, in the same order. Only passed to the declared tool
                events' ``properties`` and ``when`` callbacks; never sent.
            agent_name: Agent or subagent that made the calls.
            mcp_servers: MCP server for each call, aligned with ``tool_call_ids``.
            parent_tools: Parent tool for each nested call, aligned with ``tool_call_ids``.
            parent_tool: Parent tool shared by every call when ``parent_tools`` is not given.
            span: Reported by a tool span (internal). Without a provider ID, such a call is the execution
                of the earliest call of that tool still without an outcome and not yet matched by another
                span, so it completes that call instead of counting again.
            started_ns: With ``span``, when the span started (internal); a paused run resumed by it
                counts only the time from there as active.
            _replace_args: Replace a matched request's arguments with the execution's content-policy
                filtered arguments, including withheld values (internal).
        """
        if self._untracked or _framework_owns_tools():
            return
        from ._call_content import Projection, _Pass, capture_value

        args = list(tool_args) if tool_args is not None else []
        capture_args = list(_capture_args) if _capture_args is not None else args
        names = [_text_or_none(n) for n in tool_names] if tool_names is not None else []
        capture = _Pass()  # one report: each call's arguments are their own captured value
        captured_args = []
        ruled_args: set[int] = set()
        opaque_args: dict[int, _ArgumentSeeds] = {}
        if rules := _config.tool_rules:
            capture.track_argument_outputs = _capture_args is None or not any(
                type(arg) is Projection for arg in capture_args
            )
            for index, arg in enumerate(capture_args):
                name = names[index] if index < len(names) else None
                rule = rules.get(str.__str__(name)) if name is not None else None
                ruled = rule is not None and rule.properties is not None
                opaque = None
                if ruled and capture.track_argument_outputs:
                    opaque = opaque_args[index] = {}
                if ruled:
                    ruled_args.add(index)
                captured_args.append(
                    capture_value({"value": arg}, self._note_payload, capture=capture, opaque_seeds=opaque)
                )
        resolved: list[_ToolCall] = []
        with self._lock:
            # Bad input is dropped, never raised: a non-string name or server is unknown, an ID a string.
            servers = [_text_or_none(s) for s in mcp_servers] if mcp_servers is not None else []
            parents = [_text_or_none(p) for p in parent_tools] if parent_tools is not None else []
            parent_tool = _text_or_none(parent_tool)
            if tool_call_ids is None:
                ids: list[str | None] = [None] * (len(names) if tool_names is not None else _count(count))
            else:
                ids = [None if i is None else str(i) for i in tool_call_ids]
            if not ids:
                return
            for i, tool_call_id in enumerate(ids):
                raw_name = names[i] if i < len(names) and names[i] else None
                server = servers[i] if i < len(servers) and servers[i] else None
                name, server = _normalise_tool(raw_name, server)
                arg = args[i] if i < len(args) else None
                parent = parents[i] if i < len(parents) and parents[i] else parent_tool or None
                seen = self._tool_calls_by_id.get(tool_call_id) if tool_call_id else None
                if (
                    seen is None
                    and tool_call_id
                    and self._counted_tool_ids
                    and tool_call_id in self._counted_tool_ids
                ):
                    # Counted earlier: no record, count or event, but it resumes like any record.
                    self._resume_span(started_ns) if span else self.resume()
                    continue
                local = not tool_call_id or tool_call_id.startswith(_KEY_PREFIXES)
                folded = bool(tool_call_id and self._folded_by_id and tool_call_id in self._folded_by_id)
                if seen is None and span and local and not folded:  # a folded key keeps routing to its group
                    seen = next(
                        (
                            c
                            for c in self._tool_calls
                            if _same_tool_identity(c, name, agent_name, server, parent)
                            and not c.resolved
                            and not c.span_matched
                        ),
                        None,
                    )
                    if seen is not None and tool_call_id:  # its result is reported under the span's key
                        self._tool_calls_by_id[tool_call_id] = seen
                candidate = bool(
                    raw_name
                    and raw_name
                    == (_structured_tool_name or (_call_details.get() or {}).get("forced_tool_name"))
                )
                if seen is not None and seen.capped:
                    # Counted when it was recorded; past the cap it keeps its outcome but sends no event.
                    self._resume_span(started_ns) if span else self.resume()
                    if span:
                        seen.span_matched = seen.resolved = True
                    continue
                if seen is not None and candidate:
                    seen.structured_candidate = True
                if seen is not None and span:
                    seen.span_matched = True
                    seen.result_seen = True
                if seen is not None:  # already counted: a later source may know the name or args
                    # Like any record, the execution of a carried tool resumes a paused run (as Node.js).
                    self._resume_span(started_ns) if span else self.resume()
                    seen.name = seen.name or name
                    seen.raw_name = seen.raw_name or raw_name
                    if _replace_args or seen.args is None:
                        seen.args = arg
                        seen.captured_args = captured_args[i].get("value") if i < len(captured_args) else None
                        seen.argument_ruled = i in ruled_args
                        seen.opaque_args = opaque_args.get(i)
                        seen.projected_args = i < len(capture_args) and capture_args[i] is not arg
                    seen.agent_name = seen.agent_name or agent_name or None
                    seen.mcp_server = seen.mcp_server or server
                    seen.parent_tool = seen.parent_tool or parent
                    if seen.resolved:  # its event may have waited for the name
                        resolved.append(seen)
                    continue
                if folded:
                    # Folded when first recorded: not counted again, but it resumes like any record.
                    self._resume_span(started_ns) if span else self.resume()
                    continue
                self._resume_span(started_ns) if span else self.resume()
                provider_id = (
                    tool_call_id if tool_call_id and not tool_call_id.startswith(_KEY_PREFIXES) else None
                )
                call = _ToolCall(
                    name=name,
                    raw_name=raw_name,
                    call_id=provider_id,
                    args=arg,
                    captured_args=captured_args[i].get("value") if i < len(captured_args) else None,
                    argument_ruled=i in ruled_args,
                    opaque_args=opaque_args.get(i),
                    projected_args=i < len(capture_args) and capture_args[i] is not arg,
                    agent_name=agent_name or None,
                    mcp_server=server,
                    parent_tool=parent,
                    span_matched=span,
                    structured_candidate=True if candidate else None,
                    result_seen=True if span else None,
                )
                cap = _limits().max_calls_per_interaction
                if len(self._tool_calls) >= cap:  # past the cap: counted in its breakdown identity only
                    # Keep approval tools up to twice the cap so pause can carry them without double counting.
                    may_wait = provider_id is not None and not span and not candidate
                    if not (may_wait and len(self._tool_calls) < 2 * cap):
                        if self._under_cap():
                            self._cap_reached(cap)
                        group = self._fold_tool(call)
                        if tool_call_id:  # a provider ID or a local key: either can report its outcome later
                            self._route_folded(tool_call_id, _FoldedCall(group))
                        continue
                    if self._under_cap():
                        self._cap_reached(cap)
                    call.capped = True
                # Wrappers record a call's tools right after it, so those take that call's agent.
                call.agent_key = call.agent_name or self._last_agent
                if not call.agent_name:
                    call.key_call = self._agent_calls.get(self._last_agent)
                self._order += 1
                call.order = self._order
                self._tool_calls.append(call)
                if tool_call_id:  # no (or an empty) ID: always counted
                    self._tool_calls_by_id[tool_call_id] = call
        for call in resolved:
            self._fire_tool_event(call)
        self._report_cap()

    def _note_payload(self, value: Any) -> Any:
        """Pass ``value`` on, noting a payload in it before capture strips it."""
        if not self._held_payload and holds_payload(value):  # never writes False over another report's True
            self._held_payload = True
        return value

    def _remember_tool_id(self, tool_call_id: str) -> None:
        """Add to the counted IDs, dropping the oldest past ``max_calls_per_interaction`` (lock held)."""
        ids = self._counted_tool_ids
        if ids is None:
            ids = self._counted_tool_ids = OrderedDict()
        ids.setdefault(tool_call_id)
        while len(ids) > _limits().max_calls_per_interaction:
            ids.popitem(last=False)

    @staticmethod
    def _structured_pending(call: _ToolCall) -> bool:
        return call.structured_candidate is True and not call.result_seen and not call.tool_event_emitted

    def _awaited(self, call: _ToolCall) -> bool:
        """Carry an unrun approval tool until its agent calls again; count it when run (lock held)."""
        # A snapshot written before agent_key keys a restored tool by its own agent.
        key = call.agent_key if call.agent_key is not None else call.agent_name or ""
        return (
            call.call_id is not None
            and not call.resolved
            and not call.result_seen
            and not call.fired
            and not call.structured_candidate
            and self._agent_calls.get(key, 0) <= call.order
        )

    def _carried(self, call: _ToolCall) -> bool:
        """Left out of a paused segment and kept for the next one (lock held)."""
        return self._structured_pending(call) or self._awaited(call)

    @property
    def has_structured_tools(self) -> bool:
        """Whether spans may complete a pending structured-output candidate (internal)."""
        return any(c.structured_candidate for c in self._tool_calls)

    def _under_cap(self) -> bool:
        """Nothing went past the cap in this segment yet: the first time is reported."""
        stored = bool(self._tool_calls) and self._tool_calls[-1].capped
        return not self._overflow and not self._tool_overflow and not stored

    def _fold_tool(self, call: _ToolCall) -> _ToolGroup:
        """Count a tool call past the cap in its breakdown identity, with its outcome (lock held)."""
        key = (call.agent_name, call.mcp_server, call.name or UNKNOWN_TOOL, call.parent_tool)
        group = self._tool_overflow.get(key)
        if group is None:
            group = _ToolGroup(**{f.name: getattr(call, f.name) for f in fields(_ToolCall)})
            group.args = group.captured_args = group.error = group.error_type = group.duration_ms = None
            group.opaque_args = None
            group.fired = group.resolved = True
            self._tool_overflow[key] = group
        else:
            group.calls += call.calls
        _fold_record(group, call)
        return group

    def _route_folded(self, tool_call_id: str, call: _FoldedCall) -> None:
        """Route later reports of a folded call's ID to its group, newest max_calls_per_interaction kept."""
        routes = self._folded_by_id
        if routes is None:
            routes = self._folded_by_id = OrderedDict()
        routes[tool_call_id] = call
        while len(routes) > _limits().max_calls_per_interaction:
            routes.popitem(last=False)

    @guarded("interaction.record_tool_result", default=False)
    @sdk_callback
    def record_tool_result(
        self,
        tool_call_id: str | None,
        *,
        error: bool | None = None,
        error_type: str | None = None,
        duration_ms: float | None = None,
        result: Any = _UNSET,
        _tool_output_error: bool = False,
        _tool_name: str | None = None,
        _capture_result: Any = _UNSET,
    ) -> bool:
        """Add the outcome, measured duration or result of a tool call counted under ``tool_call_id``.

        A known outcome or result sends the call's declared tool event, if a rule names its tool.

        Args:
            tool_call_id: The ID the call was counted under (:meth:`record_tool_call`).
            error: Whether the call failed; ``None`` when unknown.
            error_type: Fixed failure category; provider or exception message text is never accepted.
            duration_ms: Measured execution time; ``None`` when not measured.
            result: What the tool returned. Only passed to the declared tool events' ``properties``
                and ``when`` callbacks; never sent.
            _tool_name: Internal Gemini fallback for a forced call and result without IDs.

        Returns:
            ``False`` when no call of this interaction has that ID (e.g. a result from an earlier turn).
        """
        if _framework_owns_tools():
            return False
        with self._lock:
            call = self._tool_calls_by_id.get(tool_call_id) if tool_call_id else None
            # Gemini can omit both IDs. Ordinary id-less calls keep their existing accounting.
            if not tool_call_id and _tool_name:
                call = next(
                    (
                        c
                        for c in self._tool_calls
                        if not c.call_id
                        and c.raw_name == _tool_name
                        and c.structured_candidate
                        and not c.resolved
                    ),
                    None,
                )
            if call is None:
                folded = self._folded_by_id.get(tool_call_id) if tool_call_id and self._folded_by_id else None
                if folded is None:
                    return False
                # Folded past the cap when recorded: its outcome joins its identity once.
                _fold_outcome(folded, error, error_type, duration_ms)
                return True
            if call.capped:
                # It ran: counted when it was recorded, with its outcome; no event past the cap.
                _merge_tool_outcome(call, error, error_type, duration_ms)
                call.resolved = True
                return True
            call.result_seen = True
            call.output_error = call.output_error or _tool_output_error
            _merge_tool_outcome(call, error, error_type, duration_ms)
            if result is not _UNSET and not call.has_result:
                call.result = result
                call.has_result = True
                call.resolved = True
            if error is not None:
                call.resolved = True
        if call.resolved:
            self._fire_tool_event(call, _capture_result)
        return True

    def _fire_tool_event(self, call: _ToolCall, projection: Any = _UNSET) -> None:
        """Send the declared tool event of one call, at most once. Never raises."""
        rules = _config.tool_rules
        rule_name = call.raw_name or call.name
        rule = rules.get(rule_name) if rules and rule_name else None
        if rule is None:
            if rules and projection is not _UNSET and call.has_result:
                self._retain_result_capture(call, projection)
            return
        with self._lock:
            if call.fired or call.capped or self._tool_events_closed:
                return
            # While paused, a settled tool's event waits for the run to go on, as in Node.js.
            deferred = self._paused_at is not None
            call.fired = not deferred
        if deferred:
            # The event is delivered later without this report: keep its detached result now.
            if projection is not _UNSET and call.has_result:
                self._retain_result_capture(call, projection)
            return
        try:
            props = self._tool_event_properties(rule, call, projection)
        except Exception as exc:
            report("internal", "event_rules", exc)
            return
        if props is not None:
            call.tool_event_emitted = True
            self.flush_prompt()  # the prompt came first
            self._send(rule.event, props)

    def _retain_result_capture(self, call: _ToolCall, projection: Any) -> None:
        """The report's detached result and its size, kept on the call for a rule that runs later."""
        from ._call_content import (
            _Budget,
            _Pass,
            _uncut,
            byte_free,
            capture_properties,
            capture_value,
            whole_budget,
        )

        with self._sdk_scope():
            capture, copied = _Pass(), _Budget()
            detached = capture_value(projection, self._note_payload, capture=capture, budget=copied)
            # The size isn't captured content, so it is main's copy's, made without the budget once cut.
            whole = (
                byte_free(_uncut(capture, projection), whole_budget())
                if capture.cut or copied.cut
                else detached
            )
            _, size = capture_properties({}, whole, True)
        call.captured_result = (detached, size)

    @sdk_callback
    def _evaluate_tool_rule(
        self, rule: ToolRule, call: _ToolCall, projection: Any = _UNSET
    ) -> dict[str, Any]:
        """Evaluate callbacks without the interaction lock, retaining only their portable outcome."""
        opaque, call.opaque_args = call.opaque_args, None
        captured_args, call.captured_args = call.captured_args, None
        captured_result, call.captured_result = call.captured_result, _UNSET
        custom: Mapping[str, Any] = {}
        suppressed = False
        if rule.when is not None:
            self._note_payload((call.args, call.result))  # when() may delete a marker
            try:
                suppressed = not rule.when(call.args, call.result)
            except Exception as exc:  # a broken filter can't say the call qualifies
                report("user_callback", "event_rules.when", exc)
                suppressed = True
        # Even when suppressed: its when() may have copied a payload into what a later call holds.
        self._note_payload((call.args, call.result))
        if suppressed:
            return {"suppressed": True, "properties": {}}
        saved = captured_args is None or self._held_payload
        marked: dict[int, tuple[Any, Any]] = {}  # noted after when(), so nothing is held through it
        if rule.properties is not None:
            for value in (call.args, call.result) if saved else ():  # each with its own budget
                holds_payload(value, marked=marked)
            try:
                returned: Any = rule.properties(call.args, call.result)
                if isinstance(returned, Mapping):
                    custom = returned
                elif returned is not None:
                    report_sdk(
                        "user_callback",
                        "event_rules.properties",
                        "your event rule's properties() returned a non-mapping; it was ignored",
                    )
            except Exception as exc:
                report("user_callback", "event_rules.properties", exc)
        from ._call_content import capture_properties

        capture_options: dict[str, Any] = {}
        if projection is not _UNSET:
            capture_options["projected_result"] = projection
        if captured_result is not _UNSET:
            capture_options["stored_result"] = captured_result
        custom, result_size = capture_properties(
            custom,
            call.result,
            call.has_result,
            arguments=call.args,
            captured_arguments=captured_args,
            saved=saved,
            stripped=marked,
            opaque_arguments=opaque,
            # An unnamed report had no rule, so its arguments were captured without seeds.
            keep_argument_seed=call.projected_args or (not call.argument_ruled and captured_args is not None),
            **capture_options,
        )
        outcome: dict[str, Any] = {
            "suppressed": False,
            "properties": {
                str(k): v
                for k, v in _drop_custom_content(custom, self.capture).items()
                if _property_name(k) not in _TOOL_EVENT_RESERVED or k in {"mcp_server", "result_size_bytes"}
            },
        }
        # Freeze the vendor category without parsing tool output again.
        if _vendor_failure_merged(call):
            outcome["error_type"] = "api_error"
        if result_size is not None:
            outcome["result_size_bytes"] = result_size
        return outcome

    @sdk_callback
    def _tool_event_properties(
        self, rule: ToolRule, call: _ToolCall, projection: Any = _UNSET
    ) -> dict[str, Any] | None:
        outcome = (
            call.rule_outcome
            if call.rule_outcome is not None
            else self._evaluate_tool_rule(rule, call, projection)
        )
        if outcome["suppressed"]:
            return None
        props = {
            str(k): v
            for k, v in _drop_custom_content(outcome["properties"], self.capture).items()
            if _property_name(k) not in _TOOL_EVENT_RESERVED or k in {"mcp_server", "result_size_bytes"}
        }
        base = self._base_properties()
        props = {k: v for k, v in props.items() if k in base or _property_name(k) not in base}
        # SDK overrides are no longer custom properties and must survive size trimming.
        custom_keys = [key for key in props if key not in base]
        props.update(base)
        props["trigger"] = self.trigger
        if call.agent_name:
            props["agent_name"] = call.agent_name
        props["tool_name"] = call.name
        if call.call_id:
            props["tool_call_id"] = call.call_id
        props["tool_status"] = (
            "denied"
            if call.error and call.error_type == "denied"
            else "unknown"
            if call.error is None
            else "error"
            if call.error
            else "success"
        )
        if "error_type" in outcome:
            props["error_type"] = outcome["error_type"]
        if _vendor_failure_merged(call):
            props["error_type"] = "api_error"
        if call.mcp_server:
            props["mcp_server"] = call.mcp_server
            if "mcp_server" in custom_keys:
                custom_keys.remove("mcp_server")
        if "result_size_bytes" in outcome:
            props["result_size_bytes"] = outcome["result_size_bytes"]
            if "result_size_bytes" in custom_keys:
                custom_keys.remove("result_size_bytes")
        # An unknown outcome never reports a 0 duration.
        if call.duration_ms is not None and not (call.error is None and call.duration_ms == 0):
            props["tool_duration_ms"] = round_half_up(call.duration_ms)
        return fit_tool_event_properties(rule.event, props, custom_keys)

    @property
    def _wants_text(self) -> bool:
        """Whether prompt, messages and answer text are kept for intent classification or evaluation."""
        if self._ended or self._paused_at is not None:
            return False
        classify = self.classify and _config.classifier is not None
        return classify or _config.evaluator is not None

    @property
    def sdk_trace_id(self) -> str:
        """Internal W3C trace, independent of the application trace ID."""
        from ._span import new_trace_id

        with self._lock:
            if self._sdk_trace_id is None:
                self._sdk_trace_id = new_trace_id()
            return self._sdk_trace_id

    @property
    def captures_wrapper_content(self) -> bool:
        """Acquire provider content independently of product-call publication."""
        return not self._untracked and (
            (not self._ended and _config.emit_llm_calls and self.capture.llm_calls)
            # A wrapper span's content is all message content: tool calls ride in its output messages.
            or (_config.emit_spans and self.capture.spans.messages)
        )

    @property
    def captures_span_content(self) -> bool:
        """Whether SDK spans of this interaction carry message or tool-call content (internal)."""
        return self.capture.spans.messages or self.capture.spans.tool_calls

    @property
    def accepts_span_calls(self) -> bool:
        """Accept span evidence through End's tool drain, independently of public ended timing."""
        return not self._ended or (self._ending and not self._tool_events_closed)

    @property
    def captures_span_call_content(self) -> bool:
        """Acquire product span-call content until End has drained its tool callbacks."""
        return (
            not self._untracked
            and self.accepts_span_calls
            and _config.emit_llm_calls
            and self.capture.llm_calls
        )

    @property
    def captures_call_content(self) -> bool:
        """Acquire per-call input/output while tracked, active, and enabled by publication and capture."""
        return not (self._ended or self._untracked) and _config.emit_llm_calls and self.capture.llm_calls

    def _note_prompt(self, text: str | None) -> None:
        """Keep the prompt for intent classification, also when no prompt event is sent (never sent)."""
        if self._wants_text and text is not None and self._prompt_text is None:
            self._prompt_text = text

    def _note_request(self, messages: Any) -> None:
        """Keep the latest request's messages, for intent classification (never sent)."""
        if self._wants_text and messages is not None:
            self._request_messages = messages

    def _note_answer(self, text: Any, source: _Call | None = None) -> None:
        """Keep the latest model answer text, for intent classification (never sent)."""
        if self._wants_text and isinstance(text, str) and text:
            self._answer_text = text
            self._answer_source = source

    @guarded("interaction.mark_first_token")
    def mark_first_token(self) -> None:
        """Record time to first token. Only the first call counts.

        Deprecated: internal (adapters only), removed in 1.0.
        """
        with self._lock:
            if not self._ended and self._paused_at is None and self._first_token is None:
                self._first_token = time.monotonic()

    @guarded("interaction.track_stream")
    def track_stream(self, stream: _OpenStream) -> None:
        """Register an open provider stream, so ending first still counts it (as cancelled).

        Deprecated: internal (adapters only), removed in 1.0.
        """
        with self._lock:
            self._open_streams.append(stream)

    @guarded("interaction.untrack_stream")
    def untrack_stream(self, stream: _OpenStream) -> None:
        """Forget a stream registered with :meth:`track_stream`.

        Deprecated: internal (adapters only), removed in 1.0.
        """
        with self._lock:
            if stream in self._open_streams:
                self._open_streams.remove(stream)

    # ---------------------------------------------------------------- lifecycle

    def _saved_context(self) -> AIContext:
        """The context work joined to this run happens in: where it started, with its own identity."""
        return replace(
            self._start_context or AIContext(),
            user_id=self.user_id,
            anonymous_id=self.anonymous_id,
            conversation_id=self.conversation_id,
            feature=self.feature,
            # Its resolved client, an adapter's included (like Node's runJoined); none leaves the global one.
            analytics=self._analytics or self._adapter_analytics,
            # With the session read from its own cookies or request, as its own events carry it.
            context=self._message_context,
            account_id=self.account_id,
            agent_version=self.agent_version,
            variant=self.variant,
            on_behalf_of=self.on_behalf_of,
            surface=self.surface,
        )

    @contextlib.contextmanager
    def activate(self) -> Iterator[Interaction]:
        """Make this the current interaction for code inside the block."""
        token = _interaction_var.set(self)
        activated = _activated_var.set(self)
        try:
            yield self
        finally:
            _activated_var.reset(activated)
            _interaction_var.reset(token)

    @overload
    def bind(self, stream: AsyncIterable[T]) -> AsyncIterator[T]: ...

    @overload
    def bind(self, stream: Iterable[T]) -> Iterator[T]: ...

    def bind(self, stream: Iterable[T] | AsyncIterable[T]) -> Iterator[T] | AsyncIterator[T]:
        """Wrap a (sync or async) generator that streams the answer to the client.

        The interaction stays active while the stream is consumed and ends when the
        stream finishes, not when the request handler returns, so the response event
        carries the real token counts.

        Args:
            stream: The iterable your web framework will consume.

        Returns:
            An iterator with the same items.
        """
        self._deferred = True
        if isinstance(stream, AsyncIterable):
            return self._bind_async(stream)
        return self._bind_sync(stream)

    def _bind_sync(self, stream: Iterable[T]) -> Iterator[T]:
        iterator: Iterator[T] | None = None
        try:
            iterator = iter(stream)
            while True:
                token = _interaction_var.set(self)
                activated = _activated_var.set(self)
                try:
                    item = next(iterator)
                except StopIteration:
                    break
                finally:
                    _activated_var.reset(activated)
                    _interaction_var.reset(token)
                yield item
        except GeneratorExit:
            # The client went away: release whatever the source holds (an HTTP stream, a file).
            self.note_client_disconnected()
            closer = getattr(iterator, "close", None)
            if closer is not None:
                safe_call(closer)
            self.end(status="cancelled")
            raise
        except BaseException as exc:
            self._end_failed(exc)
            raise
        else:
            if not self.paused:
                self.end()

    def _end_failed(self, exc: BaseException) -> None:
        """End on an exception from the bound stream; a cancellation is the consumer going away."""
        kind = answer_error_type_for_exception(exc)
        if kind == "cancelled":
            self.note_client_disconnected()
        self.end(status=status_for_exception(exc), error_type=kind)

    async def _bind_async(self, stream: AsyncIterable[T]) -> AsyncIterator[T]:
        iterator: AsyncIterator[T] | None = None
        try:
            iterator = aiter(stream)
            while True:
                token = _interaction_var.set(self)
                activated = _activated_var.set(self)
                try:
                    item = await anext(iterator)
                except StopAsyncIteration:
                    break
                finally:
                    _activated_var.reset(activated)
                    _interaction_var.reset(token)
                yield item
        except GeneratorExit:
            self.note_client_disconnected()
            closer = getattr(iterator, "aclose", None)
            if closer is not None:
                try:
                    await closer()
                except Exception:
                    logger.debug("rudderstack.ai: failed to close the bound stream", exc_info=True)
            self.end(status="cancelled")
            raise
        except BaseException as exc:
            self._end_failed(exc)
            raise
        else:
            if not self.paused:
                self.end()

    def pause(
        self,
        *,
        reason: PauseReason | None = None,
        response_text: str | None = None,
        extra_properties: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Pause the run while it waits for something outside it (an approval, a person's answer).

        Sends ``ai_response_received`` with ``response_status: paused`` and this segment's totals, then
        starts the next segment's totals from zero, so summing the segments counts each call once. A
        paused run is never ended by the TTL or :func:`shutdown`, and :func:`ai_interaction` /
        :func:`ai_task` leave it paused when their block exits. Pausing again before a resume sends
        nothing. Same-caller SDK callbacks return None with on_error kind pause_refused and
        reason in_callback, preserving credits. Other threads wait for pricing for at most 5 s;
        expiry refuses with pricing_in_flight. A loop-thread caller refuses immediately rather
        than blocking the event loop. on_error and application code remain eligible. A wrapped
        stream another thread is still reporting is waited for, at most 5 s, as in :meth:`end`.

        Args:
            reason: What the run waits for: ``approval``, ``human_input``, ``deferred_tool``,
                ``auth_required`` or ``other`` (the default).
            response_text: What the run said before it paused, such as the question. Sent only with
                content capture on.
            extra_properties: Custom properties for this event. SDK-owned names are ignored.

        Returns:
            The snapshot (a JSON-ready dict) to :meth:`resume` from, or to pass as ``resume=`` to
            :func:`ai_interaction`, :func:`ai_task` or :func:`start_interaction` in another process;
            ``None`` once ended or while another pause is in progress, including delivery.
            Retry after that pause returns to obtain its completed snapshot. Never raises.
        """
        if self._untracked:
            return None
        try:
            return self._pause(reason, response_text, extra_properties)
        except Exception as exc:
            report("internal", "interaction.pause", exc)
            return None

    def _pause(
        self,
        reason: PauseReason | None,
        response_text: str | None,
        extra_properties: Mapping[str, Any] | None,
    ) -> dict[str, Any] | None:
        refused = None
        with self._lock:
            scope = self._callback_scopes.get(caller()) if self._callback_scopes else None
            if scope is not None and not in_error_handler(scope.entry):
                refused = "in_callback"
            elif self._ending or self._pausing or self._ended:
                return None
            elif self._pricing_count and not (scope is not None and in_error_handler(scope.entry)):
                try:
                    asyncio.get_running_loop()
                except RuntimeError:
                    if self._pricing_condition is None:
                        self._pricing_condition = threading.Condition(self._lock)
                    settled = self._pricing_condition.wait_for(
                        lambda: self._pricing_count == 0, timeout=self._pause_pricing_wait_s
                    )
                    if not settled:
                        refused = "pricing_in_flight"
                else:
                    refused = "pricing_in_flight"
            if refused is None:
                if self._ending or self._pausing or self._ended:
                    return None
                paused = self._paused_at is not None
                self._pausing = True
                if not paused:
                    open_streams, self._open_streams = self._open_streams, []
                    self._pause_count += 1
        if refused is not None:
            report(
                "pause_refused",
                "interaction.pause",
                RudderStackAIError(f"pause refused: {refused}"),
                reason=refused,
            )
            return None
        if paused:
            # Freeze newly settled rules into the snapshot; unresolved tools retain theirs for their results.
            return self._frozen_snapshot()
        return self._complete_pause(open_streams, reason, response_text, extra_properties)

    def _complete_pause(
        self,
        open_streams: list[_OpenStream],
        reason: PauseReason | None,
        response_text: str | None,
        extra_properties: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        return self._frozen_snapshot(
            lambda: self._finish_pause(open_streams, reason, response_text, extra_properties)
        )

    def _frozen_snapshot(self, finish: Callable[[], None] | None = None) -> dict[str, Any]:
        """Run ``finish``, freeze the pending tool rules and snapshot; always releases the pause guard."""
        snapshot: dict[str, Any] | None = None
        try:
            if finish is not None:
                finish()
            snapshot = self._prepare_pending_tool_rules(settled_only=finish is None)
        finally:
            if snapshot is None:  # preparation already released the guard when it returned a snapshot
                with self._lock:
                    snapshot = self._snapshot()
                    self._pausing = False
        return self._with_message_context(snapshot, fresh=finish is not None)

    def _with_message_context(self, snapshot: dict[str, Any], *, fresh: bool) -> dict[str, Any]:
        """Add the app context and cookie session.

        Outside the lock, in an SDK callback scope: the JSON form runs app code. It is taken at the pause
        that pauses and reused by a repeated pause, which then runs none.
        """
        if fresh or self._pause_context is _UNSET:
            form = None
            hides_session = False
            try:
                with self._sdk_scope():
                    # In span form: a resumed span can't classify a payload whose media marker the walk cut.
                    # By key, before the walk: a walk that fails can't unhide the app's own session.
                    hides_session = _sets_key(self._track_context, "sessionId")
                    current = _current_context(self._track_context, span=True)
                    app = app_map(current, span=True, skip=_SDK_CONTEXT_KEYS.__contains__)
                    if app:
                        # In the JSON form the client sends it, so the snapshot always serializes.
                        safe = client_safe("pause snapshot", app, bounded=False)
                        text = json.dumps(
                            safe, default=_client_form, ensure_ascii=False, separators=(",", ":")
                        )
                        # No event can carry a larger one: it is dropped at emit anyway.
                        if len(text.encode(errors="backslashreplace")) < _MAX_SNAPSHOT_CONTEXT_BYTES:
                            form = _detached(json.loads(text, parse_constant=lambda _: None)) or None
            except Exception:
                logger.debug(
                    "rudderstack.ai: pause snapshot left out a context with no JSON form", exc_info=True
                )
            self._pause_context = form
            self._pause_hides_session = hides_session and not (form and "sessionId" in form)
        if self._pause_context is not None:
            snapshot["context"] = _detached(self._pause_context)
        # An app sessionId the snapshot leaves out must not give way to the cookie session (as in Node).
        if self.session_id is not None and not self._pause_hides_session:
            snapshot["session_id"] = self.session_id
        return snapshot

    def _prepare_pending_tool_rules(self, *, settled_only: bool = False) -> dict[str, Any]:
        """Freeze unfired, non-awaited tool rules; snapshot under the final pending-check lock."""
        visited: set[int] = set()
        while True:
            with self._lock:
                # Rebuild JSON-restorable order after delivery to decide which tools still wait.
                self._restart_order()
                pending = [
                    tool
                    for tool in self._tool_calls
                    if not tool.fired
                    and id(tool) not in visited
                    and not self._awaited(tool)
                    and (tool.resolved or not settled_only)
                ]
                if not pending:
                    snapshot = self._snapshot()
                    self._pausing = False
                    return snapshot
            for tool in pending:
                visited.add(id(tool))
                rules = _config.tool_rules
                name = tool.raw_name or tool.name
                rule = rules.get(name) if rules and name else None
                if rule is not None and not self._structured_pending(tool):
                    if tool.rule_outcome is None:
                        tool.rule_outcome = self._evaluate_tool_rule(rule, tool)
                    tool.args = tool.result = None
                    tool.has_result = False

    def _finish_pause(
        self,
        open_streams: list[_OpenStream],
        reason: PauseReason | None,
        response_text: str | None,
        extra_properties: Mapping[str, Any] | None,
    ) -> None:
        """Send the paused segment."""
        # Finalizers, tool callbacks, redaction and emission must run without the interaction lock.
        self._pause_token = _new_id()
        with _registry_lock:
            if _open_interactions.pop(id(self), None) is self:
                _paused_interactions[id(self)] = self
            _pause_slots[self._pause_token] = _Paused(
                self.id,
                _identity(self),
                weakref.ref(self),
                weakref.ref(continuation(self)),
                self._owner_order,
            )
            cap = _limits().max_open_interactions
            if len(_pause_slots) > cap:
                _prune_pause_slots_locked(cap)
        for pin in list(self._pins or ()):
            pin.strong = None  # a dropped paused run may be collected; its spans follow the binding
        _finish_streams(open_streams, "interaction.pause.stream")
        self.flush_prompt()
        # Capture the surviving answer before the first pause-time tool-event pass.
        visited: set[int] = set()

        def unfired_tools() -> list[_ToolCall]:  # lock held
            # Carried tools are checked on every pass: a later call by their agent ends the wait.
            return [
                c for c in self._tool_calls if not c.fired and id(c) not in visited and not self._carried(c)
            ]

        with self._lock:
            self._filter_span_calls()
        if reason is not None and not (isinstance(reason, str) and reason in _PAUSE_REASONS):
            _warn_emit(
                "invalid_pause_reason",
                "invalid pause reason of type %s; sent as other",
                _debug.value_type_name(reason),
            )
            reason = None

        def drain_tools() -> None:
            while True:
                with self._lock:
                    pending = unfired_tools()
                if not pending:
                    return
                for call in pending:
                    visited.add(id(call))
                    self._fire_tool_event(call)

        masked = self._capture_response(response_text, drain_tools, freeze=True)
        extras = self._custom_properties(extra_properties or {})
        # Redactors may add tools. Drain their events outside the lock, including any added by rules.
        while True:
            self._emit_pending_calls()
            with self._lock:
                unfired = unfired_tools()
                # Another thread can record a call between the drain above and this lock.
                self._filter_span_calls()
                undelivered = self._pending_overflow or any(c.call_event_pending for c in self._calls)
                if not unfired and not undelivered:
                    computed = self._build_response_properties("paused", None, None, reason, final=False)
                    extras = {k: v for k, v in extras.items() if _property_name(k) not in computed}
                    self._paused_properties = {**extras, **computed}
                    if masked is not None:
                        self._paused_properties["response_text"] = masked
                    self._paused_at = time.time()
                    self._calls, self._overflow, self._call_count = [], {}, 0
                    self._pending_overflow = {}
                    self._last_call = self._last_ok = self._outcome_hint = self._primary = None
                    self._tool_overflow = {}
                    if self._folded_by_id is not None:  # its groups are gone
                        self._folded_by_id = None
                    carried = [c for c in self._tool_calls if self._carried(c)]
                    for c in carried:
                        # Carried into a new segment, it is an ordinary tool there, as after a JSON restore.
                        c.capped = False
                    carried_records = {id(c) for c in carried}
                    # Provider IDs only: SDK-local span keys never reach the portable snapshot.
                    for c in self._tool_calls:
                        if c.call_id and id(c) not in carried_records:
                            self._remember_tool_id(c.call_id)
                    self._tool_calls = carried
                    self._tool_calls_by_id = {c.call_id: c for c in carried if c.call_id}
                    self._restart_order()
                    self._client_disconnected = False
                    self._compactions = 0
                    self._first_token = self._span_response_text = self._answer_text = None
                    self._span_response_source = self._answer_source = None
                    break
            for tool_call in unfired:
                visited.add(id(tool_call))  # Calls without a declared rule do not become fired.
                self._fire_tool_event(tool_call)
        self._send(
            "ai_response_received",
            fit_response_properties(self._paused_properties, set(extras) - set(computed)),
        )

    def resume(self) -> None:
        """Resume a paused run in this process: the next segment starts now.

        A model or tool call recorded while paused resumes it too. No-op unless paused.
        """
        with self._lock:
            if self._paused_at is None or self._ending or self._pausing:
                return
            self._restart()
            self._reopen()

    def _reopen(self) -> None:
        """Move only this object's entry; keep its original registration order."""
        with _registry_lock:
            _paused_interactions.pop(id(self), None)
            if _superseded.pop(id(self), None) is self:  # running again on its own
                watch = _watched.get(id(self))
                if watch is not None and watch.ref() is self:
                    watch.binding = None
            _pause_slots.pop(self._pause_token or "", None)
            _open_interactions[id(self)] = self

    def _unregister(self) -> None:
        """Remove only this object's entries; its end is a retirement for late span IDs."""
        evicted = None
        with _registry_lock:
            _open_interactions.pop(id(self), None)
            _paused_interactions.pop(id(self), None)
            _superseded.pop(id(self), None)
            _refused.pop(id(self), None)
            slot = _pause_slots.get(self._pause_token or "")
            if slot is not None and slot.interaction() is self:
                _pause_slots.pop(self._pause_token or "", None)
            watch = _watched.get(id(self))
            if watch is not None and watch.ref() is self:
                del _watched[id(self)]
                evicted = _retire_locked(self.id, watch.binding)
        _report_retired_eviction(evicted)

    def _restart(self) -> None:
        """Count the pause so far as paused time; the next segment's clocks start now."""
        if self._paused_at is not None:
            self._paused_ms += max(0.0, time.time() - self._paused_at) * 1000
        self._paused_at = None
        self._started = time.monotonic()
        self._started_ns = time.time_ns()

    def _resume_span(self, started_ns: int | None) -> None:
        """Resume for a newly counted span from its start, excluding the pause before that span."""
        with self._lock:
            if self._paused_at is None or self._ending or self._pausing or self._ended:
                return
            now_ns = time.time_ns()
            start = (
                started_ns if started_ns is not None and started_ns >= int(self._paused_at * 1e9) else now_ns
            )
            active_ns = max(0, now_ns - start)
            self._restart()
            self._paused_ms = max(0.0, self._paused_ms - active_ns / 1e6)
            self._started -= active_ns / 1e9
            self._started_ns -= active_ns
            self._reopen()

    def _restore_pending(self, snapshot: Mapping[str, Any]) -> None:
        self._compactions = _count(
            snapshot.get("pending_compactions", snapshot.get("pending_compaction_count"))
        )
        calls = snapshot.get("pending_calls")
        for p in calls if isinstance(calls, list) else []:
            if not isinstance(p, Mapping):
                continue
            restored = _restore_pending_record(p, _PENDING_CALL_FIELDS)
            restored["raw_model"] = restored["raw_model"] or restored["model"]
            restored["started_ns"] = _pending_time_ns(p, "started")
            restored["ended_ns"] = _pending_time_ns(p, "ended")
            # Older snapshots have no matching window and must not match an unrelated span.
            if "matched" not in p:
                twin_matched = p.get("twin_matched")  # legacy Go key
                restored["matched"] = twin_matched if isinstance(twin_matched, bool) else True
            if "usage_known" not in p:
                usage_unknown = p.get("usage_unknown")  # legacy Go key
                restored["usage_known"] = not usage_unknown if isinstance(usage_unknown, bool) else True
            elif restored["usage_known"] is None:
                restored["usage_known"] = True
            if not restored["call_index"]:
                restored["call_index"] = None  # a positive integer
            if valid_span_source(p.get("span_source")):
                restored["span_source"] = p["span_source"]
            registered_failure = (
                restored["error_type"] not in (None, "cancelled")
                and restored["cost_source"] == "registered"
                and restored["cost_usd"] is not None
            )
            if registered_failure:
                restored["cost_explicit"] = False
            elif restored["cost_explicit"] is None:
                restored["cost_explicit"] = bool(restored["error_type"]) and restored["cost_usd"] is not None
            if restored["error_type"] and not (restored["cost_explicit"] or registered_failure):
                restored["cost_usd"] = None
            if "credits_explicit" not in p:
                restored["credits_explicit"] = restored["credits"] is not None
            call = _Call(**restored)
            # Stored content is sent as it was captured, only when this interaction captures call content.
            if call.call_event_pending and p.get("history_only") is not True and self.captures_call_content:
                content = {k: _detached(p[k]) for k in _PENDING_CONTENT_KEYS if p.get(k, False) is not False}
                if "input_messages" not in content:
                    content.pop("input_truncated", None)  # the flag describes the messages
                call.content = content or None
            if call.error_type and not call.credits_explicit:
                call.credits = None
            sequence = p.get("report_sequence")
            call.report_sequence = (
                int(sequence) - 1
                if isinstance(sequence, int | float) and _snapshot_integer(sequence) and sequence > 0
                else self._call_count
            )
            if p.get("history_only") is True:
                if p.get("last") is True:
                    call.report_sequence = snapshot.get("report_count", self._call_count + 1) - 1
                if p.get("last_ok") is True:
                    call.report_sequence = (
                        snapshot.get("successful_call_sequence", call.report_sequence + 1) - 1
                    )
            if p.get("unpriced") is True:
                call.cost_usd = call.error_type = None
            if call.cost_usd is None:
                call.cost_source = None
            elif call.cost_source not in ("reported", "registered", "default"):
                call.cost_source = "reported" if call.cost_explicit else "registered"
            if call.cost_explicit and call.cost_usd is not None:
                call.reported_cost = (call.cost_usd, "reported")
            if p.get("fees_unknown") is True:
                call.server_tool_cost_usd = None
            if p.get("uncredited") is True:  # legacy Go partial-credits flag
                call.credits = None
            # Neither marker: a folded group's unsent call event, not the last call's outcome.
            if (
                p.get("history_only") is True
                and call.call_event_pending
                and p.get("last") is not True
                and p.get("last_ok") is not True
            ):
                ok = call.error_type is None
                call.fold = _Fold(
                    ok,
                    ok and call.cost_usd is None,
                    p.get("fees_unknown") is True,
                    ok and call.credits is None,
                )
                self._pending_overflow[_breakdown_key(call)] = call
                continue
            if p.get("history_only") is not True:
                self._calls.append(call)
                self._call_count += 1
            if p.get("last") is True:
                self._last_call = call
            if p.get("last_ok") is True:
                # A restored success precedes any override applied after restoration.
                self._last_ok = (call, call.report_sequence)
        self._call_count = snapshot.get("report_count", self._call_count)
        self._call_seq = snapshot.get("call_sequence", 0)
        if self._last_ok is not None and "successful_call_sequence" in snapshot:
            self._last_ok = (self._last_ok[0], snapshot["successful_call_sequence"] - 1)
        primary = snapshot.get("primary")
        if isinstance(primary, Mapping):
            primary = [
                primary.get("provider"),
                primary.get("model"),
                primary.get("calls"),
                primary.get("persistent"),
            ]
        if (
            isinstance(primary, list)
            and len(primary) in (3, 4)
            and isinstance(primary[2], int)
            and not isinstance(primary[2], bool)
            and primary[2] >= 0
        ):
            self._primary = (
                _text_or_none(primary[0]),
                _text_or_none(primary[1]),
                primary[2],
                len(primary) == 4 and primary[3] is True,
            )
        hint = snapshot.get("outcome_hint")
        try:
            if isinstance(hint, Mapping):
                hint = [
                    hint.get("status"),
                    hint.get("errorType") if "errorType" in hint else hint.get("error_type"),
                    hint.get("calls"),
                    hint.get("pauseReason") if "pauseReason" in hint else hint.get("pause_reason"),
                ]
        except Exception as exc:
            report("internal", "interaction.restore.outcome", exc)
            hint = None
        if (
            isinstance(hint, list)
            and len(hint) == 4
            and isinstance(hint[0], str)
            and hint[0] in _RESPONSE_STATUSES
            and isinstance(hint[2], int)
            and not isinstance(hint[2], bool)
            and hint[2] >= 0
        ):
            self._outcome_hint = (
                cast("ResponseStatus", hint[0]),
                _text_or_none(hint[1]),
                hint[2],
                _text_or_none(hint[3]),
            )
        tools = snapshot.get("pending_tools")
        for p in tools if isinstance(tools, list) else []:
            if not isinstance(p, Mapping):
                continue
            restored = _restore_pending_record(p, _PENDING_TOOL_FIELDS)
            # A folded group's outcome totals; a snapshot without them restores the group without outcomes.
            if "error_types" in p or any(key in p for key, _, _ in _PENDING_GROUP_FIELDS):
                tool: _ToolCall = _ToolGroup(
                    **restored,
                    **_restore_pending_record(p, _PENDING_GROUP_FIELDS),
                    error_types=_restore_error_types(p.get("error_types")),
                )
            else:
                tool = _ToolCall(**restored)
            if "rule_outcome" in p:
                tool.rule_outcome = dict(p["rule_outcome"])
            if p.get("overflow") is True:
                # An overflow record with an ID that never ran was kept past the cap, in case a pause
                # waits on it.
                tool.capped = bool(tool.call_id) and not tool.resolved
                if not tool.capped:
                    self._fold_tool(tool)  # several records of one identity add up
                    continue
            self._tool_calls.append(tool)
            if tool.call_id:
                self._tool_calls_by_id[tool.call_id] = tool
        for tool_call_id in snapshot.get("counted_tool_ids", ()):
            self._remember_tool_id(tool_call_id)
        self._restart_order()

    def _restart_order(self) -> None:
        """Order a segment after a pause as a JSON snapshot can rebuild it, so both resume paths agree.

        It starts with its carried and pending tools, then the calls recorded during pause delivery.
        """
        self._order = 0
        self._agent_calls.clear()
        self._last_agent = ""
        for tool in self._tool_calls:
            tool.order = 0
            tool.key_call = None
        for call in self._all_calls():
            self._stamp_call(call)

    def _snapshot(self) -> dict[str, Any]:
        self._complete_span_ancestry(self._calls)
        snapshot: dict[str, Any] = {
            "pause_token": self._pause_token,
            "interaction_id": self.id,
            "conversation_id": self.conversation_id,
            "trigger": self.trigger,
            "pause_count": self._pause_count,
            "total_paused_ms": round_half_up(self._paused_ms),
            "paused_at": round_half_up((self._paused_at or time.time()) * 1000),
        }
        if self._sdk_trace_id:
            snapshot["sdk_trace_id"] = self._sdk_trace_id
        snapshot.update({k: v for k in _RESUMED_FIELDS if (v := getattr(self, k))})
        if self._primary is not None:
            provider, model, primary_calls, persistent = self._primary
            snapshot["primary"] = {"model": model, "calls": primary_calls}
            if provider is not None:
                snapshot["primary"]["provider"] = provider
            if persistent:
                snapshot["primary"]["persistent"] = True
        if self._outcome_hint is not None:
            status, error, hint_calls, reason = self._outcome_hint
            snapshot["outcome_hint"] = {"status": status, "calls": hint_calls}
            if error is not None:
                snapshot["outcome_hint"]["errorType"] = error
            if reason is not None:
                snapshot["outcome_hint"]["pauseReason"] = reason
        if self._compactions:
            snapshot["pending_compactions"] = self._compactions
        if self._call_count:
            snapshot["report_count"] = self._call_count
        if self._call_seq and _config.emit_llm_calls:  # only call_index needs it
            snapshot["call_sequence"] = self._call_seq
        if self._last_ok is not None:
            snapshot["successful_call_sequence"] = self._last_ok[1] + 1
        if self._seen_response_ids:
            snapshot["seen_response_ids"] = [
                list(pair)
                for pair in sorted(
                    self._seen_response_ids, key=lambda pair: tuple(_utf16_units(v) for v in pair)
                )
            ]
        retained = [*self._calls, *self._overflow.values()]
        pending = []
        for call in retained:
            p = _pending_record(call, _PENDING_CALL_FIELDS)
            if call.span_source is not None:
                p["span_source"] = call.span_source
            # Only an unsent event's content: a twin merged into a sent call can still bring some.
            if call.call_event_pending and call.content:
                # As its event would send it, fitted to the event size limit; nothing of the call changes.
                fitted = fit_properties(
                    "ai_llm_response_received",
                    {**self._llm_call_properties(call, call.response_id), **call.content},
                    warn=False,
                )
                p.update({k: _detached(v) for k in _PENDING_CONTENT_KEYS if (v := fitted.get(k)) is not None})
                if "input_messages" not in p:
                    p.pop("input_truncated", None)
            if not _config.emit_llm_calls:
                p.pop("call_index", None)
            if call is self._last_call:
                p["last"] = True
            if self._last_ok is not None and call is self._last_ok[0]:
                p["last_ok"] = True
            pending.append(p)
        for selected, role in (
            (self._last_call, "last"),
            (self._last_ok[0] if self._last_ok else None, "last_ok"),
        ):
            if selected is not None and not any(selected is c for c in retained):
                record = _pending_record(selected, _PENDING_CALL_FIELDS)
                if selected.span_source is not None:
                    record["span_source"] = selected.span_source
                if not _config.emit_llm_calls:
                    record.pop("call_index", None)
                pending.append({**record, "history_only": True, role: True})
        # A folded group's unsent call event: it restores as that event and adds no totals.
        for call in self._pending_overflow.values():
            record = _pending_record(call, _PENDING_CALL_FIELDS)
            pending.append({**record, "call_event_pending": True, "history_only": True})
        if pending:
            snapshot["pending_calls"] = pending
        tools = [*self._tool_calls, *self._tool_overflow.values()]
        if tools:
            pending_tools = []
            overflow_ids = {id(tool) for tool in self._tool_overflow.values()}
            for tool in tools:
                written = _as_folded_totals(tool) if tool.capped and tool.resolved else tool
                p = _pending_record(written, _PENDING_TOOL_FIELDS)
                # result_seen stays: seen without an outcome (a duration-only result) still ends a wait.
                if not tool.structured_candidate:
                    p.pop("tool_event_emitted", None)
                # An empty key differs from an agent named later: restore must not fall back to that name.
                if tool.agent_key == "" and tool.agent_name:
                    p["agent_key"] = ""
                if isinstance(written, _ToolGroup):
                    p.update(_pending_record(written, _PENDING_GROUP_FIELDS))
                    if written.error_types:
                        p["error_types"] = dict(written.error_types)
                if id(tool) in overflow_ids or tool.capped:
                    p["overflow"] = True
                if tool.rule_outcome is not None:
                    p["rule_outcome"] = tool.rule_outcome
                    if _vendor_failure_merged(tool):
                        p["rule_outcome"] = {**tool.rule_outcome, "error_type": "api_error"}
                pending_tools.append(p)
            snapshot["pending_tools"] = pending_tools
        if self._counted_tool_ids:
            snapshot["counted_tool_ids"] = list(self._counted_tool_ids)
        return snapshot

    def _task_started(self) -> None:
        """Send ``ai_task_started`` when it is switched on and the run did not resume."""
        if _config.emit_task_started and not self._resumed and not self._ended:
            self._send("ai_task_started", self._base_properties())

    def end(
        self,
        *,
        status: ResponseStatus | None = None,
        error_type: str | None = None,
        response_text: str | None = None,
        trace_id: str | None = None,
        extra_properties: Mapping[str, Any] | None = None,
        pause_reason: PauseReason | None = None,
        block_reason: BlockReason | None = None,
        client_disconnected: bool | None = None,
    ) -> dict[str, Any] | None:
        """Emit the segment response. A paused end can resume; a final end is idempotent.

        A wrapped stream another thread is still reporting reports first: ``end`` waits for it,
        only while that report runs and at most 5 s in total, also on an event-loop thread.

        Args:
            status: Override the status. By default the last call decides: a failed retry
                followed by success is ``success``; a failed final call is ``error`` or ``timeout``;
                a last call cut off at the output-token limit (``finish_reason`` ``length``) is
                ``incomplete``. ``paused``: the run waits for something outside it (see
                ``pause_reason``). ``incomplete``: it stopped at a cap; ``error_type`` names it.
            error_type: Error category for a non-success status. A generic ``error`` / ``app_error``
                marker preserves the latest unresolved provider classification. More specific errors
                and non-error app statuses still override it.
            response_text: The answer. Sent only with content capture on.
            trace_id: Shortcut for :meth:`set_trace_id`.
            extra_properties: Custom properties added to the event. SDK-owned names (``response_status``,
                ``response_text``, ``total_cost_usd``...) are ignored, so they can't override computed values.
            pause_reason: What a ``paused`` run waits for: ``approval``, ``human_input``,
                ``deferred_tool``, ``auth_required`` or ``other`` (the default). Ignored unless paused.
            block_reason: Why an answer is blocked; defaults to other. Ignored unless blocked.
            client_disconnected: ``True`` when the client went away (request closed, stream aborted) before
                the answer finished.

        Returns:
            The emitted properties, or ``None`` when already ended (or untracked). Never raises.
        """
        if self._untracked:
            self._ending = self._ended = True
            self._unregister()  # a run refused at the cap leaves product lookup
            return None
        return self._end_safely(
            status,
            error_type,
            response_text,
            trace_id,
            extra_properties,
            pause_reason,
            client_disconnected,
            block_reason=block_reason,
        )

    def _end_safely(
        self,
        status: ResponseStatus | None = None,
        error_type: str | None = None,
        response_text: str | None = None,
        trace_id: str | None = None,
        extra_properties: Mapping[str, Any] | None = None,
        pause_reason: PauseReason | None = None,
        client_disconnected: bool | None = None,
        *,
        sdk_reason: str | None = None,
        block_reason: BlockReason | None = None,
    ) -> dict[str, Any] | None:
        try:
            props = self._end(
                status,
                error_type,
                response_text,
                trace_id,
                extra_properties,
                pause_reason,
                client_disconnected,
                block_reason,
                sdk_reason=sdk_reason,
            )
        except Exception as exc:
            report("internal", "interaction.end", exc)
            self._ending = self._ended = True
            self._unregister()
            return None
        with guard("interaction.end"):  # the TTL check also runs on ends (at most once a second)
            _sweep_open()
        return props

    def _end(
        self,
        status: ResponseStatus | None,
        error_type: str | None,
        response_text: str | None,
        trace_id: str | None,
        extra_properties: Mapping[str, Any] | None,
        pause_reason: PauseReason | None,
        client_disconnected: bool | None,
        block_reason: BlockReason | None,
        *,
        sdk_reason: str | None = None,
    ) -> dict[str, Any] | None:
        if status is not None and not (isinstance(status, str) and status in _RESPONSE_STATUSES):
            _warn_emit(
                "invalid_status",
                "invalid status of type %s; derived from the calls instead",
                _debug.value_type_name(status),
            )
            status = None
        with self._lock:
            if self._ending or self._pausing or (sdk_reason is not None and self.paused):
                return None
            if sdk_reason == "ttl_expired" and self._started >= (
                time.monotonic() - _limits().interaction_ttl_ms / 1000
            ):
                return None
            if sdk_reason is not None:
                self._end_reason = sdk_reason
            hint = self._outcome_hint
            hinted_pause = (
                status is None and hint is not None and hint[2] == self._call_count and hint[0] == "paused"
            )
            if client_disconnected is True:
                self._client_disconnected = True
            if self._request_state is not None and self._request_state.disconnected:
                self._client_disconnected = True
            if self._end_reason is None and (status == "paused" or hinted_pause):
                if trace_id:
                    self.trace_id = trace_id
                reason = pause_reason or (hint[3] if hinted_pause and hint is not None else None)
                should_pause = True
            else:
                should_pause = False
                self._ending = True
                open_streams, self._open_streams = self._open_streams, []
        if should_pause:
            self._pause(cast("PauseReason | None", reason), response_text, extra_properties)
            return self._paused_properties
        # Finalize open streams before marking ended so their calls are still recorded.
        # SDK-initiated ends (shutdown, TTL) run inline in other work, so they never wait.
        _finish_streams(open_streams, "interaction.end.stream", wait=sdk_reason is None)
        with self._lock:
            # A stream finalizer can supply the first pause hint. Reserve a pause before ending.
            hint = self._outcome_hint
            finalizer_pause = (
                self._end_reason is None
                and status is None
                and hint is not None
                and hint[2] == self._call_count
                and hint[0] == "paused"
            )
            if finalizer_pause:
                self._ending = False
                self._pausing = True
                self._pause_count += 1
            else:
                self._ended = True
                if self._paused_at is not None:  # ended while paused: the final segment starts now
                    self._restart()
                    # Never resumed: a tool the pause still waits on never ran, so nothing counts it.
                    unrun = {id(c) for c in self._tool_calls if self._awaited(c)}
                    self._tool_calls = [c for c in self._tool_calls if id(c) not in unrun]
                    self._tool_calls_by_id = {
                        k: c for k, c in self._tool_calls_by_id.items() if id(c) not in unrun
                    }
                cap = _limits().max_calls_per_interaction
                for pending_call in self._unadmitted_calls.values():
                    if pending_call.matched:
                        pending_call.pricing_active = None
                        self._admit_call(pending_call, cap)
        if finalizer_pause:
            if trace_id:
                self.trace_id = trace_id
            reason = pause_reason or (hint[3] if hint is not None else None)
            self._complete_pause([], cast("PauseReason | None", reason), response_text, extra_properties)
            return self._paused_properties
        self._unregister()
        if trace_id:
            self.trace_id = trace_id
        self.flush_prompt()
        next_tool = 0

        def drain_tools() -> None:
            nonlocal next_tool
            while True:
                with self._lock:
                    queued = self._tool_calls[next_tool:]
                    next_tool += len(queued)
                if not queued:
                    return
                for call in queued:
                    if not self._structured_pending(call):
                        self._fire_tool_event(call)

        drain_tools()
        with self._lock:
            self._filter_span_calls()
        masked = self._capture_response(response_text, drain_tools)
        self._tool_events_closed = True
        with self._lock:
            excluded = [c for c in self._tool_calls if self._structured_pending(c)]
            self._tool_calls = [c for c in self._tool_calls if not self._structured_pending(c)]
            excluded_ids = {id(c) for c in excluded}
            self._tool_calls_by_id = {
                k: c for k, c in self._tool_calls_by_id.items() if id(c) not in excluded_ids
            }
        for call in excluded:
            logger.debug(
                "structured output: forced tool with no result %s %s",
                call.raw_name or call.name,
                call.call_id,
            )
        self._emit_pending_calls()
        try:
            try:
                computed = self._build_response_properties(
                    status, error_type, masked, pause_reason, block_reason
                )
                extras = self._custom_properties(extra_properties or {}, computed)
                props = {**extras, **computed}
            except Exception as exc:
                report("internal", "interaction.end", exc)
                return None
            self._send("ai_response_received", fit_response_properties(props, set(extras) - set(computed)))
            self._evaluate_after(props["response_status"], response_text)
            self._classify_after(props["response_status"], response_text)
            return props
        finally:
            # The scheduled jobs took their copy: never keep the text, whether or not one runs.
            self._prompt_text = self._request_messages = self._answer_text = None
            self._span_response_source = self._answer_source = None

    def _turn(self, classifier: Classifier | None, response_text: str | None) -> _classify.Turn:
        with self._lock:
            tool_names = [c.name for c in self._all_tools() if c.name]
        return _classify.build_turn(
            self.id,
            self.conversation_id,
            self._prompt_text,
            response_text if response_text is not None else self._answer_text,
            self._request_messages,
            tool_names,
            classifier,
        )

    def _evaluate_after(self, status: str, response_text: str | None) -> None:
        """Score this interaction in the background with the configured evaluator. Never raises or blocks."""
        evaluator = _config.evaluator
        if evaluator is None or status != "success":
            return
        try:
            turn = _classify.evaluation_turn(self._turn(None, response_text))

            def send(scores: list[Any]) -> None:
                for item in scores:
                    props = _score_properties(item, self.capture.score_explanation)
                    if isinstance(props, str):
                        logger.warning("rudderstack.ai: ai_interaction_scored dropped: %s", props)
                    else:
                        base = {**self._base_properties(), "trigger": self.trigger}
                        self._send(_classify.SCORED_EVENT, {**base, **props})

            self._evaluation = _classify.schedule_evaluation(self, evaluator, turn, send)
        except Exception as exc:
            report("internal", "evaluator.start", exc)

    def _classify_after(self, status: str, response_text: str | None) -> None:
        """Start this interaction's classification in the background. Never raises or blocks."""
        classifier = _config.classifier
        # Only answers that succeeded: an error, timeout or cancellation has nothing to label.
        if classifier is None or not self.classify or status != "success":
            return
        try:
            turn = self._turn(classifier, response_text)
            if not turn.prompt and not turn.answer:
                _classify.warn_once(
                    "no_text", "classification needs prompt or answer text; interaction %s skipped", self.id
                )
                return

            def send(labels: _classify.Labels) -> None:
                props = self._base_properties()
                props["trigger"] = self.trigger
                props.update(
                    _classify.event_properties(labels, classifier, redact_text, self.capture.intent_summary)
                )
                self._send(_classify.EVENT, props)

            self._classification = _classify.schedule(self, classifier, turn, send)
        except Exception as exc:
            report("internal", "classifier.start", exc)

    def _build_response_properties(
        self,
        status: str | None,
        error_type: str | None,
        response_text: str | None,
        pause_reason: str | None = None,
        block_reason: str | None = None,
        *,
        final: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            calls = self._all_calls()
            tool_calls = self._all_tools()
            last, last_ok = self._last_call, self._last_ok
            recorded = self._call_count
        hint = self._outcome_hint
        if status == "error" and error_type == "app_error":
            with self._lock:
                failure = self._classified_failure()
            if failure is not None:
                status, error_type = failure
        if self._end_reason is not None:  # the SDK closed an open interaction: the answer never finished
            status = "incomplete"
        if status is None and hint is not None and hint[2] == recorded:
            status, error_type, pause_reason = hint[0], error_type or hint[1], pause_reason or hint[3]
        if status is None:
            last_error = last.error_type if last is not None else None
            finished = self._finish_outcome(last) if last is not None else None
            if last_error is not None:
                status = last_error if last_error in ("timeout", "cancelled") else "error"
                status = "incomplete" if last_error in _CAP_ERRORS else status
                error_type = error_type or last_error
            elif finished is not None:
                status, error_type = finished[0], error_type or finished[1]
            else:
                status = "success"
        if status == "cancelled":
            error_type = error_type or "cancelled"  # a cancelled answer always says so

        props = self._base_properties()
        props["response_status"] = status
        if self._end_reason is not None:
            props["end_reason"] = self._end_reason
        if status == "paused":
            if pause_reason is not None and not (
                isinstance(pause_reason, str) and pause_reason in _PAUSE_REASONS
            ):
                _warn_emit(
                    "invalid_pause_reason",
                    "invalid pause reason of type %s; sent as other",
                    _debug.value_type_name(pause_reason),
                )
                pause_reason = None
            props["pause_reason"] = pause_reason or "other"
        if status == "blocked":
            if block_reason is not None and not (
                isinstance(block_reason, str) and block_reason in _BLOCK_REASONS
            ):
                _warn_emit(
                    "invalid_block_reason",
                    "invalid block reason of type %s; sent as other",
                    _debug.value_type_name(block_reason),
                )
                block_reason = None
            props["block_reason"] = block_reason or "other"
        props["trigger"] = self.trigger
        if self._client_disconnected:
            props["client_disconnected"] = True

        primary: tuple[str | None, str | None] | None = None
        override = self._primary
        # A marked run survives later calls and ordinary adapter overrides.
        if override is not None and (
            override[3] or (last_ok[1] if last_ok is not None else -1) < override[2]
        ):
            primary = (override[0], override[1])
        if primary is None and last_ok is not None:
            primary = (last_ok[0].provider, last_ok[0].model)
        elif primary is None and last is not None:  # no call succeeded: report the last attempted model
            primary = (last.provider, last.model)
        if primary is not None:
            if primary[1]:
                props["primary_model"] = canonical_model(primary[1])
            if primary[0]:
                props["primary_provider"] = primary[0]

        props["latency_ms"] = round_half_up((time.monotonic() - self._started) * 1000)
        first_token = self._first_token
        # A recorded call's first token counts only while the call's merged outcome is a success.
        for c in calls:
            if c.answer_first_token_ns is not None and c.error_type is None:
                first_token = self._earlier_token(first_token, c.answer_first_token_ns)
        if first_token is not None:
            props["time_to_first_token_ms"] = round_half_up((first_token - self._started) * 1000)

        props.update(_usage_properties(calls, include_tokens=status != "cancelled" or bool(recorded)))
        # Pending forced tools and tools the pause waits on stay in the snapshot; a later segment counts them.
        if status == "paused":
            with self._lock:
                tool_calls = [c for c in tool_calls if not self._carried(c)]
        props["tool_call_count"] = sum(c.calls for c in tool_calls)
        if last_ok is not None and last_ok[0].finish_reason:
            props["finish_reason"] = last_ok[0].finish_reason
        if status not in ("success", "blocked") and error_type:
            props["error_type"] = error_type
        if self.intent:
            props["intent"] = self.intent
        if self.outcome:
            props["outcome"] = self.outcome
        if self.confidence is not None:
            props["confidence"] = self.confidence
        if self._compactions:
            props["compaction_count"] = self._compactions
        if self.tool_breakdown and tool_calls:
            props["tool_breakdown"] = _tool_breakdown(tool_calls)
        # _capture_response already redacted the surviving answer outside the lock.
        if response_text is not None and self.capture.answer_text:
            props["response_text"] = response_text
        if self.trace_id:
            props["trace_id"] = self.trace_id
        if final and self._pause_count:
            props["pause_count"] = self._pause_count
            props["total_paused_ms"] = round_half_up(self._paused_ms)
        return props


def _usage_properties(calls: list[_Call], *, include_tokens: bool = True) -> dict[str, Any]:
    """Aggregate the usage fields shared by snapshots and response events."""
    props: dict[str, Any] = {"llm_call_count": sum(c.call_count for c in calls)}
    if include_tokens:
        props["total_input_tokens"] = sum(c.input_tokens for c in calls)
        props["total_output_tokens"] = sum(c.output_tokens for c in calls)
        if any(c.reasoning_tokens is not None for c in calls):
            props["total_reasoning_tokens"] = sum(c.reasoning_tokens or 0 for c in calls)
        props["total_tokens"] = props["total_input_tokens"] + props["total_output_tokens"]
        props["total_cached_input_tokens"] = sum(c.cached_input_tokens for c in calls)
        props["total_cache_write_tokens"] = sum(c.cache_write_tokens for c in calls)
    total_cost = _priced_total(calls)
    if total_cost is not None:
        props["total_cost_usd"] = total_cost
        props["total_cost_source"] = _least_certain_source(calls)
    total_credits = _credited_total(calls)
    if total_credits is not None:
        props["total_credits"] = total_credits
    breakdown = _breakdown(calls)
    if breakdown:
        props["usage_breakdown"] = breakdown
    return props


def _usage_snapshot(props: dict[str, Any]) -> InteractionUsage:
    return InteractionUsage(
        call_count=props.get("llm_call_count", 0),
        input_tokens=props.get("total_input_tokens", 0),
        output_tokens=props.get("total_output_tokens", 0),
        reasoning_tokens=props.get("total_reasoning_tokens"),
        total_tokens=props.get("total_tokens", 0),
        cached_input_tokens=props.get("total_cached_input_tokens", 0),
        cache_write_tokens=props.get("total_cache_write_tokens", 0),
        cost_usd=props.get("total_cost_usd"),
        cost_source=props.get("total_cost_source"),
        credits=props.get("total_credits"),
        breakdown=tuple(InteractionUsageEntry(**entry) for entry in props.get("usage_breakdown", ())),
    )


def _priced_total(calls: list[_Call]) -> float | None:
    """Sum of the known call costs, or ``None`` when no call was priced or a successful one was not.

    A partial total would understate spend; failed and cancelled calls add only a reported cost or,
    for failed calls, the registered price that replaced it.
    """
    priced = [c.cost_usd for c in calls if c.cost_usd is not None]
    if not priced or any(c.error_type is None and c.cost_usd is None for c in calls):
        return None
    return round_cost(sum(priced))


def _least_certain_source(calls: Iterable[_Call]) -> CostSource:
    source: CostSource = "reported"
    for call in calls:
        if call.cost_usd is None:
            continue
        if call.cost_source == "default":
            return "default"
        if call.cost_source != "reported":
            source = "registered"
    return source


def _credited_total(calls: list[_Call]) -> float | None:
    """Total credits only when all successful calls have credits."""
    amounts = [c.credits for c in calls if c.credits is not None]
    if not amounts or any(c.error_type is None and c.credits is None for c in calls):
        return None
    total = sum(amounts)
    if not math.isfinite(total * 1e8):
        return None
    return round_cost(total)


def _breakdown_key(c: _Call) -> tuple[str | None, ...]:
    """A call's ``usage_breakdown`` group."""
    return (
        c.agent_name,
        c.call_purpose,
        c.provider,
        canonical_model(c.model),
        c.requested_model,
        c.service_tier,
    )


def _breakdown(calls: list[_Call]) -> list[dict[str, Any]]:
    groups: dict[tuple[str | None, ...], dict[str, Any]] = {}
    members: dict[tuple[str | None, ...], list[_Call]] = {}
    for c in calls:
        key = _breakdown_key(c)
        entry = groups.setdefault(
            key,
            {
                "agent_name": c.agent_name,
                "call_purpose": c.call_purpose,
                "provider": c.provider,
                "model": canonical_model(c.model),
                "requested_model": c.requested_model,
                "call_count": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cached_input_tokens": 0,
                "cache_write_tokens": 0,
                "error_count": 0,
            },
        )
        entry["call_count"] += c.call_count
        entry["input_tokens"] += c.input_tokens
        entry["output_tokens"] += c.output_tokens
        if c.reasoning_tokens is not None:
            entry["reasoning_tokens"] = entry.get("reasoning_tokens", 0) + c.reasoning_tokens
        entry["cached_input_tokens"] += c.cached_input_tokens
        entry["cache_write_tokens"] += c.cache_write_tokens
        if c.cache_write_1h_tokens:
            entry["cache_write_1h_tokens"] = entry.get("cache_write_1h_tokens", 0) + c.cache_write_1h_tokens
        if c.service_tier is not None:
            entry["service_tier"] = c.service_tier
        if c.server_tool_call_count:
            entry["server_tool_call_count"] = (
                entry.get("server_tool_call_count", 0) + c.server_tool_call_count
            )
        entry["error_count"] += c.error_count
        members.setdefault(key, []).append(c)
    out = []
    for group, entry in groups.items():
        cost = _priced_total(members[group])
        if cost is not None:
            entry["cost_usd"] = cost
            entry["cost_source"] = _least_certain_source(members[group])
        # Fees only when every call that used server tools had them priced.
        used = [c for c in members[group] if c.server_tool_call_count]
        if used and all(c.server_tool_cost_usd is not None for c in used):
            entry["server_tool_cost_usd"] = round_cost(sum(c.server_tool_cost_usd or 0.0 for c in used))
        credits = _credited_total(members[group])
        if credits is not None:
            entry["credits"] = credits
        if entry["call_purpose"] is None:
            entry.pop("call_purpose")
        if entry["agent_name"] is None:
            entry.pop("agent_name")
        if entry["requested_model"] is None:
            entry.pop("requested_model")
        entry["total_tokens"] = entry["input_tokens"] + entry["output_tokens"]
        out.append(entry)
    return out


# Keys adapters mint for calls without a provider ID (LangChain runs, spans): never sent as tool_call_id.
_KEY_PREFIXES = ("langchain:", "span:")

UNKNOWN_TOOL = "unknown"
"""``tool_name`` of calls whose tool name was not observed."""


def _normalise_tool(name: str | None, mcp_server: str | None) -> tuple[str | None, str | None]:
    """Split Claude-style ``mcp__server__tool`` names; explicit server metadata wins."""
    if not name or not name.startswith("mcp__"):
        return name, mcp_server
    parts = name.split("__", 2)
    if len(parts) == 3 and parts[1] and parts[2]:
        return parts[2], mcp_server or parts[1]
    return name, mcp_server


def _same_tool_identity(
    call: _ToolCall,
    name: str | None,
    agent_name: str | None,
    mcp_server: str | None,
    parent_tool: str | None,
) -> bool:
    """Whether a span-local report can complete a previously counted tool call.

    A side that does not know the agent or parent still matches (wrappers rarely know them).
    """
    return (
        call.name == name
        and call.mcp_server == mcp_server
        and (not agent_name or not call.agent_name or call.agent_name == agent_name)
        and (not parent_tool or not call.parent_tool or call.parent_tool == parent_tool)
    )


_TOOL_ERROR_TYPES = frozenset(
    {
        "rate_limit",
        "timeout",
        "cancelled",
        "auth_error",
        "invalid_request",
        "connection_error",
        "api_error",
        "denied",
    }
)
"""Safe tool failure categories. Free-form provider and exception messages are never emitted."""


def _tool_sort_key(key: tuple[str | None, str | None, str, str | None]) -> tuple[bytes, ...]:
    """JavaScript-compatible ordering by agent, MCP server, tool and parent tool."""
    return tuple((value or "").encode("utf-16-be") for value in key)


def _tool_breakdown(tool_calls: list[_ToolCall]) -> list[dict[str, Any]]:
    """One entry per agent and tool identity; counts sum to ``tool_call_count``.

    Durations are measured-only sums. ``measured_count`` says how many calls contributed, while
    ``max_duration_ms`` preserves the slowest measured call. Nested durations are inclusive and
    ``parent_tool`` identifies nested entries when an integration exposes the relationship.
    """
    groups: dict[tuple[str | None, str | None, str, str | None], list[_ToolCall]] = {}
    for call in tool_calls:
        key = (call.agent_name, call.mcp_server, call.name or UNKNOWN_TOOL, call.parent_tool)
        groups.setdefault(key, []).append(call)
    out = []
    for key in sorted(groups, key=_tool_sort_key):
        agent_name, mcp_server, name, parent_tool = key
        members = groups[key]
        entry: dict[str, Any] = {"tool_name": name, "call_count": sum(c.calls for c in members)}
        if agent_name is not None:
            entry["agent_name"] = agent_name
        if mcp_server is not None:
            entry["mcp_server"] = mcp_server
        if parent_tool is not None:
            entry["parent_tool"] = parent_tool
        known = any(c.error is not None for c in members)
        errors = sum(1 for c in members if c.error)
        error_types = Counter(c.error_type for c in members if c.error_type is not None)
        durations = [c.duration_ms for c in members if c.duration_ms is not None]
        measured, total, longest = len(durations), sum(durations), max(durations, default=0.0)
        for c in members:
            if isinstance(c, _ToolGroup):  # calls folded past the cap: their outcome totals
                if c.error_count is not None:
                    known = True
                    errors += c.error_count
                if c.error_types:
                    error_types.update(c.error_types)
                if c.measured_count:
                    measured += c.measured_count
                    total += c.total_ms or 0
                    longest = max(longest, c.max_ms or 0)
        if known:
            entry["error_count"] = errors
        if error_types:
            entry["error_types"] = dict(sorted(error_types.items()))
        if measured:
            entry["duration_ms"] = round_half_up(total)
            entry["max_duration_ms"] = round_half_up(longest)
            entry["measured_count"] = measured
        out.append(entry)
    return out


def _merge_tool_outcome(
    call: _ToolCall, error: bool | None, error_type: str | None, duration_ms: float | None
) -> None:
    """A failure from any source sticks; the first failure's category and measured duration win."""
    if error is not None:
        call.error = call.error is True or error
    if error:  # error_type only categorises a failure, as in Node.js
        call.error_type = call.error_type or (error_type if error_type in _TOOL_ERROR_TYPES else "api_error")
    if (
        call.duration_ms is None
        and duration_ms is not None
        and math.isfinite(duration_ms)
        and duration_ms >= 0
    ):
        call.duration_ms = duration_ms


def _fold_outcome(
    call: _FoldedCall, error: bool | None, error_type: str | None, duration_ms: float | None
) -> None:
    """Add a folded call's outcome to its group once, by the rules of :func:`_merge_tool_outcome`."""
    group = call.group
    if error is not None:
        before = call.error
        # Marked before the category is read, as _merge_tool_outcome does: a report it triggers sees it.
        call.error = before is True or error
        if group.error_count is None:
            group.error_count = 0
        if error and before is not True:
            try:
                category = error_type if error_type in _TOOL_ERROR_TYPES else "api_error"
            except BaseException:
                call.error = before  # nothing was counted: a later report of this failure still counts it
                raise
            group.error_count += 1
            if group.error_types is None:
                group.error_types = {}
            group.error_types[category] = group.error_types.get(category, 0) + 1
    if not call.measured and duration_ms is not None and math.isfinite(duration_ms) and duration_ms >= 0:
        call.measured = True
        group.measured_count = (group.measured_count or 0) + 1
        group.total_ms = (group.total_ms or 0) + duration_ms
        group.max_ms = max(group.max_ms or 0, duration_ms)


def _fold_record(group: _ToolGroup, call: _ToolCall) -> None:
    """Add a record's outcome and measured duration, as :func:`_tool_breakdown` counts them, to a group."""
    errors: int | None = None
    error_types: Counter[str] = Counter()
    measured, total, longest = 0, 0.0, 0.0
    if isinstance(call, _ToolGroup):  # a group restored from a snapshot
        errors = call.error_count
        error_types.update(call.error_types or {})
        if call.measured_count:
            measured, total, longest = call.measured_count, call.total_ms or 0, call.max_ms or 0
    if call.error is not None:
        errors = (errors or 0) + (1 if call.error else 0)
    if call.error_type is not None:
        error_types[call.error_type] += 1
    if call.duration_ms is not None:
        measured, total, longest = measured + 1, total + call.duration_ms, max(longest, call.duration_ms)
    if errors is not None:
        group.error_count = (group.error_count or 0) + errors
    if error_types:
        group.error_types = dict(Counter(group.error_types or {}) + error_types)
    if measured:
        group.measured_count = (group.measured_count or 0) + measured
        group.total_ms = (group.total_ms or 0) + total
        group.max_ms = max(group.max_ms or 0, longest)


def _as_folded_totals(call: _ToolCall) -> _ToolGroup:
    """A settled call kept past the cap, its outcome as the group totals it restores into.

    Readers released before those keys ignore them, as they ignored that outcome.
    """
    group = _ToolGroup(**{f.name: getattr(call, f.name) for f in fields(_ToolCall)})
    group.error = group.error_type = group.duration_ms = None
    _fold_record(group, call)
    return group


def _valid_counts(value: Any) -> bool:
    """A mapping of nonnegative integer counts, as ``error_types`` is written."""
    return isinstance(value, Mapping) and all(_snapshot_integer(n) for n in value.values())


def _restore_error_types(value: Any) -> dict[str, int] | None:
    if not _valid_counts(value):
        return None
    types: dict[str, int] = {}
    for key, n in value.items():
        category = key if key in _TOOL_ERROR_TYPES else "api_error"
        if n:
            types[category] = types.get(category, 0) + int(n)
    return types or None


# --------------------------------------------------------------------------- public helpers


def start_interaction(
    *,
    input_method: str | None = None,
    prompt_text: str | None = None,
    emit_prompt: bool = True,
    trigger: Trigger = "user",
    user_id: str | None = None,
    anonymous_id: str | None = None,
    conversation_id: str | None = None,
    one_shot: bool = False,
    interaction_id: str | None = None,
    feature: str | None = None,
    intent: str | None = None,
    trace_id: str | None = None,
    analytics: AnalyticsClient | None = None,
    capture_content: bool | CaptureContent | None = None,
    integration: str | None = None,
    context: Mapping[str, Any] | None = None,
    account_id: str | None = None,
    agent_version: str | None = None,
    variant: str | None = None,
    on_behalf_of: str | None = None,
    trigger_source: str | None = None,
    task_name: str | None = None,
    parent_interaction_id: str | None = None,
    tool_breakdown: bool | None = None,
    request: Any = None,
    cookies: CookieSource | None = None,
    identity_from_cookies: bool | None = None,
    classify: bool | None = None,
    surface: Surface | None = None,
    trigger_event_id: str | None = None,
    attachment_count: int | None = None,
    attachment_types: Iterable[AttachmentType | str] | None = None,
    resume: Mapping[str, Any] | None = None,
) -> Interaction:
    """Create an interaction without activating it, for frameworks with their own lifecycle hooks.

    Queues ``ai_user_prompt_created`` unless ``emit_prompt=False`` or ``trigger="system"``.
    Call :meth:`Interaction.end` (or :meth:`Interaction.bind` a stream) to emit
    ``ai_response_received``; wrap the work in :meth:`Interaction.activate` so adapters see it.

    Args:
        input_method: How the prompt was entered, e.g. ``text``.
        prompt_text: The prompt. Sent only with content capture on.
        emit_prompt: Queue the prompt event.
        trigger: ``user`` for a user prompt, ``system`` for background work.
        user_id: RudderStack ``userId``. Falls back to :func:`ai_context`.
        anonymous_id: RudderStack ``anonymousId``. Falls back to :func:`ai_context`.
        conversation_id: Conversation ID. Falls back to :func:`ai_context`, else minted.
        one_shot: Since v0.4. Use the interaction ID when no explicit/context conversation ID exists.
            Default: off.
        interaction_id: Use your own interaction ID instead of a generated one.
            To join MCP server events, use a UUID or 32 hex digits: MCP servers ignore other shapes.
        feature: AI feature name. Falls back to :func:`ai_context`.
        intent: App-set intent, sent on the prompt and response events.
        trace_id: Tracing tool ID, sent on the response event.
            MCP servers keep it from ``com.rudderstack/trace_id`` only as a UUID or 32 hex digits.
        analytics: RudderStack client for this interaction.
        capture_content: Override the global content capture setting; per key, unset keys follow it.
        integration: Adapter tag (``openai``...). Set by adapters. Deprecated: internal, removed in 1.0
            (custom adapters pass it to :meth:`Interaction.record_call`).
        context: ``context`` for this interaction's track calls, replacing the :func:`ai_context`
            one. A ``wrapperLibrary`` here is nested inside ours.
        account_id: Customer, workspace or tenant the work is for. Falls back to :func:`ai_context`.
        agent_version: App release or configuration version; falls back to ai_context.
        variant: App experiment arm or rollout variant; falls back to ai_context.
        on_behalf_of: The human who requested or owns the work. Falls back to :func:`ai_context`.
        trigger_source: Why the run started: ``schedule``, ``webhook``, ``slack``, ``queue``,
            ``agent``, ``api``, ``user`` or your own value.
        task_name: The job or task being run, e.g. ``alert-triage``.
        parent_interaction_id: The interaction that started this one (agent hand-offs, sub-tasks).
        tool_breakdown: Override the global ``tool_breakdown`` setting.
        request: The incoming request: ``anonymousId``, ``context.sessionId`` and a fallback ``userId``
            from its RudderStack JavaScript SDK cookies, below explicit and :func:`ai_context` values.
        cookies: The same cookies as a raw ``Cookie`` header or a name → value map.
        identity_from_cookies: Override the global ``identity_from_cookies`` setting.
        classify: Classify this interaction when a classifier is configured. Default: on when
            ``trigger`` is ``user``.
        surface: Where the user met the AI: ``web``, ``mobile``, ``slack``, ``teams``, ``email``,
            ``chatgpt_app``, ``claude_app``, ``ide``, ``api`` or ``other``. Falls back to :func:`ai_context`.
        trigger_event_id: The ID of the update that started the run, e.g. the ``event_id`` of an MCP
            Events delivery (with ``trigger_source="mcp_event"``).
        attachment_count: Files the user attached to the prompt (prompt event).
        attachment_types: Kinds attached: ``image``, ``audio``, ``video``, ``pdf``, ``file``.
        resume: The snapshot :meth:`Interaction.pause` returned: continues that paused run, in this or
            another process. Its IDs, identity and background fields win over these arguments, no prompt
            event or ``ai_task_started`` is sent, and its pause count and paused time carry on.

    Returns:
        The new :class:`Interaction`.
    """
    capture_content_of(capture_content)  # an invalid mapping raises here, before any tracking
    interaction = Interaction(
        user_id=user_id,
        anonymous_id=anonymous_id,
        conversation_id=conversation_id,
        one_shot=one_shot,
        interaction_id=interaction_id,
        feature=feature,
        intent=intent,
        trace_id=trace_id,
        trigger=trigger,
        analytics=analytics,
        capture_content=capture_content,
        integration=integration,
        context=context,
        account_id=account_id,
        on_behalf_of=on_behalf_of,
        agent_version=agent_version,
        variant=variant,
        trigger_source=trigger_source,
        task_name=task_name,
        parent_interaction_id=parent_interaction_id,
        tool_breakdown=tool_breakdown,
        request=request,
        cookies=cookies,
        identity_from_cookies=identity_from_cookies,
        classify=classify,
        surface=surface,
        trigger_event_id=trigger_event_id,
        resume=resume,
    )
    if emit_prompt and trigger == "user" and not interaction._resumed:
        interaction.emit_prompt(
            input_method=input_method,
            prompt_text=prompt_text,
            attachment_count=attachment_count,
            attachment_types=attachment_types,
        )
    else:
        interaction._note_prompt(prompt_text)
    return interaction


@contextlib.contextmanager
def _run_context(interaction: Interaction, base: AIContext | None = None) -> Iterator[None]:
    """Expose a run's account and owner to its body, so nested tasks and actions inherit them."""
    ctx = replace(
        base or _ctx_var.get() or AIContext(),
        account_id=interaction.account_id,
        on_behalf_of=interaction.on_behalf_of,
        agent_version=interaction.agent_version,
        variant=interaction.variant,
    )
    token = _ctx_var.set(ctx)
    try:
        yield
    finally:
        _ctx_var.reset(token)


class InteractionScope[S]:
    """What :func:`ai_interaction` returns: use it with ``with`` or ``async with``."""

    def __init__(self, scope: contextlib.AbstractContextManager[S]) -> None:
        self._scope = scope

    def __enter__(self) -> S:
        return self._scope.__enter__()

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: Any
    ) -> bool | None:
        return self._scope.__exit__(exc_type, exc, tb)

    async def __aenter__(self) -> S:
        return self.__enter__()

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: Any
    ) -> bool | None:
        return self.__exit__(exc_type, exc, tb)


def _sync_and_async[**P, S](
    fn: Callable[P, contextlib.AbstractContextManager[S]],
) -> Callable[P, InteractionScope[S]]:
    @functools.wraps(fn)
    def scope(*args: P.args, **kwargs: P.kwargs) -> InteractionScope[S]:
        return InteractionScope(fn(*args, **kwargs))

    return scope


@_sync_and_async
@contextlib.contextmanager
def ai_interaction(
    *,
    user_id: str | None = None,
    anonymous_id: str | None = None,
    conversation_id: str | None = None,
    one_shot: bool = False,
    feature: str | None = None,
    intent: str | None = None,
    trace_id: str | None = None,
    input_method: str | None = None,
    prompt_text: str | None = None,
    emit_prompt: bool = True,
    interaction_id: str | None = None,
    analytics: AnalyticsClient | None = None,
    capture_content: bool | CaptureContent | None = None,
    context: Mapping[str, Any] | None = None,
    trigger: Trigger = "user",
    account_id: str | None = None,
    agent_version: str | None = None,
    variant: str | None = None,
    on_behalf_of: str | None = None,
    trigger_source: str | None = None,
    task_name: str | None = None,
    parent_interaction_id: str | None = None,
    tool_breakdown: bool | None = None,
    request: Any = None,
    cookies: CookieSource | None = None,
    identity_from_cookies: bool | None = None,
    classify: bool | None = None,
    surface: Surface | None = None,
    trigger_event_id: str | None = None,
    attachment_count: int | None = None,
    attachment_types: Iterable[AttachmentType | str] | None = None,
    resume: Mapping[str, Any] | None = None,
) -> Iterator[Interaction]:
    """Track one prompt and its answer. Every instrumented model call inside is aggregated.

    Use it with ``with`` or ``async with``. Identity falls back to :func:`ai_context`. The
    interaction ends (emitting ``ai_response_received``) when the block exits, unless a stream was passed to
    :meth:`Interaction.bind`, in which case it ends when that stream finishes. An
    exception escaping the block sets the status (``error``, ``timeout``, ``cancelled``)
    and is re-raised unchanged.

    Args:
        user_id: RudderStack ``userId``.
        anonymous_id: RudderStack ``anonymousId``.
        conversation_id: Conversation ID; minted when unknown.
        one_shot: Since v0.4. Use the interaction ID when no explicit/context conversation ID exists.
            Default: off.
        feature: AI feature name.
        intent: App-set intent, sent on the prompt and response events.
        trace_id: Tracing tool ID, sent on the response event.
            MCP servers keep it from ``com.rudderstack/trace_id`` only as a UUID or 32 hex digits.
        input_method: How the prompt was entered, e.g. ``text``.
        prompt_text: The prompt. Sent only with content capture on.
        emit_prompt: Send ``ai_user_prompt_created``; ``False`` when the block continues an earlier
            answer (e.g. resuming a LangGraph run paused at ``interrupt()``).
        interaction_id: Use your own interaction ID.
            To join MCP server events, use a UUID or 32 hex digits: MCP servers ignore other shapes.
        analytics: RudderStack client for this interaction.
        capture_content: Override the global content capture setting; per key, unset keys follow it.
        context: ``context`` for this interaction's track calls, replacing the :func:`ai_context`
            one. A ``wrapperLibrary`` here is nested inside ours.
        trigger: ``user`` for a user prompt, ``system`` for background work (no prompt event).
        account_id: Customer, workspace or tenant the work is for. Falls back to :func:`ai_context`.
            Applies to the body too, like ``on_behalf_of``: nested tasks and actions inherit it.
        agent_version: App release or configuration version; falls back to ai_context.
        variant: App experiment arm or rollout variant; falls back to ai_context.
        on_behalf_of: The human who requested or owns the work. Falls back to :func:`ai_context`.
        trigger_source: Why the run started: ``schedule``, ``webhook``, ``slack``, ``queue``,
            ``agent``, ``api``, ``user`` or your own value.
        task_name: The job or task being run, e.g. ``alert-triage``.
        parent_interaction_id: The interaction that started this one (agent hand-offs, sub-tasks).
        tool_breakdown: Override the global ``tool_breakdown`` setting.
        request: The incoming request: ``anonymousId``, ``context.sessionId`` and a fallback ``userId``
            from its RudderStack JavaScript SDK cookies, below explicit and :func:`ai_context` values.
        cookies: The same cookies as a raw ``Cookie`` header or a name → value map.
        identity_from_cookies: Override the global ``identity_from_cookies`` setting.
        classify: Classify this interaction when a classifier is configured. Default: on when
            ``trigger`` is ``user``.
        surface: Where the user met the AI: ``web``, ``mobile``, ``slack``, ``teams``, ``email``,
            ``chatgpt_app``, ``claude_app``, ``ide``, ``api`` or ``other``. Falls back to :func:`ai_context`.
        trigger_event_id: The ID of the update that started the run, e.g. the ``event_id`` of an MCP
            Events delivery (with ``trigger_source="mcp_event"``).
        attachment_count: Files the user attached to the prompt (prompt event).
        attachment_types: Kinds attached: ``image``, ``audio``, ``video``, ``pdf``, ``file``.
        resume: The snapshot :meth:`Interaction.pause` returned: continues that paused run, in this or
            another process. Its IDs, identity and background fields win over these arguments, no prompt
            event or ``ai_task_started`` is sent, and its pause count and paused time carry on.

    Yields:
        The active :class:`Interaction`.
    """
    capture_content_of(capture_content)  # an invalid mapping raises here, before any tracking
    interaction = start_interaction(
        user_id=user_id,
        anonymous_id=anonymous_id,
        conversation_id=conversation_id,
        one_shot=one_shot,
        feature=feature,
        intent=intent,
        trace_id=trace_id,
        input_method=input_method,
        prompt_text=prompt_text,
        emit_prompt=emit_prompt,
        interaction_id=interaction_id,
        analytics=analytics,
        capture_content=capture_content,
        context=context,
        trigger=trigger,
        account_id=account_id,
        on_behalf_of=on_behalf_of,
        agent_version=agent_version,
        variant=variant,
        trigger_source=trigger_source,
        task_name=task_name,
        parent_interaction_id=parent_interaction_id,
        tool_breakdown=tool_breakdown,
        request=request,
        cookies=cookies,
        identity_from_cookies=identity_from_cookies,
        classify=classify,
        surface=surface,
        trigger_event_id=trigger_event_id,
        attachment_count=attachment_count,
        attachment_types=attachment_types,
        resume=resume,
    )
    # The body sees the interaction's own values (as the Node.js SDK does), e.g. for track_action inside it.
    own: dict[str, Any] = {
        "user_id": user_id,
        "anonymous_id": anonymous_id,
        "conversation_id": conversation_id,
        "feature": feature,
        "analytics": analytics,
        "context": context,
        "cookies": _cookie_source(request, cookies),
        "identity_from_cookies": identity_from_cookies,
        "surface": surface,
    }
    # The session is this run's own (a restored run's), never the enclosing run's.
    body = replace(
        _ctx_var.get() or AIContext(), **{k: v for k, v in own.items() if v is not None}, session_id=None
    )
    if interaction._resumed:
        body = replace(
            body,
            **{
                key: getattr(interaction, key)
                for key in (
                    "user_id",
                    "anonymous_id",
                    "conversation_id",
                    "feature",
                    "surface",
                    "account_id",
                    "on_behalf_of",
                    "agent_version",
                    "variant",
                )
            },
            cookies=None,
            identity_from_cookies=False,
            session_id=interaction.session_id,
        )
        # The helpers in the body send the run's own context, which a snapshot's context and session shape.
        if (restored_context := _restored_body_context(interaction, body)) is not None:
            body = replace(body, context=restored_context)
    with _run_context(interaction, body), interaction.activate():
        try:
            yield interaction
        except BaseException as exc:
            interaction.end(status=status_for_exception(exc), error_type=answer_error_type_for_exception(exc))
            raise
    if not interaction._deferred and not interaction.paused:  # a paused run stays open for its resume
        interaction.end()


@dataclass
class _TaskRun:
    interaction: Interaction
    body: AIContext  # what code inside the run sees
    chained: bool  # chained to a running interaction, whose owner flushes


@contextlib.contextmanager
def _inside(run: _TaskRun) -> Iterator[None]:
    """Make a run current for code inside the block."""
    ctx_token = _ctx_var.set(run.body)
    token = _interaction_var.set(run.interaction)
    activated = _activated_var.set(run.interaction)
    try:
        yield
    finally:
        _activated_var.reset(activated)
        _interaction_var.reset(token)
        _ctx_var.reset(ctx_token)


class AITask:
    """A background run, made by :func:`ai_task`: a sync or async context manager, or a decorator.

    One object can be entered again or by concurrent tasks and threads: each entry is its own run.
    """

    def __init__(
        self,
        task_name: str,
        flush: bool | None,
        parent_interaction_id: Any,
        options: dict[str, Any],
        flush_timeout: float = TASK_FLUSH_TIMEOUT,
    ):
        self._task_name = task_name
        self._flush = flush
        self._flush_timeout = flush_timeout
        self._parent_interaction_id = parent_interaction_id
        self._options = options
        # Runs entered with `with` / `async with`, per context (so concurrent entries don't mix).
        self._entered: contextvars.ContextVar[tuple[tuple[_TaskRun, contextlib.ExitStack], ...]] = (
            contextvars.ContextVar(f"rudderstack_ai_task_{id(self)}", default=())
        )

    def _open(self) -> _TaskRun:
        options = dict(self._options)
        parent_id = self._parent_interaction_id
        current = _interaction_var.get()
        chained = False
        if parent_id is _UNSET:  # chain to the run we are called from
            parent_id = current.id if current is not None else None
            # Flushing is left to the parent's owner only while it runs: once it ended, nobody else flushes.
            chained = current is not None and not current.ended
            if current is not None and not options.get("conversation_id"):
                options["conversation_id"] = current.conversation_id
        if parent_id and not options.get("trigger_source"):
            options["trigger_source"] = "agent"
        # The actor of a background run is the system: never a person's identity from the context or cookies.
        base = replace(
            _ctx_var.get() or AIContext(), user_id=None, anonymous_id=None, conversation_id=None, cookies=None
        )
        token = _ctx_var.set(base)
        try:
            interaction = start_interaction(
                trigger="system", task_name=self._task_name, parent_interaction_id=parent_id, **options
            )
        finally:
            _ctx_var.reset(token)
        interaction._task_started()
        # The body sees the run's own values (as with ai_interaction), never the scrubbed person's.
        body = replace(
            base,
            user_id=interaction.user_id,
            anonymous_id=interaction.anonymous_id,
            feature=interaction.feature,
            conversation_id=interaction.conversation_id,
            account_id=interaction.account_id,
            on_behalf_of=interaction.on_behalf_of,
            agent_version=interaction.agent_version,
            variant=interaction.variant,
            surface=interaction.surface,
            session_id=interaction.session_id if interaction._resumed else None,
        )
        if (
            interaction._resumed
            and (restored_context := _restored_body_context(interaction, body)) is not None
        ):
            body = replace(body, context=restored_context)
        return _TaskRun(interaction, body, chained)

    def _close(self, run: _TaskRun, exc: BaseException | None) -> bool:
        """End the run; ``True`` when its client should be flushed next."""
        interaction = run.interaction
        if exc is not None:
            interaction.end(status=status_for_exception(exc), error_type=answer_error_type_for_exception(exc))
        elif not interaction._deferred and not interaction.paused:  # a paused run stays open for its resume
            interaction.end()
        # A task chained inside a run leaves flushing to that run's owner, unless asked.
        flush = not run.chained if self._flush is None else self._flush
        return flush and callable(getattr(interaction.analytics, "flush", None))

    @staticmethod
    def _client_flush(run: _TaskRun) -> Any:
        """Return the result of the client's ``flush()``."""
        try:
            return run.interaction.analytics.flush()  # type: ignore[union-attr]
        except Exception as exc:
            _no_failure([exc], "ai_task")
            return None

    def _flush_sync(self, run: _TaskRun) -> None:
        """Flush on exit, waiting at most the task's flush timeout for its classification and the client."""
        client = run.interaction.analytics
        seconds = TASK_FLUSH_TIMEOUT if self._flush_timeout is None else self._flush_timeout
        if _running_loop():
            # Waiting here would stall every request on the loop: flush on a thread, without waiting.
            handle = run.interaction._classification or run.interaction._evaluation
            if handle is not None and not handle.done():
                logger.warning(
                    "rudderstack.ai: ai_task exited with `with` inside an event loop, so the flush does not "
                    "wait for its classification; use `async with ai_task(...)`"
                )
            deadline = time.monotonic() + seconds

            def drain_in_background() -> None:
                failures = _Failures("ai_task")
                _drain_sync(client, deadline, failures)
                failures.finish()

            threading.Thread(target=drain_in_background, name="rudderstack-ai-drain", daemon=True).start()
            return
        deadline = time.monotonic() + seconds
        for work in (run.interaction._classification, run.interaction._evaluation):
            _classify.wait_one(work, max(0.0, deadline - time.monotonic()))
        failures = _Failures("ai_task")
        if not _drain_sync(client, deadline, failures):
            _task_flush_timeout(seconds)
        failures.finish()

    async def _flush_async(self, run: _TaskRun) -> None:
        """Flush on exit without blocking the loop, within the task's flush timeout."""
        client = run.interaction.analytics
        seconds = TASK_FLUSH_TIMEOUT if self._flush_timeout is None else self._flush_timeout
        deadline = time.monotonic() + seconds

        def remaining() -> float:
            return max(0.0, deadline - time.monotonic())

        failures = _Failures("ai_task")
        try:
            await _classify.await_one(run.interaction._classification, remaining())
            await _classify.await_one(run.interaction._evaluation, remaining())
            async with asyncio.timeout(remaining()):
                if inspect.iscoroutinefunction(getattr(client, "flush", None)):
                    drained: Any = self._client_flush(run)
                else:  # a sync flush() blocks: drain on threads, never on the loop
                    drained = await asyncio.to_thread(_drain_client, client, deadline, failures)
                if inspect.isawaitable(drained):
                    try:
                        await drained
                    except Exception as exc:  # the client's own async flush() failed
                        failures.add(exc)
                elif drained is False:
                    _task_flush_timeout(seconds)
        except TimeoutError:
            _task_flush_timeout(seconds)
        except Exception as exc:
            report("internal", "ai_task", exc)
        finally:  # also when cancelled: errors so far, and later ones as they come, still reach on_error
            failures.finish()

    def _enter(self) -> Interaction:
        run = self._open()
        scope = contextlib.ExitStack()
        scope.enter_context(_inside(run))
        self._entered.set((*self._entered.get(), (run, scope)))
        return run.interaction

    def _exit(self, exc: BaseException | None) -> _TaskRun | None:
        """Leave the latest run entered in this context; the run when it should be flushed next."""
        entered = self._entered.get()
        if not entered:
            return None
        (run, scope) = entered[-1]
        self._entered.set(entered[:-1])
        scope.close()
        return run if self._close(run, exc) else None

    def __enter__(self) -> Interaction:
        return self._enter()

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: Any) -> None:
        run = self._exit(exc)
        if run is not None:
            self._flush_sync(run)

    async def __aenter__(self) -> Interaction:
        return self._enter()

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: Any
    ) -> None:
        run = self._exit(exc)
        if run is not None:
            await self._flush_async(run)

    def __call__(self, fn: _F) -> _F:
        """Run every call of ``fn`` as its own task: sync, async, or a (sync or async) generator.

        A generator's run lasts for the whole iteration, and it is current only while the generator runs.
        """
        if inspect.isasyncgenfunction(fn):

            @functools.wraps(fn)
            async def run_async_gen(*args: Any, **kwargs: Any) -> Any:
                run = self._open()
                source = fn(*args, **kwargs)
                failure: BaseException | None = None
                try:
                    while True:
                        with _inside(run):
                            try:
                                item = await anext(source)
                            except StopAsyncIteration:
                                break
                        yield item
                except BaseException as exc:
                    failure = exc
                    if isinstance(exc, GeneratorExit):
                        await source.aclose()
                    raise
                finally:
                    if self._close(run, failure):
                        await self._flush_async(run)

            return cast(_F, run_async_gen)

        if inspect.isgeneratorfunction(fn):

            @functools.wraps(fn)
            def run_gen(*args: Any, **kwargs: Any) -> Any:
                run = self._open()
                source = fn(*args, **kwargs)
                failure: BaseException | None = None
                try:
                    while True:
                        with _inside(run):
                            try:
                                item = next(source)
                            except StopIteration:
                                break
                        yield item
                except BaseException as exc:
                    failure = exc
                    if isinstance(exc, GeneratorExit):
                        source.close()
                    raise
                finally:
                    if self._close(run, failure):
                        self._flush_sync(run)

            return cast(_F, run_gen)

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def run_async(*args: Any, **kwargs: Any) -> Any:
                async with self:
                    return await fn(*args, **kwargs)

            return cast(_F, run_async)

        @functools.wraps(fn)
        def run(*args: Any, **kwargs: Any) -> Any:
            with self:
                return fn(*args, **kwargs)

        return cast(_F, run)


def ai_task(
    task_name: str,
    *,
    flush: bool | Mapping[str, float] | None = None,
    parent_interaction_id: str | None = _UNSET,
    account_id: str | None = None,
    agent_version: str | None = None,
    variant: str | None = None,
    on_behalf_of: str | None = None,
    trigger_source: str | None = None,
    user_id: str | None = None,
    anonymous_id: str | None = None,
    conversation_id: str | None = None,
    one_shot: bool = False,
    interaction_id: str | None = None,
    feature: str | None = None,
    intent: str | None = None,
    trace_id: str | None = None,
    analytics: AnalyticsClient | None = None,
    capture_content: bool | CaptureContent | None = None,
    context: Mapping[str, Any] | None = None,
    tool_breakdown: bool | None = None,
    classify: bool = False,
    surface: Surface | None = None,
    trigger_event_id: str | None = None,
    resume: Mapping[str, Any] | None = None,
) -> AITask:
    """Track one background run (a scheduled job, webhook handler, queue worker or sub-agent).

    Sugar over a ``system``-triggered interaction: no ``ai_user_prompt_created``, one
    ``ai_response_received``. Use it as ``with``, ``async with`` or a decorator. Inside another
    interaction or task, the run is chained to it: ``parent_interaction_id`` and
    ``conversation_id`` default to the current interaction's, and ``trigger_source`` to ``agent``.

    Keep the human the work is for in ``on_behalf_of``, not ``user_id``: the actor of a
    background run is the system, so it never inflates a person's activity.

    On exit the interaction ends (an exception sets the status and is re-raised unchanged),
    then, for a task not chained inside another running run, the client is flushed, so short-lived
    workers and Lambdas deliver the events before they stop. The classification (when opted in) and the
    flush share one 2 s deadline, so a task never waits long; a plain ``with`` inside a running event loop
    flushes on a thread without waiting. A failing flush is reported, never raised.

    Args:
        task_name: The job or task being run, e.g. ``alert-triage``.
        flush: Flush the client on exit (awaited under ``async with``); ``{"timeout": seconds}`` flushes with
            another deadline than 2 s. Default: only when the task is not chained to a current interaction
            that is still running (that run's owner flushes).
        parent_interaction_id: The interaction that started this run. Defaults to the current
            interaction; ``None`` opts out of chaining.
        account_id: Customer, workspace or tenant the work is for. Falls back to :func:`ai_context`.
        agent_version: App release or configuration version; falls back to ai_context.
        variant: App experiment arm or rollout variant; falls back to ai_context.
        on_behalf_of: The human who requested or owns the work. Falls back to :func:`ai_context`.
        trigger_source: Why the run started: ``schedule``, ``webhook``, ``slack``, ``queue``,
            ``agent``, ``api``, ``user`` or your own value.
        user_id: RudderStack ``userId``. Never taken from :func:`ai_context`; usually left unset.
        anonymous_id: RudderStack ``anonymousId``. Never taken from :func:`ai_context`.
        conversation_id: Conversation ID. Defaults to the parent's when chained, else minted.
        one_shot: Since v0.4. Use the interaction ID when no explicit/context conversation ID exists.
            Default: off.
        interaction_id: Use your own interaction ID.
            To join MCP server events, use a UUID or 32 hex digits: MCP servers ignore other shapes.
        feature: AI feature name.
        intent: App-set intent.
        trace_id: Tracing tool ID.
            MCP servers keep it from ``com.rudderstack/trace_id`` only as a UUID or 32 hex digits.
        analytics: RudderStack client for this run.
        capture_content: Override the global content capture setting; per key, unset keys follow it.
        context: ``context`` for this run's track calls, replacing the :func:`ai_context` one.
        tool_breakdown: Override the global ``tool_breakdown`` setting.
        classify: Classify this run when a classifier is configured. Off by default: no person typed a
            prompt. With ``flush``, exit waits for the classification before flushing.
        surface: Where the run's output is met (``slack``, ``email``, ``api``...). Falls back to
            :func:`ai_context`.
        trigger_event_id: The ID of the update that started the run, e.g. the ``event_id`` of an MCP
            Events delivery (with ``trigger_source="mcp_event"``).
        resume: The snapshot :meth:`Interaction.pause` returned: continues that paused run, in this or
            another process, without ``ai_task_started``. A run still paused when the block exits stays
            open for its resume.

    Returns:
        An :class:`AITask`; entering it yields the active :class:`Interaction`.

    Raises:
        TypeError: ``flush`` is a mapping with keys other than ``timeout``, or a ``capture_content``
            mapping has an unknown key or a non-boolean value.
    """
    capture_content_of(capture_content)  # an invalid mapping raises here, before any tracking
    options: dict[str, Any] = {
        "account_id": account_id,
        "on_behalf_of": on_behalf_of,
        "agent_version": agent_version,
        "variant": variant,
        "trigger_source": trigger_source,
        "user_id": user_id,
        "anonymous_id": anonymous_id,
        "conversation_id": conversation_id,
        "one_shot": one_shot,
        "interaction_id": interaction_id,
        "feature": feature,
        "intent": intent,
        "trace_id": trace_id,
        "analytics": analytics,
        "capture_content": capture_content,
        "context": context,
        "tool_breakdown": tool_breakdown,
        "classify": classify,
        "surface": surface,
        "trigger_event_id": trigger_event_id,
        "resume": resume,
    }
    flush_timeout = TASK_FLUSH_TIMEOUT
    if isinstance(flush, Mapping):
        if set(flush) - {"timeout"}:
            raise TypeError('ai_task(flush=...) takes True, False, None or {"timeout": seconds}')
        flush_timeout = _seconds(flush.get("timeout"), TASK_FLUSH_TIMEOUT)
        flush = True
    return AITask(task_name, flush, parent_interaction_id, options, flush_timeout)


def track_action(
    action_type: ActionType | str,
    *,
    interaction_id: str,
    conversation_id: str | None = None,
    action_details: Mapping[str, Any] | None = None,
    user_id: str | None = None,
    anonymous_id: str | None = None,
    analytics: AnalyticsClient | None = None,
    context: Mapping[str, Any] | None = None,
    account_id: str | None = None,
    agent_version: str | None = None,
    variant: str | None = None,
    on_behalf_of: str | None = None,
    surface: Surface | None = None,
) -> None:
    """Emit ``ai_user_action`` server-side, e.g. from a feedback endpoint.

    The event is dropped with a warning when no ``conversation_id`` is given or in context,
    since the spec requires it. ``feedback_text`` in ``action_details`` is sent only with
    content capture on. Nothing is sent with ``configure(server_feedback=False)``.

    Args:
        action_type: ``feedback_given``, ``feedback_retracted``, ``copied_response``, ``shared``,
            ``reported``, ``regenerated``, ``accepted``, ``rejected``, ``edited`` (the user kept an AI
            suggestion unchanged, discarded it, or kept it after changing it) or ``clicked_through`` (opened
            something from the
            answer; ``card_kind`` and ``target_type`` in ``action_details``). ``feedback_retracted`` clears
            the interaction's feedback.
        interaction_id: The ``interaction_id`` of the answer acted on.
        conversation_id: Conversation ID. Falls back to :func:`ai_context`.
        action_details: e.g. ``{"feedback_type": "thumbs", "feedback_value": False}``, or
            ``{"card_kind": "source_card", "target_type": "doc"}`` (never a URL).
        user_id: RudderStack ``userId``. Falls back to :func:`ai_context`, then its cookies.
        anonymous_id: RudderStack ``anonymousId``. Falls back to :func:`ai_context`, then its cookies.
        analytics: RudderStack client. Falls back to :func:`ai_context`, then :func:`configure`.
        context: The event's ``context``, replacing the :func:`ai_context` one. A
            ``wrapperLibrary`` here is nested inside ours.
        account_id: Customer, workspace or tenant of the run acted on. Falls back to :func:`ai_context`.
        agent_version: App release or configuration version; falls back to ai_context.
        variant: App experiment arm or rollout variant; falls back to ai_context.
        on_behalf_of: The human the run acted on was for. Falls back to :func:`ai_context`.
        surface: Where the user acted (``web``, ``slack``...). Falls back to :func:`ai_context`.
    """
    if not _config.server_feedback:
        return
    try:
        if action_type not in ACTION_TYPES:
            logger.warning(
                "rudderstack.ai: non-standard action_type of type %s", _debug.value_type_name(action_type)
            )
        ctx = _ctx_var.get() or AIContext()
        conversation_id = conversation_id or ctx.conversation_id
        if not conversation_id or not interaction_id:
            logger.warning("rudderstack.ai: ai_user_action needs conversation_id and interaction_id; dropped")
            return
        props: dict[str, Any] = {
            "conversation_id": conversation_id,
            "interaction_id": interaction_id,
            "action_type": action_type,
        }
        run = {
            "account_id": account_id or ctx.account_id,
            "on_behalf_of": on_behalf_of or ctx.on_behalf_of,
            "agent_version": _text_or_none(agent_version) or _text_or_none(ctx.agent_version),
            "variant": _text_or_none(variant) or _text_or_none(ctx.variant),
            "surface": valid_surface(surface) or valid_surface(ctx.surface),
        }
        props.update({k: v for k, v in run.items() if v})
        if action_details:
            # Free text is content: sent only with feedback_text capture (the interaction's setting wins).
            details = app_map(
                action_details, skip=_content_dropped(_current_capture()), reject=_wrong_action_type
            )
            if isinstance(details.get("feedback_text"), str):
                masked = redact_text(details["feedback_text"])
                if masked:
                    details["feedback_text"] = masked
                else:
                    details.pop("feedback_text")
            if details:  # absent, never empty
                props["action_details"] = details
        cookie = _cookie_identity(ctx.cookies, ctx.identity_from_cookies)
        _emit(
            analytics or ctx.analytics or _config.analytics,
            "ai_user_action",
            user_id or ctx.user_id or _cookie_user(cookie, anonymous_id or ctx.anonymous_id),
            anonymous_id or ctx.anonymous_id or cookie.anonymous_id,
            props,
            integration=MANUAL,
            context=_with_session(
                context if context is not None else ctx.context,
                _helper_session(ctx, cookie),
            ),
        )
    except Exception as exc:
        report("internal", "track_action", exc)


def track_score(
    *,
    interaction_id: str,
    evaluation_name: str,
    evaluator: Evaluator,
    score_value: float | None = None,
    score_label: str | None = None,
    conversation_id: str | None = None,
    sampled: bool | None = None,
    explanation: str | None = None,
    user_id: str | None = None,
    anonymous_id: str | None = None,
    feature: str | None = None,
    surface: Surface | None = None,
    trigger: Trigger | None = None,
    account_id: str | None = None,
    agent_version: str | None = None,
    variant: str | None = None,
    on_behalf_of: str | None = None,
    analytics: AnalyticsClient | None = None,
    context: Mapping[str, Any] | None = None,
) -> None:
    """Emit ``ai_interaction_scored`` for a score from elsewhere: a human review, an offline judge.

    One event per score. Never raises: a score that can't be made conformant (no ``interaction_id`` or
    ``conversation_id``, no ``evaluation_name``, an invalid ``evaluator``, or neither a finite
    ``score_value`` nor a ``score_label``) is dropped with a warning.

    Args:
        interaction_id: The ``interaction_id`` of the answer scored.
        evaluation_name: What was scored, e.g. ``groundedness``.
        evaluator: ``model`` (an LLM judge), ``code`` (a deterministic check) or ``human``.
        score_value: The numeric score.
        score_label: The label, e.g. ``pass``.
        conversation_id: The answer's conversation. Falls back to :func:`ai_context`.
        sampled: ``True`` when the interaction was picked by sampling rather than scored every time.
        explanation: Why the score was given. Sent only with content capture on, masked and capped at 280
            characters. Treat as personal data.
        user_id: RudderStack ``userId``. Falls back to :func:`ai_context`, then its cookies.
        anonymous_id: RudderStack ``anonymousId``. Falls back to :func:`ai_context`, then its cookies.
        feature: The answer's AI feature. Falls back to :func:`ai_context`.
        surface: Where the user met the AI. Falls back to :func:`ai_context`.
        trigger: ``user`` or ``system``: who started the scored answer.
        account_id: Customer, workspace or tenant. Falls back to :func:`ai_context`.
        agent_version: App release or configuration version; falls back to ai_context.
        variant: App experiment arm or rollout variant; falls back to ai_context.
        on_behalf_of: The human who owns the work scored. Falls back to :func:`ai_context`.
        analytics: RudderStack client. Falls back to :func:`ai_context`, then :func:`configure`.
        context: The event's ``context``, replacing the :func:`ai_context` one.
    """
    try:
        ctx = _ctx_var.get() or AIContext()
        conversation_id = conversation_id or ctx.conversation_id
        if not interaction_id or not conversation_id:
            logger.warning(
                "rudderstack.ai: ai_interaction_scored dropped: interaction_id and conversation_id required"
            )
            return
        capture = _current_capture().score_explanation
        score = {
            "evaluation_name": evaluation_name,
            "score_value": score_value,
            "score_label": score_label,
            "evaluator": evaluator,
            "sampled": sampled,
            "explanation": explanation,
        }
        props = _score_properties(score, capture)
        if isinstance(props, str):
            logger.warning("rudderstack.ai: ai_interaction_scored dropped: %s", props)
            return
        base: dict[str, Any] = {"conversation_id": conversation_id, "interaction_id": interaction_id}
        scope = {
            "feature": feature or ctx.feature,
            "surface": valid_surface(surface) or valid_surface(ctx.surface),
            "account_id": account_id or ctx.account_id,
            "on_behalf_of": on_behalf_of or ctx.on_behalf_of,
            "agent_version": _text_or_none(agent_version) or _text_or_none(ctx.agent_version),
            "variant": _text_or_none(variant) or _text_or_none(ctx.variant),
            "trigger": trigger if trigger in ("user", "system") else None,
        }
        base.update({k: v for k, v in scope.items() if v})
        cookie = _cookie_identity(ctx.cookies, ctx.identity_from_cookies)
        _emit(
            analytics or ctx.analytics or _config.analytics,
            _classify.SCORED_EVENT,
            user_id or ctx.user_id or _cookie_user(cookie, anonymous_id or ctx.anonymous_id),
            anonymous_id or ctx.anonymous_id or cookie.anonymous_id,
            {**base, **props},
            integration=MANUAL,
            context=_with_session(
                context if context is not None else ctx.context,
                _helper_session(ctx, cookie),
            ),
        )
    except Exception as exc:
        report("internal", "track_score", exc)


def track_classification(
    *,
    interaction_id: str,
    intent: str,
    outcome: str,
    conversation_id: str | None = None,
    intent_summary: str | None = None,
    classifier: Literal["model", "custom"] = "model",
    classifier_model: str | None = None,
    classifier_duration_ms: float | None = None,
    classifier_cost_usd: float | None = None,
    user_id: str | None = None,
    anonymous_id: str | None = None,
    feature: str | None = None,
    surface: Surface | None = None,
    trigger: Trigger | None = None,
    account_id: str | None = None,
    agent_version: str | None = None,
    variant: str | None = None,
    on_behalf_of: str | None = None,
    analytics: AnalyticsClient | None = None,
    context: Mapping[str, Any] | None = None,
) -> None:
    """Emit ``ai_interaction_classified`` for a label from your own pipeline.

    For any interaction, including one that errored, was cancelled or has ended: it needs no open
    interaction and never changes the interaction's ``total_cost_usd``. Never raises: without an
    ``interaction_id``, a ``conversation_id`` or a non-empty ``intent`` nothing is sent and the first
    such call logs a warning, as does a non-string ``outcome``. An invalid ``classifier``,
    ``classifier_duration_ms`` or ``classifier_cost_usd`` is left out or defaulted (the first one logs a
    warning); an invalid ``trigger`` or empty ``classifier_model`` is left out silently.

    ``intent`` and ``outcome`` follow the configured classifier's lists exactly as the hook's labels do:
    an off-list outcome is sent as ``unclear`` (the default outcomes apply without a classifier), and
    with ``intents`` configured an off-list intent as ``other``.

    Args:
        interaction_id: The ``interaction_id`` of the answer labelled.
        intent: What the user tried to do.
        outcome: How it went, e.g. ``resolved``.
        conversation_id: The answer's conversation. Falls back to :func:`ai_context`.
        intent_summary: One sentence on what the user tried to do. Masked, capped at 280 characters and
            withheld when it still matches a sensitive pattern. Treat as personal data.
        classifier: ``model`` (default) or ``custom``: what made the label.
        classifier_model: The model behind the label.
        classifier_duration_ms: How long the classification took; non-negative, rounded to an integer.
        classifier_cost_usd: What the classification cost; finite and non-negative.
        user_id: RudderStack ``userId``. Falls back to :func:`ai_context`, then its cookies.
        anonymous_id: RudderStack ``anonymousId``. Falls back to :func:`ai_context`, then its cookies.
        feature: The answer's AI feature. Falls back to :func:`ai_context`.
        surface: Where the user met the AI. Falls back to :func:`ai_context`.
        trigger: ``user`` or ``system``: who started the labelled answer.
        account_id: Customer, workspace or tenant. Falls back to :func:`ai_context`.
        agent_version: App release or configuration version; falls back to ai_context.
        variant: App experiment arm or rollout variant; falls back to ai_context.
        on_behalf_of: The human who owns the work labelled. Falls back to :func:`ai_context`.
        analytics: RudderStack client. Falls back to :func:`ai_context`, then :func:`configure`.
        context: The event's ``context``, replacing the :func:`ai_context` one.
    """
    try:
        ctx = _ctx_var.get() or AIContext()
        conversation_id = conversation_id or ctx.conversation_id
        if not _text_or_none(interaction_id) or not _text_or_none(conversation_id):
            _classify.warn_once(
                "track_classification.ids",
                "ai_interaction_classified dropped: interaction_id and conversation_id required",
            )
            return
        if not isinstance(intent, str) or not intent:
            _classify.warn_once(
                "track_classification.intent", "ai_interaction_classified dropped: intent is required"
            )
            return
        untyped_outcome: Any = outcome  # callers without type checking
        if not isinstance(untyped_outcome, str):
            _classify.warn_once(
                "track_classification.outcome", "ai_interaction_classified dropped: outcome must be a string"
            )
            return
        # The hook's own normalisation: the configured lists, else the defaults and any intent.
        props = _classify.label_properties(intent, outcome, _config.classifier or Classifier())
        base: dict[str, Any] = {"conversation_id": conversation_id, "interaction_id": interaction_id}
        scope = {
            "feature": feature or ctx.feature,
            "surface": valid_surface(surface) or valid_surface(ctx.surface),
            "account_id": account_id or ctx.account_id,
            "on_behalf_of": on_behalf_of or ctx.on_behalf_of,
            "agent_version": _text_or_none(agent_version) or _text_or_none(ctx.agent_version),
            "variant": _text_or_none(variant) or _text_or_none(ctx.variant),
            "trigger": trigger if trigger in ("user", "system") else None,
        }
        base.update({k: v for k, v in scope.items() if v})
        # Only an explicit capture_content intent_summary gates it (unset: sent as before the policy).
        if intent_summary is not None and _current_capture().intent_summary is not False:
            summary = _classify.summary_of(intent_summary, redact_text)
            if summary is not None:
                props["intent_summary"] = summary
        if classifier in ("model", "custom"):
            props["classifier"] = classifier
        else:
            _classify.warn_once(
                "track_classification.classifier",
                "track_classification: classifier must be model or custom; using model",
            )
            props["classifier"] = "model"
        if isinstance(classifier_model, str) and classifier_model:
            props["classifier_model"] = classifier_model
        if classifier_duration_ms is not None:
            if _non_negative_number(classifier_duration_ms):
                props["classifier_duration_ms"] = round_half_up(classifier_duration_ms)
            else:
                _classify.warn_once(
                    "track_classification.duration",
                    "track_classification: classifier_duration_ms must be a non-negative number; left out",
                )
        if classifier_cost_usd is not None:
            if _non_negative_number(classifier_cost_usd):
                props["classifier_cost_usd"] = classifier_cost_usd
                props["classifier_cost_source"] = "reported"
            else:
                _classify.warn_once(
                    "track_classification.cost",
                    "track_classification: classifier_cost_usd must be a non-negative number; left out",
                )
        cookie = _cookie_identity(ctx.cookies, ctx.identity_from_cookies)
        _emit(
            analytics or ctx.analytics or _config.analytics,
            _classify.EVENT,
            user_id or ctx.user_id or _cookie_user(cookie, anonymous_id or ctx.anonymous_id),
            anonymous_id or ctx.anonymous_id or cookie.anonymous_id,
            {**base, **props},
            integration=MANUAL,
            context=_with_session(
                context if context is not None else ctx.context,
                _helper_session(ctx, cookie),
            ),
        )
    except Exception as exc:
        report("internal", "track_classification", exc)


def _non_negative_number(value: Any) -> bool:
    if not isinstance(value, int | float) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:  # an int beyond float range
        return False


def _score_properties(score: Any, capture: bool) -> dict[str, Any] | str:
    """One score as event properties, or why it can't be sent."""
    item: Mapping[str, Any] = score if isinstance(score, Mapping) else {}
    name, kind = item.get("evaluation_name"), item.get("evaluator")
    if not isinstance(name, str) or not name:
        return "evaluation_name is required"
    if not isinstance(kind, str) or kind not in _EVALUATORS:
        return "evaluator must be model, code or human"
    value = item.get("score_value")
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        value = None
    label = item.get("score_label")
    label = label if isinstance(label, str) and label else None
    if value is None and label is None:
        return "score_value or score_label is required"
    props: dict[str, Any] = {"evaluation_name": name}
    if value is not None:
        props["score_value"] = value
    if label is not None:
        props["score_label"] = label
    props["evaluator"] = kind
    if isinstance(item.get("sampled"), bool):
        props["sampled"] = item["sampled"]
    explanation = _explanation(item.get("explanation")) if capture else None
    if explanation:
        props["explanation"] = explanation
    return props


def _explanation(text: Any) -> str | None:
    """``explanation`` as sent: masked, then capped at 280 characters; ``None`` when masking fails."""
    if not isinstance(text, str):
        return None
    masked = redact_text(text)
    if masked is None:
        return None
    return masked.strip()[:EXPLANATION_CHARS].strip() or None


def _attachments(count: Any, types: Any) -> dict[str, Any]:
    """``attachment_count`` and ``attachment_types``, as sent.

    A 0 count is kept, an invalid one left out. Known kinds, anything else as ``file``, each kind once.
    """
    out: dict[str, Any] = {}
    attached = _count(count)
    if attached or (count == 0 and not isinstance(count, bool)):
        out["attachment_count"] = attached
    if types is not None and not isinstance(types, str | bytes | Mapping):
        kinds = [
            t.lower() if t.lower() in _ATTACHMENT_TYPES else "file" for t in types if isinstance(t, str) and t
        ]
        if kinds:
            out["attachment_types"] = list(dict.fromkeys(kinds))
    return out


def resolve_interaction_for_call(
    analytics: AnalyticsClient | None = None, integration: str | None = None
) -> tuple[Interaction, bool] | None:
    """Return the interaction an adapter should report a starting model call into.

    That is the active interaction (for a model call of a tracked framework run, the one that run
    counts it in: see :func:`call_owner`), or an ephemeral one for a call made outside any
    interaction, which still produces a conformant event: ``trigger`` is ``user`` when
    identity is in context, else ``system``.

    Returns:
        ``(interaction, is_ephemeral)``, or ``None`` inside :func:`suppress_tracking` (not tracked).
    """
    if _suppressed.get():
        return None
    active = call_owner()
    if active is None and _config.emit_spans:
        from ._span import integration_parent

        span_parent = safe_call(integration_parent)
        active = span_parent.interaction if span_parent else None
    if active is not None and not active.ended:
        active.resume()
        active.note_integration(integration)
        active.adopt_analytics(analytics)
        active.flush_prompt()  # a model call is starting
        return active, False
    parent = None
    if active is not None:  # still in its context, e.g. a streamed response body calling the model again
        parent = active.id
        _warn_late_call(active.id)
    # Never classified: only explicit interactions are (one label per answer, not per model call).
    interaction = Interaction(
        trigger="system", integration=integration, classify=False, parent_interaction_id=parent
    )
    if interaction.user_id or interaction.anonymous_id:  # identity from the context or its cookies
        interaction.trigger = "user"
    interaction.adopt_analytics(analytics)
    return interaction, True


_late_call_warned = False


def _warn_late_call(interaction_id: str) -> None:
    """Once per process: a call outside its interaction's lifetime gets its own answer event."""
    global _late_call_warned
    level = logging.DEBUG if _late_call_warned else logging.WARNING
    _late_call_warned = True
    logger.log(
        level,
        "rudderstack.ai: model call ran after its ai_interaction ended (%s); reported as its own answer "
        "with parent_interaction_id. End the interaction after the work, or bind() the stream that makes it",
        interaction_id,
    )


def classify_error(error: BaseException) -> str:
    """Return the ``error_type`` the SDK would record for an exception ending an interaction.

    Provider errors retain their category; otherwise an unrecognised application exception is
    ``app_error``. Follows causes, retry wrappers and provider signals using the SDK's own rules.

    Args:
        error: The exception to classify.

    Returns:
        The recorded error category (for example ``rate_limit``, ``timeout`` or ``app_error``).
    """
    return answer_error_type_for_exception(error)


def error_type_for_exception(exc: BaseException) -> str:
    """Map an exception to a spec ``error_type`` (same rules as the Node.js package).

    An error that maps to nothing more specific than ``api_error`` follows the error behind it: a retry
    wrapper's last attempt (tenacity's ``RetryError``), its ``__cause__``, else the error it was raised
    while handling (``__context__``, unless suppressed with ``from None``). botocore errors add
    ``response["Error"]["Code"]`` to the name and ``response["ResponseMetadata"]["HTTPStatusCode"]`` as
    the status. Never raises: an error it can't inspect is ``api_error``.
    """
    try:
        return _error_type_for_exception(exc)
    except Exception as err:
        report("internal", "error_type_for_exception", err)
        return "api_error"


def _error_chain(exc: BaseException) -> Iterator[BaseException]:
    """``exc``, then the errors behind it: a retry's last attempt, ``__cause__`` or ``__context__``."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen and len(seen) < _MAX_ERRORS_WALKED:
        seen.add(id(current))
        yield current
        current = (
            _last_attempt_error(current)
            or _last_error(current)
            or current.__cause__
            or (None if current.__suppress_context__ else current.__context__)
        )


def _error_type_for_exception(exc: BaseException) -> str:
    for current in _error_chain(exc):
        if _error_code(current) in _RATE_LIMIT_CODES:  # e.g. a streamed Responses API error event
            return "rate_limit"
        name = type(current).__name__
        status = getattr(current, "status_code", None) or getattr(current, "status", None)
        if not isinstance(status, int):
            code = getattr(current, "code", None)
            status = code if isinstance(code, int) and _provider_signal(current) else status
        response = getattr(current, "response", None)
        if isinstance(response, dict):
            code = (response.get("Error") or {}).get("Code")
            if isinstance(code, str):
                name = f"{name} {code}"
            if not isinstance(status, int):
                status = (response.get("ResponseMetadata") or {}).get("HTTPStatusCode")
        kind = error_type_for(name, status, current)
        if kind != "api_error":
            return kind
    return "api_error"


def answer_error_type_for_exception(exc: BaseException) -> str:
    """The answer's ``error_type`` for an exception that ended it (app code raised it, or let it through).

    As :func:`error_type_for_exception`, except that ``api_error`` becomes ``app_error`` unless a
    wrapped model call already failed with an error of the chain (it keeps that call's type) or the
    chain carries a provider signal: an integer HTTP status, a provider error code, or a provider SDK
    error (openai or anthropic ``APIError``, botocore ``ClientError``, google-genai ``APIError``). The
    members of an exception group (``asyncio.TaskGroup``) and their chains count as the chain too.
    """
    kind = error_type_for_exception(exc)
    if kind != "api_error":
        return kind
    try:
        errors = list(_error_tree(exc))
        recorded = next((e for e in errors if was_recorded(e)), None)
        if recorded is not None:
            return error_type_for_exception(recorded)  # that failed call's type, e.g. a group member's
        if any(_provider_signal(e) for e in errors):
            return kind
    except Exception as err:
        report("internal", "answer_error_type_for_exception", err)
        return kind
    return "app_error"


_MAX_ERRORS_WALKED = 100


def _error_tree(exc: BaseException) -> Iterator[BaseException]:
    """The chain of ``exc`` and of every exception group member in it, each error once (at most 100)."""
    seen: set[int] = set()
    pending = [exc]
    while pending and len(seen) < _MAX_ERRORS_WALKED:
        for error in _error_chain(pending.pop()):
            if id(error) in seen or len(seen) >= _MAX_ERRORS_WALKED:
                continue
            seen.add(id(error))
            yield error
            if isinstance(error, BaseExceptionGroup):
                pending.extend(error.exceptions)


# Provider SDK error base classes, by module; looked up only when the module is already imported.
_PROVIDER_ERRORS = (
    ("openai", "APIError"),
    ("anthropic", "APIError"),
    ("botocore.exceptions", "ClientError"),
    ("google.genai.errors", "APIError"),
)


def _provider_signal(exc: BaseException) -> bool:
    """HTTP status, provider response shape, known provider code, or SDK error class."""
    response = getattr(exc, "response", None)
    for holder, names in ((exc, ("status_code", "status")), (response, ("status_code", "status"))):
        for name in names:
            value = getattr(holder, name, None)
            if isinstance(value, int) and not isinstance(value, bool):
                return True
    if isinstance(response, dict) and (
        isinstance((response.get("Error") or {}).get("Code"), str)
        or isinstance((response.get("ResponseMetadata") or {}).get("HTTPStatusCode"), int)
    ):
        return True
    # Unknown top-level codes also belong to runtime/system exceptions.
    code = getattr(exc, "code", None)
    if isinstance(code, str) and code in _RATE_LIMIT_CODES | {
        "context_length_exceeded",
        "context_window_exceeded",
        "prompt_too_long",
    }:
        return True

    def field(holder: Any, name: str) -> Any:
        return holder.get(name) if isinstance(holder, Mapping) else getattr(holder, name, None)

    error = getattr(exc, "error", None)
    body = getattr(exc, "body", None)
    for holder in (error, field(error, "error"), field(body, "error")):
        nested_code = field(holder, "code")
        if (isinstance(nested_code, str) and nested_code) or (
            isinstance(nested_code, int) and not isinstance(nested_code, bool)
        ):
            return True
    for module_name, class_name in _PROVIDER_ERRORS:
        cls = getattr(sys.modules.get(module_name), class_name, None)
        if isinstance(cls, type) and isinstance(exc, cls):
            return True
    return False


def _last_attempt_error(exc: BaseException) -> BaseException | None:
    """The error of a retry wrapper's last attempt (tenacity ``RetryError.last_attempt``, a future)."""
    attempt = getattr(exc, "last_attempt", None)
    try:
        error = attempt.exception(timeout=0) if attempt is not None and attempt.failed else None
    except Exception:
        return None
    return error if isinstance(error, BaseException) else None


def _last_error(exc: BaseException) -> BaseException | None:
    """The last provider error carried by a retry wrapper, matching Node's ``lastError``."""
    error = getattr(exc, "lastError", None)
    return error if isinstance(error, BaseException) else None


def error_type_for_code(code: Any) -> str:
    """A provider error code (e.g. a failed Responses API response's ``error.code``) as an ``error_type``."""
    return "rate_limit" if code in _RATE_LIMIT_CODES else "api_error"


_RATE_LIMIT_CODES = frozenset({"insufficient_quota", "rate_limit_exceeded"})


def _error_code(exc: BaseException) -> Any:
    """Prefer known provider codes over runtime codes, including codes in the response body."""
    codes = []
    for holder in (exc, getattr(exc, "error", None), (getattr(exc, "body", None) or {})):
        error = holder.get("error") if isinstance(holder, dict) else None
        for source in (holder, error):
            code = source.get("code") if isinstance(source, dict) else getattr(source, "code", None)
            if isinstance(code, str):
                codes.append(code)
    for known in (
        _RATE_LIMIT_CODES,
        {"context_length_exceeded", "context_window_exceeded", "prompt_too_long"},
    ):
        for code in codes:
            if code in known:
                return code
    return codes[0] if codes else None


def error_type_for(name: str, status: Any = None, exc: BaseException | None = None) -> str:
    """Map an error (class) name and HTTP status, plus the exception if any, to an ``error_type``."""
    name = name.lower()
    code = str(_error_code(exc) or "").lower() if exc is not None else ""
    message = str(exc).lower() if exc is not None else ""
    if exc is not None:
        body = getattr(exc, "body", None)
        if isinstance(body, dict):
            error = body.get("error")
            for source in (body, error):
                if isinstance(source, dict) and isinstance(source.get("message"), str):
                    message += " " + source["message"].lower()
    if status == 429 or "ratelimit" in name or "throttling" in name:
        return "rate_limit"
    if status in (408, 504) or isinstance(exc, TimeoutError) or "timeout" in name:
        return "timeout"
    if isinstance(exc, (asyncio.CancelledError, GeneratorExit, KeyboardInterrupt)) or (
        "cancel" in name or "abort" in name
    ):
        return "cancelled"
    if (
        status in (401, 403)
        or "authentication" in name
        or "permissiondenied" in name
        or "accessdenied" in name
    ):
        return "auth_error"
    request_error = (
        status in (400, 422)
        or (
            status is None
            and code in {"context_length_exceeded", "context_window_exceeded", "prompt_too_long"}
        )
        or any(x in name for x in ("badrequest", "unprocessable", "validationexception"))
    )
    if request_error and (
        code in {"context_length_exceeded", "context_window_exceeded", "prompt_too_long"}
        or any(
            x in message
            for x in (
                "maximum context length",
                "context window",
                "context limit",
                "prompt is too long",
                "input is too long",
                "exceeds the maximum number of tokens",
            )
        )
    ):
        return "context_limit"
    if request_error:
        return "invalid_request"
    if "connection" in name:
        return "connection_error"
    if "maxturnsexceeded" in name:  # OpenAI Agents SDK
        return "max_turns"
    # The OpenAI SDK's parse helpers raise these on a completed (billed) call: name the finish reason.
    if "lengthfinishreason" in name:
        return "length"
    if "contentfilterfinishreason" in name:
        return "content_filter"
    return "api_error"


_RECORDED = "_rudderstack_ai_recorded"


def mark_recorded(exc: BaseException) -> None:
    """Flag an exception whose failed call was already recorded (by a provider wrapper)."""
    try:
        setattr(exc, _RECORDED, True)
    except Exception:  # exceptions without a __dict__; type only, as the repr can hold content
        logger.debug("rudderstack.ai: could not mark %s as recorded", type(exc).__name__)


def was_recorded(exc: BaseException) -> bool:
    """Whether :func:`mark_recorded` flagged ``exc``, so a framework callback doesn't count it again."""
    return getattr(exc, _RECORDED, False) is True


def status_for_exception(exc: BaseException) -> ResponseStatus:
    """Map an exception to a ``response_status``."""
    kind = error_type_for_exception(exc)
    if kind == "timeout":
        return "timeout"
    if kind == "cancelled":
        return "cancelled"
    if kind in _CAP_ERRORS:  # a run stopped at a cap: max turns, the output-token limit
        return "incomplete"
    return "error"


def safe_call(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Run tracking logic, reporting any failure: tracking must never break the call."""
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        report("internal", getattr(fn, "__qualname__", None) or "tracking", exc)
        return None


_call_details: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "rudderstack_ai_call_details", default=None
)


@contextlib.contextmanager
def call_details(details: dict[str, Any] | None) -> Iterator[None]:
    """Scope app call metadata and the first streamed token timestamp (internal)."""
    token = _call_details.set(details)
    try:
        yield
    finally:
        _call_details.reset(token)


def track_limit_reached(
    limit_type: str,
    *,
    feature: str | None = None,
    interaction_id: str | None = None,
    conversation_id: str | None = None,
    user_id: str | None = None,
    anonymous_id: str | None = None,
    account_id: str | None = None,
    on_behalf_of: str | None = None,
    surface: Surface | None = None,
    agent_version: str | None = None,
    variant: str | None = None,
    analytics: AnalyticsClient | None = None,
    context: Mapping[str, Any] | None = None,
) -> None:
    """Emit ai_limit_reached for an app-enforced AI usage limit.

    Identity and scope fall back to ai_context. Provider rate limits remain model errors.
    No conversation or interaction is required.
    """
    try:
        if not _text_or_none(limit_type):
            _warn_emit("invalid_limit_type", "ai_limit_reached needs a non-empty limit_type; dropped")
            return
        ctx = _ctx_var.get() or AIContext()
        props: dict[str, Any] = {"limit_type": limit_type}
        scope = {
            "feature": feature or ctx.feature,
            "interaction_id": interaction_id,
            "conversation_id": conversation_id or ctx.conversation_id,
            "account_id": account_id or ctx.account_id,
            "on_behalf_of": on_behalf_of or ctx.on_behalf_of,
            "surface": valid_surface(surface) or valid_surface(ctx.surface),
            "agent_version": _text_or_none(agent_version) or _text_or_none(ctx.agent_version),
            "variant": _text_or_none(variant) or _text_or_none(ctx.variant),
        }
        props.update({k: v for k, v in scope.items() if v})
        cookie = _cookie_identity(ctx.cookies, ctx.identity_from_cookies)
        _emit(
            analytics or ctx.analytics or _config.analytics,
            "ai_limit_reached",
            user_id or ctx.user_id or _cookie_user(cookie, anonymous_id or ctx.anonymous_id),
            anonymous_id or ctx.anonymous_id or cookie.anonymous_id,
            props,
            integration=MANUAL,
            context=_with_session(
                context if context is not None else ctx.context,
                _helper_session(ctx, cookie),
            ),
        )
    except Exception as exc:
        report("internal", "track_limit_reached", exc)
