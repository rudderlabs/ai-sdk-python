"""Claude Agent SDK integration.

The SDK already aggregates usage: the final ``ResultMessage`` carries ``total_cost_usd``
and a per-model ``model_usage`` breakdown covering subagents. So this integration maps
the result instead of intercepting calls, and the cost comes from the SDK.

Example:
    >>> from rudderstack.ai import ai_context
    >>> from rudderstack.ai.claude_agent_sdk import tracked_query
    >>> async def handle(question: str) -> None:  # doctest: +SKIP
    ...     with ai_context(user_id="user_42", conversation_id="conv_123"):
    ...         async for message in tracked_query(prompt=question, options=options, analytics=rudder_client):
    ...             ...  # the same messages query() yields

With ``ClaudeSDKClient``, wrap the response stream: ``tracked_messages(client.receive_response())``,
or map the final message yourself with :func:`record_claude_result`.

``model_usage`` and ``total_cost_usd`` cover the whole session so far: on a resumed session
(``options.resume`` / ``continue_conversation``), on every later turn of a ``ClaudeSDKClient`` and on
every later result of a streaming-input ``query()``. Each event still carries its turn alone:

* Within one stream, each result is recorded as the difference from the previous one.
* ``tracked_messages`` and :func:`record_claude_result` remember the last result of each session in
  this process (the most recent 1000 sessions) and subtract it from the session's next result.
* Across processes, keep :func:`usage_snapshot` of each turn's ``ResultMessage`` with the session and
  pass it as the next turn's ``usage_baseline``.
* Without any of these, a resumed turn takes its tokens
  from the turn itself and prices them with the registered prices (no cost when none is registered).

A run aborted by the caller is reported as ``cancelled`` only with claude-agent-sdk versions whose
``ResultMessage`` has ``terminal_reason``; older versions report it as a success.

Anthropic documents ``total_cost_usd`` / ``model_usage`` as accurate for tracking, but
points to its Usage and Cost API for invoice reconciliation.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import copy
import inspect
import itertools
import math
import os
import re
import threading
import time
from collections import OrderedDict
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any
from weakref import WeakKeyDictionary, WeakSet

from claude_agent_sdk import AssistantMessage, ResultMessage, query
from claude_agent_sdk.types import (
    ClaudeAgentOptions,
    Message,
    StreamEvent,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)

from . import _core
from ._bounded import BoundedDict, BoundedSet, limits
from ._call_content import (
    Projection,
    _Pass,
    blob_part,
    capture_value,
    file_ref_part,
    other_part,
    reasoning_part,
    text_part,
    tool_call_part,
    tool_response_part,
    uri_part,
)
from ._call_content import (
    message as genai_message,
)
from ._call_content import (
    messages as genai_messages,
)
from ._classify import warn_once
from ._claude_spans import ClaudeIntegrationSpans
from ._core import (
    AnalyticsClient,
    Interaction,
    PauseReason,
    ResponseStatus,
    Trigger,
    current_context,
    current_interaction,
    error_type_for_exception,
    mark_recorded,
    safe_call,
    start_interaction,
    status_for_exception,
)
from ._errors import guard, guarded, report, report_sdk
from ._intercept import get, tool_result_value
from ._pricing import round_cost, round_half_up
from ._providers import normalize_provider
from ._tool_results import tool_result_outcome

__all__ = ["record_claude_result", "tracked_messages", "tracked_query", "usage_snapshot"]

INTEGRATION = "claude-agent-sdk"

# Allocate at stream creation; successful selections must not depend on read/cleanup order.
_primary_run_order = itertools.count(1)
_primary_selections: WeakKeyDictionary[Interaction, int] = WeakKeyDictionary()

# Keep fire-and-catch callbacks alive until their futures finish.
_snapshot_callbacks: set[asyncio.Future[Any]] = set()


def _snapshot_callback_done(future: asyncio.Future[Any]) -> None:
    """Release a finished usage callback and contain its failure."""
    _snapshot_callbacks.discard(future)
    try:
        future.result()
    except BaseException as exc:
        report("user_callback", "claude_agent_sdk.on_usage_snapshot", exc)


_HTTP_ERRORS = {
    429: "rate_limit",
    401: "auth_error",
    403: "auth_error",
    400: "invalid_request",
    422: "invalid_request",
    408: "timeout",
    504: "timeout",
}


def _number(value: Any) -> float:
    """A finite non-negative number from SDK data, else 0."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value < 0:
        return 0.0
    return float(value)


def _int(value: Any) -> int:
    """A token or turn count from SDK data (invalid values count as 0)."""
    return round_half_up(_number(value))


def _provider(label: Any, model: str | None = None) -> str:
    if model:
        if re.match(r"^(?:[a-z0-9-]+\.)*anthropic\.", model.lower()):
            return "aws.bedrock"
        if "@" in model:
            return "gcp.vertex_ai"
    return (normalize_provider(label) if isinstance(label, str) else None) or "anthropic"


_MODEL_SUFFIX_PARTS = tuple(
    re.compile(pattern)
    for pattern in (
        r"[:@][0-9a-z._-]+$",
        r"-[0-9]{4}-[0-9]{2}-[0-9]{2}$",
        r"-[0-9]{8}$",
        r"-[0-9]{3,4}$",
        r"-v[0-9]+(?:\.[0-9]+)*$",
        r"-latest$",
    )
)


def _canonical_model_id(model: str) -> str:
    """Provider-neutral model ID used only to match SDK usage aliases to observed calls."""
    value = model.lower()
    if "/" in value:  # Vertex resource IDs can end in /models/<model>
        value = value.rsplit("/", 1)[-1]
    # Bedrock can prefix Anthropic model IDs as anthropic.* or regional inference profiles like
    # us.anthropic.*.
    return re.sub(r"^(?:[a-z0-9-]+\.)*anthropic\.", "", value)


def _canonical_model_base(model: str) -> str:
    """A Claude family name with provider prefixes and deploy/version suffixes removed."""
    value = _canonical_model_id(model)
    while True:
        stripped = value
        for pattern in _MODEL_SUFFIX_PARTS:
            stripped = pattern.sub("", stripped)
        if stripped == value:
            return value
        value = stripped


def _model_ids_match(a: str, b: str) -> bool:
    """Whether two provider/deployment-shaped Claude model IDs can name the same API call."""
    return _canonical_model_base(a) == _canonical_model_base(b)


def _string(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value or None


# Tools that run a subagent (``Agent`` is the newer name of ``Task``).
_SUBAGENT_TOOLS = frozenset({"Task", "Agent"})

# Relative token prices shared by every Claude model (input 1, cache read 0.1, cache write 1.25,
# output 5): the SDK prices each model, not each agent, so a model's cost is split by these.
_PRICE_WEIGHTS = {"input": 1, "cache_read": 0.1, "cache_write": 1.25, "output": 5}


@dataclass
class _Draft:
    """What the message stream shows of one API call: the conversation up to it and the model's answer."""

    system: list[dict[str, Any]]
    thread: _Thread
    end: int  # history length when the call was made, counted from the thread's start
    parts: list[dict[str, Any]] = field(default_factory=list)
    text: str = ""
    tools: list[dict[str, Any]] = field(default_factory=list)

    @property
    def input(self) -> list[dict[str, Any]]:
        """The system prompt and the history up to the call, built when its event is made."""
        return [*self.system, *self.thread.history[: max(0, self.end - self.thread.dropped)]]


@dataclass
class _Msg:
    """One observed API call's usage and, with per-call content captured, its draft."""

    input: int
    output: int
    cache_read: int
    cache_write: int
    draft: _Draft | None = None


@dataclass
class _Thread:
    """One conversation: the main loop, or a subagent (its launching tool-use ID)."""

    history: list[dict[str, Any]] = field(default_factory=list)
    pending: _Draft | None = None  # the latest call, added to the history once something follows it
    dropped: int = 0  # messages cut from the front of the history so far


# The prompt each turn's interaction was started with: the first user message of its history.
_turn_prompts: WeakKeyDictionary[Interaction, str] = WeakKeyDictionary()


def _block_type(block: Any) -> str | None:
    if isinstance(block, Mapping):
        kind = block.get("type")
        return kind if isinstance(kind, str) else None
    return {
        "TextBlock": "text",
        "ThinkingBlock": "thinking",
        "ToolUseBlock": "tool_use",
        "ServerToolUseBlock": "server_tool_use",
        "ToolResultBlock": "tool_result",
        "ServerToolResultBlock": "advisor_tool_result",
    }.get(type(block).__name__)


def _block_projection(block: Any) -> Projection:
    kind = _block_type(block)
    return Projection(block, lambda v: {**v, "type": kind} if isinstance(v, dict) else v)


def _source_part(modality: str, block: Mapping[str, Any]) -> list[dict[str, Any]]:
    """An image or document block: its kind, URL or media type, never the bytes."""
    source = block.get("source")
    source = source if isinstance(source, Mapping) else {}
    if source.get("type") == "url":
        return uri_part(modality, source.get("url"))
    if source.get("type") == "file":
        return file_ref_part(modality, source.get("file_id"), source.get("media_type"))
    if source.get("type") == "text":
        return text_part(source.get("data"))
    if source.get("type") == "base64" or source.get("data") is not None:
        return [blob_part(modality, source.get("media_type"))]
    return other_part(block.get("type"))


def _without_bytes(content: Any) -> Any:
    """A tool result as the CLI sent it, with inline image and file bytes left out."""
    if not isinstance(content, list):
        return content
    out = []
    for block in content:
        source = block.get("source") if isinstance(block, Mapping) else None
        if isinstance(source, Mapping) and source.get("data") is not None:
            block = {**block, "source": {k: v for k, v in source.items() if k != "data"}}
        out.append(block)
    return out


def _user_messages(content: Any) -> list[dict[str, Any]]:
    """User-side blocks as GenAI messages: tool results become ``tool`` messages, the rest ``user``."""
    if isinstance(content, str):
        return genai_messages([genai_message("user", text_part(content))])
    out: list[dict[str, Any] | None] = []
    parts: list[dict[str, Any]] = []

    def flush() -> None:
        out.append(genai_message("user", list(parts)))
        parts.clear()

    for block in content if isinstance(content, list) else []:
        kind = _block_type(block)
        if kind == "tool_result":
            flush()
            out.append(
                genai_message(
                    "tool",
                    [tool_response_part(get(block, "tool_use_id"), _without_bytes(get(block, "content")))],
                )
            )
        elif kind == "text":
            parts.extend(text_part(get(block, "text")))
        elif kind == "image" and isinstance(block, Mapping):
            parts.extend(_source_part("image", block))
        elif kind == "document" and isinstance(block, Mapping):
            parts.extend(_source_part("document", block))
        else:
            parts.extend(other_part(kind))
    flush()
    return genai_messages(out)


def _draft_blocks(draft: _Draft, content: Any) -> None:
    """Adds an assistant message's blocks to the call's answer."""
    for block in content if isinstance(content, list) else []:
        kind = _block_type(block)
        if kind == "text":
            text = get(block, "text")
            if isinstance(text, str):
                draft.text += text
            draft.parts.extend(text_part(text))
        elif kind == "thinking":
            draft.parts.extend(reasoning_part(get(block, "thinking")))
        elif kind in ("tool_use", "server_tool_use", "mcp_tool_use"):
            name = get(block, "name")
            if isinstance(name, str) and name:
                draft.tools.append({"name": name, "arguments": get(block, "input")})
            draft.parts.extend(tool_call_part(get(block, "id"), name, get(block, "input")))
        else:
            draft.parts.extend(other_part(kind))


def _draft_content(draft: _Draft | None) -> dict[str, Any]:
    """A call's content for ``record_call``; nothing for a call the stream did not show."""
    if draft is None:
        return {}
    return {
        "input_messages": draft.input or None,
        "output_text": draft.text or None,
        "output_tool_calls": draft.tools or None,
    }


def _system_prompt_text(value: Any) -> str | None:
    """The system prompt the app gave the CLI, when it is plain text (a preset's text is not exposed)."""
    prompt = value.get("prompt") if isinstance(value, Mapping) and value.get("type") == "custom" else value
    return prompt if isinstance(prompt, str) and prompt else None


@dataclass
class _Group:
    """This turn's assistant messages of one agent, loop (main or subagent) and model."""

    model: str
    main: bool
    agent_name: str | None
    input: int = 0  # excludes cache reads and writes, as the SDK reports it
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0
    calls: int = 0
    exact: bool = False  # tokens known exactly (the main loop's, from result.usage)
    msgs: list[_Msg] = field(default_factory=list)  # the calls this group adds up, in order


def _price_weight(group: _Group) -> float:
    return (
        group.input * _PRICE_WEIGHTS["input"]
        + group.cache_read * _PRICE_WEIGHTS["cache_read"]
        + group.cache_write * _PRICE_WEIGHTS["cache_write"]
        + group.output * _PRICE_WEIGHTS["output"]
    )


def _allocate(total: float, preferred: list[int], fallback: list[int]) -> list[int]:
    """Split a rounded total in proportion to ``preferred`` (else ``fallback``), largest remainders first."""
    rounded = max(round_half_up(total), 0)
    if not rounded or not preferred:
        return [0] * len(preferred)
    weights = preferred if any(w > 0 for w in preferred) else fallback
    weight_total = sum(max(w, 0) for w in weights)
    if not weight_total:
        return [rounded] + [0] * (len(preferred) - 1)
    shares = []
    for index, weight in enumerate(weights):
        exact = rounded * max(weight, 0) / weight_total
        shares.append([index, math.floor(exact), exact - math.floor(exact)])
    remaining = rounded - sum(share[1] for share in shares)
    for share in sorted(shares, key=lambda s: (-s[2], s[0])):
        if remaining <= 0:
            break
        share[1] += 1
        remaining -= 1
    return [int(share[1]) for share in shares]


def _split_model_totals(groups: list[_Group], delta: Mapping[str, Any]) -> list[_Group]:
    """One model's turn totals over its groups: as observed when they add up, else in proportion."""
    fields = ("input", "output", "cache_read", "cache_write")
    if all(sum(getattr(g, f) for g in groups) == delta[f] for f in fields):
        return [replace(g) for g in groups]
    # The main loop's tokens are exact: the other groups (subagents) share the rest.
    exact = [g for g in groups if g.exact]
    rest = [g for g in groups if not g.exact]
    if exact and rest:
        left = dict(delta) | {f: delta[f] - sum(getattr(g, f) for g in exact) for f in fields}
        if all(left[f] >= 0 for f in fields):
            split_rest = iter(_split_model_totals(rest, left))
            return [replace(g) if g.exact else next(split_rest) for g in groups]
    calls = [g.calls for g in groups]
    split = {f: _allocate(delta[f], [getattr(g, f) for g in groups], calls) for f in fields}
    return [
        replace(
            g,
            input=split["input"][i],
            output=split["output"][i],
            cache_read=split["cache_read"][i],
            cache_write=split["cache_write"][i],
        )
        for i, g in enumerate(groups)
    ]


_SNAPSHOT_DATE = re.compile(r"[-@](\d{8}|\d{4}-\d{2}-\d{2})(?!\d)")


def _recency(model: str) -> tuple[str, str]:
    """Snapshot date (YYYYMMDD, '' when none), then the canonical ID: the latest snapshot sorts last."""
    canonical = _canonical_model_id(model)
    match = _SNAPSHOT_DATE.search(canonical)
    return (match.group(1).replace("-", "") if match else "", canonical)


def _covers(alias: str, model: str) -> bool:
    """An alias stands for any deployed ID of its family; a dated ID only for its own snapshot."""
    snapshot = _recency(alias)[0]
    return _model_ids_match(alias, model) and (not snapshot or snapshot == _recency(model)[0])


def _matching_model_id(alias: str, seen: set[str]) -> str | None:
    if alias in seen:
        return alias
    matches = sorted((model for model in seen if _covers(alias, model)), key=_recency)
    return matches[-1] if matches else None


def _api_model_id(alias: str, seen: set[str]) -> str:
    """The API model ID seen in the run for a ``model_usage`` alias, else ``alias``."""
    return _matching_model_id(alias, seen) or alias


# ResultMessage.usage / AssistantMessage.usage keys -> model_usage keys
_USAGE_KEYS = {
    "input_tokens": "inputTokens",
    "output_tokens": "outputTokens",
    "cache_read_input_tokens": "cacheReadInputTokens",
    "cache_creation_input_tokens": "cacheCreationInputTokens",
}


def usage_snapshot(result: ResultMessage | Any) -> dict[str, Any]:
    """The cumulative usage a ``ResultMessage`` reports, to pass as the next turn's ``usage_baseline``.

    It is JSON-serialisable, so a stateless app can store it with the session ID.

    Args:
        result: The last ``ResultMessage`` of a turn.

    Returns:
        ``{"model_usage": ..., "total_cost_usd": ...}``.
    """
    try:
        return {
            "model_usage": copy.deepcopy(dict(get(result, "model_usage") or {})),
            "total_cost_usd": get(result, "total_cost_usd"),
        }
    except Exception as exc:
        report("internal", "claude_agent_sdk.usage_snapshot", exc)
        return {"model_usage": {}, "total_cost_usd": None}


class _Counts(BoundedDict[str, int]):
    """API calls per model, bounded like every stream map; a missing model counts 0."""

    def __init__(self, initial: Mapping[str, int]) -> None:
        super().__init__("claude-agent-sdk.callsByModel")
        self.models: BoundedDict[str, str] = BoundedDict("claude-agent-sdk.rawModels")
        for model, n in initial.items():
            self.add(model, n)

    def add(self, model: str, count: int = 1, *, streamed: bool = False) -> None:
        """Count each deployed ID separately for pricing and credit hooks."""
        if streamed:  # only an assistant message names an API model ID
            self.models[model] = model
        self[model] += count

    def clear(self) -> None:
        super().clear()
        self.models.clear()

    def __missing__(self, key: str) -> int:
        return 0


def _previous(rows: Mapping[str, dict[str, Any]]) -> BoundedDict[str, dict[str, Any]]:
    """The previous result's counters per raw usage alias, bounded."""
    out: BoundedDict[str, dict[str, Any]] = BoundedDict("claude-agent-sdk.previous")
    for alias, row in rows.items():
        out[alias] = dict(row)
    return out


# The last result of each session seen in this process, so a session's next result counts its turn alone.
_MAX_SESSIONS = 1000
_sessions: OrderedDict[str, dict[str, Any]] = OrderedDict()
_sessions_lock = threading.Lock()
# The conversation each session's turns were reported under, so resuming it keeps that conversation.
# Every remembered session has one, so bounding it (oldest first) bounds _sessions too.
_conversations: OrderedDict[str, str] = OrderedDict()


def _remember(result: Any, conversation_id: str) -> None:
    session_id = get(result, "session_id")
    if not isinstance(session_id, str) or not session_id:
        return
    snapshot = usage_snapshot(result)
    with _sessions_lock:
        _sessions[session_id] = snapshot
        _sessions.move_to_end(session_id)
        _conversations[session_id] = conversation_id
        _conversations.move_to_end(session_id)
        while len(_conversations) > _MAX_SESSIONS:
            oldest, _ = _conversations.popitem(last=False)
            _sessions.pop(oldest, None)


def _forget(session_id: str | None) -> None:
    """Drop a session's last result: usage recorded since makes it no baseline for the next one."""
    if session_id:
        with _sessions_lock:
            _sessions.pop(session_id, None)


def _conversation_of(session_id: str) -> str | None:
    with _sessions_lock:
        return _conversations.get(session_id)


def _previous_result(session_id: Any) -> dict[str, Any] | None:
    if not isinstance(session_id, str):
        return None
    with _sessions_lock:
        return _sessions.get(session_id)


def _totals(usage: Any) -> dict[str, Any]:
    """A ``model_usage`` row's counters; ``cost`` is ``None`` when the SDK reported none."""
    cost = get(usage, "costUSD")
    return {
        "input": _number(get(usage, "inputTokens")),
        "output": _number(get(usage, "outputTokens")),
        "cache_read": _number(get(usage, "cacheReadInputTokens")),
        "cache_write": _number(get(usage, "cacheCreationInputTokens")),
        "thinking": _thinking(usage),
        "cost": None if cost is None else _number(cost),
    }


def _thinking(usage: Any) -> float | None:
    """``thinkingTokens`` (part of the output), only on CLI versions that record it: absent is no count."""
    value = get(usage, "thinkingTokens")
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return _number(value)


def _tokens(totals: Mapping[str, Any]) -> float:
    return float(totals["input"] + totals["output"] + totals["cache_read"] + totals["cache_write"])


def _usage_tokens(usage: Any) -> float:
    return sum(_number(get(usage, key)) for key in _USAGE_KEYS)


def _input_side(usage: Any) -> float:
    return sum(_number(get(usage, key)) for key in _USAGE_KEYS if key != "output_tokens")


# Runs stopped at a cap: incomplete, not failed.
_CAPS = frozenset({"max_turns", "max_budget_usd"})


def _status(result: Any) -> tuple[ResponseStatus, str | None, PauseReason | None]:
    if str(get(result, "terminal_reason") or "").startswith("aborted"):
        return "cancelled", "cancelled", None
    if get(result, "terminal_reason") == "tool_deferred" or get(result, "deferred_tool_use"):
        # A PreToolUse hook deferred a tool: the run waits for its result outside the loop.
        return "paused", None, "deferred_tool"
    if not get(result, "is_error"):
        if get(result, "stop_reason") == "max_tokens":  # cut off at the output-token cap, as `length`
            return "incomplete", "length", None
        return "success", None, None
    subtype = str(get(result, "subtype") or "")
    if subtype.startswith("error_"):
        kind = subtype.removeprefix("error_") or "api_error"
    else:  # e.g. subtype "success" with a failed final API call
        kind = _HTTP_ERRORS.get(get(result, "api_error_status") or 0, "api_error")
    if kind in _CAPS:
        return "incomplete", kind, None
    return ("timeout" if "timeout" in kind else "error"), kind, None


def _main_loop_extras(result: Any) -> dict[str, Any]:
    """Tier, server tool runs and 1-hour cache writes: only the main loop's ``result.usage`` has them."""
    usage = get(result, "usage") or {}
    calls = {
        key.removesuffix("_requests"): _int(n)
        for key, n in (get(usage, "server_tool_use") or {}).items()
        if key.endswith("_requests") and _number(n) > 0
    }
    return {
        "service_tier": "fast" if get(usage, "speed") == "fast" else get(usage, "service_tier"),
        "server_tool_calls": calls or None,
        "cache_write_1h_tokens": _int(get(get(usage, "cache_creation"), "ephemeral_1h_input_tokens")),
    }


def _allocate_main_loop_extras(groups: list[_Group], result: Any) -> dict[int, dict[str, Any]]:
    """Conserve additive turn extras across deployed main-loop IDs before pricing."""
    # Largest weighted usage owns server-tool counts; the oldest ID breaks ties.
    ordered = sorted(groups, key=lambda g: (-_price_weight(g), _recency(g.model)))
    extras = _main_loop_extras(result)
    writes = [g.cache_write for g in ordered]
    one_hour = _allocate(min(extras["cache_write_1h_tokens"], sum(writes)), writes, writes)
    return {
        id(group): {
            "service_tier": extras["service_tier"],
            "server_tool_calls": extras["server_tool_calls"] if index == 0 else None,
            "cache_write_1h_tokens": one_hour[index],
        }
        for index, group in enumerate(ordered)
    }


_FRESH: Any = object()  # no earlier cost known to subtract: the result's total is this run's


def _zeroed(result: Any, model_usage: Mapping[str, Any]) -> bool:
    """A result reporting no usage, no cost and no models: no model call happened."""
    usage = get(result, "usage") or {}
    return (
        not model_usage
        and not _number(get(result, "total_cost_usd"))
        and not any(_number(get(usage, key)) for key in _USAGE_KEYS)
    )


class _Recorder:
    """Turns a stream's results into calls on an interaction.

    ``model_usage`` and ``total_cost_usd`` are cumulative over a session, so each result is recorded as
    the difference from the previous one (the caller's baseline, the session's last result in this
    process, or the previous result of the same stream). Also counts API calls per model and tool calls
    from the message stream; a tool call's duration runs from its ``tool_use`` block to its
    ``tool_result``, and its outcome is the result's ``is_error``.
    """

    def __init__(
        self,
        *,
        baseline: Any = None,
        resumed: bool = False,
        remembered: bool = False,
        calls_by_model: Mapping[str, int] | None = None,
        standalone: bool = False,
        agent_name: str | None = None,
        env: Mapping[str, str] | None = None,
        system_prompt: str | None = None,
    ) -> None:
        self.system = genai_messages([genai_message("system", text_part(system_prompt))])
        self.selection: tuple[str, str] | None = None
        self.primary_selection: tuple[str, str] | None = None
        self.env = dict(os.environ if env is None else env)
        self.seen_provider: str | None = None
        self.model_providers: BoundedDict[str, str] = BoundedDict("claude-agent-sdk.modelProviders")
        self.agent_name = agent_name if isinstance(agent_name, str) and agent_name else None
        self.previous = _previous({})  # model_usage alias -> counters
        self.previous_cost: Any = _FRESH
        # Resumed without a baseline: the next result's cumulative figures include restored turns.
        self.unknown_baseline = resumed and baseline is None
        self.baseline_pending = False  # a baseline not yet checked against a result
        # Look up the session's last result in this process on the first result.
        self.remembered = remembered and baseline is None
        self.standalone = standalone or calls_by_model is None  # a result without its message stream
        self.calls = _Counts(calls_by_model or {})
        self.seen: BoundedSet[str] = BoundedSet("claude-agent-sdk.seenMessages")
        # Assistant API IDs stay known for this stream across results, as in Node.js.
        self.api_models: BoundedSet[str] = BoundedSet("claude-agent-sdk.apiModels")
        self.empty_calls = 0
        self.main_model: str | None = None
        self.session_id: str | None = None  # the stream's session, from its messages and results
        # Message ID -> (model, main loop, usage, agent name).
        self.turn_calls: BoundedDict[str, tuple[str, bool, dict[str, Any], str | None]] = BoundedDict(
            "claude-agent-sdk.turnMessages"
        )
        # Per-call content (only while captured): the draft of each call by message ID, the conversations
        # seen on the stream (main loop "", subagents by launching tool-use ID) and the prompts
        # subagents were launched with.
        self.drafts: BoundedDict[str, _Draft] = BoundedDict("claude-agent-sdk.callDrafts")
        self.threads: BoundedDict[str, _Thread] = BoundedDict("claude-agent-sdk.threads")
        self.task_prompts: BoundedDict[str, str] = BoundedDict("claude-agent-sdk.taskPrompts")
        self.prompted: WeakSet[Interaction] = WeakSet()
        # This turn's subagent tool calls, those whose model is known, and the models they ran on.
        self.subagent_launches: BoundedSet[str] = BoundedSet("claude-agent-sdk.subagentLaunches")
        self.subagents_resolved: BoundedSet[str] = BoundedSet("claude-agent-sdk.subagentsResolved")
        self.subagent_models: BoundedSet[str] = BoundedSet("claude-agent-sdk.subagentModels")
        # Subagent tool-use ID -> its last streamed message.
        self.last_subagent_message: BoundedDict[str, str] = BoundedDict(
            "claude-agent-sdk.lastSubagentMessage"
        )
        # Tool-use ID -> tool name, and subagent tool-use ID -> its subagent_type: a subagent's messages
        # name their launching call. Kept for the stream, as background subagents outlive turns.
        self.tool_names: BoundedDict[str, str] = BoundedDict("claude-agent-sdk.toolNamesById")
        self.task_agents: BoundedDict[str, str] = BoundedDict("claude-agent-sdk.taskAgents")
        # Tool_use ID -> time.monotonic_ns() it arrived.
        self.tool_started: BoundedDict[str, int] = BoundedDict("claude-agent-sdk.toolStarts")
        if baseline is not None:
            with guard("claude_agent_sdk.usage_baseline"):  # a bad baseline counts the turn as fresh
                self._load(baseline)

    def mark_primary(self, interaction: Interaction) -> bool:
        """Apply this run's last successful main-model selection persistently."""
        if self.primary_selection is not None:
            model, provider = self.primary_selection
            interaction.set_primary_model(model, provider, persistent=True)
            return True
        return False

    def _select_primary(self, interaction: Interaction, model: str, provider: str) -> None:
        self.selection = (model, provider)
        interaction.set_primary_model(model, provider)

    def _provider(self, label: Any, model: str | None = None) -> str:
        """Provider hints and usage observed in this run win over its query environment."""
        if isinstance(label, str) and label:
            self.seen_provider = _provider(label, model)
            return self.seen_provider
        if model and (re.match(r"^(?:[a-z0-9-]+\.)*anthropic\.", model.lower()) or "@" in model):
            self.seen_provider = _provider(None, model)
            return self.seen_provider
        known = self.model_providers.get(_canonical_model_base(model)) if model else None
        if known or self.seen_provider:
            return known or self.seen_provider or "anthropic"
        if self.env.get("CLAUDE_CODE_USE_BEDROCK") == "1":
            return "aws.bedrock"
        if self.env.get("CLAUDE_CODE_USE_VERTEX") == "1":
            return "gcp.vertex_ai"
        return "anthropic"

    def _load(self, baseline: Any) -> None:
        self.previous = _previous(
            {alias: _totals(u) for alias, u in (get(baseline, "model_usage") or {}).items()}
        )
        cost = get(baseline, "total_cost_usd")
        self.previous_cost = None if cost is None else _number(cost)
        self.baseline_pending = True

    # ------------------------------------------------------------ the message stream

    def observe(self, interaction: Interaction, message: Any, capture: _Pass | None = None) -> None:
        if isinstance(message, UserMessage):
            # A detached call is still running; its result arrives in a later turn. An MCP tool's
            # tool_use_result is its content list, not a mapping.
            detail = message.tool_use_result if isinstance(message.tool_use_result, Mapping) else {}
            if interaction.captures_call_content and not detail.get("detachedToolCall"):
                thread = self._thread(message.parent_tool_use_id)
                self._commit(thread)
                with interaction._sdk_scope():
                    thread.history.extend(
                        capture_value(
                            [_block_projection(b) for b in message.content],
                            _user_messages,
                            capture=capture,
                        )
                        if isinstance(message.content, list)
                        else _user_messages(message.content)
                    )
            if isinstance(message.content, list) and not detail.get("detachedToolCall"):
                # A finished subagent's result names the model it ran on; its calls are not streamed.
                resolved = detail.get("resolvedModel")
                if isinstance(resolved, str) and resolved:
                    self.subagent_models.add(resolved)
                for block in message.content:
                    if isinstance(block, ToolResultBlock):
                        if isinstance(resolved, str) and resolved:
                            self.subagents_resolved.add(block.tool_use_id)
                            self._subagent_answer(block.tool_use_id, resolved, detail)
                        self._tool_result(interaction, block)
            return
        if isinstance(message, StreamEvent):  # include_partial_messages
            if (message.event or {}).get("type") == "content_block_delta":
                interaction.mark_first_token()
            return
        if not isinstance(message, AssistantMessage):
            return
        self.session_id = _string(getattr(message, "session_id", None)) or self.session_id
        parent_tool_use_id = message.parent_tool_use_id
        if message.model:
            self.api_models.add(message.model)
        if parent_tool_use_id is None:
            self.main_model = message.model or self.main_model
        # The launching call's subagent_type, else the message's own (newer SDKs may expose it).
        agent_name = (
            self.task_agents.get(parent_tool_use_id) or _string(get(message, "subagent_type"))
            if parent_tool_use_id
            else None
        ) or self.agent_name
        parent_tool = self.tool_names.get(parent_tool_use_id) if parent_tool_use_id else None
        message_id = getattr(message, "message_id", None)
        if not message_id and not message.content and message.usage is not None:
            # Empty terminal replies still represent a billed call; there are no blocks to deduplicate.
            self.empty_calls += 1
            message_id = f"empty:{self.empty_calls}"
        # One API response can arrive as several AssistantMessages (one per content block).
        if message_id and message_id not in self.seen:
            self.seen.add(message_id)
            self.calls.add(message.model, streamed=True)
            usage = {field: _int(get(message.usage, key)) for key, field in _USAGE_KEYS.items()}
            if message.usage is None:
                usage["usage_known"] = False
            self.turn_calls[message_id] = (
                message.model,
                message.parent_tool_use_id is None,
                usage,
                agent_name,
            )
            if interaction.captures_call_content:
                self.drafts[message_id] = self._start_draft(interaction, parent_tool_use_id)
        elif message_id and message_id in self.turn_calls:
            # Streamed messages carry the stream-start usage: keep the highest output count seen.
            seen = self.turn_calls[message_id][2]
            if message.usage is not None and seen.pop("usage_known", None) is False:
                seen.update({field: _int(get(message.usage, key)) for key, field in _USAGE_KEYS.items()})
            seen["outputTokens"] = max(seen["outputTokens"], _int(get(message.usage, "output_tokens")))
        draft = self.drafts.get(message_id) if message_id else None
        if draft is not None:
            with interaction._sdk_scope():
                resolved = capture_value([_block_projection(b) for b in message.content], capture=capture)
                _draft_blocks(draft, resolved)
        if message.parent_tool_use_id is not None:
            self.subagents_resolved.add(message.parent_tool_use_id)
            if message_id:
                self.last_subagent_message[message.parent_tool_use_id] = message_id
        for block in message.content:
            # Client tools and server tools (web search, web fetch...) are both tool calls.
            if isinstance(block, ToolUseBlock) or type(block).__name__ == "ServerToolUseBlock":
                tool_call_id = getattr(block, "id", None)
                name = getattr(block, "name", None)
                inputs = getattr(block, "input", None)
                interaction.record_tool_call(
                    tool_call_ids=[tool_call_id],
                    tool_names=[name],
                    tool_args=[inputs],
                    _capture_args=[Projection(block, lambda v: get(v, "input"))],
                    agent_name=agent_name,
                    mcp_servers=[_string(getattr(block, "server_name", None))],
                    parent_tool=parent_tool,
                )
                if tool_call_id:
                    if tool_call_id not in self.tool_started:
                        self.tool_started[tool_call_id] = time.monotonic_ns()
                    if isinstance(block, ToolUseBlock) and block.name in _SUBAGENT_TOOLS:
                        self.subagent_launches.add(tool_call_id)
                        launched = get(inputs, "prompt")
                        if isinstance(launched, str):
                            self.task_prompts[tool_call_id] = launched
                    if tool_name := _string(name):
                        self.tool_names[tool_call_id] = tool_name
                    subagent = (
                        _string(get(inputs, "subagent_type"))
                        if isinstance(block, ToolUseBlock)
                        and name in _SUBAGENT_TOOLS
                        and isinstance(inputs, Mapping)
                        else None
                    )
                    if subagent:
                        self.task_agents[tool_call_id] = subagent
            elif isinstance(block, TextBlock) and block.text:
                interaction.mark_first_token()

    def _start_draft(self, interaction: Interaction, parent_id: str | None) -> _Draft:
        """A call starts: its input is the conversation so far, led by the system prompt on the main loop."""
        thread = self._thread(parent_id)
        self._commit(thread)
        if parent_id is None and interaction not in self.prompted:
            self.prompted.add(interaction)
            if prompt := _turn_prompts.get(interaction):
                thread.history.extend(genai_messages([genai_message("user", text_part(prompt))]))
        elif parent_id is not None and not thread.history:
            if launched := self.task_prompts.get(parent_id):
                thread.history.extend(genai_messages([genai_message("user", text_part(launched))]))
        draft = _Draft(
            system=[] if parent_id else self.system,
            thread=thread,
            end=thread.dropped + len(thread.history),
        )
        thread.pending = draft
        return draft

    def _thread(self, parent_id: str | None) -> _Thread:
        key = parent_id or ""
        thread = self.threads.get(key)
        if thread is None:
            thread = self.threads[key] = _Thread()
        return thread

    def _commit(self, thread: _Thread) -> None:
        """The latest call joins the history once something follows it."""
        pending, thread.pending = thread.pending, None
        if pending is not None:
            thread.history.extend(genai_messages([genai_message("assistant", pending.parts)]))
        extra = len(thread.history) - limits().max_map_entries
        if extra > 0:
            del thread.history[:extra]
            thread.dropped += extra

    def _subagent_answer(self, tool_use_id: str, resolved_model: str, detail: Mapping[str, Any]) -> None:
        """A finished subagent's last call (its answer) is not streamed; its tool result has its usage.

        Recorded as one more call of the subagent, unless it was streamed after all.
        """
        usage = detail.get("usage")
        if tool_use_id not in self.subagent_launches or not isinstance(usage, Mapping):
            return
        call = {field: _int(usage.get(key)) for key, field in _USAGE_KEYS.items()}
        last = self.turn_calls.get(self.last_subagent_message.get(tool_use_id, ""))
        input_side = ("inputTokens", "cacheReadInputTokens", "cacheCreationInputTokens")
        # The same call: a request's input side is known from its first streamed message.
        if last is not None and all(last[2][k] == call[k] for k in input_side):
            last[2]["outputTokens"] = max(last[2]["outputTokens"], call["outputTokens"])
            return
        model = self._api_model(resolved_model)
        agent_name = self.task_agents.get(tool_use_id) or _string(detail.get("agentType")) or self.agent_name
        self.turn_calls[f"result:{tool_use_id}"] = (model, False, call, agent_name)
        self.calls.add(model)

    def _tool_result(self, interaction: Interaction, block: ToolResultBlock) -> None:
        started = self.tool_started.pop(block.tool_use_id, None)
        if started is None:  # not a call of this run
            return
        interaction.record_tool_result(
            block.tool_use_id,
            **tool_result_outcome(
                result_parsed=True,
                error=block.is_error is True,
                error_type="api_error" if block.is_error is True else None,
                duration_ms=(time.monotonic_ns() - started) / 1e6,
                result=tool_result_value(block.content),
            ),
        )

    # ------------------------------------------------------------ results

    def _api_model(self, alias: str, primary_model: str | None = None) -> str:
        """The CLI keys model_usage by alias (``claude-haiku-4-5``): report the API's model ID instead."""
        seen = set(self.api_models) | {m for m in (self.main_model, primary_model) if m}
        return _api_model_id(alias, seen)

    def _main_row(self, model_usage: Mapping[str, Any], main: str) -> str | None:
        """The main model's ``model_usage`` key: its own, its alias, else its family's costliest."""
        if main in model_usage:
            return main
        return next(
            (a for a in model_usage if self._api_model(a, main) == main),
            max(
                (a for a in model_usage if _model_ids_match(a, main)),
                key=lambda a: _number(get(model_usage[a], "costUSD")),
                default=None,
            ),
        )

    def _is_internal_row(self, alias: str, primary_model: str | None = None) -> bool:
        """A ``model_usage`` row is the CLI's own bookkeeping call (e.g. its small-model haiku call).

        True when this stream has shown no assistant message and no current subagent on that model.
        Unknowable while a subagent's model is unknown, or without a stream: then every row is kept.
        """
        if self.standalone or not self.calls:
            return False
        if any(launch not in self.subagents_resolved for launch in self.subagent_launches):
            return False
        seen = set(self.api_models) | {m for m in (self.main_model, primary_model) if m}
        if any(_model_ids_match(alias, model) for model in seen):
            return False
        return not any(_model_ids_match(alias, model) for model in self.subagent_models)

    def record(self, interaction: Interaction, result: Any, primary_model: str | None = None) -> None:
        """Record one result's calls (this turn's part of it) into ``interaction``."""
        calls_before = interaction._call_count
        self.selection = None
        self.session_id = _string(get(result, "session_id")) or self.session_id
        model_usage = get(result, "model_usage") or {}
        for model, usage in model_usage.items():
            label = get(usage, "provider")
            if label or re.match(r"^(?:[a-z0-9-]+\.)*anthropic\.", model.lower()) or "@" in model:
                provider = _provider(label, model)
                self.model_providers[_canonical_model_base(model)] = provider
                self.seen_provider = provider
        if self.remembered:
            self.remembered = False
            previous = _previous_result(get(result, "session_id"))
            if previous is not None:  # a session already seen here: its last result is the baseline
                self._load(previous)
                self.unknown_baseline = False
            elif not self.standalone and self._looks_restored(model_usage):
                self.unknown_baseline = True
        if _zeroed(result, model_usage):
            self.unknown_baseline = False  # nothing ran (e.g. an interrupted or empty turn): no call
            # The observed main-loop model still answered the turn.
            if main := primary_model or self.main_model:
                self._select_primary(interaction, main, self._provider(None, main))
        elif self.unknown_baseline:
            self.unknown_baseline = False
            self._record_from_messages(interaction, result, model_usage)
        else:
            self._record_differences(interaction, result, model_usage, primary_model)
        if _status(result)[0] == "success" and interaction._call_count > calls_before:
            self.primary_selection = self.selection
        self.previous = _previous({alias: _totals(u) for alias, u in model_usage.items()})
        cost = get(result, "total_cost_usd")
        self.previous_cost = None if cost is None else _number(cost)
        self.calls.clear()
        self.turn_calls.clear()
        self.drafts.clear()
        self.subagent_launches.clear()
        self.subagents_resolved.clear()
        self.subagent_models.clear()
        self.last_subagent_message.clear()
        self.main_model = None
        _remember(result, interaction.conversation_id)

    def _looks_restored(self, model_usage: Mapping[str, Any]) -> bool:
        calls = [call for call in self.turn_calls.values() if call[0] == self.main_model]
        first = next((call for call in calls if call[1]), None)
        if first is None or any(call[2].get("usage_known") is False for call in calls):
            return False
        alias = self._main_row(model_usage, first[0])
        row = model_usage.get(alias) if alias else None
        if row is None:
            return False
        keys = ("inputTokens", "cacheReadInputTokens", "cacheCreationInputTokens")
        sent = sum(sum(_number(call[2][key]) for key in keys) for call in calls)
        allowance = sum(_number(first[2][key]) for key in keys)
        # Prior history carries another prompt/context; allow one small title call up to first-call input.
        return sum(_number(get(row, key)) for key in keys) - sent > allowance

    def record_unfinished(self, interaction: Interaction) -> None:
        """A turn that ended without a result: the calls its messages showed, with the usage they reported.

        Each API response is its own call, its usage counted once (by message ID) and priced with
        registered prices; one that reported no usage stays unpriced.
        """
        capture = interaction.captures_call_content
        for message_id, (model, _main, usage, agent_name) in self.turn_calls.items():
            cache_read, cache_write = usage["cacheReadInputTokens"], usage["cacheCreationInputTokens"]
            interaction.record_call(
                provider=self._provider(None, model),
                model=model,
                input_tokens=usage["inputTokens"] + cache_read + cache_write,
                output_tokens=usage["outputTokens"],
                cached_input_tokens=cache_read,
                cache_write_tokens=cache_write,
                agent_name=agent_name,
                usage_known=any(usage.values()),
                **(_draft_content(self.drafts.get(message_id)) if capture else {}),
            )
        if self.main_model:
            interaction.set_primary_model(self.main_model, self._provider(None, self.main_model))
        if self.turn_calls:
            # The session's next result counts these calls too: no earlier result is its baseline any
            # more, so it is recorded from its own messages (as a resumed turn without a baseline).
            self.previous, self.previous_cost = _previous({}), _FRESH
            self.unknown_baseline, self.remembered = True, False
            _forget(self.session_id)
        self.calls.clear()
        self.turn_calls.clear()
        self.drafts.clear()
        self.main_model = None

    def _includes_baseline(self, result: Any, alias: str, model_usage: Mapping[str, Any]) -> bool:
        """Whether the result carries the baseline: its counter is at least the baseline plus this run.

        SDK versions that do not restore usage on resume report the run alone. Unknown counts as yes.
        """
        before, now = self.previous.get(alias), model_usage.get(alias)
        if before is None or now is None:
            return True
        return _tokens(_totals(now)) >= _tokens(before) + _usage_tokens(get(result, "usage"))

    def _record_differences(
        self, interaction: Interaction, result: Any, model_usage: Mapping[str, Any], primary_model: str | None
    ) -> None:
        main = primary_model or self.main_model
        top = max(model_usage, key=lambda a: _number(get(model_usage[a], "costUSD")), default=None)
        primary_alias = (main and self._main_row(model_usage, main)) or top
        if self.baseline_pending:
            self.baseline_pending = False
            if primary_alias and not self._includes_baseline(result, primary_alias, model_usage):
                self.previous, self.previous_cost = _previous({}), _FRESH
        turns = max(_int(get(result, "num_turns")), 1)
        if self.standalone and not self.calls and primary_alias:
            # A standalone result has no per-call detail: num_turns for the main model, 1 for the others.
            self.calls = _Counts({self._api_model(primary_alias, main): turns})
        stop_reason = get(result, "stop_reason")
        groups, _ = self._message_groups(result)
        # Node visits first-seen model IDs, then each model's groups in first-seen order.
        by_model: dict[str, list[_Group]] = {}
        for group in groups:
            by_model.setdefault(group.model, []).append(group)
        groups = [group for same_model in by_model.values() for group in same_model]
        models = sorted(model_usage.items(), key=lambda kv: kv[0] == primary_alias)
        observed_by_alias: dict[str, list[_Group]] = {}
        for group in groups:
            # An alias can cover several deployed IDs; assign each observed call to just one row.
            alias = next((a for a, _ in models if a == group.model), None)
            if alias is None:
                alias = next((a for a, _ in models if self._api_model(a, main) == group.model), None)
            if alias is None:
                alias = next((a for a, _ in models if _model_ids_match(a, group.model)), None)
            if alias is not None:
                observed_by_alias.setdefault(alias, []).append(group)

        def api_model(alias: str) -> str:
            model = self._api_model(alias, main)
            # Without a stream nothing ties a row to another row's ID: each row is its own deployed ID.
            return alias if self.standalone and model != alias and model in model_usage else model

        rows: list[tuple[str, str, Any, dict[str, Any], list[_Group] | None]] = []
        # The main model's call is recorded last and carries the result's stop reason.
        for alias, usage in models:
            # The primary row is never dropped, whatever its alias looks like.
            if alias != primary_alias and self._is_internal_row(alias, main):
                continue
            model = api_model(alias)
            now, before = _totals(usage), self.previous.get(alias)
            # A counter that went down means the session was reset (e.g. /clear): start over.
            reset = (
                before is None
                or now["input"] < before["input"]
                or now["output"] < before["output"]
                or (now["cost"] is not None and before["cost"] is not None and now["cost"] < before["cost"])
            )
            delta = dict(now)
            if not reset:
                assert before is not None
                delta["input"] = now["input"] - before["input"]
                delta["output"] = now["output"] - before["output"]
                delta["cache_read"] = max(now["cache_read"] - before["cache_read"], 0)
                delta["cache_write"] = max(now["cache_write"] - before["cache_write"], 0)
                delta["thinking"] = (
                    None if now["thinking"] is None else max(now["thinking"] - (before["thinking"] or 0), 0)
                )
                delta["cost"] = (
                    None if now["cost"] is None or before["cost"] is None else now["cost"] - before["cost"]
                )
            if not (_tokens(delta) or delta["cost"]):
                continue  # restored from the transcript: no call this turn
            observed = observed_by_alias.get(alias)
            ordered = sorted(_split_model_totals(observed, delta), key=lambda g: g.main) if observed else None
            rows.append((alias, model, usage, delta, ordered))
        # Turn extras cover the whole main loop, whichever deployed-ID rows its calls landed in.
        main_groups = [g for *_, ordered in rows for g in ordered or [] if g.main]
        # No main-loop call observed (a standalone result): the main model's family rows share them.
        family: dict[str, _Group] = {}
        if not main_groups and primary_alias:
            for alias, model, _, delta, ordered in rows:
                if ordered is None and _model_ids_match(alias, primary_alias):
                    family[alias] = _Group(
                        model,
                        True,
                        None,
                        input=round_half_up(delta["input"]),
                        output=round_half_up(delta["output"]),
                        cache_read=round_half_up(delta["cache_read"]),
                        cache_write=round_half_up(delta["cache_write"]),
                        calls=1,
                    )
                    main_groups.append(family[alias])
        extras = _allocate_main_loop_extras(main_groups, result)
        for alias, model, usage, delta, ordered in rows:
            if ordered:
                weights = [_price_weight(g) for g in ordered]
                total_weight = sum(weights)
                # The model's thinking tokens follow each group's output tokens.
                thinking = (
                    None
                    if delta["thinking"] is None
                    else _allocate(delta["thinking"], [g.output for g in ordered], [g.calls for g in ordered])
                )
                allocated = 0.0
                for index, group in enumerate(ordered):
                    # The last entry takes the rest, so the entries add up to the SDK's cost for the model.
                    cost_usd: float | None
                    if delta["cost"] is None:
                        cost_usd = None
                    elif index == len(ordered) - 1:
                        cost_usd = round_cost(max(delta["cost"] - allocated, 0.0))
                    else:
                        share = delta["cost"] * weights[index] / total_weight if total_weight else 0.0
                        cost_usd = round_cost(share)
                    if cost_usd is not None:
                        allocated = round_cost(allocated + cost_usd)
                    _record_group(
                        interaction,
                        {
                            "provider": self._provider(get(usage, "provider"), group.model),
                            "model": group.model,
                            "input_tokens": group.input + group.cache_read + group.cache_write,
                            "output_tokens": group.output,
                            "reasoning_tokens": None
                            if thinking is None
                            else min(thinking[index], group.output),
                            "cached_input_tokens": group.cache_read,
                            "cache_write_tokens": group.cache_write,
                            "cost_usd": cost_usd,
                            "call_count": group.calls,
                            "agent_name": group.agent_name,
                            "finish_reason": stop_reason if group.main and alias == primary_alias else None,
                            **extras.get(id(group), {}),
                        },
                        group,
                    )
                continue
            cache_read, cache_write = round_half_up(delta["cache_read"]), round_half_up(delta["cache_write"])
            interaction.record_call(
                provider=self._provider(get(usage, "provider"), model),
                model=model,
                # the SDK's inputTokens excludes cache reads and writes: normalise to the total
                input_tokens=round_half_up(delta["input"]) + cache_read + cache_write,
                output_tokens=round_half_up(delta["output"]),
                reasoning_tokens=(
                    None
                    if delta["thinking"] is None
                    else min(round_half_up(delta["thinking"]), round_half_up(delta["output"]))
                ),
                cached_input_tokens=cache_read,
                cache_write_tokens=cache_write,
                # SDK-reported cost wins over registered prices
                cost_usd=None if delta["cost"] is None else round_cost(delta["cost"]),
                # counts are per usage key; a standalone main row's is under the ID it is reported as
                call_count=self.calls.get(alias) or self.calls.get(model, 1),
                agent_name=self.agent_name,
                finish_reason=stop_reason if alias == primary_alias else None,
                **(extras[id(family[alias])] if alias in family else {}),
            )
        if not model_usage:
            # No per-model data (older or crashed runs): fall back to the main-loop usage.
            usage = get(result, "usage") or {}
            total = get(result, "total_cost_usd")
            if total is None or self.previous_cost is None:
                cost = None
            elif self.previous_cost is _FRESH:
                cost = round_cost(_number(total))
            else:
                cost = round_cost(max(_number(total) - self.previous_cost, 0.0))
            cache_read = _int(get(usage, "cache_read_input_tokens"))
            cache_write = _int(get(usage, "cache_creation_input_tokens"))
            interaction.record_call(
                provider=self._provider(None, main),
                model=main,
                input_tokens=_int(get(usage, "input_tokens")) + cache_read + cache_write,
                output_tokens=_int(get(usage, "output_tokens")),
                cached_input_tokens=cache_read,
                cache_write_tokens=cache_write,
                cost_usd=cost,
                call_count=sum(group.calls for group in groups if group.main)
                or (self.calls.get(main, turns) if main else turns),
                agent_name=self.agent_name,
                finish_reason=stop_reason,
                usage_known=any(_number(get(usage, key)) for key in _USAGE_KEYS),
                **_main_loop_extras(result),
            )
        primary = main or (api_model(top) if top else None)
        if primary:
            primary_row = next((u for a, u in model_usage.items() if api_model(a) == primary), None)
            if primary_row is None and primary_alias and _model_ids_match(primary_alias, primary):
                primary_row = model_usage[primary_alias]  # only the family is known: the row chosen for it
            self._select_primary(interaction, primary, self._provider(get(primary_row, "provider"), primary))

    def _record_from_messages(
        self, interaction: Interaction, result: Any, model_usage: Mapping[str, Any]
    ) -> None:
        """A turn whose ``model_usage`` and cost include restored turns, with no baseline to subtract.

        Tokens come from this turn: the main agent's model takes ``result.usage`` (this turn's main loop,
        with final output counts), other models their assistant messages. No cost: registered prices
        apply. Models seen only in ``model_usage`` (no message this turn) were restored and are left out.
        """
        primary = self.main_model
        groups, main = self._message_groups(result)
        extras = _allocate_main_loop_extras([g for g in groups if g.main], result)
        # Keyed by deployed ID: dated IDs of one family can run on different providers.
        providers = {self._api_model(a): get(u, "provider") for a, u in model_usage.items()}
        stop_reason = get(result, "stop_reason")
        for group in sorted(groups, key=lambda g: g is main):
            _record_group(
                interaction,
                {
                    "provider": self._provider(providers.get(group.model), group.model),
                    "model": group.model,
                    "input_tokens": group.input + group.cache_read + group.cache_write,
                    "output_tokens": group.output,
                    "cached_input_tokens": group.cache_read,
                    "cache_write_tokens": group.cache_write,
                    "call_count": group.calls,
                    "agent_name": group.agent_name,
                    "finish_reason": stop_reason if group is main else None,
                    **extras.get(id(group), {}),
                },
                group,
            )
        if primary:
            self._select_primary(interaction, primary, self._provider(providers.get(primary), primary))

    def _message_groups(self, result: Any) -> tuple[list[_Group], _Group | None]:
        """This turn's messages by agent, loop and model; the main loop's tokens from ``result.usage``."""
        groups: dict[tuple[str, bool, str], _Group] = {}
        for message_id, (model, main, usage, agent_name) in self.turn_calls.items():
            # Price and credit deployed IDs before Interaction groups emitted canonical names.
            key = (agent_name or "", main, model)
            group = groups.get(key)
            if group is None:
                group = groups[key] = _Group(model, main, agent_name)
            group.input += usage["inputTokens"]
            group.output += usage["outputTokens"]
            group.cache_read += usage["cacheReadInputTokens"]
            group.cache_write += usage["cacheCreationInputTokens"]
            group.calls += 1
            group.msgs.append(
                _Msg(
                    usage["inputTokens"],
                    usage["outputTokens"],
                    usage["cacheReadInputTokens"],
                    usage["cacheCreationInputTokens"],
                    self.drafts.get(message_id),
                )
            )
        main_groups = [
            g for g in groups.values() if g.main and _model_ids_match(g.model, self.main_model or "")
        ]
        main_group = next((g for g in main_groups if g.model == self.main_model), None)
        usage = get(result, "usage")
        if main_group is not None and usage:
            # result.usage covers every main-loop call of the turn with final output counts
            allocated = _split_model_totals(
                main_groups,
                {
                    "input": _int(get(usage, "input_tokens")),
                    "output": _int(get(usage, "output_tokens")),
                    "cache_read": _int(get(usage, "cache_read_input_tokens")),
                    "cache_write": _int(get(usage, "cache_creation_input_tokens")),
                },
            )
            for group, allocation in zip(main_groups, allocated, strict=True):
                group.input = allocation.input
                group.output = allocation.output
                group.cache_read = allocation.cache_read
                group.cache_write = allocation.cache_write
                group.exact = True
        return list(groups.values()), main_group


def _record_group(interaction: Interaction, call: dict[str, Any], group: _Group) -> None:
    """Records a group's call; with per-call content captured, as the calls it adds up.

    The SDK reports totals per model: each call's share follows its own streamed usage and the shares add
    up to the group's totals, so every call carries its own input and output.
    """
    calls = group.msgs
    if not interaction.captures_call_content or not calls:
        interaction.record_call(**call)
        return
    if len(calls) == 1:
        interaction.record_call(**call, **_draft_content(calls[0].draft))
        return
    even = [1] * len(calls)
    cache_read = _allocate(call.get("cached_input_tokens") or 0, [c.cache_read for c in calls], even)
    cache_write = _allocate(call.get("cache_write_tokens") or 0, [c.cache_write for c in calls], even)
    fresh = _allocate(
        max(
            (call.get("input_tokens") or 0)
            - (call.get("cached_input_tokens") or 0)
            - (call.get("cache_write_tokens") or 0),
            0,
        ),
        [c.input for c in calls],
        even,
    )
    output = _allocate(call.get("output_tokens") or 0, [c.output for c in calls], even)
    reasoning = call.get("reasoning_tokens")
    thinking = None if reasoning is None else _allocate(reasoning, output, even)
    one_hour = _allocate(call.get("cache_write_1h_tokens") or 0, cache_write, even)
    weights = [
        c.input * _PRICE_WEIGHTS["input"]
        + c.cache_read * _PRICE_WEIGHTS["cache_read"]
        + c.cache_write * _PRICE_WEIGHTS["cache_write"]
        + c.output * _PRICE_WEIGHTS["output"]
        for c in calls
    ]
    total_weight = sum(weights)
    cost = call.get("cost_usd")
    allocated = 0.0
    for i, c in enumerate(calls):
        last = i == len(calls) - 1
        cost_usd: float | None
        if cost is None:
            cost_usd = None
        elif last:
            cost_usd = round_cost(max(cost - allocated, 0.0))
        else:
            cost_usd = round_cost(cost * weights[i] / total_weight if total_weight else 0.0)
        if cost_usd is not None:
            allocated = round_cost(allocated + cost_usd)
        interaction.record_call(
            **{
                **call,
                "input_tokens": fresh[i] + cache_read[i] + cache_write[i],
                "output_tokens": output[i],
                "reasoning_tokens": None if thinking is None else min(thinking[i], output[i]),
                "cached_input_tokens": cache_read[i],
                "cache_write_tokens": cache_write[i],
                "cache_write_1h_tokens": one_hour[i],
                "cost_usd": cost_usd,
                "call_count": 1,
                # the SDK reports hosted tool runs per turn, not per call: the first call carries them
                "server_tool_calls": call.get("server_tool_calls") if i == 0 else None,
                "finish_reason": call.get("finish_reason") if last else None,
                **_draft_content(c.draft),
            }
        )


def _conclude(interaction: Interaction, result: Any, end: bool) -> dict[str, Any] | None:
    """End the interaction with the result's status, or leave a failure for the caller's ``end()``."""
    status, error_type, pause_reason = _status(result)
    if not end:
        if status != "success":
            interaction.note_outcome(status, error_type, pause_reason)
        return None
    return interaction.end(
        status=status,
        error_type=error_type,
        pause_reason=pause_reason,
        # On errors it holds the error; a max_tokens answer is truncated but real.
        response_text=get(result, "result") if status == "success" or error_type == "length" else None,
    )


@guarded("claude_agent_sdk.record_claude_result")
def record_claude_result(
    result: ResultMessage | Any,
    interaction: Interaction | None = None,
    *,
    calls_by_model: dict[str, int] | None = None,
    primary_model: str | None = None,
    usage_baseline: Mapping[str, Any] | ResultMessage | None = None,
    agent_name: str | None = None,
    end: bool = True,
    **interaction_kwargs: Any,
) -> dict[str, Any] | None:
    """Map a ``ResultMessage`` into an interaction and, by default, emit ``ai_response_received``.

    Uses ``interaction``, else the active one, else creates one from ``interaction_kwargs``
    (``user_id=``, ``feature=``... as for :func:`~rudderstack.ai.start_interaction`).

    A later result of a session already recorded in this process counts only what happened since.
    For a session resumed in another process, pass the previous turn's :func:`usage_snapshot` as
    ``usage_baseline``; without one the result's session-wide usage and cost are reported as this turn's.

    Args:
        result: The final ``ResultMessage`` of a run.
        interaction: Interaction to report into.
        calls_by_model: Number of API calls per ``model_usage`` key, when known. Defaults to
            ``num_turns`` for the main model's row and 1 for the others.
        primary_model: Model of the main agent. Defaults to the model that cost the most.
        usage_baseline: :func:`usage_snapshot` of the session's previous turn (or that
            ``ResultMessage``). Its usage and cost are subtracted, so the event covers this turn only.
        agent_name: Default agent name for this run's calls and tools. Claude subagent names take precedence.
        end: End the interaction. An interaction created here always ends.
        **interaction_kwargs: Used when a new interaction is created.

    Returns:
        The emitted properties, or ``None`` when nothing was emitted.
    """
    owned = False
    if interaction is None:
        interaction = current_interaction()
        if interaction is None or interaction.ended:
            interaction = start_interaction(
                emit_prompt=False, integration=INTEGRATION, **{"classify": False, **interaction_kwargs}
            )
            owned = True
    interaction.note_integration(INTEGRATION)
    recorder = _Recorder(
        baseline=usage_baseline,
        remembered=True,
        calls_by_model=calls_by_model,
        standalone=True,
        agent_name=agent_name,
    )
    recorder.record(interaction, result, primary_model)
    return _conclude(interaction, result, end or owned)


def tracked_messages(
    messages: AsyncIterable[Message],
    *,
    analytics: AnalyticsClient | None = None,
    prompt_text: str | None = None,
    usage_baseline: Mapping[str, Any] | ResultMessage | None = None,
    resumed: bool = False,
    on_usage_snapshot: Callable[[dict[str, Any] | None], Any] | None = None,
    require_interaction: bool = False,
    agent_name: str | None = None,
    primary: bool = False,
    **interaction_kwargs: Any,
) -> AsyncGenerator[Message]:
    """Pass a Claude Agent SDK message stream through unchanged, emitting the spec events.

    Use it with ``ClaudeSDKClient``: ``async for m in tracked_messages(client.receive_response()): ...``.
    Inside an active :func:`~rudderstack.ai.ai_interaction` it reports into it. Otherwise it
    opens its own, one per turn: ``ai_user_prompt_created`` first, ``ai_response_received`` from the
    turn's ``ResultMessage``. Later turns of the stream keep the first turn's conversation.

    Each result counts only its turn: the difference from the session's previous result (in this stream
    or, for a ``ClaudeSDKClient``, the previous ``tracked_messages`` of the same session in this process).

    Args:
        messages: The SDK's message stream.
        analytics: RudderStack client.
        prompt_text: The (first) prompt. Sent only with content capture on.
        usage_baseline: :func:`usage_snapshot` of the session's previous turn, for a session continued
            from another process.
        resumed: The stream continues an earlier session and no baseline is known: the main agent's
            tokens come from ``result.usage`` (this turn only), subagents' from their messages, and
            they are priced with registered prices.
        on_usage_snapshot: Called once at stream close, after unfinished-turn cleanup, with the latest
            fresh snapshot, or ``None`` when the run ends without a result, or its last result is
            cancelled or empty; an error result that reports usage is still a valid baseline.
            Accepted prompts without results keep the snapshot stale, as does a run that throws.
            Save a value; delete your persisted baseline on ``None``.
            Sync and async callbacks are accepted; async callbacks run without delaying stream close.
            Failures go to ``configure(on_error=...)`` as ``user_callback`` and do not interrupt the stream.
        require_interaction: With no current interaction, warn once and pass through untracked.
            Defaults to false: each run opens its own interaction without an outer one.
        agent_name: Default agent name for this run's calls and tools. Claude subagent names take precedence.
        primary: Use this successful run's main model as the interaction's primary model. Default false.
            The last created marked run with a successful result wins, regardless of completion order.
        **interaction_kwargs: Options of an interaction it opens, as for
            :func:`~rudderstack.ai.start_interaction` (``user_id``, ``conversation_id``, ``feature``,
            ``account_id``, ``classify``...).

    Yields:
        Every message, unchanged.
    """
    return _track(
        messages,
        analytics=analytics,
        prompt_text=prompt_text,
        usage_baseline=usage_baseline,
        resumed=resumed,
        remembered=True,  # a session already seen in this process has a known last result
        interaction_kwargs=interaction_kwargs,
        reply_trigger="user",  # no prompt known here: a turn starting with its reply is still the person's
        on_usage_snapshot=on_usage_snapshot,
        require_interaction=require_interaction,
        agent_name=agent_name,
        primary=primary,
        primary_order=next(_primary_run_order) if primary else 0,
    )


@dataclass(eq=False)
class _RunStream:
    interaction: Interaction
    open: bool = True

    def finish_cancelled(self) -> None:
        if self.open:
            self.interaction.note_outcome("cancelled", "cancelled")


async def _track(
    messages: AsyncIterable[Message],
    *,
    on_usage_snapshot: Callable[[dict[str, Any] | None], Any] | None = None,
    require_interaction: bool = False,
    agent_name: str | None = None,
    primary: bool = False,
    prompt_watch: _PromptWatch | None = None,
    **kwargs: Any,
) -> AsyncGenerator[Message]:
    outer = current_interaction()
    owned = outer is None or outer.ended
    unfinished = [False]
    if require_interaction and owned:
        warn_once(
            "claude-agent-sdk.require_interaction",
            "Claude Agent SDK run has no current interaction; require_interaction leaves it untracked",
        )
        stream = messages
    else:
        stream = _track_run(
            messages,
            run_unfinished=unfinished,
            agent_name=agent_name,
            primary=primary,
            prompt_watch=prompt_watch,
            **kwargs,
        )
    run_stream = _RunStream(outer) if outer is not None and not owned else None
    if run_stream is not None:
        safe_call(run_stream.interaction.track_stream, run_stream)
    snapshot = None
    failure: BaseException | None = None
    stream_open = True
    pending_prompts = 0  # accepted streaming inputs need one result each, in every mode

    def accepted(_sent: _SentPrompt) -> None:
        nonlocal snapshot, pending_prompts
        if stream_open:
            pending_prompts += 1
            snapshot = None
            if run_stream is not None:
                run_stream.open = True

    if prompt_watch is not None:
        safe_call(prompt_watch.observe, accepted)
    try:
        async for message in stream:
            if isinstance(message, AssistantMessage | StreamEvent | UserMessage):
                snapshot = None  # a later turn started: the previous result is no longer fresh
            elif isinstance(message, ResultMessage):
                pending_prompts = max(0, pending_prompts - 1)
                snapshot = (
                    None
                    if pending_prompts > 0
                    or _zeroed(message, get(message, "model_usage") or {})
                    or _status(message)[0] == "cancelled"
                    else usage_snapshot(message)
                )
            if run_stream is not None:
                if isinstance(message, ResultMessage):
                    run_stream.open = pending_prompts > 0
                elif isinstance(message, AssistantMessage | StreamEvent | UserMessage):
                    run_stream.open = True
            yield message
    except GeneratorExit:
        raise
    except BaseException as exc:
        snapshot = None
        failure = exc
        raise
    finally:
        try:
            thrower = getattr(stream, "athrow", None)
            if failure is not None and thrower is not None:
                # Preserve injected consumer failures so _track_run classifies them as errors.
                await thrower(failure)
            else:
                closer = getattr(stream, "aclose", None)
                if closer is not None:
                    await closer()
        finally:
            stream_open = False
            if prompt_watch is not None:
                prompt_watch.observer = None
            if run_stream is not None:
                safe_call(run_stream.interaction.untrack_stream, run_stream)
            if on_usage_snapshot is not None:
                try:
                    returned = on_usage_snapshot(None if unfinished[0] else snapshot)
                    if inspect.isawaitable(returned):
                        future = asyncio.ensure_future(returned)
                        _snapshot_callbacks.add(future)
                        future.add_done_callback(_snapshot_callback_done)
                except BaseException as exc:
                    report("user_callback", "claude_agent_sdk.on_usage_snapshot", exc)


async def _track_run(
    messages: AsyncIterable[Message],
    *,
    analytics: AnalyticsClient | None,
    prompt_text: str | None,
    usage_baseline: Any,
    resumed: bool,
    remembered: bool,
    interaction_kwargs: dict[str, Any],
    run_unfinished: list[bool],
    prompt_watch: _PromptWatch | None = None,
    reply_trigger: Trigger = "system",
    agent_name: str | None = None,
    primary: bool = False,
    primary_order: int = 0,
    env: Mapping[str, str] | None = None,
    system_prompt: str | None = None,
) -> AsyncGenerator[Message]:
    outer = current_interaction()
    owned = outer is None or outer.ended
    integration_spans = ClaudeIntegrationSpans(lambda: owned) if _core._config.emit_spans else None
    recorder = _Recorder(
        baseline=usage_baseline,
        resumed=resumed,
        remembered=remembered,
        calls_by_model={},
        agent_name=agent_name,
        env=env,
        system_prompt=system_prompt,
    )

    def mark_primary(interaction: Interaction) -> None:
        if primary_order < _primary_selections.get(interaction, 0):
            return
        # Failed/empty marked runs leave an earlier successful selection in place.
        if recorder.mark_primary(interaction):
            _primary_selections[interaction] = primary_order

    options = {k: v for k, v in interaction_kwargs.items() if k not in ("emit_prompt", "integration")}
    options.setdefault("classify", False)  # an integration-opened turn is classified only on request
    turns: list[Interaction] = []  # turns started and not yet answered, oldest first
    first = True

    def start(sent: _SentPrompt | None = None, trigger: Trigger = "user") -> Interaction:
        nonlocal first
        turn_prompt = sent.text if sent is not None else (prompt_text if first else None)
        started = start_interaction(
            # A turn's own user message text, else the first turn's known prompt.
            prompt_text=turn_prompt,
            analytics=analytics,
            integration=INTEGRATION,
            **{**options, "trigger": options.get("trigger", "user") if trigger == "user" else "system"},
        )
        first = False
        if turn_prompt and started.captures_call_content:
            _turn_prompts[started] = turn_prompt
        if sent is not None:
            # A prompt read before listening started has an earlier start than this call.
            started._started, started._started_ns = sent.started, sent.started_ns
        options["conversation_id"] = started.conversation_id
        if integration_spans:
            safe_call(integration_spans.start, started)
        turns.append(started)
        return started

    run_failed = False
    turn_open = True  # the current turn has no result yet (one turn per result, in a multi-turn stream)
    stream_open = True
    pending_prompts = 0
    if prompt_watch is not None:
        # Input can arrive before any reply, including inside an outer interaction.
        context = contextvars.copy_context()

        def accepted(sent: _SentPrompt) -> None:
            nonlocal turn_open, pending_prompts
            if stream_open:
                pending_prompts += 1
                turn_open = True
                if owned:
                    safe_call(context.run, start, sent)

        safe_call(prompt_watch.listen, accepted)
    if owned:
        if prompt_watch is None:
            safe_call(start)
    else:
        assert outer is not None
        outer.note_integration(INTEGRATION)
        outer.adopt_analytics(analytics)
        if prompt_text and outer.captures_call_content:
            _turn_prompts[outer] = prompt_text
        if integration_spans:
            safe_call(integration_spans.start, outer)
        safe_call(outer.resume)  # the query is the work starting again after a pause
    consumer_error = False
    try:
        async for message in messages:
            interaction = (turns[0] if turns else None) if owned else outer
            # A turn no user message started (a background task's notification) is a system answer.
            if owned and interaction is None and isinstance(message, AssistantMessage | StreamEvent):
                interaction = safe_call(start, None, reply_trigger)
            if isinstance(message, AssistantMessage | StreamEvent | UserMessage):
                turn_open = True
            elif isinstance(message, ResultMessage):
                pending_prompts = max(0, pending_prompts - 1)
                turn_open = pending_prompts > 0
            capture = _Pass()  # one serializer run per value, whether it feeds the span or the call event
            if integration_spans:
                if interaction is not None:
                    integration_spans.observe(interaction, message, capture)
                else:
                    safe_call(integration_spans.settle_task, message)
            if interaction is not None:
                safe_call(recorder.observe, interaction, message, capture)
                if isinstance(message, ResultMessage):
                    run_failed = _status(message)[0] != "success"
                    safe_call(recorder.record, interaction, message)
                    # A successful marked result stays primary even if the stream later fails.
                    if primary and not run_failed:
                        safe_call(mark_primary, interaction)
                    if owned:
                        safe_call(_conclude, interaction, message, True)
                        turns.pop(0)
                    else:
                        safe_call(interaction._note_answer, get(message, "result"))
                        safe_call(_conclude, interaction, message, False)
            try:
                yield message
            except GeneratorExit:
                raise
            except BaseException:
                consumer_error = True
                raise
    except GeneratorExit:
        run_unfinished[0] = bool(turns) if owned else turn_open
        if integration_spans:
            safe_call(integration_spans.close, "cancelled")
        _record_unfinished(recorder, turns, outer, owned)
        _finish(turns, outer, owned, turn_open, "cancelled", "cancelled")
        closer = getattr(messages, "aclose", None)
        if closer is not None:
            try:
                await closer()
            except BaseException:
                run_failed = True
                raise
        raise
    except BaseException as exc:
        run_failed = True
        status: ResponseStatus = "error"
        error_type = "api_error"
        with guard("claude_agent_sdk.stream_error"):  # the user's exception is re-raised whatever happens
            status, error_type = (
                ("error", "app_error")
                if consumer_error and status_for_exception(exc) != "cancelled"
                else (status_for_exception(exc), error_type_for_exception(exc))
            )
            # The SDK's own failure, not app code: an enclosing ai_interaction keeps this error_type.
            mark_recorded(exc)
        if integration_spans:
            safe_call(integration_spans.close, error_type if turn_open else None)
        _record_unfinished(recorder, turns, outer, owned)
        _finish(turns, outer, owned, turn_open, status, error_type)
        closer = getattr(messages, "aclose", None)
        if closer is not None:
            try:
                await closer()
            except BaseException as cleanup_error:
                report("internal", "claude_agent_sdk.stream_close", cleanup_error)
        raise
    finally:
        stream_open = False
        if integration_spans:
            safe_call(integration_spans.close, "no_result" if turn_open else None)
        if primary and not owned and not run_failed and not turn_open and outer is not None:
            safe_call(mark_primary, outer)
    # The stream ended without a result.
    run_unfinished[0] = bool(turns) if owned else turn_open
    _record_unfinished(recorder, turns, outer, owned)
    _finish(turns, outer, owned, turn_open, "error", "no_result")


def _record_unfinished(
    recorder: _Recorder, turns: list[Interaction], outer: Interaction | None, owned: bool
) -> None:
    """Record the calls of a turn the stream left without a result (it failed, closed or ended)."""
    interaction = (turns[0] if turns else None) if owned else outer
    if interaction is not None:
        safe_call(recorder.record_unfinished, interaction)


def _finish(
    turns: list[Interaction],
    outer: Interaction | None,
    owned: bool,
    turn_open: bool,
    status: ResponseStatus,
    error_type: str,
) -> None:
    """End every turn we opened that got no result, or leave the outcome for the caller who owns it.

    The caller's interaction gets it when its last turn is open, even after an earlier turn's result.
    """
    if owned:
        for turn in turns:
            safe_call(turn.end, status=status, error_type=error_type)
        turns.clear()
    elif outer is not None and turn_open:
        safe_call(outer.note_outcome, status, error_type)


@dataclass
class _SentPrompt:
    """A user message the app's prompt stream sent: it starts a turn."""

    text: str | None
    started: float  # time.monotonic() when the SDK read it
    started_ns: int  # time.time_ns() at the same moment, for spans


class _PromptWatch:
    """User messages of a streaming-input prompt, as the SDK reads them."""

    def __init__(self) -> None:
        self.pending: list[_SentPrompt] = []  # within limits.max_map_entries, oldest dropped
        self.listener: Callable[[_SentPrompt], Any] | None = None
        self.observer: Callable[[_SentPrompt], Any] | None = None

    async def wrap(self, prompt: AsyncIterable[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        async for message in prompt:
            if get(message, "type") == "user":
                safe_call(self._sent, message)
            yield message

    def _sent(self, message: Any) -> None:
        content = get(get(message, "message"), "content")
        sent = _SentPrompt(content if isinstance(content, str) else None, time.monotonic(), time.time_ns())
        if self.observer is not None:
            self.observer(sent)
        if self.listener is not None:
            self.listener(sent)
        else:
            self.pending.append(sent)
            cap = limits().max_map_entries
            if len(self.pending) > cap:
                del self.pending[: len(self.pending) - cap]
                report_sdk(
                    "limit_reached",
                    "claude-agent-sdk.pendingPrompts",
                    f"claude-agent-sdk.pendingPrompts reached limits.max_map_entries ({cap}); "
                    "dropped its oldest",
                )

    def observe(self, observer: Callable[[_SentPrompt], Any]) -> None:
        """Watch accepted prompts without draining the queue used to start owned turns."""
        self.observer = observer
        for sent in self.pending:
            observer(sent)

    def listen(self, listener: Callable[[_SentPrompt], Any]) -> None:
        """Deliver the prompts sent so far, then each one as it is sent."""
        self.listener = listener
        for sent in self.pending:
            listener(sent)
        self.pending.clear()


def tracked_query(
    *,
    prompt: str | AsyncIterable[dict[str, Any]],
    options: ClaudeAgentOptions | None = None,
    transport: Any = None,
    analytics: AnalyticsClient | None = None,
    usage_baseline: Mapping[str, Any] | ResultMessage | None = None,
    on_usage_snapshot: Callable[[dict[str, Any] | None], Any] | None = None,
    require_interaction: bool = False,
    agent_name: str | None = None,
    primary: bool = False,
    **interaction_kwargs: Any,
) -> AsyncGenerator[Message]:
    """Drop-in for ``claude_agent_sdk.query()`` that also emits the spec events.

    Yields the same messages as ``query()``. See :func:`tracked_messages` for how the
    interaction is chosen; a string ``prompt`` is used as ``prompt_text``. With an async iterable
    ``prompt`` (streaming input), each turn gets its own ``ai_response_received``.

    Args:
        prompt: As for ``query()``.
        options: As for ``query()``.
        transport: As for ``query()``.
        analytics: RudderStack client.
        usage_baseline: :func:`usage_snapshot` of the session's previous turn, when ``options.resume``
            continues a session. Without it, the turn's tokens are counted from the turn itself.
        on_usage_snapshot: Called once at stream close, after unfinished-turn cleanup, with the latest
            fresh snapshot, or ``None`` when the run ends without a result, or its last result is
            cancelled or empty; an error result that reports usage is still a valid baseline.
            Accepted prompts without results keep the snapshot stale, as does a run that throws.
            Save a value; delete your persisted baseline on ``None``.
            Sync and async callbacks are accepted; async callbacks run without delaying stream close.
            Failures go to ``configure(on_error=...)`` as ``user_callback`` without breaking the stream.
        require_interaction: Require a current interaction; otherwise warn once and pass through
            untracked. Defaults to false: without an outer interaction each run opens its own.
        agent_name: Default agent name for this run's calls and tools. Claude subagent names take precedence.
        primary: Use this successful run's main model as the interaction's primary model. Default false.
            The last created marked run with a successful result wins, regardless of completion order.
        **interaction_kwargs: Options of an interaction it opens, as for
            :func:`~rudderstack.ai.start_interaction` (``user_id``, ``conversation_id``, ``feature``,
            ``input_method``, ``account_id``, ``on_behalf_of``, ``classify``...).

    Yields:
        Every message from ``query()``, unchanged.
    """
    # Order is eager, while SDK input and tracking still start on the first read.
    primary_order = next(_primary_run_order) if primary else 0

    async def run() -> AsyncGenerator[Message]:
        query_prompt = prompt
        prompt_watch: _PromptWatch | None = None
        if not isinstance(query_prompt, str):
            prompt_watch = _PromptWatch()
            query_prompt = prompt_watch.wrap(query_prompt)
        stream = query(prompt=query_prompt, options=options, transport=transport)
        resume = options.resume if options is not None else None
        resumed = bool(resume or (options is not None and options.continue_conversation))
        current = current_context()
        if (
            resume
            and not interaction_kwargs.get("conversation_id")
            and not (current and current.conversation_id)
        ):
            # The resumed session's conversation: the one its turns already used here, else the session ID.
            interaction_kwargs["conversation_id"] = _conversation_of(resume) or resume
        tracked = _track(
            stream,
            analytics=analytics,
            prompt_text=query_prompt if isinstance(query_prompt, str) else None,
            usage_baseline=usage_baseline,
            resumed=resumed,
            # A new session has no earlier turns: never read its first result as cumulative.
            remembered=resumed,
            interaction_kwargs=interaction_kwargs,
            prompt_watch=prompt_watch,
            on_usage_snapshot=on_usage_snapshot,
            require_interaction=require_interaction,
            agent_name=agent_name,
            primary=primary,
            primary_order=primary_order,
            env=options.env if options is not None else None,
            system_prompt=_system_prompt_text(options.system_prompt if options is not None else None),
        )
        # aclosing: an early `break` by the caller closes the tracker (cancelled) and the CLI stream.
        async with contextlib.aclosing(tracked) as messages:
            try:
                async for message in messages:
                    yield message
            except GeneratorExit:
                raise
            except BaseException as exc:
                await tracked.athrow(exc)
                raise

    return run()
