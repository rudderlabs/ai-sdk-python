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

A resumed session (``options.resume``) and every later turn of a ``ClaudeSDKClient`` report
``model_usage`` and ``total_cost_usd`` for the whole session so far. Keep
:func:`usage_snapshot` of each turn's ``ResultMessage`` with the session and pass it as the next
turn's ``usage_baseline``, so each event carries that turn alone. Without a baseline, a resumed
``tracked_query`` takes the turn's tokens from the turn itself and prices them with the registered
prices (no cost when none is registered).

Anthropic documents ``total_cost_usd`` / ``model_usage`` as accurate for tracking, but
points to its Usage and Cost API for invoice reconciliation.
"""

from __future__ import annotations

import contextlib
import copy
import math
import re
import time
from collections import Counter
from collections.abc import AsyncGenerator, AsyncIterable, Iterable, Mapping
from typing import Any

from claude_agent_sdk import AssistantMessage, ResultMessage, query
from claude_agent_sdk.types import (
    ClaudeAgentOptions,
    Message,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)

from ._core import (
    AnalyticsClient,
    Interaction,
    ResponseStatus,
    current_interaction,
    error_type_for_exception,
    safe_call,
    start_interaction,
    status_for_exception,
)
from ._intercept import get

__all__ = ["record_claude_result", "tracked_messages", "tracked_query", "usage_snapshot"]

INTEGRATION = "claude-agent-sdk"

# Claude Agent SDK provider labels -> OTel gen_ai.provider.name style values
_PROVIDERS = {
    "firstParty": "anthropic",
    "bedrock": "aws.bedrock",
    "anthropicAws": "aws.bedrock",
    "vertex": "gcp.vertex_ai",
    "anthropicGoogleCloud": "gcp.vertex_ai",
    "foundry": "azure.ai.inference",
}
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
    return round(_number(value))


def _api_model_id(alias: str, seen: set[str]) -> str:
    """The dated model ID (``<alias>-YYYYMMDD``) seen in the run for ``alias``, else ``alias``."""
    if alias in seen:
        return alias
    dated = sorted(m for m in seen if re.fullmatch(re.escape(alias) + r"-\d{8}", m))
    return dated[-1] if dated else alias


_TOKEN_FIELDS = ("inputTokens", "outputTokens", "cacheReadInputTokens", "cacheCreationInputTokens")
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
    return {
        "model_usage": copy.deepcopy(dict(get(result, "model_usage") or {})),
        "total_cost_usd": get(result, "total_cost_usd"),
    }


def _since(usage: Any, base: Any) -> dict[str, Any] | None:
    """This turn's part of a cumulative ``model_usage`` row, or ``None`` when the model made no call."""
    if base is None or any(_number(get(usage, f)) < _number(get(base, f)) for f in _TOKEN_FIELDS):
        return dict(usage)  # no baseline row, or one from another session
    delta: dict[str, Any] = {
        **usage,
        **{f: _number(get(usage, f)) - _number(get(base, f)) for f in _TOKEN_FIELDS},
    }
    if not any(delta[f] for f in _TOKEN_FIELDS):
        return None  # restored from the transcript: no call this turn
    cost, base_cost = get(usage, "costUSD"), get(base, "costUSD")
    delta.pop("costUSD", None)
    if cost is not None and base_cost is not None:
        delta["costUSD"] = max(_number(cost) - _number(base_cost), 0.0)
    return delta


def _add_usage(row: dict[str, Any], usage: Any) -> None:
    """Add an API ``usage`` (snake_case) to a ``model_usage`` row."""
    for key, field in _USAGE_KEYS.items():
        row[field] = row.get(field, 0) + _int(get(usage, key))


def _status(result: Any) -> tuple[ResponseStatus, str | None]:
    if str(get(result, "terminal_reason") or "").startswith("aborted"):
        return "cancelled", "cancelled"
    if not get(result, "is_error"):
        return "success", None
    subtype = str(get(result, "subtype") or "")
    if subtype.startswith("error_"):
        kind = subtype.removeprefix("error_") or "api_error"
    else:  # e.g. subtype "success" with a failed final API call
        kind = _HTTP_ERRORS.get(get(result, "api_error_status") or 0, "api_error")
    return ("timeout" if "timeout" in kind else "error"), kind


def record_claude_result(
    result: ResultMessage | Any,
    interaction: Interaction | None = None,
    *,
    calls_by_model: dict[str, int] | None = None,
    primary_model: str | None = None,
    usage_baseline: Mapping[str, Any] | ResultMessage | None = None,
    end: bool = True,
    **interaction_kwargs: Any,
) -> dict[str, Any] | None:
    """Map a ``ResultMessage`` into an interaction and, by default, emit ``ai_response_received``.

    Uses ``interaction``, else the active one, else creates one from ``interaction_kwargs``
    (``user_id=``, ``feature=``... as for :func:`~rudderstack.ai.start_interaction`).

    Args:
        result: The final ``ResultMessage`` of a run.
        interaction: Interaction to report into.
        calls_by_model: Number of API calls per model, when known (``tracked_query`` counts them).
        primary_model: Model of the main agent. Defaults to the model that cost the most.
        usage_baseline: :func:`usage_snapshot` of the session's previous turn (or that
            ``ResultMessage``). Its usage and cost are subtracted, so the event covers this turn only.
        end: End the interaction. An interaction created here always ends.
        **interaction_kwargs: Used when a new interaction is created.

    Returns:
        The emitted properties, or ``None`` when nothing was emitted.
    """
    return _record_result(
        result,
        interaction,
        calls_by_model=calls_by_model,
        primary_model=primary_model,
        usage_baseline=usage_baseline,
        resumed=False,
        end=end,
        **interaction_kwargs,
    )


def _record_result(
    result: Any,
    interaction: Interaction | None,
    *,
    calls_by_model: dict[str, int] | None,
    primary_model: str | None,
    usage_baseline: Any,
    resumed: bool,
    end: bool,
    turn_calls: Iterable[tuple[str, bool, dict[str, Any]]] = (),
    **interaction_kwargs: Any,
) -> dict[str, Any] | None:
    owned = False
    if interaction is None:
        interaction = current_interaction()
        if interaction is None or interaction.ended:
            interaction = start_interaction(emit_prompt=False, integration=INTEGRATION, **interaction_kwargs)
            owned = True
    interaction.note_integration(INTEGRATION)

    standalone = calls_by_model is None
    calls_by_model = calls_by_model or {}
    seen = set(calls_by_model) | ({primary_model} if primary_model else set())
    # The CLI keys model_usage by alias (claude-haiku-4-5); report the API's model ID seen in
    # assistant messages (claude-haiku-4-5-20251001) instead, so every event names one model.
    model_usage: dict[str, Any] = {
        _api_model_id(alias, seen): usage for alias, usage in (get(result, "model_usage") or {}).items()
    }
    turns = max(_int(get(result, "num_turns")), 1)
    stop_reason = get(result, "stop_reason")
    if not primary_model and model_usage:
        # The model that cost the most is usually the main agent's model.
        primary_model = max(model_usage.items(), key=lambda kv: _number(get(kv[1], "costUSD")))[0]
    total_cost = get(result, "total_cost_usd")
    if usage_baseline is not None:
        base_usage = {
            _api_model_id(a, seen): u for a, u in (get(usage_baseline, "model_usage") or {}).items()
        }
        model_usage = {
            model: delta
            for model, usage in model_usage.items()
            if (delta := _since(usage, base_usage.get(model)))
        }
        base_cost = get(usage_baseline, "total_cost_usd")
        total_cost = (
            None
            if total_cost is None or base_cost is None
            else max(_number(total_cost) - _number(base_cost), 0.0)
        )
    elif resumed:
        # model_usage covers the whole session (models it only restored included): count this turn
        # from its messages. Their output count is the stream-start one, so the main agent's model
        # takes result.usage (this turn's main loop) instead. No cost: registered prices apply.
        rows: dict[str, dict[str, Any]] = {}
        from_result = bool(get(result, "usage")) and any(
            main and model == primary_model for model, main, _ in turn_calls
        )
        if from_result:
            _add_usage(rows.setdefault(str(primary_model), {}), get(result, "usage"))
        for model, main, usage in turn_calls:
            if from_result and main and model == primary_model:
                continue
            row = rows.setdefault(model, {})
            for field in _TOKEN_FIELDS:
                row[field] = row.get(field, 0) + usage[field]
        for model, row in rows.items():
            row["provider"] = get(model_usage.get(model), "provider")
        model_usage = rows
        total_cost = None
    if standalone and primary_model:
        # A standalone result has no per-call detail: num_turns for the main model, 1 for the others.
        calls_by_model = {primary_model: turns}
    if model_usage:
        # The main model's call is recorded last and carries the result's stop reason.
        for model, usage in sorted(model_usage.items(), key=lambda kv: kv[0] == primary_model):
            cache_read = _int(get(usage, "cacheReadInputTokens"))
            cache_write = _int(get(usage, "cacheCreationInputTokens"))
            label = get(usage, "provider")
            interaction.record_call(
                provider=_PROVIDERS.get(label, label or "anthropic"),
                model=model,
                # the SDK's inputTokens excludes cache reads and writes: normalise to the total
                input_tokens=_int(get(usage, "inputTokens")) + cache_read + cache_write,
                output_tokens=_int(get(usage, "outputTokens")),
                cached_input_tokens=cache_read,
                cache_write_tokens=cache_write,
                cost_usd=get(usage, "costUSD"),  # SDK-reported cost wins over registered prices
                call_count=calls_by_model.get(model, 1),
                finish_reason=stop_reason if model == primary_model else None,
            )
    else:
        usage = get(result, "usage") or {}
        cache_read = _int(get(usage, "cache_read_input_tokens"))
        cache_write = _int(get(usage, "cache_creation_input_tokens"))
        interaction.record_call(
            provider="anthropic",
            model=primary_model,
            input_tokens=_int(get(usage, "input_tokens")) + cache_read + cache_write,
            output_tokens=_int(get(usage, "output_tokens")),
            cached_input_tokens=cache_read,
            cache_write_tokens=cache_write,
            cost_usd=total_cost,
            call_count=turns,
            finish_reason=stop_reason,
            usage_known=bool(usage),
        )

    if primary_model:
        label = get(model_usage.get(primary_model), "provider")  # the provider that served it
        interaction.set_primary_model(primary_model, _PROVIDERS.get(label, label or "anthropic"))

    status, error_type = _status(result)
    if not (end or owned):
        if status != "success":
            interaction.note_outcome(status, error_type)  # the caller's end() reports it
        return None
    return interaction.end(
        status=status,
        error_type=error_type,
        response_text=get(result, "result") if status == "success" else None,  # on errors it holds the error
    )


class _Observer:
    """Counts API calls per model and tool calls from the message stream.

    A tool call's duration runs from its ``tool_use`` block to its ``tool_result``: the CLI runs the tool
    in between. Its outcome is the result's ``is_error``.
    """

    def __init__(self, interaction: Interaction) -> None:
        self.interaction = interaction
        self.calls: Counter[str] = Counter()
        self.seen: set[str] = set()
        self.main_model: str | None = None
        self.turn_calls: dict[str, tuple[str, bool, dict[str, Any]]] = {}  # ID -> (model, main loop, usage)
        self.tool_started: dict[str, int] = {}  # tool_use ID -> time.monotonic_ns() it arrived

    def observe(self, message: Any) -> None:
        if isinstance(message, UserMessage):
            # A detached call is still running; its result arrives in a later turn.
            if isinstance(message.content, list) and not (message.tool_use_result or {}).get(
                "detachedToolCall"
            ):
                for block in message.content:
                    if isinstance(block, ToolResultBlock):
                        self._tool_result(block)
            return
        if not isinstance(message, AssistantMessage):
            return
        if message.parent_tool_use_id is None:
            self.main_model = message.model or self.main_model
        message_id = getattr(message, "message_id", None)
        # One API response can arrive as several AssistantMessages (one per content block).
        if message_id and message_id not in self.seen:
            self.seen.add(message_id)
            self.calls[message.model] += 1
            usage: dict[str, Any] = {}
            _add_usage(usage, message.usage)
            self.turn_calls[message_id] = (message.model, message.parent_tool_use_id is None, usage)
        elif message_id in self.turn_calls:
            # Streamed messages carry the stream-start usage: keep the highest output count seen.
            seen = self.turn_calls[message_id][2]
            seen["outputTokens"] = max(seen["outputTokens"], _int(get(message.usage, "output_tokens")))
        for block in message.content:
            # Client tools and server tools (web search, web fetch...) are both tool calls.
            if isinstance(block, ToolUseBlock) or type(block).__name__ == "ServerToolUseBlock":
                tool_call_id = getattr(block, "id", None)
                self.interaction.record_tool_call(
                    tool_call_ids=[tool_call_id],
                    tool_names=[getattr(block, "name", None)],
                    tool_args=[getattr(block, "input", None)],
                )
                if tool_call_id:
                    self.tool_started.setdefault(tool_call_id, time.monotonic_ns())
            elif isinstance(block, TextBlock) and block.text:
                self.interaction.mark_first_token()

    def _tool_result(self, block: ToolResultBlock) -> None:
        started = self.tool_started.pop(block.tool_use_id, None)
        if started is None:  # not a call of this run
            return
        self.interaction.record_tool_result(
            block.tool_use_id,
            error=block.is_error is True,
            duration_ms=(time.monotonic_ns() - started) / 1e6,
            result=block.content,
        )


async def tracked_messages(
    messages: AsyncIterable[Message],
    *,
    analytics: AnalyticsClient | None = None,
    prompt_text: str | None = None,
    input_method: str | None = None,
    user_id: str | None = None,
    anonymous_id: str | None = None,
    conversation_id: str | None = None,
    feature: str | None = None,
    intent: str | None = None,
    trace_id: str | None = None,
    usage_baseline: Mapping[str, Any] | ResultMessage | None = None,
    resumed: bool = False,
) -> AsyncGenerator[Message]:
    """Pass a Claude Agent SDK message stream through unchanged, emitting the spec events.

    Use it with ``ClaudeSDKClient``: ``async for m in tracked_messages(client.receive_response()): ...``.
    Inside an active :func:`~rudderstack.ai.ai_interaction` it reports into it. Otherwise it
    opens its own: ``ai_user_prompt_created`` first, ``ai_response_received`` from the final
    ``ResultMessage``. Keyword arguments other than ``analytics`` apply to an interaction it opens.

    Args:
        messages: The SDK's message stream.
        analytics: RudderStack client.
        prompt_text: The prompt. Sent only with content capture on.
        input_method: How the prompt was entered.
        user_id: RudderStack ``userId``.
        anonymous_id: RudderStack ``anonymousId``.
        conversation_id: Conversation ID.
        feature: AI feature name.
        intent: App-set intent.
        trace_id: Tracing tool ID.
        usage_baseline: :func:`usage_snapshot` of the session's previous turn. Needed from the second
            turn of a ``ClaudeSDKClient`` on, whose usage covers the whole session.
        resumed: The stream continues an earlier session and no baseline is known: the main agent's
            tokens come from ``result.usage`` (this turn only), subagents' from their messages, and
            they are priced with registered prices.

    Yields:
        Every message, unchanged.
    """
    interaction = current_interaction()
    owned = interaction is None or interaction.ended
    if interaction is None or owned:
        interaction = start_interaction(
            prompt_text=prompt_text,
            input_method=input_method,
            feature=feature,
            intent=intent,
            trace_id=trace_id,
            user_id=user_id,
            anonymous_id=anonymous_id,
            conversation_id=conversation_id,
            analytics=analytics,
            integration=INTEGRATION,
        )
    else:
        interaction.note_integration(INTEGRATION)
        interaction.adopt_analytics(analytics)

    observer = _Observer(interaction)
    saw_result = False
    try:
        async for message in messages:
            safe_call(observer.observe, message)
            if isinstance(message, ResultMessage):
                saw_result = True
                safe_call(
                    _record_result,
                    message,
                    interaction,
                    calls_by_model=dict(observer.calls),
                    primary_model=observer.main_model,
                    usage_baseline=usage_baseline,
                    resumed=resumed,
                    end=owned,
                    turn_calls=list(observer.turn_calls.values()),
                )
            yield message
    except GeneratorExit:
        if not saw_result:
            _finish(interaction, owned, "cancelled", "cancelled")
        closer = getattr(messages, "aclose", None)
        if closer is not None:
            await closer()
        raise
    except BaseException as exc:
        if not saw_result:
            _finish(interaction, owned, status_for_exception(exc), error_type_for_exception(exc))
        raise
    if not saw_result:  # the stream ended without a result (CLI exited early)
        _finish(interaction, owned, "error", "no_result")


def _finish(interaction: Interaction, owned: bool, status: ResponseStatus, error_type: str) -> None:
    """End an interaction we opened, or leave the outcome for the caller who owns it."""
    if owned:
        interaction.end(status=status, error_type=error_type)
    else:
        interaction.note_outcome(status, error_type)


async def tracked_query(
    *,
    prompt: str | AsyncIterable[dict[str, Any]],
    options: ClaudeAgentOptions | None = None,
    transport: Any = None,
    analytics: AnalyticsClient | None = None,
    input_method: str | None = None,
    user_id: str | None = None,
    anonymous_id: str | None = None,
    conversation_id: str | None = None,
    feature: str | None = None,
    intent: str | None = None,
    trace_id: str | None = None,
    usage_baseline: Mapping[str, Any] | ResultMessage | None = None,
) -> AsyncGenerator[Message]:
    """Drop-in for ``claude_agent_sdk.query()`` that also emits the spec events.

    Yields the same messages as ``query()``. See :func:`tracked_messages` for how the
    interaction is chosen; a string ``prompt`` is used as ``prompt_text``.

    Args:
        prompt: As for ``query()``.
        options: As for ``query()``.
        transport: As for ``query()``.
        analytics: RudderStack client.
        input_method: How the prompt was entered.
        user_id: RudderStack ``userId``.
        anonymous_id: RudderStack ``anonymousId``.
        conversation_id: Conversation ID.
        feature: AI feature name.
        intent: App-set intent.
        trace_id: Tracing tool ID.
        usage_baseline: :func:`usage_snapshot` of the session's previous turn, when ``options.resume``
            continues a session. Without it, the turn's tokens are counted from the turn itself.

    Yields:
        Every message from ``query()``, unchanged.
    """
    stream = query(prompt=prompt, options=options, transport=transport)
    tracked = tracked_messages(
        stream,
        analytics=analytics,
        prompt_text=prompt if isinstance(prompt, str) else None,
        input_method=input_method,
        user_id=user_id,
        anonymous_id=anonymous_id,
        conversation_id=conversation_id,
        feature=feature,
        intent=intent,
        trace_id=trace_id,
        usage_baseline=usage_baseline,
        resumed=bool(options and (options.resume or options.continue_conversation)),
    )
    # aclosing: an early `break` by the caller closes the tracker (cancelled) and the CLI stream.
    async with contextlib.aclosing(tracked) as messages:
        async for message in messages:
            yield message
