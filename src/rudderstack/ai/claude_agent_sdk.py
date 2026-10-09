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

Anthropic documents ``total_cost_usd`` / ``model_usage`` as accurate for tracking, but
points to its Usage and Cost API for invoice reconciliation.
"""

from __future__ import annotations

import contextlib
import math
import re
from collections import Counter
from collections.abc import AsyncGenerator, AsyncIterable
from typing import Any

from claude_agent_sdk import AssistantMessage, ResultMessage, query
from claude_agent_sdk.types import ClaudeAgentOptions, Message, TextBlock, ToolUseBlock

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

__all__ = ["record_claude_result", "tracked_messages", "tracked_query"]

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
        end: End the interaction. An interaction created here always ends.
        **interaction_kwargs: Used when a new interaction is created.

    Returns:
        The emitted properties, or ``None`` when nothing was emitted.
    """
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
            cost_usd=get(result, "total_cost_usd"),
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
    """Counts API calls per model and tool calls from the message stream."""

    def __init__(self, interaction: Interaction) -> None:
        self.interaction = interaction
        self.calls: Counter[str] = Counter()
        self.seen: set[str] = set()
        self.main_model: str | None = None

    def observe(self, message: Any) -> None:
        if not isinstance(message, AssistantMessage):
            return
        if message.parent_tool_use_id is None:
            self.main_model = message.model or self.main_model
        message_id = getattr(message, "message_id", None)
        # One API response can arrive as several AssistantMessages (one per content block).
        if message_id and message_id not in self.seen:
            self.seen.add(message_id)
            self.calls[message.model] += 1
        for block in message.content:
            # Client tools and server tools (web search, web fetch...) are both tool calls.
            if isinstance(block, ToolUseBlock) or type(block).__name__ == "ServerToolUseBlock":
                self.interaction.record_tool_call(tool_call_ids=[getattr(block, "id", None)])
            elif isinstance(block, TextBlock) and block.text:
                self.interaction.mark_first_token()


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
                    record_claude_result,
                    message,
                    interaction,
                    calls_by_model=dict(observer.calls),
                    primary_model=observer.main_model,
                    end=owned,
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
    )
    # aclosing: an early `break` by the caller closes the tracker (cancelled) and the CLI stream.
    async with contextlib.aclosing(tracked) as messages:
        async for message in messages:
            yield message
