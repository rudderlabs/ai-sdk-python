"""Amazon Bedrock Converse integration for boto3 ``bedrock-runtime`` clients.

The module does not import boto3, so the optional dependency is needed only by apps
that create a real client. Both ``converse`` and ``converse_stream`` are tracked.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, cast

from ._core import AnalyticsClient, Interaction, resolve_interaction_for_call, safe_call
from ._intercept import (
    BaseStreamObserver,
    get,
    guarded_stream,
    parse_arguments,
    record_error,
    tool_result_value,
    wrap_stream,
)
from ._proxy import ClientProxy, Interceptor, Path

__all__ = ["wrap_bedrock"]

PROVIDER = "aws.bedrock"
INTEGRATION = "bedrock"

# Converse stopReason -> spec finish_reason; other values pass through unchanged.
_FINISH_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "tool_use": "tool_calls",
    "max_tokens": "length",
    "guardrail_intervened": "content_filter",
    "content_filtered": "content_filter",
}


class _StreamIncomplete(Exception):
    """A Converse stream that ended without ``messageStop``: recorded as ``api_error``."""


def _finish_reason(stop_reason: Any) -> Any:
    return _FINISH_REASONS.get(stop_reason, stop_reason)


def _normalise_usage(usage: Any) -> tuple[int, int, int, int]:
    # AWS inputTokens excludes cache reads and writes; spec input_tokens includes them.
    uncached = get(usage, "inputTokens", 0) or 0
    cache_read = get(usage, "cacheReadInputTokens", 0) or 0
    cache_write = get(usage, "cacheWriteInputTokens", 0) or 0
    output = get(usage, "outputTokens", 0) or 0
    return uncached + cache_read + cache_write, output, cache_read, cache_write


def _tool_result_content(content: Any) -> Any:
    """Convert Bedrock's text/json result blocks to the value tool rules receive."""
    if isinstance(content, list) and len(content) == 1:
        block = content[0]
        if get(block, "json") is not None:
            return get(block, "json")
        if get(block, "text") is not None:
            return parse_arguments(get(block, "text"))
    return tool_result_value(content)


def _record_tool_results(interaction: Interaction, kwargs: dict[str, Any]) -> None:
    for message in kwargs.get("messages") or []:
        for block in get(message, "content", []) or []:
            result = get(block, "toolResult")
            if result is not None and get(result, "toolUseId"):
                interaction.record_tool_result(
                    get(result, "toolUseId"),
                    error=get(result, "status") == "error",
                    result=_tool_result_content(get(result, "content")),
                )


def _response_id(response: Any) -> str | None:
    value = get(get(response, "ResponseMetadata"), "RequestId")
    return value if isinstance(value, str) else None


def _record_response(interaction: Interaction, response: Any, model: str | None, started_ns: int) -> None:
    usage = get(response, "usage")
    input_tokens, output_tokens, cache_read, cache_write = _normalise_usage(usage)
    content = get(get(get(response, "output"), "message"), "content", []) or []
    tools = [get(block, "toolUse") for block in content if get(block, "toolUse") is not None]
    interaction._note_answer("".join(get(block, "text") or "" for block in content))
    interaction.record_call(
        provider=PROVIDER,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=cache_read,
        cache_write_tokens=cache_write,
        response_id=_response_id(response),
        finish_reason=_finish_reason(get(response, "stopReason")),
        usage_known=usage is not None,
        started_ns=started_ns,
    )
    if tools:
        interaction.record_tool_call(
            tool_call_ids=[get(tool, "toolUseId") for tool in tools],
            tool_names=[get(tool, "name") for tool in tools],
            tool_args=[get(tool, "input") for tool in tools],
        )


class _ConverseStreamObserver(BaseStreamObserver):
    def __init__(self, interaction: Interaction, ephemeral: bool, model: str | None) -> None:
        super().__init__(interaction, ephemeral, model, PROVIDER)
        self.input_json: dict[Any, list[str]] = {}
        self.tool_positions: dict[Any, int] = {}
        self.stopped = False

    def on_chunk(self, chunk: Any) -> bool:
        start_event = get(chunk, "contentBlockStart")
        tool = get(get(start_event, "start"), "toolUse")
        if tool is not None:
            self.tool_positions[get(start_event, "contentBlockIndex")] = len(self.tool_call_ids)
            self.tool_call_ids.append(get(tool, "toolUseId"))
            self.tool_names.append(get(tool, "name"))
            self.tool_args.append(None)
        delta_event = get(chunk, "contentBlockDelta")
        if delta_event is not None:
            self.note_first_token()
            delta = get(delta_event, "delta")
            if get(delta, "text") is not None:
                self.add_text(get(delta, "text"))
            tool_delta = get(delta, "toolUse")
            if tool_delta is not None:
                index = get(delta_event, "contentBlockIndex")
                self.input_json.setdefault(index, []).append(get(tool_delta, "input") or "")
        stop = get(chunk, "messageStop")
        if stop is not None:
            self.stopped = True
            self.finish_reason = _finish_reason(get(stop, "stopReason"))
        usage = get(get(chunk, "metadata"), "usage")
        if usage is not None:
            (
                self.input_tokens,
                self.output_tokens,
                self.cached_input_tokens,
                self.cache_write_tokens,
            ) = _normalise_usage(usage)
        return True

    def finish(self, status: str | None, exc: BaseException | None) -> None:
        for index, parts in self.input_json.items():
            if index in self.tool_positions and "".join(parts):
                self.tool_args[self.tool_positions[index]] = parse_arguments("".join(parts))
        if status is None and not self.stopped:
            status, exc = "error", _StreamIncomplete("Converse stream ended without messageStop")
        super().finish(status, exc)


def _interceptor(analytics: AnalyticsClient | None, *, stream: bool) -> Interceptor:
    def interceptor(original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            resolved = safe_call(resolve_interaction_for_call, analytics, INTEGRATION)
            interaction, ephemeral = resolved if resolved else (None, False)
            if interaction is not None:
                safe_call(interaction._note_request, kwargs.get("messages"))
                safe_call(_record_tool_results, interaction, kwargs)
            model = kwargs.get("modelId")
            started = time.time_ns()
            try:
                response = original(*args, **kwargs)
            except BaseException as exc:
                record_error(interaction, ephemeral, PROVIDER, model, exc, started)
                raise
            if interaction is None:
                return response
            if not stream:
                safe_call(_record_response, interaction, response, model, started)
                if ephemeral:
                    safe_call(interaction.end)
                return response
            if not isinstance(response, dict) or "stream" not in response:
                return response

            def observed() -> Any:
                observer = _ConverseStreamObserver(interaction, ephemeral, model)
                observer.started_ns = started
                observer.response_id = _response_id(response)
                return {
                    **response,
                    "stream": wrap_stream(response["stream"], observer, interaction, ephemeral),
                }

            return guarded_stream(observed, response, interaction, ephemeral)

        wrapper.__wrapped__ = original  # type: ignore[attr-defined]
        wrapper.__doc__ = original.__doc__
        return wrapper

    return interceptor


def wrap_bedrock[ClientT](
    client: ClientT,
    *,
    analytics: AnalyticsClient | None = None,
    call_purpose: str | None = None,
    fallback_used: bool | None = None,
    byok: bool | None = None,
) -> ClientT:
    """Return a proxy that tracks a boto3 Bedrock Runtime client's Converse calls.

    The original client is untouched and available as ``proxy.unwrapped``. No boto3
    symbols are imported, keeping Bedrock an optional exact-pinned extra.
    """
    interceptors: dict[Path, Interceptor] = {
        ("converse",): _interceptor(analytics, stream=False),
        ("converse_stream",): _interceptor(analytics, stream=True),
    }
    from ._intercept import scoped_interceptor

    details = {"call_purpose": call_purpose, "fallback_used": fallback_used, "byok": byok}
    interceptors = {
        path: scoped_interceptor(interceptor, details) for path, interceptor in interceptors.items()
    }
    return cast(ClientT, ClientProxy(client, interceptors))
