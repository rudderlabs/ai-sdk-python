"""Anthropic integration: wrap an ``anthropic.Anthropic`` / ``anthropic.AsyncAnthropic`` client.

Example:
    >>> from anthropic import Anthropic
    >>> from rudderstack.ai.anthropic import wrap_anthropic
    >>> client = wrap_anthropic(Anthropic(), analytics=rudder_client)  # doctest: +SKIP

Tracked: ``messages.create`` (incl. ``stream=True``), ``messages.parse``, the
``messages.stream()`` helper, and the same three under ``beta.messages``, plus every model call
of ``beta.messages.tool_runner()``; sync and async.

Token normalisation (spec v0.4): Anthropic reports cache reads and writes separately
from ``input_tokens``. Events report ``input_tokens`` as the total (uncached + cache
read + cache write) so totals mean the same for every provider; cache reads are also
counted in ``cached_input_tokens``.
"""

from __future__ import annotations

import copy
import functools
from collections.abc import Callable
from typing import Any, cast

from ._call_content import (
    Projection,
    blob_part,
    file_ref_part,
    messages,
    other_part,
    reasoning_part,
    response_of,
    text_part,
    tool_call_part,
    tool_calls,
    tool_response_part,
    uri_part,
)
from ._call_content import (
    message as genai_message,
)
from ._core import AnalyticsClient, Interaction, safe_call
from ._intercept import (
    BaseStreamObserver,
    build_interceptor,
    build_stream_helper_interceptor,
    get,
    parse_arguments,
    request_input,
    shown_arguments,
    shown_child,
    tool_result_value,
)
from ._proxy import ClientProxy, Interceptor, Path
from ._tool_results import tool_result_outcome

__all__ = ["wrap_anthropic"]

# Every tool the model invoked: client, server (web search, code execution) and MCP connector tools.
_TOOL_BLOCKS = frozenset({"tool_use", "server_tool_use", "mcp_tool_use"})

INTEGRATION = "anthropic"


def _normalise_usage(usage: Any) -> tuple[int, int, int]:
    uncached = get(usage, "input_tokens", 0) or 0
    cache_read = get(usage, "cache_read_input_tokens", 0) or 0
    cache_write = get(usage, "cache_creation_input_tokens", 0) or 0
    return uncached + cache_read + cache_write, cache_read, cache_write


def _write_1h(usage: Any) -> int:
    """One-hour cache writes, priced at their own rate (``cache_write_1h_per_mtok``)."""
    return get(get(usage, "cache_creation"), "ephemeral_1h_input_tokens", 0) or 0


def _tier(usage: Any) -> str | None:
    """``usage.service_tier``; fast mode is reported in ``usage.speed``."""
    return "fast" if get(usage, "speed") == "fast" else get(usage, "service_tier")


def server_tool_calls(usage: Any) -> dict[str, int] | None:
    """``usage.server_tool_use`` counts by kind: ``web_search_requests`` becomes ``web_search``."""
    found = get(usage, "server_tool_use")
    counts = found if isinstance(found, dict) else getattr(found, "__dict__", None) or {}
    out = {
        str(key).removesuffix("_requests"): int(n)
        for key, n in counts.items()
        if str(key).endswith("_requests") and isinstance(n, int | float) and not isinstance(n, bool) and n > 0
    }
    return out or None


def _thinking_tokens(usage: Any) -> int | None:
    """Extended thinking: the thinking part of ``output_tokens``."""
    value = get(get(usage, "output_tokens_details"), "thinking_tokens")
    return value if isinstance(value, int) else None


def _mcp_server(block: Any) -> str | None:
    """An MCP server label when Anthropic exposes one separately from the tool name."""
    if get(block, "type") != "mcp_tool_use":
        return None
    value = get(block, "server_name")
    return value if isinstance(value, str) else None


def _source_part(modality: str, block: Any) -> list[dict[str, Any]]:
    """An image or document block: inline data keeps its kind only."""
    source = get(block, "source")
    kind = get(source, "type")
    if kind == "url":
        return uri_part(modality, get(source, "url"), get(source, "media_type"))
    if kind == "file":
        return file_ref_part(modality, get(source, "file_id"), get(source, "media_type"))
    if kind == "text":
        return text_part(get(source, "data"))
    if kind == "content":
        inner = get(source, "content")
        return [p for b in inner for p in _block_parts(b)] if isinstance(inner, list) else []
    if kind == "base64":
        return [blob_part(modality, get(source, "media_type"))]
    return other_part(get(block, "type"))


def _block_parts(block: Any) -> list[dict[str, Any]]:
    """One content block as parts; ``tool_result`` blocks are split out by the caller."""
    kind = get(block, "type")
    if kind == "text":
        return text_part(get(block, "text"))
    if kind == "thinking":
        return reasoning_part(get(block, "thinking"))
    if kind in ("image", "document"):
        return _source_part(kind, block)
    if kind in _TOOL_BLOCKS:
        return tool_call_part(get(block, "id"), get(block, "name"), get(block, "input"))
    return other_part(kind)


def _tool_result_response(content: Any) -> Any:
    """A ``tool_result`` content: text as a string, anything else as its parts."""
    if not isinstance(content, list):
        return content
    return response_of([part for block in content for part in _block_parts(block)])


def _input_messages(params: dict[str, Any]) -> list[dict[str, Any]]:
    """A request's ``system`` and ``messages`` as GenAI messages; a ``tool_result`` is a ``tool`` message."""
    system = params.get("system")
    if isinstance(system, str):
        system_parts = text_part(system)
    elif isinstance(system, list):
        system_parts = [part for block in system for part in _block_parts(block)]
    else:
        system_parts = []
    out = [genai_message("system", system_parts)]
    for m in params.get("messages") or []:
        role = str(get(m, "role"))
        content = get(m, "content")
        if isinstance(content, str):
            out.append(genai_message(role, text_part(content)))
            continue
        parts: list[dict[str, Any]] = []
        for block in content if isinstance(content, list) else []:
            if get(block, "type") != "tool_result":
                parts += _block_parts(block)
                continue
            out.append(genai_message(role, parts))
            parts = []
            out.append(
                genai_message(
                    "tool",
                    [
                        tool_response_part(
                            get(block, "tool_use_id"), _tool_result_response(get(block, "content"))
                        )
                    ],
                )
            )
        out.append(genai_message(role, parts))
    return messages(out)


def _record_message(provider: str) -> Any:
    def on_response(
        interaction: Interaction,
        message: Any,
        requested_model: str | None,
        started_ns: int | None = None,
        request: Any = None,
    ) -> None:
        usage = get(message, "usage")
        total_in, cache_read, cache_write = _normalise_usage(usage)
        content = get(message, "content") or []
        tool_uses = [block for block in content if get(block, "type") in _TOOL_BLOCKS]
        text = "".join(get(b, "text") or "" for b in content if get(b, "type") == "text")
        interaction._note_answer(text)
        captured: dict[str, Any] = {}
        if interaction.captures_wrapper_content or interaction._wants_text:
            captured = {
                "input_messages": request_input(interaction, _input_messages, request)
                if isinstance(request, dict)
                else None,
                "output_text": Projection(
                    message,
                    lambda m: (
                        "".join(
                            get(b, "text") or "" for b in get(m, "content") or [] if get(b, "type") == "text"
                        )
                        or None
                    ),
                ),
                "output_tool_calls": Projection(
                    message,
                    lambda m: tool_calls(
                        [
                            {"name": get(b, "name"), "args": get(b, "input")}
                            for b in get(m, "content") or []
                            if get(b, "type") in _TOOL_BLOCKS
                        ]
                    ),
                ),
            }
        interaction.record_call(
            provider=provider,
            model=get(message, "model") or requested_model,
            requested_model=requested_model,
            input_tokens=total_in,
            output_tokens=get(usage, "output_tokens", 0) or 0,
            reasoning_tokens=_thinking_tokens(usage),
            cached_input_tokens=cache_read,
            cache_write_tokens=cache_write,
            cache_write_1h_tokens=_write_1h(usage),
            response_id=get(message, "id"),
            finish_reason=get(message, "stop_reason"),
            usage_known=usage is not None,
            started_ns=started_ns,
            service_tier=_tier(usage),
            server_tool_calls=server_tool_calls(usage),
            **captured,
        )
        if tool_uses:
            interaction.record_tool_call(
                tool_call_ids=[get(block, "id") for block in tool_uses],
                tool_names=[get(block, "name") for block in tool_uses],
                tool_args=[get(block, "input") for block in tool_uses],
                _capture_args=[
                    Projection(message, functools.partial(_shown_tool_input, block, position))
                    for position, block in enumerate(tool_uses)
                ],
                mcp_servers=[_mcp_server(block) for block in tool_uses],
            )

    return on_response


def _shown_tool_input(block: Any, position: int, message: Any) -> Any:
    """``block``'s input as the message's serializers show it; ``None`` for a block left out."""
    shown = [b for b in get(message, "content") or [] if get(b, "type") in _TOOL_BLOCKS]
    return get(shown_child(shown, block, position, lambda b: get(b, "id")), "input")


def _record_tool_results(interaction: Interaction, kwargs: dict[str, Any]) -> None:
    """Outcomes of this interaction's tool calls, from the results the next request sends back."""
    for message in kwargs.get("messages") or []:
        content = get(message, "content")
        if not isinstance(content, list):
            continue
        for block in content:
            if get(block, "type") == "tool_result" and get(block, "tool_use_id"):
                # Results of an earlier turn's calls are ignored: no call of this interaction has their ID.
                result: dict[str, Any] = {}
                missing = object()
                content = get(block, "content", missing)
                if content is not missing:
                    result["result"] = tool_result_value(content)
                interaction.record_tool_result(
                    get(block, "tool_use_id"),
                    _capture_result=Projection(
                        block, lambda b: tool_result_value(get(b, "content")), fallback=result.get("result")
                    ),
                    **tool_result_outcome(
                        result_parsed=True,
                        error=get(block, "is_error") is True,
                        **result,
                    ),
                )


class _MessagesStreamObserver(BaseStreamObserver):
    def __init__(
        self, interaction: Interaction, ephemeral: bool, model: str | None, provider: str, request: Any = None
    ) -> None:
        super().__init__(interaction, ephemeral, model, provider)
        self.input_messages = request_input(interaction, _input_messages, request or {})
        self.uncached_input = 0
        self.cache_write_1h = 0
        self.stopped = False
        self.input_json: dict[Any, list[str]] = {}  # content block index -> streamed tool input
        self.shown_json: dict[Any, list[str]] = {}  # the same, as the delta's serializer shows it
        self.tool_positions: dict[Any, int] = {}  # content block index -> position in tool_call_ids

    def _update_usage(self, usage: Any) -> None:
        # message_delta may omit fields or send null: only overwrite what is reported
        # (values are cumulative), so cache counts from message_start survive.
        value = get(usage, "input_tokens")
        if value is not None:
            self.uncached_input = value
        value = get(usage, "cache_read_input_tokens")
        if value is not None:
            self.cached_input_tokens = value
        value = get(usage, "cache_creation_input_tokens")
        if value is not None:
            self.cache_write_tokens = value
        value = get(usage, "output_tokens")
        if value is not None:
            self.output_tokens = value
        if get(usage, "cache_creation") is not None:
            self.cache_write_1h = _write_1h(usage)
        self.service_tier = _tier(usage) or self.service_tier
        self.server_tool_calls = server_tool_calls(usage) or self.server_tool_calls
        thinking = _thinking_tokens(usage)
        if thinking is not None:
            self.reasoning_tokens = thinking
        self.input_tokens = self.uncached_input + self.cached_input_tokens + self.cache_write_tokens

    def on_chunk(self, chunk: Any) -> bool:
        kind = get(chunk, "type")
        if kind == "message_start":
            message = get(chunk, "message")
            self.model = get(message, "model") or self.model
            self.response_id = get(message, "id")
            usage = get(message, "usage")
            if usage is not None:
                self._update_usage(usage)
        elif kind == "content_block_start":
            block = get(chunk, "content_block")
            if get(block, "type") in _TOOL_BLOCKS:
                self.tool_positions[get(chunk, "index")] = len(self.tool_call_ids)
                self.tool_call_ids.append(get(block, "id"))
                self.tool_names.append(get(block, "name"))
                self.tool_args.append(get(block, "input"))
                self.tool_shown[len(self.tool_args) - 1] = get(self.shown(block), "input")
                self.mcp_servers.append(_mcp_server(block))
        elif kind == "content_block_delta":
            self.note_first_token()
            delta = get(chunk, "delta")
            if get(delta, "type") == "text_delta":
                self.add_text(get(self.shown(delta), "text"))
            elif get(delta, "type") == "input_json_delta":
                self.input_json.setdefault(get(chunk, "index"), []).append(get(delta, "partial_json") or "")
                self.shown_json.setdefault(get(chunk, "index"), []).append(
                    get(self.shown(delta), "partial_json") or ""
                )
        elif kind == "message_delta":
            usage = get(chunk, "usage")
            if usage is not None:
                self._update_usage(usage)
            self.finish_reason = get(get(chunk, "delta"), "stop_reason") or self.finish_reason
        elif kind == "message_stop":
            self.stopped = True
        return True

    def finish(self, status: str | None, exc: BaseException | None) -> None:
        for index, parts in self.input_json.items():
            if index in self.tool_positions and "".join(parts):
                self.tool_args[self.tool_positions[index]] = parse_arguments("".join(parts))
                self.tool_shown[self.tool_positions[index]] = shown_arguments(
                    self.shown_json.get(index, parts)
                )
        if status is None and not self.stopped:
            # The stream ended cleanly but without message_stop: a truncated response.
            self.interaction.record_call(
                provider=self.provider,
                model=self.model,
                requested_model=self.requested_model,
                input_tokens=self.input_tokens or 0,
                output_tokens=self.output_tokens or 0,
                reasoning_tokens=self.reasoning_tokens,
                cached_input_tokens=self.cached_input_tokens,
                cache_write_tokens=self.cache_write_tokens,
                cache_write_1h_tokens=self.cache_write_1h,
                response_id=self.response_id,
                error_type="api_error",
                usage_known=False,
                started_ns=self.started_ns,
                input_messages=self.input_messages,
                output_text="".join(self.text_parts) or None,
                output_tool_calls=self.output_tool_calls(),
            )
            if self.tool_call_ids:
                self.interaction.record_tool_call(
                    tool_call_ids=self.tool_call_ids,
                    tool_names=self.tool_names,
                    tool_args=self.tool_args,
                    _capture_args=self.capture_args(),
                    mcp_servers=self.mcp_servers,
                )
            if self.ephemeral:
                self.interaction.end()
            return
        super().finish(status, exc)


def _observer(provider: str) -> Any:
    def make(
        interaction: Interaction, ephemeral: bool, model: str | None, _state: Any, _request: Any = None
    ) -> _MessagesStreamObserver:
        return _MessagesStreamObserver(interaction, ephemeral, model, provider, _request)

    return make


def _tool_runner(interceptors: dict[Path, Interceptor]) -> Interceptor:
    """``beta.messages.tool_runner`` on the wrapped client, so each of the runner's model calls is tracked.

    The runner calls ``parse`` / ``stream`` on the client its resource holds, not through the proxy.
    """

    def interceptor(original: Callable[..., Any]) -> Callable[..., Any]:
        def tracked_resource() -> Any:
            resource = original.__self__  # type: ignore[attr-defined]
            shim = copy.copy(resource)
            shim._client = ClientProxy(resource._client, interceptors)
            return shim

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            shim = safe_call(tracked_resource)
            if shim is None:
                return original(*args, **kwargs)
            return type(shim).tool_runner(shim, *args, **kwargs)

        wrapper.__wrapped__ = original  # type: ignore[attr-defined]
        wrapper.__doc__ = original.__doc__
        return wrapper

    return interceptor


def _spans_enabled() -> bool:
    from ._core import _config

    return _config.emit_spans


def wrap_anthropic[ClientT](
    client: ClientT,
    *,
    analytics: AnalyticsClient | None = None,
    provider: str = "anthropic",
    call_purpose: str | None = None,
    fallback_used: bool | None = None,
    byok: bool | None = None,
) -> ClientT:
    """Return a proxy of ``client`` that reports every Messages API call to RudderStack.

    The original client is untouched (``proxy.unwrapped`` returns it), and the proxy keeps
    the client's type for editors and type checkers. ``with_options()`` and ``copy()``
    return instrumented clients too.

    Args:
        call_purpose: App-set purpose of calls; included in usage grouping.
        fallback_used: Whether the app selected a fallback model or provider.
        byok: Whether calls use the end customer's provider key.
        client: An ``anthropic.Anthropic`` or ``AsyncAnthropic`` (also Bedrock, Vertex, Foundry clients).
        analytics: RudderStack client for these calls. Used when neither the interaction
            nor :func:`~rudderstack.ai.ai_context` sets one; falls back to
            :func:`~rudderstack.ai.configure`.
        provider: ``primary_provider`` label, e.g. ``aws.bedrock`` for ``AnthropicBedrock``.

    Returns:
        The instrumented client.
    """
    on_response = _record_message(provider)
    make_observer = _observer(provider)
    interceptors: dict[Path, Interceptor] = {}
    for prefix in (("messages",), ("beta", "messages")):
        for method in ("create", "parse"):
            interceptors[(*prefix, method)] = build_interceptor(
                provider=provider,
                integration=INTEGRATION,
                analytics=analytics,
                on_response=on_response,
                make_observer=make_observer,
                on_request=_record_tool_results,
                input_messages=_input_messages,
            )
        for method in ("create", "parse"):
            interceptors[(*prefix, "with_raw_response", method)] = build_interceptor(
                provider=provider,
                integration=INTEGRATION,
                analytics=analytics,
                on_response=lambda *args: None,
                make_observer=make_observer,
                input_messages=_input_messages,
                on_request=_record_tool_results,
                raw_response=True,
                untracked=lambda kwargs: kwargs.get("stream") is True or not _spans_enabled(),
            )
        interceptors[(*prefix, "stream")] = build_stream_helper_interceptor(
            provider=provider,
            integration=INTEGRATION,
            analytics=analytics,
            make_observer=make_observer,
            on_request=_record_tool_results,
            input_messages=_input_messages,
        )
    interceptors[("beta", "messages", "tool_runner")] = _tool_runner(interceptors)
    from ._intercept import build_raw_streaming_interceptor

    for raw_prefix in (("messages",), ("beta", "messages")):
        for method in ("create", "parse"):
            interceptors[(*raw_prefix, "with_streaming_response", method)] = build_raw_streaming_interceptor(
                provider=provider,
                integration=INTEGRATION,
                analytics=analytics,
            )

    from ._intercept import scoped_interceptor

    details = {"call_purpose": call_purpose, "fallback_used": fallback_used, "byok": byok}
    interceptors.update(
        {path: scoped_interceptor(interceptor, details) for path, interceptor in interceptors.items()}
    )
    return cast(ClientT, ClientProxy(client, interceptors))
