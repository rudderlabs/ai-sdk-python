"""Amazon Bedrock Converse integration for boto3 ``bedrock-runtime`` clients.

Tracks ``converse`` and ``converse_stream`` without importing boto3; real clients require boto3.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import time
from collections.abc import Callable
from typing import Any, cast

from ._call_content import (
    Projection,
    _Pass,
    blob_part,
    capture_value,
    messages,
    other_part,
    reasoning_part,
    release_call_capture,
    response_of,
    text_part,
    tool_call_part,
    tool_calls,
    tool_response_part,
    uri_part,
)
from ._call_content import message as genai_message
from ._core import (
    AnalyticsClient,
    Interaction,
    _call_details,
    resolve_interaction_for_call,
    safe_call,
)
from ._intercept import (
    BaseStreamObserver,
    get,
    guarded_stream,
    parse_arguments,
    record_error,
    shown_arguments,
    shown_child,
    tool_result_value,
    wrap_stream,
)
from ._proxy import ClientProxy, Interceptor, Path
from ._span import begin_wrapper, finish_wrapper, wrapper_details
from ._tool_results import parse_tool_output, tool_result_outcome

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
            return parse_tool_output(get(block, "text"))
    return tool_result_value(content)


def _media_part(modality: str, block: Any, mime_type: str | None = None) -> list[dict[str, Any]]:
    """An image, video or document block: its S3 location as a URI, inline bytes as a bare blob."""
    s3 = get(get(block, "source"), "s3Location")
    return (
        uri_part(modality, get(s3, "uri"), mime_type) if s3 is not None else [blob_part(modality, mime_type)]
    )


def _tool_result_response(content: Any) -> Any:
    """A ``toolResult`` content as sent: one ``json`` block is its value, text only a string, else parts."""
    if not isinstance(content, list):
        return content
    if len(content) == 1 and isinstance(content[0], dict) and "json" in content[0]:
        return content[0]["json"]
    return response_of(
        [
            p
            for b in content
            for p in (
                [{"type": "json", "content": b["json"]}]
                if isinstance(b, dict) and "json" in b
                else _block_parts(b)[0]
            )
        ]
    )


def _block_parts(block: Any) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """One Converse content block as GenAI parts, or a tool result to send as its own message."""
    if not isinstance(block, dict):
        return [], None
    if isinstance(get(block, "text"), str):
        return text_part(get(block, "text")), None
    if (tool := get(block, "toolUse")) is not None:
        return tool_call_part(get(tool, "toolUseId"), get(tool, "name"), get(tool, "input")), None
    if (result := get(block, "toolResult")) is not None:
        return [], tool_response_part(get(result, "toolUseId"), _tool_result_response(get(result, "content")))
    if (reasoning := get(block, "reasoningContent")) is not None:
        text = get(get(reasoning, "reasoningText"), "text")
        return (
            reasoning_part(text)
            if get(reasoning, "reasoningText") is not None
            else other_part("reasoningContent")
        ), None
    if (image := get(block, "image")) is not None:
        fmt = get(image, "format")
        return _media_part("image", image, f"image/{fmt}" if fmt else None), None
    if (video := get(block, "video")) is not None:
        return _media_part("video", video), None
    if (document := get(block, "document")) is not None:
        return _media_part("document", document), None
    return other_part(next(iter(block), None)), None


def _content_messages(role: str, content: Any) -> list[dict[str, Any]]:
    """Content blocks as messages: a tool result is its own ``tool`` message, in order."""
    if not isinstance(content, list):
        return []
    out: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal current
        if current:
            out.append(genai_message(role, current))
        current = []

    for block in content:
        parts, response = _block_parts(block)
        if response is not None:
            flush()
            out.append(genai_message("tool", [response]))
        else:
            current.extend(parts)
    flush()
    return out


def _input_messages(kwargs: dict[str, Any]) -> list[dict[str, Any]]:
    """The conversation Converse was sent: system blocks first, then every message."""
    system = kwargs.get("system")
    lead = (
        genai_message("system", [p for b in system for p in _block_parts(b)[0]])
        if isinstance(system, list)
        else None
    )
    turns = [
        m
        for turn in kwargs.get("messages") or []
        for m in _content_messages(
            "assistant" if get(turn, "role") == "assistant" else "user", get(turn, "content")
        )
    ]
    return messages([lead, *turns])


def _record_tool_results(interaction: Interaction, kwargs: dict[str, Any]) -> None:
    for message in kwargs.get("messages") or []:
        for block in get(message, "content", []) or []:
            result = get(block, "toolResult")
            if result is not None and get(result, "toolUseId"):
                output = _tool_result_content(get(result, "content"))
                interaction.record_tool_result(
                    get(result, "toolUseId"),
                    _capture_result=Projection(
                        result, lambda r: _tool_result_content(get(r, "content")), fallback=output
                    ),
                    **tool_result_outcome(
                        result_parsed=True,
                        error=get(result, "status") == "error",
                        result=output,
                    ),
                )


def _response_id(response: Any) -> str | None:
    value = get(get(response, "ResponseMetadata"), "RequestId")
    return value if isinstance(value, str) else None


def _shown_tool_input(tool: Any, position: int, blocks: Any) -> Any:
    """``tool``'s input as its content block's serializers show it; ``None`` for a block left out."""
    shown = [t for b in blocks or [] if (t := get(b, "toolUse")) is not None]
    return get(shown_child(shown, tool, position, lambda t: get(t, "toolUseId")), "input")


def _record_response(interaction: Interaction, response: Any, model: str | None, started_ns: int) -> None:
    usage = get(response, "usage")
    input_tokens, output_tokens, cache_read, cache_write = _normalise_usage(usage)
    content = get(get(get(response, "output"), "message"), "content", []) or []
    tools = [get(block, "toolUse") for block in content if get(block, "toolUse") is not None]
    interaction._note_answer("".join(get(block, "text") or "" for block in content))
    interaction.record_call(
        output_text=Projection(content, lambda blocks: "".join(get(b, "text") or "" for b in blocks) or None),
        output_tool_calls=Projection(
            content,
            lambda blocks: tool_calls(
                [
                    {"id": get(t, "toolUseId"), "name": get(t, "name"), "args": get(t, "input")}
                    for b in blocks
                    if (t := get(b, "toolUse")) is not None
                ]
            ),
        )
        if interaction.captures_wrapper_content
        else None,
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
            _capture_args=[
                Projection(content, functools.partial(_shown_tool_input, tool, position))
                for position, tool in enumerate(tools)
            ],
        )


class _ConverseStreamObserver(BaseStreamObserver):
    def __init__(self, interaction: Interaction, ephemeral: bool, model: str | None) -> None:
        super().__init__(interaction, ephemeral, model, PROVIDER)
        self.input_json: dict[Any, list[str]] = {}
        self.shown_json: dict[Any, list[str]] = {}  # the same, as the delta's serializer shows it
        self.tool_positions: dict[Any, int] = {}
        self.tool_starts: dict[int, Any] = {}  # position -> the start holding its ID, read at finish
        self.stopped = False

    def on_chunk(self, chunk: Any) -> bool:
        start_event = get(chunk, "contentBlockStart")
        tool = get(get(start_event, "start"), "toolUse")
        if tool is not None:
            self.tool_positions[get(start_event, "contentBlockIndex")] = len(self.tool_call_ids)
            self.tool_call_ids.append(get(tool, "toolUseId"))
            if self.interaction.captures_wrapper_content:  # a copy: the app may change the yielded chunk
                self.tool_starts[len(self.tool_call_ids) - 1] = safe_call(
                    copy.deepcopy, get(start_event, "start")
                )
            self.tool_names.append(get(tool, "name"))
            self.tool_args.append(None)
        delta_event = get(chunk, "contentBlockDelta")
        if delta_event is not None:
            self.note_first_token()
            delta = get(delta_event, "delta")
            tool_delta = get(delta, "toolUse")
            shown = self.shown(delta)  # one serializer pass for the delta's text and tool input
            if get(delta, "text") is not None:
                self.add_text(get(shown, "text"))
            if tool_delta is not None:
                index = get(delta_event, "contentBlockIndex")
                self.input_json.setdefault(index, []).append(get(tool_delta, "input") or "")
                self.shown_json.setdefault(index, []).append(get(get(shown, "toolUse"), "input") or "")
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
        for at, start in self.tool_starts.items():  # serialized after the stream, not before its first token
            self.tool_shown_ids[at] = get(get(self.shown(start), "toolUse"), "toolUseId")
        for index, parts in self.input_json.items():
            if index in self.tool_positions and "".join(parts):
                self.tool_args[self.tool_positions[index]] = parse_arguments("".join(parts))
                self.tool_shown[self.tool_positions[index]] = shown_arguments(
                    self.shown_json.get(index, parts)
                )
        if status is None and not self.stopped:
            status, exc = "error", _StreamIncomplete("Converse stream ended without messageStop")
        super().finish(status, exc)


def _interceptor(analytics: AnalyticsClient | None, *, stream: bool) -> Interceptor:
    def interceptor(original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            from ._core import _config, call_owner
            from ._span import _active

            inherited = _call_details.get() or {}
            handle = inherited.get("invocation_span") or inherited.get("wrapper_span")
            active = _active.get()
            owner = call_owner()
            if (
                handle is not None
                and not handle.ended
                and (owner is None or owner is handle.interaction)
                and active is handle
                and id(wrapper) in inherited.get("wrapper_methods", ())
            ):
                return original(*args, **kwargs)
            resolved = safe_call(resolve_interaction_for_call, analytics, INTEGRATION)
            interaction, ephemeral = resolved if resolved else (None, False)
            if _config.emit_spans:
                model = kwargs.get("modelId")
                started = time.time_ns()
                handle = begin_wrapper(interaction, started, provider=PROVIDER, model=model)
            if interaction is not None:
                safe_call(interaction._note_request, kwargs.get("messages"))
                safe_call(_record_tool_results, interaction, kwargs)
            capture = _Pass()  # this report's: the request and the response share it
            with interaction._sdk_scope() if interaction is not None else contextlib.nullcontext():
                input_messages = (
                    safe_call(
                        capture_value,
                        {k: v for k, v in kwargs.items() if k in {"system", "messages"}},
                        _input_messages,
                        capture=capture,
                    )
                    # A classifier or evaluator reads the serializers' view too; capture decides what is sent.
                    if interaction is not None
                    and (interaction.captures_wrapper_content or interaction._wants_text)
                    else None
                )
            from ._structured_output import forced_tool_name

            details = dict(_call_details.get() or {})
            details["forced_tool_name"] = forced_tool_name(kwargs)
            details["content_capture"] = capture
            if input_messages is not None:
                details["input_messages"] = input_messages  # read by record_call, error path included
            if not _config.emit_spans:
                model = kwargs.get("modelId")
                started = time.time_ns()
                handle = begin_wrapper(interaction, started, provider=PROVIDER, model=model)
            details["wrapper_span"] = handle
            methods = []
            method: Any = original
            while method is not None and id(method) not in methods:
                methods.append(id(method))
                method = getattr(method, "__wrapped__", None)
            details["wrapper_methods"] = tuple(methods)
            with wrapper_details(details):
                try:
                    response = original(*args, **kwargs)
                except BaseException as exc:
                    record_error(interaction, ephemeral, PROVIDER, model, exc, started)
                    raise
                if interaction is None:
                    return response
                if not stream:

                    def record() -> bool:
                        _record_response(interaction, response, model, started)
                        return True

                    with wrapper_details(details, completion=True):
                        recorded = safe_call(record)
                        finish_wrapper(
                            details["wrapper_span"],
                            interaction,
                            {
                                "provider": PROVIDER,
                                "model": model,
                                "usage_known": False,
                                "error_type": None
                                if recorded and response is not None
                                else "response_extraction_error",
                            },
                        )
                    release_call_capture(details)
                    if ephemeral:
                        safe_call(interaction.end)
                    return response
                if (
                    not isinstance(response, dict)
                    or "stream" not in response
                    or (_config.emit_spans and response["stream"] is None)
                ):
                    finish_wrapper(
                        details["wrapper_span"],
                        interaction,
                        {
                            "provider": PROVIDER,
                            "model": model,
                            "usage_known": False,
                            "error_type": "response_extraction_error",
                        },
                    )
                    release_call_capture(details)
                    return response

                def observed() -> Any:
                    observer = _ConverseStreamObserver(interaction, ephemeral, model)
                    observer.started_ns = started
                    observer.input_messages = input_messages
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

    The original client is untouched and available as ``proxy.unwrapped``.
    No boto3 symbols are imported; install boto3 to create real clients.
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
