"""OpenAI integration: wrap an ``openai.OpenAI`` / ``openai.AsyncOpenAI`` client.

Example:
    >>> from openai import OpenAI
    >>> from rudderstack.ai.openai import wrap_openai
    >>> client = wrap_openai(OpenAI(), analytics=rudder_client)  # doctest: +SKIP

Tracked: ``chat.completions.create`` / ``parse`` / ``stream`` (also under ``beta.chat``),
``responses.create`` / ``parse`` / ``stream`` and ``beta.responses.create``, on sync and async
clients, streaming or not. Raw-response methods and streaming-response managers emit only
wrapper spans when ``emit_spans`` is enabled, without reading the body or recording product calls.
Everything else passes straight through to the real client.
Works with ``AzureOpenAI`` and any OpenAI-compatible endpoint
(OpenRouter, vLLM, LiteLLM proxy...): pass ``provider=`` to label it.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from typing import Any, cast

from ._call_content import (
    Projection,
    audio_mime,
    blob_part,
    file_ref_part,
    messages,
    other_part,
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
from ._core import AnalyticsClient, Interaction, error_type_for_code, safe_call
from ._intercept import (
    BaseStreamObserver,
    Prepared,
    build_interceptor,
    build_stream_helper_interceptor,
    get,
    parse_arguments,
    request_input,
    shown_arguments,
    shown_child,
)
from ._providers import reported_cost
from ._proxy import ClientProxy, Interceptor, Path, unwrap
from ._tool_results import parse_tool_output, tool_result_outcome

__all__ = ["wrap_openai"]

INTEGRATION = "openai"


def _chat_tool_name(tool_call: Any) -> str | None:
    """A function tool's name, or a custom tool's."""
    name: str | None = get(get(tool_call, "function"), "name") or get(get(tool_call, "custom"), "name")
    return name


def _chat_tool_arguments(tool_call: Any) -> Any:
    """A function tool's decoded arguments, or a custom tool's input (decoded when it is JSON)."""
    function = get(tool_call, "function")
    if function is not None:
        return parse_arguments(get(function, "arguments"))
    return parse_arguments(get(get(tool_call, "custom"), "input"))


def _file_part(part: Any, kind: str) -> list[dict[str, Any]]:
    """An OpenAI file input: by ``file_id``, URL, or inline ``file_data`` (kind only)."""
    file = get(part, "file") or part
    if isinstance(get(file, "file_id"), str):
        return file_ref_part("document", get(file, "file_id"))
    if isinstance(get(file, "file_url"), str):
        return uri_part("document", get(file, "file_url"))
    data = get(file, "file_data")
    if isinstance(data, str):  # a data: URI or raw base64: either way, kind only
        return uri_part("document", data) if data[:5].lower() == "data:" else [blob_part("document")]
    return other_part(kind)


def _openai_parts(content: Any) -> list[dict[str, Any]]:
    """Content of an OpenAI message or Responses item: a string, or typed parts."""
    if isinstance(content, str):
        return text_part(content)
    if not isinstance(content, list):
        return []
    parts: list[dict[str, Any]] = []
    for part in content:
        kind = get(part, "type")
        kind = kind if isinstance(kind, str) else None
        if kind in ("text", "input_text", "output_text"):
            parts += text_part(get(part, "text"))
        elif kind == "refusal":
            parts += text_part(get(part, "refusal"))
        elif kind == "image_url":
            parts += uri_part("image", get(get(part, "image_url"), "url"))
        elif kind == "input_image":
            if isinstance(get(part, "file_id"), str):
                parts += file_ref_part("image", get(part, "file_id"))
            else:
                parts += uri_part("image", get(part, "image_url"))
        elif kind == "input_audio":
            parts.append(blob_part("audio", audio_mime(get(get(part, "input_audio"), "format"))))
        elif kind in ("file", "input_file"):
            parts += _file_part(part, kind)
        else:
            parts += other_part(kind)
    return parts


def _text_or_parts(content: Any) -> Any:
    """A tool result's content: text as a string, anything else as its parts."""
    if isinstance(content, str | Mapping) or content is None:
        return content
    return response_of(_openai_parts(content))


def _chat_input_messages(params: dict[str, Any]) -> list[dict[str, Any]]:
    """Chat Completions ``messages`` as GenAI messages (``developer`` is ``system``)."""
    items = params.get("messages")
    if not isinstance(items, list):
        return []
    out: list[dict[str, Any] | None] = []
    for m in items:
        if m is None:
            continue
        role = get(m, "role")
        if role in ("tool", "function"):
            call_id = get(m, "tool_call_id") or get(m, "name")
            out.append(
                genai_message("tool", [tool_response_part(call_id, _text_or_parts(get(m, "content")))])
            )
            continue
        parts = _openai_parts(get(m, "content"))
        for call in get(m, "tool_calls") or []:
            function = get(call, "function")
            args = get(function, "arguments") if function is not None else get(get(call, "custom"), "input")
            parts += tool_call_part(get(call, "id"), _chat_tool_name(call), args)
        legacy = get(m, "function_call")
        if legacy:
            parts += tool_call_part(None, get(legacy, "name"), get(legacy, "arguments"))
        out.append(genai_message("system" if role == "developer" else str(role), parts))
    return messages(out)


def _responses_input_messages(params: dict[str, Any]) -> list[dict[str, Any]]:
    """Responses ``instructions`` and ``input`` as GenAI messages."""
    value = params.get("input")
    out: list[dict[str, Any] | None] = []
    if isinstance(params.get("instructions"), str):
        out.append(genai_message("system", text_part(params["instructions"])))
    if isinstance(value, str):
        out.append(genai_message("user", text_part(value)))
    for item in value if isinstance(value, list) else []:
        if item is None:
            continue
        kind = get(item, "type")
        kind = kind if isinstance(kind, str) else "message"
        if kind in ("function_call", "custom_tool_call"):
            call_id = get(item, "call_id") or get(item, "id")
            args = get(item, "arguments") if get(item, "arguments") is not None else get(item, "input")
            out.append(genai_message("assistant", tool_call_part(call_id, get(item, "name"), args)))
        elif kind.endswith("_call_output"):
            out.append(
                genai_message(
                    "tool", [tool_response_part(get(item, "call_id"), _text_or_parts(get(item, "output")))]
                )
            )
        elif kind == "message":
            role = get(item, "role")
            out.append(
                genai_message(
                    "system" if role == "developer" else str(role), _openai_parts(get(item, "content"))
                )
            )
        else:
            out.append(genai_message("assistant", other_part(kind)))
    return messages(out)


def _chat_tool_calls(calls: list[Any]) -> list[dict[str, Any]]:
    return tool_calls(
        [{"id": get(c, "id"), "name": _chat_tool_name(c), "args": _chat_tool_arguments(c)} for c in calls]
    )


# Responses API incomplete reasons in Chat Completions' finish_reason terms.
_INCOMPLETE = {"max_output_tokens": "length"}


def _tier(response: Any) -> Any:
    return get(response, "service_tier")


# Hosted tools OpenAI bills per call; function, custom, MCP and computer calls are not.
SERVER_TOOLS = {
    "web_search_call": "web_search",
    "file_search_call": "file_search",
    "code_interpreter_call": "code_interpreter",
    "image_generation_call": "image_generation",
}


def server_tool_calls(output: Any) -> dict[str, int] | None:
    """Per-call billed hosted tools of a Responses output, by kind."""
    counts: dict[str, int] = {}
    for item in output or []:
        kind = SERVER_TOOLS.get(str(get(item, "type") or ""))
        if kind:
            counts[kind] = counts.get(kind, 0) + 1
    return counts or None


def _record_chat_tool_results(interaction: Interaction, kwargs: dict[str, Any]) -> None:
    """Results of this interaction's tool calls, from the ``tool`` messages the next request sends back.

    They carry no error flag; only top-level ``successful: false`` identifies a failed output.
    """
    for message in kwargs.get("messages") or []:
        if get(message, "role") == "tool" and get(message, "tool_call_id"):
            result = parse_tool_output(get(message, "content"))
            interaction.record_tool_result(
                get(message, "tool_call_id"),
                _capture_result=Projection(
                    message, lambda m: parse_tool_output(get(m, "content")), fallback=result
                ),
                **tool_result_outcome(result=result, result_parsed=True),
            )


# Response headers of the current non-streamed call, read through ``with_raw_response`` (see _raw).
_HEADERS: ContextVar[Any] = ContextVar("rudderstack_ai_openai_headers", default=None)


def _take_headers() -> Any:
    headers = _HEADERS.get()
    _HEADERS.set(None)
    return headers


def _header(headers: Any, name: str) -> Any:
    getter = getattr(headers, "get", None)
    return safe_call(getter, name) if callable(getter) else None


def _gateway(response: Any, headers: Any) -> tuple[Any, Any]:
    """The served model and reported cost: LiteLLM proxy headers and OpenRouter's ``usage.cost``.

    The proxy rewrites the body's ``model`` to the alias the app asked for; ``x-litellm-model-name`` names
    the deployment that answered. Its ``x-litellm-response-cost`` is ``str(float)``.
    """
    served = _header(headers, "x-litellm-model-name") or get(response, "model")
    cost = reported_cost(get(get(response, "usage"), "cost"))
    if cost is None:
        cost = reported_cost(_header(headers, "x-litellm-response-cost"))
    return served, cost


def _raw(original: Callable[..., Any]) -> Callable[..., Any]:
    """``original`` called through its ``with_raw_response`` twin, returning what ``original`` returns.

    The raw response's headers (a gateway's served model and cost) go to ``_HEADERS`` for the recorder.
    Streams keep the original call: a stream object carries its response itself.
    """
    owner = getattr(original, "__self__", None)
    twin = getattr(getattr(owner, "with_raw_response", None), getattr(original, "__name__", ""), None)

    @functools.wraps(original)
    def call(*args: Any, **kwargs: Any) -> Any:
        _HEADERS.set(None)
        if twin is None or kwargs.get("stream") is True:
            return original(*args, **kwargs)
        raw = twin(*args, **kwargs)
        if inspect.isawaitable(raw):

            async def parsed() -> Any:
                response = await raw
                _HEADERS.set(get(response, "headers"))
                return response.parse()

            return parsed()
        _HEADERS.set(get(raw, "headers"))
        return raw.parse()

    return call


def _with_headers(interceptor: Interceptor) -> Interceptor:
    return lambda original: interceptor(_raw(original))


def _content(
    interaction: Interaction,
    build: Callable[[dict[str, Any]], list[dict[str, Any]]],
    request: Any,
    output_text: Any,
    calls: Any,
) -> dict[str, Any]:
    """Per-call content for ``record_call``: nothing unless the call's content is captured."""
    if not (interaction.captures_wrapper_content or interaction._wants_text):
        return {}
    return {
        "input_messages": request_input(interaction, build, request) if isinstance(request, dict) else None,
        "output_text": output_text,
        "output_tool_calls": calls or None,
    }


def _record_chat_completion(provider: str) -> Any:
    def on_response(
        interaction: Interaction,
        response: Any,
        requested_model: str | None,
        started_ns: int | None = None,
        _request: Any = None,
        headers: Any = None,
    ) -> None:
        usage = get(response, "usage")
        choices = get(response, "choices") or []
        served_model, cost = _gateway(response, _take_headers() if headers is None else headers)
        # With n > 1 every choice can call tools; usage and finish reason stay request / first-choice level.
        tool_calls = [call for choice in choices for call in get(get(choice, "message"), "tool_calls") or []]
        if choices:
            interaction._note_answer(get(get(choices[0], "message"), "content"))
        finish_reason = get(choices[0], "finish_reason") if choices else None
        # A refusal (structured outputs) finishes with stop on the wire; name it as Anthropic does.
        if choices and get(get(choices[0], "message"), "refusal"):
            finish_reason = "refusal"
        recorded = interaction.record_call(
            provider=provider,
            model=served_model or requested_model,
            requested_model=requested_model,
            input_tokens=get(usage, "prompt_tokens", 0) or 0,  # includes cached tokens
            output_tokens=get(usage, "completion_tokens", 0) or 0,
            reasoning_tokens=get(get(usage, "completion_tokens_details"), "reasoning_tokens"),
            cached_input_tokens=get(get(usage, "prompt_tokens_details"), "cached_tokens", 0) or 0,
            cost_usd=cost,
            response_id=get(response, "id"),
            finish_reason=finish_reason,
            usage_known=usage is not None,
            started_ns=started_ns,
            service_tier=_tier(response),
            **_content(
                interaction,
                _chat_input_messages,
                _request,
                Projection(get(choices[0], "message"), lambda m: get(m, "content")) if choices else None,
                Projection(
                    [get(c, "message") for c in choices],
                    lambda ms: _chat_tool_calls([t for m in ms for t in get(m, "tool_calls") or []]),
                ),
            ),
        )
        if not recorded:  # a repeated response (same ID) must not add its tool calls again
            return
        if tool_calls:
            interaction.record_tool_call(
                tool_call_ids=[get(call, "id") for call in tool_calls],
                tool_names=[_chat_tool_name(call) for call in tool_calls],
                tool_args=[_chat_tool_arguments(call) for call in tool_calls],
                _capture_args=_chat_capture_args([get(c, "message") for c in choices]),
            )

    return on_response


def _chat_capture_args(messages: list[Any]) -> list[Projection]:
    """Each tool call's arguments as its message's serializers show them; ``None`` for a call left out."""

    def shown(call: Any, position: int, message: Any) -> Any:
        return _chat_tool_arguments(shown_child(get(message, "tool_calls"), call, position, _call_id))

    return [
        Projection(message, functools.partial(shown, call, position))
        for message in messages
        for position, call in enumerate(get(message, "tool_calls") or [])
    ]


def _call_id(call: Any) -> Any:
    return get(call, "id")


def _stream_index(call: Any) -> Any:
    """A streamed tool call's ``index``: it matches the call across a delta's views."""
    return get(call, "index")


def _usage_injector(stream_usage: bool | None, rejected_hosts: set[str], host: str) -> Any:
    # Hosts that rejected stream_options: this client and its copies stop adding it there.
    def accepted() -> None:
        rejected_hosts.add(host)

    def inject(kwargs: dict[str, Any]) -> Any:
        """Ask for usage in the final chunk. The state is True when WE added it, so that chunk is hidden."""
        options = dict(kwargs.get("stream_options") or {})
        if stream_usage is False or host in rejected_hosts or options.get("include_usage"):
            return False
        caller = dict(kwargs)
        options["include_usage"] = True
        kwargs["stream_options"] = options
        if stream_usage is True:
            return True
        # Some OpenAI-compatible hosts reject stream_options: never break the caller's request.
        return Prepared(
            state=True,
            fallback_kwargs=caller,
            fallback_state=False,
            accepted=accepted,
            names=("stream_options", "include_usage"),
        )

    return inject


class _ChatStreamObserver(BaseStreamObserver):
    def __init__(
        self,
        interaction: Interaction,
        ephemeral: bool,
        model: str | None,
        provider: str,
        injected: bool,
        request: Any = None,
    ) -> None:
        super().__init__(interaction, ephemeral, model, provider)
        self.input_messages = request_input(interaction, _chat_input_messages, request or {})
        self.injected = injected
        self.requested_model = model
        self.served_model: Any = None  # x-litellm-model-name
        # (choice index, tool call index) -> ID, sent with the tool call's first delta. The lists the
        # base class reports are built once at the end: per chunk they would cost O(chunks^2).
        self.tool_ids: dict[tuple[Any, Any], str | None] = {}
        self.tool_names_by_key: dict[tuple[Any, Any], str | None] = {}
        self.arguments_by_key: dict[tuple[Any, Any], list[str]] = {}
        self.shown_by_key: dict[tuple[Any, Any], list[str]] = {}  # as the tool call's serializer shows it
        self.shown_ids_by_key: dict[tuple[Any, Any], Any] = {}

    def on_chunk(self, chunk: Any) -> bool:
        self.model = get(chunk, "model") or self.model
        self.response_id = get(chunk, "id") or self.response_id
        self.service_tier = _tier(chunk) or self.service_tier
        usage = get(chunk, "usage")
        if usage is not None:
            self.input_tokens = get(usage, "prompt_tokens", 0) or 0
            self.output_tokens = get(usage, "completion_tokens", 0) or 0
            self.reasoning_tokens = get(get(usage, "completion_tokens_details"), "reasoning_tokens")
            self.cached_input_tokens = get(get(usage, "prompt_tokens_details"), "cached_tokens", 0) or 0
        cost = reported_cost(get(usage, "cost"))  # OpenRouter's (and a LiteLLM proxy's) final usage chunk
        if cost is not None:
            self.cost_usd = cost
        choices = get(chunk, "choices") or []
        for choice in choices:
            delta = get(choice, "delta")
            shown_delta = self.shown(delta)  # one serializer pass for the delta's text and tool calls
            if get(delta, "content") or get(delta, "refusal") or get(delta, "tool_calls"):
                self.note_first_token()
            if get(delta, "content") and get(choice, "index", 0) == 0:  # the primary choice
                self.add_text(get(shown_delta, "content"))
            for position, tool_call in enumerate(get(delta, "tool_calls") or []):
                key = (get(choice, "index"), get(tool_call, "index"))
                self.tool_ids[key] = self.tool_ids.get(key) or get(tool_call, "id")
                self.tool_names_by_key[key] = self.tool_names_by_key.get(key) or _chat_tool_name(tool_call)
                shown = shown_child(get(shown_delta, "tool_calls"), tool_call, position, _stream_index)
                # The first ID shown, as tool_call_id, with or without a provider ID.
                if key not in self.shown_ids_by_key and get(shown, "id"):
                    self.shown_ids_by_key[key] = get(shown, "id")
                # a function tool's JSON arguments, or a custom tool's input
                piece = get(get(tool_call, "function"), "arguments") or get(get(tool_call, "custom"), "input")
                if piece:
                    self.arguments_by_key.setdefault(key, []).append(piece)
                    self.shown_by_key.setdefault(key, []).append(
                        get(get(shown, "function"), "arguments") or get(get(shown, "custom"), "input") or ""
                    )
            if get(choice, "finish_reason") and get(choice, "index", 0) == 0:  # the primary choice
                self.finish_reason = get(choice, "finish_reason")
        # Hide the usage-only chunk we asked for, so the caller sees no difference.
        return not (self.injected and not choices and usage is not None)

    def on_stream(self, stream: Any) -> None:
        headers = get(get(stream, "response"), "headers")
        self.served_model = _header(headers, "x-litellm-model-name")
        self.cost_usd = reported_cost(_header(headers, "x-litellm-response-cost"))

    def finish(self, status: str | None, exc: BaseException | None) -> None:
        self.model = self.served_model or self.model
        self.tool_call_ids = list(self.tool_ids.values())
        self.tool_shown_ids = {at: self.shown_ids_by_key.get(key) for at, key in enumerate(self.tool_ids)}
        self.tool_names = [self.tool_names_by_key.get(key) for key in self.tool_ids]
        self.tool_args = [
            parse_arguments("".join(self.arguments_by_key[key])) if key in self.arguments_by_key else None
            for key in self.tool_ids
        ]
        self.tool_shown = {
            at: shown_arguments(self.shown_by_key[key])
            for at, key in enumerate(self.tool_ids)
            if key in self.shown_by_key
        }
        super().finish(status, exc)


def _chat_observer(provider: str) -> Any:
    def make(
        interaction: Interaction, ephemeral: bool, model: str | None, injected: Any, _request: Any = None
    ) -> _ChatStreamObserver:
        return _ChatStreamObserver(interaction, ephemeral, model, provider, injected is True, _request)

    return make


def _response_tool_name(item: Any) -> str | None:
    """A function, custom or MCP tool's name; a hosted tool's type without ``_call`` (``web_search``)."""
    kind = str(get(item, "type") or "")
    return get(item, "name") or (kind.removesuffix("_call") or None)


def _response_mcp_server(item: Any) -> str | None:
    """An MCP call's server label, when the Responses API exposes it."""
    if get(item, "type") != "mcp_call":
        return None
    value = get(item, "server_label") or get(item, "server_name") or get(item, "server")
    return value if isinstance(value, str) else None


def _response_tool_arguments(item: Any) -> Any:
    """A function or MCP tool's decoded arguments, or a custom tool's input."""
    return parse_arguments(get(item, "arguments") or get(item, "input"))


def _shown_response_arguments(item: Any, position: int, response: Any) -> Any:
    """``item``'s arguments as the response's serializers show it; ``None`` for an item left out."""
    shown = [i for i in get(response, "output") or [] if str(get(i, "type") or "").endswith("_call")]
    return _response_tool_arguments(shown_child(shown, item, position, _response_item_id))


def _response_item_id(item: Any) -> Any:
    return get(item, "call_id") or get(item, "id")


def _record_response_tool_results(interaction: Interaction, kwargs: dict[str, Any]) -> None:
    """Results of this interaction's tool calls, from the ``*_call_output`` input items sent back."""
    items = kwargs.get("input")
    if not isinstance(items, list):
        return
    for item in items:
        if str(get(item, "type") or "").endswith("_call_output") and get(item, "call_id"):
            result = parse_tool_output(get(item, "output"))
            interaction.record_tool_result(
                get(item, "call_id"),
                _capture_result=Projection(
                    item, lambda i: parse_tool_output(get(i, "output")), fallback=result
                ),
                **tool_result_outcome(result=result, result_parsed=True),
            )


def _responses_text(output: Any) -> str:
    return "".join(
        get(part, "text") or ""
        for item in output or []
        if get(item, "type") == "message"
        for part in get(item, "content") or []
        if get(part, "type") == "output_text"
    )


def _record_response(provider: str) -> Any:
    def on_response(
        interaction: Interaction,
        response: Any,
        requested_model: str | None,
        started_ns: int | None = None,
        _request: Any = None,
        headers: Any = None,
        *,
        model_override: str | None = None,
        cost_override: float | None = None,
        cache_write_tokens: int = 0,
    ) -> None:
        usage = get(response, "usage")
        output = get(response, "output") or []
        served_model, cost = _gateway(response, _take_headers() if headers is None else headers)
        # Every tool the model invoked, hosted ones too (web_search_call, mcp_call, ...): output
        # items of type "*_call". Their results ("*_call_output") and mcp_list_tools don't count.
        tool_calls_items = [item for item in output if str(get(item, "type") or "").endswith("_call")]
        interaction._note_answer(_responses_text(output))
        status = get(response, "status")
        # A failed or cancelled response arrives as a normal object, not an exception. The
        # provider's failure code (e.g. server_error) is not a spec error_type: it maps to api_error.
        error_type = {
            "failed": error_type_for_code(get(get(response, "error"), "code")),
            "cancelled": "cancelled",
        }.get(status)
        output_messages = [item for item in output if get(item, "type") == "message"]
        if status == "completed":
            if any(
                get(part, "type") == "refusal" for m in output_messages for part in get(m, "content") or []
            ):
                finish_reason = "refusal"
            else:  # only tool calls: the model handed over to the app, as Chat Completions' tool_calls says
                finish_reason = "tool_calls" if tool_calls_items and not output_messages else "stop"
        elif status == "incomplete":
            reason = get(get(response, "incomplete_details"), "reason")
            finish_reason = _INCOMPLETE.get(reason, reason) or status
        else:
            finish_reason = status
        recorded = interaction.record_call(
            provider=provider,
            model=model_override or served_model or requested_model,
            requested_model=requested_model,
            input_tokens=get(usage, "input_tokens", 0) or 0,  # includes cached tokens
            output_tokens=get(usage, "output_tokens", 0) or 0,
            reasoning_tokens=get(get(usage, "output_tokens_details"), "reasoning_tokens"),
            cached_input_tokens=get(get(usage, "input_tokens_details"), "cached_tokens", 0) or 0,
            cache_write_tokens=cache_write_tokens,
            # A cancelled response stays unpriced, like any cancelled call.
            cost_usd=(cost_override if cost_override is not None else cost)
            if status != "cancelled"
            else None,
            response_id=get(response, "id"),
            finish_reason=finish_reason,
            error_type=error_type,
            # A cancelled response keeps its tokens but stays unpriced, like any cancelled call.
            usage_known=usage is not None and status != "cancelled",
            started_ns=started_ns,
            service_tier=_tier(response),
            server_tool_calls=server_tool_calls(output),
            **_content(
                interaction,
                _responses_input_messages,
                _request,
                Projection(response, lambda r: get(r, "output_text") or _responses_text(get(r, "output"))),
                Projection(
                    response,
                    lambda r: tool_calls(
                        [
                            {
                                "id": get(i, "call_id") or get(i, "id"),
                                "name": _response_tool_name(i),
                                "args": _response_tool_arguments(i),
                            }
                            for i in get(r, "output") or []
                            if str(get(i, "type") or "").endswith("_call")
                        ]
                    ),
                ),
            ),
        )
        if not recorded:  # a repeated response (same ID) must not add its tool calls again
            return
        if tool_calls_items:
            ids = [get(item, "call_id") or get(item, "id") for item in tool_calls_items]
            interaction.record_tool_call(
                tool_call_ids=ids,
                tool_names=[_response_tool_name(item) for item in tool_calls_items],
                tool_args=[_response_tool_arguments(item) for item in tool_calls_items],
                _capture_args=[
                    Projection(response, functools.partial(_shown_response_arguments, item, position))
                    for position, item in enumerate(tool_calls_items)
                ],
                mcp_servers=[_response_mcp_server(item) for item in tool_calls_items],
            )

    return on_response


class _ResponsesStreamObserver(BaseStreamObserver):
    def __init__(
        self, interaction: Interaction, ephemeral: bool, model: str | None, provider: str, request: Any = None
    ) -> None:
        super().__init__(interaction, ephemeral, model, provider)
        self.request = request
        self.input_messages = request_input(interaction, _responses_input_messages, request or {})
        self._requested_model = self.requested_model = model
        self.headers: Any = {}
        self.final_response: Any = None
        self.record = _record_response(provider)

    def on_stream(self, stream: Any) -> None:
        self.headers = get(get(stream, "response"), "headers") or {}

    def on_chunk(self, chunk: Any) -> bool:
        kind = get(chunk, "type") or ""
        if kind.endswith(".delta"):
            self.note_first_token()
        if kind == "response.output_text.delta" and isinstance(get(chunk, "delta"), str):
            self.add_text(get(self.shown(chunk), "delta"))
        response = get(chunk, "response")
        if response is not None:
            self.model = get(response, "model") or self.model
            self.response_id = get(response, "id") or self.response_id
            self.service_tier = _tier(response) or self.service_tier
            usage = get(response, "usage")
            if usage is not None:  # only a terminal event's: kept if the stream fails after it
                self.input_tokens = get(usage, "input_tokens", 0) or 0
                self.output_tokens = get(usage, "output_tokens", 0) or 0
                self.reasoning_tokens = get(get(usage, "output_tokens_details"), "reasoning_tokens")
                self.cached_input_tokens = get(get(usage, "input_tokens_details"), "cached_tokens", 0) or 0
        if kind in ("response.completed", "response.incomplete", "response.failed", "response.cancelled"):
            self.final_response = get(chunk, "response")
        elif kind == "response.output_item.added":
            # Tool calls as they start, so a stream that never completes still reports them.
            item = get(chunk, "item")
            if str(get(item, "type") or "").endswith("_call"):
                self.tool_call_ids.append(get(item, "call_id") or get(item, "id"))
                self.tool_names.append(_response_tool_name(item))
                self.tool_args.append(_response_tool_arguments(item))
                shown = self.shown(item)
                self.tool_shown[len(self.tool_args) - 1] = _response_tool_arguments(shown)
                self.tool_shown_ids[len(self.tool_args) - 1] = get(shown, "call_id") or get(shown, "id")
                self.mcp_servers.append(_response_mcp_server(item))
        elif kind == "response.output_item.done":  # the item with its full arguments
            item = get(chunk, "item")
            item_id = get(item, "call_id") or get(item, "id")
            if item_id in self.tool_call_ids:
                at = self.tool_call_ids.index(item_id)
                self.tool_args[at] = _response_tool_arguments(item)
                shown = self.shown(item)
                self.tool_shown[at] = _response_tool_arguments(shown)
                self.tool_shown_ids[at] = get(shown, "call_id") or get(shown, "id")
        return True

    def finish(self, status: str | None, exc: BaseException | None) -> None:
        if self.final_response is not None and status != "error":
            self.record(
                self.interaction,
                self.final_response,
                self._requested_model,
                self.started_ns,
                self.request,
                self.headers,
            )
            if self.ephemeral:
                self.interaction.end()  # status derived from the recorded call
            return
        if status is None:
            # The stream ended cleanly but without a terminal event: a truncated response that
            # keeps the tokens seen so far, unpriced.
            self.interaction.record_call(
                provider=self.provider,
                model=self.model,
                input_tokens=self.input_tokens or 0,
                output_tokens=self.output_tokens or 0,
                reasoning_tokens=self.reasoning_tokens,
                cached_input_tokens=self.cached_input_tokens,
                cache_write_tokens=self.cache_write_tokens,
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


def _responses_observer(provider: str) -> Any:
    def make(
        interaction: Interaction, ephemeral: bool, model: str | None, _state: Any, _request: Any = None
    ) -> _ResponsesStreamObserver:
        return _ResponsesStreamObserver(interaction, ephemeral, model, provider, _request)

    return make


def _is_background(kwargs: dict[str, Any]) -> bool:
    """A non-streamed background response is only queued; a streamed one carries its outcome."""
    return kwargs.get("background") is True and kwargs.get("stream") is not True


def _is_stream(kwargs: dict[str, Any]) -> bool:
    return kwargs.get("stream") is True


def _parsed(on_response: Callable[..., None]) -> Callable[..., None]:
    """``on_response`` for ``with_raw_response``: ``parse()`` is cached, so the app's own call is free."""

    def record(
        interaction: Interaction, raw: Any, requested_model: str | None, started_ns: int, request: Any = None
    ) -> None:
        parsed = raw.parse()
        if inspect.isawaitable(parsed):  # a future SDK's async parse: not read here
            if inspect.iscoroutine(parsed):
                parsed.close()
            return
        on_response(interaction, parsed, requested_model, started_ns, request, get(raw, "headers") or {})

    return record


def wrap_openai[ClientT](
    client: ClientT,
    *,
    analytics: AnalyticsClient | None = None,
    provider: str = "openai",
    stream_usage: bool | None = None,
    call_purpose: str | None = None,
    fallback_used: bool | None = None,
    byok: bool | None = None,
) -> ClientT:
    """Return a proxy of ``client`` that reports every model call to RudderStack.

    The original client is untouched (``proxy.unwrapped`` returns it), and the proxy keeps
    the client's type for editors and type checkers. ``with_options()`` and ``copy()``
    return instrumented clients too.

    Args:
        call_purpose: App-set purpose of calls; included in usage grouping.
        fallback_used: Whether the app selected a fallback model or provider.
        byok: Whether calls use the end customer's provider key.
        client: An ``openai.OpenAI``, ``AsyncOpenAI``, ``AzureOpenAI`` or ``AsyncAzureOpenAI``.
        analytics: RudderStack client for these calls. Used when neither the interaction
            nor :func:`~rudderstack.ai.ai_context` sets one; falls back to
            :func:`~rudderstack.ai.configure`.
        provider: ``primary_provider`` label, e.g. ``azure.ai.openai`` or ``openrouter``.
        stream_usage: Ask streamed chat completions for their usage (``stream_options.include_usage``; the
            extra chunk is hidden from you), so tokens and cost are known. Default: asked on every host; a
            request the host rejects (HTTP 400 or 422 naming the parameter, or with no error code) is sent
            once more without it, and once a host names it this client and its copies stop adding it there.
            ``True`` always adds it (no fallback), ``False`` never does. Without it,
            streamed calls have no usage (unpriced).

    Returns:
        The instrumented client.
    """
    details = {"call_purpose": call_purpose, "fallback_used": fallback_used, "byok": byok}
    return _wrap(client, analytics, provider, stream_usage, set(), details)


def _wrap[ClientT](
    client: ClientT,
    analytics: AnalyticsClient | None,
    provider: str,
    stream_usage: bool | None,
    rejected_hosts: set[str],
    details: dict[str, Any],
) -> ClientT:
    host = str(getattr(unwrap(client), "base_url", ""))
    inject = _usage_injector(stream_usage, rejected_hosts, host)
    on_chat = _record_chat_completion(provider)
    on_response = _record_response(provider)
    common: dict[str, Any] = {"provider": provider, "integration": INTEGRATION, "analytics": analytics}
    interceptors: dict[Path, Interceptor] = {}
    for chat in (("chat", "completions"), ("beta", "chat", "completions")):
        chat_options = {
            **common,
            "make_observer": _chat_observer(provider),
            "on_request": _record_chat_tool_results,
            "input_messages": _chat_input_messages,
        }
        interceptors[(*chat, "create")] = _with_headers(
            build_interceptor(**chat_options, on_response=on_chat, prepare_stream=inject)
        )
        interceptors[(*chat, "parse")] = _with_headers(build_interceptor(**chat_options, on_response=on_chat))
        interceptors[(*chat, "stream")] = build_stream_helper_interceptor(
            **chat_options, prepare_stream=inject
        )
        for method in ("create", "parse"):
            interceptors[(*chat, "with_raw_response", method)] = build_interceptor(
                **chat_options, on_response=_parsed(on_chat), untracked=_is_stream, raw_response=True
            )
    responses_options = {
        **common,
        "make_observer": _responses_observer(provider),
        "on_request": _record_response_tool_results,
        "input_messages": _responses_input_messages,
    }
    for responses in (("responses",), ("beta", "responses")):
        interceptors[(*responses, "create")] = _with_headers(
            build_interceptor(
                **responses_options,
                # A non-streamed background response is only queued here; its outcome and usage come later.
                untracked=_is_background,
                on_response=on_response,
            )
        )
    interceptors[("responses", "parse")] = _with_headers(
        build_interceptor(**responses_options, on_response=on_response)
    )
    interceptors[("responses", "stream")] = build_stream_helper_interceptor(**responses_options)
    interceptors[("responses", "with_raw_response", "create")] = build_interceptor(
        **responses_options,
        untracked=lambda kwargs: _is_stream(kwargs) or _is_background(kwargs),
        on_response=_parsed(on_response),
        raw_response=True,
    )
    interceptors[("responses", "with_raw_response", "parse")] = build_interceptor(
        **responses_options, untracked=_is_stream, on_response=_parsed(on_response), raw_response=True
    )

    from ._intercept import build_raw_streaming_interceptor

    for prefix in [
        ("chat", "completions"),
        ("beta", "chat", "completions"),
        ("responses",),
        ("beta", "responses"),
    ]:
        for method in ("create", "parse"):
            interceptors[(*prefix, "with_streaming_response", method)] = build_raw_streaming_interceptor(
                provider=provider,
                integration=INTEGRATION,
                analytics=analytics,
                make_observer=_responses_observer(provider)
                if "responses" in prefix
                else _chat_observer(provider),
                input_messages=_responses_input_messages if "responses" in prefix else _chat_input_messages,
            )

    def rewrap(copy: Any) -> Any:
        # A with_options() / copy() client (often one per request) shares what its hosts rejected.
        return _wrap(copy, analytics, provider, stream_usage, rejected_hosts, details)

    from ._intercept import scoped_interceptor

    if any(value is not None for value in details.values()):
        interceptors = {
            path: scoped_interceptor(interceptor, details) for path, interceptor in interceptors.items()
        }
    return cast(ClientT, ClientProxy(client, interceptors, rewrap=rewrap))
