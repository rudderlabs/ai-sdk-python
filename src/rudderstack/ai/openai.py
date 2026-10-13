"""OpenAI integration: wrap an ``openai.OpenAI`` / ``openai.AsyncOpenAI`` client.

Example:
    >>> from openai import OpenAI
    >>> from rudderstack.ai.openai import wrap_openai
    >>> client = wrap_openai(OpenAI(), analytics=rudder_client)  # doctest: +SKIP

Tracked: ``chat.completions.create`` / ``parse`` / ``stream`` and ``responses.create`` /
``parse`` / ``stream``, on sync and async clients, streaming or not. Everything else
passes straight through to the real client. Works with ``AzureOpenAI`` and any
OpenAI-compatible endpoint (OpenRouter, vLLM, LiteLLM proxy...): pass ``provider=`` to label it.
"""

from __future__ import annotations

from typing import Any, cast

from ._core import AnalyticsClient, Interaction
from ._intercept import (
    BaseStreamObserver,
    build_interceptor,
    build_stream_helper_interceptor,
    get,
    parse_arguments,
)
from ._proxy import ClientProxy, Interceptor, Path

__all__ = ["wrap_openai"]

INTEGRATION = "openai"


# ------------------------------------------------------------------ chat completions


def _chat_tool_name(tool_call: Any) -> str | None:
    """A function tool's name, or a custom tool's."""
    name: str | None = get(get(tool_call, "function"), "name") or get(get(tool_call, "custom"), "name")
    return name


def _chat_tool_arguments(tool_call: Any) -> Any:
    """A function tool's decoded arguments, or a custom tool's input."""
    function = get(tool_call, "function")
    if function is not None:
        return parse_arguments(get(function, "arguments"))
    return get(get(tool_call, "custom"), "input")


def _record_chat_tool_results(interaction: Interaction, kwargs: dict[str, Any]) -> None:
    """Results of this interaction's tool calls, from the ``tool`` messages the next request sends back.

    They carry no error flag, so the outcome stays unknown.
    """
    for message in kwargs.get("messages") or []:
        if get(message, "role") == "tool" and get(message, "tool_call_id"):
            interaction.record_tool_result(
                get(message, "tool_call_id"), result=parse_arguments(get(message, "content"))
            )


def _record_chat_completion(provider: str) -> Any:
    def on_response(
        interaction: Interaction, response: Any, requested_model: str | None, started_ns: int | None = None
    ) -> None:
        usage = get(response, "usage")
        choices = get(response, "choices") or []
        # With n > 1 every choice can call tools; usage and finish reason stay request / first-choice level.
        tool_calls = [call for choice in choices for call in get(get(choice, "message"), "tool_calls") or []]
        if choices:
            interaction._note_answer(get(get(choices[0], "message"), "content"))
        interaction.record_call(
            provider=provider,
            model=get(response, "model") or requested_model,
            input_tokens=get(usage, "prompt_tokens", 0) or 0,  # includes cached tokens
            output_tokens=get(usage, "completion_tokens", 0) or 0,
            cached_input_tokens=get(get(usage, "prompt_tokens_details"), "cached_tokens", 0) or 0,
            response_id=get(response, "id"),
            finish_reason=get(choices[0], "finish_reason") if choices else None,
            usage_known=usage is not None,
            started_ns=started_ns,
        )
        if tool_calls:
            interaction.record_tool_call(
                tool_call_ids=[get(call, "id") for call in tool_calls],
                tool_names=[_chat_tool_name(call) for call in tool_calls],
                tool_args=[_chat_tool_arguments(call) for call in tool_calls],
            )

    return on_response


def _inject_usage(kwargs: dict[str, Any]) -> bool:
    """Ask for usage in the final chunk. True when WE added it, so that chunk can be hidden."""
    options = dict(kwargs.get("stream_options") or {})
    if options.get("include_usage"):
        return False
    options["include_usage"] = True
    kwargs["stream_options"] = options
    return True


class _ChatStreamObserver(BaseStreamObserver):
    def __init__(
        self, interaction: Interaction, ephemeral: bool, model: str | None, provider: str, injected: bool
    ) -> None:
        super().__init__(interaction, ephemeral, model, provider)
        self.injected = injected
        # (choice index, tool call index) -> ID, sent with the tool call's first delta
        self.tool_ids: dict[tuple[Any, Any], str | None] = {}
        self.tool_names_by_key: dict[tuple[Any, Any], str | None] = {}
        self.arguments_by_key: dict[tuple[Any, Any], list[str]] = {}

    def on_chunk(self, chunk: Any) -> bool:
        self.model = get(chunk, "model") or self.model
        self.response_id = get(chunk, "id") or self.response_id
        usage = get(chunk, "usage")
        if usage is not None:
            self.input_tokens = get(usage, "prompt_tokens", 0) or 0
            self.output_tokens = get(usage, "completion_tokens", 0) or 0
            self.cached_input_tokens = get(get(usage, "prompt_tokens_details"), "cached_tokens", 0) or 0
        choices = get(chunk, "choices") or []
        for choice in choices:
            delta = get(choice, "delta")
            if get(delta, "content") or get(delta, "tool_calls"):
                self.interaction.mark_first_token()
            if get(delta, "content") and get(choice, "index", 0) == 0:  # the primary choice
                self.text_parts.append(get(delta, "content"))
            for tool_call in get(delta, "tool_calls") or []:
                key = (get(choice, "index"), get(tool_call, "index"))
                self.tool_ids[key] = self.tool_ids.get(key) or get(tool_call, "id")
                self.tool_names_by_key[key] = self.tool_names_by_key.get(key) or _chat_tool_name(tool_call)
                arguments = get(get(tool_call, "function"), "arguments")
                if arguments:
                    self.arguments_by_key.setdefault(key, []).append(arguments)
            if get(choice, "finish_reason") and get(choice, "index", 0) == 0:  # the primary choice
                self.finish_reason = get(choice, "finish_reason")
        self.tool_call_ids = list(self.tool_ids.values())
        self.tool_names = [self.tool_names_by_key.get(key) for key in self.tool_ids]
        self.tool_args = [
            parse_arguments("".join(self.arguments_by_key[key])) if key in self.arguments_by_key else None
            for key in self.tool_ids
        ]
        # Hide the usage-only chunk we asked for, so the caller sees no difference.
        return not (self.injected and not choices and usage is not None)


def _chat_observer(provider: str) -> Any:
    def make(
        interaction: Interaction, ephemeral: bool, model: str | None, injected: Any
    ) -> _ChatStreamObserver:
        return _ChatStreamObserver(interaction, ephemeral, model, provider, bool(injected))

    return make


# ------------------------------------------------------------------ responses API


def _response_tool_name(item: Any) -> str | None:
    """A function, custom or MCP tool's name; a hosted tool's type without ``_call`` (``web_search``)."""
    kind = str(get(item, "type") or "")
    return get(item, "name") or (kind.removesuffix("_call") or None)


def _response_tool_arguments(item: Any) -> Any:
    """A function or MCP tool's decoded arguments, or a custom tool's input."""
    return parse_arguments(get(item, "arguments") or get(item, "input"))


def _record_response_tool_results(interaction: Interaction, kwargs: dict[str, Any]) -> None:
    """Results of this interaction's tool calls, from the ``*_call_output`` input items sent back."""
    items = kwargs.get("input")
    if not isinstance(items, list):
        return
    for item in items:
        if str(get(item, "type") or "").endswith("_call_output") and get(item, "call_id"):
            interaction.record_tool_result(get(item, "call_id"), result=parse_arguments(get(item, "output")))


def _record_response(provider: str) -> Any:
    def on_response(
        interaction: Interaction, response: Any, requested_model: str | None, started_ns: int | None = None
    ) -> None:
        usage = get(response, "usage")
        output = get(response, "output") or []
        # Every tool the model invoked, hosted ones too (web_search_call, mcp_call, ...): output
        # items of type "*_call". Their results ("*_call_output") and mcp_list_tools don't count.
        tool_calls = [item for item in output if str(get(item, "type") or "").endswith("_call")]
        interaction._note_answer(
            "".join(
                get(part, "text") or ""
                for item in output
                if get(item, "type") == "message"
                for part in get(item, "content") or []
                if get(part, "type") == "output_text"
            )
        )
        status = get(response, "status")
        # A failed or cancelled response arrives as a normal object, not an exception. The
        # provider's failure code (e.g. server_error) is not a spec error_type: it maps to api_error.
        error_type = {"failed": "api_error", "cancelled": "cancelled"}.get(status)
        if status == "completed":
            finish_reason = "stop"
        elif status == "incomplete":
            finish_reason = get(get(response, "incomplete_details"), "reason") or status
        else:
            finish_reason = status
        interaction.record_call(
            provider=provider,
            model=get(response, "model") or requested_model,
            input_tokens=get(usage, "input_tokens", 0) or 0,  # includes cached tokens
            output_tokens=get(usage, "output_tokens", 0) or 0,
            cached_input_tokens=get(get(usage, "input_tokens_details"), "cached_tokens", 0) or 0,
            response_id=get(response, "id"),
            finish_reason=finish_reason,
            error_type=error_type,
            # A cancelled response keeps its tokens but stays unpriced, like any cancelled call.
            usage_known=usage is not None and status != "cancelled",
            started_ns=started_ns,
        )
        if tool_calls:
            ids = [get(item, "call_id") or get(item, "id") for item in tool_calls]
            interaction.record_tool_call(
                tool_call_ids=ids,
                tool_names=[_response_tool_name(item) for item in tool_calls],
                tool_args=[_response_tool_arguments(item) for item in tool_calls],
            )

    return on_response


class _ResponsesStreamObserver(BaseStreamObserver):
    def __init__(self, interaction: Interaction, ephemeral: bool, model: str | None, provider: str) -> None:
        super().__init__(interaction, ephemeral, model, provider)
        self.final_response: Any = None
        self.record = _record_response(provider)

    def on_chunk(self, chunk: Any) -> bool:
        kind = get(chunk, "type") or ""
        if kind.endswith(".delta"):
            self.interaction.mark_first_token()
        if kind in ("response.completed", "response.incomplete", "response.failed", "response.cancelled"):
            self.final_response = get(chunk, "response")
        elif kind == "response.output_item.added":
            # Tool calls as they start, so a stream that never completes still reports them.
            item = get(chunk, "item")
            if str(get(item, "type") or "").endswith("_call"):
                self.tool_call_ids.append(get(item, "call_id") or get(item, "id"))
                self.tool_names.append(_response_tool_name(item))
                self.tool_args.append(_response_tool_arguments(item))
        elif kind == "response.output_item.done":  # the item with its full arguments
            item = get(chunk, "item")
            item_id = get(item, "call_id") or get(item, "id")
            if item_id in self.tool_call_ids:
                self.tool_args[self.tool_call_ids.index(item_id)] = _response_tool_arguments(item)
        return True

    def finish(self, status: str | None, exc: BaseException | None) -> None:
        if self.final_response is not None and status != "error":
            self.record(self.interaction, self.final_response, self.model, self.started_ns)
            if self.ephemeral:
                self.interaction.end()  # status derived from the recorded call
            return
        if status is None:
            # The stream ended cleanly but without a terminal event: a truncated response.
            self.interaction.record_call(
                provider=self.provider, model=self.model, error_type="api_error", started_ns=self.started_ns
            )
            if self.tool_call_ids:
                self.interaction.record_tool_call(
                    tool_call_ids=self.tool_call_ids, tool_names=self.tool_names, tool_args=self.tool_args
                )
            if self.ephemeral:
                self.interaction.end()
            return
        super().finish(status, exc)


def _responses_observer(provider: str) -> Any:
    def make(
        interaction: Interaction, ephemeral: bool, model: str | None, _state: Any
    ) -> _ResponsesStreamObserver:
        return _ResponsesStreamObserver(interaction, ephemeral, model, provider)

    return make


def _is_background(kwargs: dict[str, Any]) -> bool:
    return kwargs.get("background") is True


# ------------------------------------------------------------------ public API


def wrap_openai[ClientT](
    client: ClientT, *, analytics: AnalyticsClient | None = None, provider: str = "openai"
) -> ClientT:
    """Return a proxy of ``client`` that reports every model call to RudderStack.

    The original client is untouched (``proxy.unwrapped`` returns it), and the proxy keeps
    the client's type for editors and type checkers. ``with_options()`` and ``copy()``
    return instrumented clients too.

    Args:
        client: An ``openai.OpenAI``, ``AsyncOpenAI``, ``AzureOpenAI`` or ``AsyncAzureOpenAI``.
        analytics: RudderStack client for these calls. Used when neither the interaction
            nor :func:`~rudderstack.ai.ai_context` sets one; falls back to
            :func:`~rudderstack.ai.configure`.
        provider: ``primary_provider`` label, e.g. ``azure.ai.openai`` or ``openrouter``.

    Returns:
        The instrumented client.
    """
    interceptors: dict[Path, Interceptor] = {
        ("chat", "completions", "create"): build_interceptor(
            provider=provider,
            integration=INTEGRATION,
            analytics=analytics,
            on_response=_record_chat_completion(provider),
            make_observer=_chat_observer(provider),
            prepare_stream=_inject_usage,
            on_request=_record_chat_tool_results,
        ),
        ("chat", "completions", "parse"): build_interceptor(
            provider=provider,
            integration=INTEGRATION,
            analytics=analytics,
            on_response=_record_chat_completion(provider),
            make_observer=_chat_observer(provider),
            on_request=_record_chat_tool_results,
        ),
        ("chat", "completions", "stream"): build_stream_helper_interceptor(
            provider=provider,
            integration=INTEGRATION,
            analytics=analytics,
            make_observer=_chat_observer(provider),
            prepare_stream=_inject_usage,
            on_request=_record_chat_tool_results,
        ),
        ("responses", "create"): build_interceptor(
            provider=provider,
            integration=INTEGRATION,
            analytics=analytics,
            # A background response is only queued here; its outcome and usage come later.
            untracked=_is_background,
            on_response=_record_response(provider),
            make_observer=_responses_observer(provider),
            on_request=_record_response_tool_results,
        ),
        ("responses", "parse"): build_interceptor(
            provider=provider,
            integration=INTEGRATION,
            analytics=analytics,
            on_response=_record_response(provider),
            make_observer=_responses_observer(provider),
            on_request=_record_response_tool_results,
        ),
        ("responses", "stream"): build_stream_helper_interceptor(
            provider=provider,
            integration=INTEGRATION,
            analytics=analytics,
            make_observer=_responses_observer(provider),
            on_request=_record_response_tool_results,
        ),
    }
    return cast(ClientT, ClientProxy(client, interceptors))
