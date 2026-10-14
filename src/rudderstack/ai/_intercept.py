"""Interceptors for provider methods, shared by the OpenAI and Anthropic wrappers.

One implementation covers sync and async clients, streaming and non-streaming: the
wrapper calls the original method and inspects what comes back (an awaitable means an
async client; ``stream=True`` means a stream to wrap).
"""

from __future__ import annotations

import inspect
import json
import time
from collections.abc import Callable
from typing import Any

from ._core import (
    AnalyticsClient,
    Interaction,
    error_type_for_exception,
    logger,
    mark_recorded,
    resolve_interaction_for_call,
    safe_call,
    status_for_exception,
)
from ._proxy import AsyncStreamProxy, Interceptor, StreamObserver, SyncStreamProxy, is_async_stream

# on_response(interaction, response, requested_model, started_ns)
OnResponse = Callable[[Interaction, Any, str | None, int], None]
# make_observer(interaction, ephemeral, requested_model, prepare_state)
MakeObserver = Callable[[Interaction, bool, str | None, Any], StreamObserver]
# prepare(kwargs) -> state; may mutate kwargs before a streaming call
Prepare = Callable[[dict[str, Any]], Any]
# on_request(interaction, kwargs): reads the request, e.g. tool results the app sends back
OnRequest = Callable[[Interaction, dict[str, Any]], None]


def get(obj: Any, name: str, default: Any = None) -> Any:
    """Read a field from an SDK model or a plain dict."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def request_messages(kwargs: dict[str, Any]) -> Any:
    """A request's conversation: ``messages`` (Chat Completions, Anthropic) or ``input`` (Responses)."""
    return kwargs["messages"] if "messages" in kwargs else kwargs.get("input")


def parse_arguments(raw: Any) -> Any:
    """Tool call arguments as sent by the model: a JSON string is decoded, anything else kept."""
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def tool_result_value(content: Any) -> Any:
    """An Anthropic ``tool_result`` content as tool rules see it.

    A string, or a list of exactly one text block, is decoded like an OpenAI tool output (non-JSON stays
    text); anything else is kept as sent.
    """
    if isinstance(content, list) and len(content) == 1 and get(content[0], "type") == "text":
        content = get(content[0], "text")
    return parse_arguments(content)


def build_interceptor(
    *,
    provider: str,
    integration: str,
    analytics: AnalyticsClient | None,
    on_response: OnResponse,
    make_observer: MakeObserver,
    prepare_stream: Prepare | None = None,
    untracked: Callable[[dict[str, Any]], bool] | None = None,
    on_request: OnRequest | None = None,
    is_stream: Callable[[dict[str, Any]], bool] | None = None,
    request: Callable[[dict[str, Any]], Any] | None = None,
    model: Callable[[dict[str, Any]], str | None] | None = None,
) -> Interceptor:
    """Interceptor for provider methods, sync or async, streaming or not.

    By default this is an OpenAI/Anthropic ``create``-style method where
    ``stream=True`` returns a stream, ``model`` is a keyword argument, and the
    request body is in ``messages`` or ``input``. Adapters with different method
    shapes can supply the small extractor callables instead of duplicating the
    lifecycle.

    ``untracked(kwargs)`` returning ``True`` passes the call through without tracking it.
    """

    def interceptor(original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if untracked is not None and safe_call(untracked, kwargs):
                return original(*args, **kwargs)
            stream_call = (
                safe_call(is_stream, kwargs) if is_stream is not None else kwargs.get("stream") is True
            )
            state = safe_call(prepare_stream, kwargs) if (stream_call and prepare_stream) else None
            resolved = safe_call(resolve_interaction_for_call, analytics, integration)
            interaction, ephemeral = resolved if resolved else (None, False)
            if interaction is not None:
                request_value = (
                    safe_call(request, kwargs) if request is not None else request_messages(kwargs)
                )
                safe_call(interaction._note_request, request_value)
                if on_request is not None:
                    safe_call(on_request, interaction, kwargs)
            requested_model = safe_call(model, kwargs) if model is not None else kwargs.get("model")
            started = time.time_ns()
            try:
                result = original(*args, **kwargs)
            except BaseException as exc:
                record_error(interaction, ephemeral, provider, requested_model, exc, started)
                raise
            if inspect.isawaitable(result):
                return _finish_async(
                    result,
                    interaction,
                    ephemeral,
                    provider,
                    requested_model,
                    stream_call,
                    state,
                    on_response,
                    make_observer,
                    started,
                )
            return _handle(
                result,
                interaction,
                ephemeral,
                requested_model,
                stream_call,
                state,
                on_response,
                make_observer,
                started,
            )

        wrapper.__wrapped__ = original  # type: ignore[attr-defined]
        wrapper.__doc__ = original.__doc__
        return wrapper

    return interceptor


async def _finish_async(
    awaitable: Any,
    interaction: Interaction | None,
    ephemeral: bool,
    provider: str,
    model: str | None,
    is_stream: bool,
    state: Any,
    on_response: OnResponse,
    make_observer: MakeObserver,
    started: int,
) -> Any:
    try:
        result = await awaitable
    except BaseException as exc:
        record_error(interaction, ephemeral, provider, model, exc, started)
        raise
    return _handle(
        result, interaction, ephemeral, model, is_stream, state, on_response, make_observer, started
    )


def _handle(
    result: Any,
    interaction: Interaction | None,
    ephemeral: bool,
    model: str | None,
    is_stream: bool,
    state: Any,
    on_response: OnResponse,
    make_observer: MakeObserver,
    started: int,
) -> Any:
    if interaction is None:
        return result
    if is_stream:
        observer = safe_call(make_observer, interaction, ephemeral, model, state)
        if observer is None:
            return result
        if isinstance(observer, BaseStreamObserver):
            observer.started_ns = started
        return wrap_stream(result, observer, interaction, ephemeral)
    safe_call(on_response, interaction, result, model, started)
    if ephemeral:
        safe_call(interaction.end)
    return result


def wrap_stream(stream: Any, observer: StreamObserver, interaction: Interaction, ephemeral: bool) -> Any:
    """Wrap a raw provider stream so the observer sees every chunk."""
    proxy_cls = AsyncStreamProxy if is_async_stream(stream) else SyncStreamProxy
    # Ephemeral interactions end with their only stream, so they need no registration.
    return proxy_cls(stream, observer, None if ephemeral else interaction)


def record_error(
    interaction: Interaction | None,
    ephemeral: bool,
    provider: str,
    model: str | None,
    exc: BaseException,
    started_ns: int | None = None,
) -> None:
    """Record a failed call (and end its ephemeral interaction)."""
    if interaction is None:
        return
    kind = error_type_for_exception(exc)
    safe_call(interaction.record_call, provider=provider, model=model, error_type=kind, started_ns=started_ns)
    mark_recorded(exc)
    if ephemeral:
        safe_call(interaction.end, status=status_for_exception(exc), error_type=kind)


def build_stream_helper_interceptor(
    *,
    provider: str,
    integration: str,
    analytics: AnalyticsClient | None,
    make_observer: MakeObserver,
    prepare_stream: Prepare | None = None,
    on_request: OnRequest | None = None,
) -> Interceptor:
    """Interceptor for a ``.stream()`` helper that returns a stream manager.

    The helpers of both SDKs call the real ``create`` internally (not through the proxy)
    and read a private ``_raw_stream``. On enter we swap that raw stream for an observing
    proxy, so iteration, ``text_stream``, ``get_final_*()`` and ``until_done()`` are all
    seen. If a future SDK renames the attribute, the call still works but goes untracked.
    """

    def interceptor(original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            state = safe_call(prepare_stream, kwargs) if prepare_stream else None
            manager = original(*args, **kwargs)
            resolved = safe_call(resolve_interaction_for_call, analytics, integration)
            if resolved is None:
                return manager
            interaction, ephemeral = resolved
            safe_call(interaction._note_request, request_messages(kwargs))
            if on_request is not None:
                safe_call(on_request, interaction, kwargs)
            return _StreamManagerProxy(
                manager, interaction, ephemeral, provider, kwargs.get("model"), make_observer, state
            )

        wrapper.__wrapped__ = original  # type: ignore[attr-defined]
        wrapper.__doc__ = original.__doc__
        return wrapper

    return interceptor


class _StreamManagerProxy:
    def __init__(
        self,
        manager: Any,
        interaction: Interaction,
        ephemeral: bool,
        provider: str,
        model: str | None,
        make_observer: MakeObserver,
        state: Any,
    ) -> None:
        self._manager = manager
        self._interaction = interaction
        self._ephemeral = ephemeral
        self._provider = provider
        self._model = model
        self._make_observer = make_observer
        self._state = state
        self._started = time.time_ns()

    def _observe(self, stream: Any) -> Any:
        raw = getattr(stream, "_raw_stream", None)
        if raw is None:
            logger.debug(
                "rudderstack.ai: %s stream helper has no _raw_stream; call untracked", self._provider
            )
            return stream  # not observed, so nothing is emitted for it
        observer = safe_call(
            self._make_observer, self._interaction, self._ephemeral, self._model, self._state
        )
        if observer is not None:
            if isinstance(observer, BaseStreamObserver):
                observer.started_ns = self._started
            stream._raw_stream = wrap_stream(raw, observer, self._interaction, self._ephemeral)
        return stream

    def __enter__(self) -> Any:
        self._started = time.time_ns()
        try:
            stream = self._manager.__enter__()
        except BaseException as exc:
            record_error(self._interaction, self._ephemeral, self._provider, self._model, exc, self._started)
            raise
        return safe_call(self._observe, stream) or stream

    def __exit__(self, *exc_info: Any) -> Any:
        return self._manager.__exit__(*exc_info)

    async def __aenter__(self) -> Any:
        self._started = time.time_ns()
        try:
            stream = await self._manager.__aenter__()
        except BaseException as exc:
            record_error(self._interaction, self._ephemeral, self._provider, self._model, exc, self._started)
            raise
        return safe_call(self._observe, stream) or stream

    async def __aexit__(self, *exc_info: Any) -> Any:
        return await self._manager.__aexit__(*exc_info)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._manager, name)


class BaseStreamObserver(StreamObserver):
    """Common finish logic: record usage (or the error) and end ephemeral interactions."""

    def __init__(self, interaction: Interaction, ephemeral: bool, model: str | None, provider: str) -> None:
        self.interaction = interaction
        self.ephemeral = ephemeral
        self.model = model
        self.provider = provider
        self.response_id: str | None = None
        self.input_tokens: int | None = None
        self.output_tokens: int | None = None
        self.reasoning_tokens: int | None = None
        # Provider requests the stream spans: more with Google automatic function calling, where
        # some of them may report no usage.
        self.call_count = 1
        self.usage_complete = True
        self.cached_input_tokens = 0
        self.cache_write_tokens = 0
        self.finish_reason: str | None = None
        self.tool_call_ids: list[str | None] = []
        self.tool_names: list[str | None] = []  # aligned with tool_call_ids
        self.tool_args: list[Any] = []  # aligned with tool_call_ids
        self.mcp_servers: list[str | None] = []  # aligned with tool_call_ids when populated
        self.text_parts: list[str] = []  # the answer's text, for intent classification
        self.started_ns: int | None = None  # set by the interceptor

    def finish(self, status: str | None, exc: BaseException | None) -> None:
        if status == "error" and exc is not None:
            kind = error_type_for_exception(exc)
            if kind != "cancelled":  # a task cancelled mid-stream is the consumer going away: see below
                self.interaction.record_call(
                    provider=self.provider,
                    model=self.model,
                    response_id=self.response_id,
                    error_type=kind,
                    started_ns=self.started_ns,
                )
                mark_recorded(exc)
                if self.tool_call_ids:  # tools the model invoked before the stream failed
                    self.interaction.record_tool_call(
                        tool_call_ids=self.tool_call_ids,
                        tool_names=self.tool_names,
                        tool_args=self.tool_args,
                        mcp_servers=self.mcp_servers,
                    )
                if self.ephemeral:
                    self.interaction.end(status=status_for_exception(exc), error_type=kind)
                return
            status = "cancelled"
        # Closed or abandoned before the end: a cancelled call. Its usage is at best partial,
        # so it stays unpriced rather than understating the cost.
        usage_known = (
            status != "cancelled"
            and self.usage_complete
            and (self.input_tokens is not None or self.output_tokens is not None)
        )
        self.interaction.record_call(
            error_type="cancelled" if status == "cancelled" else None,
            provider=self.provider,
            model=self.model,
            input_tokens=self.input_tokens or 0,
            output_tokens=self.output_tokens or 0,
            reasoning_tokens=self.reasoning_tokens,
            call_count=self.call_count,
            cached_input_tokens=self.cached_input_tokens,
            cache_write_tokens=self.cache_write_tokens,
            cache_write_1h_tokens=getattr(self, "cache_write_1h", 0),
            response_id=self.response_id,
            finish_reason=self.finish_reason,
            usage_known=usage_known,
            started_ns=self.started_ns,
        )
        self.interaction._note_answer("".join(self.text_parts))
        if self.tool_call_ids:
            self.interaction.record_tool_call(
                tool_call_ids=self.tool_call_ids,
                tool_names=self.tool_names,
                tool_args=self.tool_args,
                mcp_servers=self.mcp_servers,
            )
        if self.ephemeral:
            self.interaction.end()  # status derived from the recorded call
