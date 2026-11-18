"""LiteLLM SDK integration: completions and Responses, sync and async.

Example:
    >>> import litellm
    >>> from rudderstack.ai.litellm import instrument_litellm
    >>> instrument_litellm()  # once at startup  # doctest: +SKIP
    >>> litellm.completion(model="anthropic/claude-sonnet-4-5", messages=messages)  # doctest: +SKIP

This is the path for frameworks that call LiteLLM (CrewAI, DSPy, smolagents). One public call is one
recorded call: LiteLLM's ``fallbacks=`` retries through ``litellm.acompletion`` again, and those inner
attempts are not reported on their own. Cost is LiteLLM's ``_hidden_params["response_cost"]`` (the
provider's own cost when it reports one, e.g. OpenRouter's), then usage cost, else a registered price.
Completion streams report usage only with ``stream_options.include_usage``: it is asked for when the
caller set no ``stream_options``, and
the extra usage-only chunk is then hidden. Their cost comes from ``usage.cost`` when present, else a
registered price. Responses reuse the OpenAI Responses parser for usage, status, hosted and function
tools, content and streamed events; inner completion bridges are excluded.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import importlib
import inspect
import sys
import threading
import time
import weakref
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Protocol, cast

from ._call_content import Projection, release_call_capture
from ._core import AnalyticsClient, Interaction, resolve_interaction_for_call, safe_call
from ._errors import report
from ._intercept import (
    BaseStreamObserver,
    get,
    guarded_stream,
    parse_arguments,
    record_error,
    request_input,
    request_messages,
    shown_arguments,
    shown_child,
)
from ._providers import normalize_provider, reported_cost, router_vendor
from ._proxy import AsyncStreamProxy, SyncStreamProxy
from .openai import (
    _chat_capture_args,
    _chat_input_messages,
    _chat_tool_arguments,
    _chat_tool_calls,
    _chat_tool_name,
    _content,
    _is_background,
    _record_chat_tool_results,
    _record_response,
    _record_response_tool_results,
    _responses_input_messages,
    _ResponsesStreamObserver,
    _stream_index,
)

__all__ = ["instrument_litellm", "uninstrument_litellm"]

INTEGRATION = "litellm"


class _LiteLLMModule(Protocol):
    completion: Any
    acompletion: Any
    responses: Any
    aresponses: Any


@dataclass
class _State:
    completion: Any
    acompletion: Any
    responses: Any
    aresponses: Any
    wrapped_completion: Any
    wrapped_acompletion: Any
    wrapped_responses: Any
    wrapped_aresponses: Any


_states: weakref.WeakKeyDictionary[ModuleType, _State] = weakref.WeakKeyDictionary()
_lock = threading.Lock()
# The owner matters: LiteLLM copies contextvars into independent background callbacks.
_inside_call: contextvars.ContextVar[tuple[int, Any] | None] = contextvars.ContextVar(
    "rudderstack_litellm_call", default=None
)
# A sync completion(fallbacks=...) inside a running event loop runs its attempts on another thread, which
# does not see the contextvar: those attempts are recognised by their caller instead.
_FALLBACKS = "litellm.litellm_core_utils.fallback_utils"


def _fallback_attempt() -> bool:
    caller = sys._getframe(2)  # the wrapper's caller
    return caller.f_globals.get("__name__") == _FALLBACKS


def _call_owner() -> tuple[int, Any]:
    try:
        task = asyncio.current_task()
    except RuntimeError:
        task = None
    return threading.get_ident(), task


def _inner_call() -> bool:
    owner = _inside_call.get()
    if owner is None:
        return False
    if owner == _call_owner():
        return True
    # aresponses moves the synchronous bridge to an executor with a copied context.
    caller = sys._getframe(2)
    return str(caller.f_globals.get("__name__", "")).startswith("litellm.responses.")


def _module(module: ModuleType | None) -> ModuleType:
    if module is not None:
        return module
    # Not `import litellm`: mypy runs without LiteLLM installed (it has its own dependency group).
    return importlib.import_module("litellm")


def _cache_usage(usage: Any) -> tuple[int, int]:
    """Cache-read and cache-write tokens, included in LiteLLM's completion or Responses input."""
    details = get(usage, "prompt_tokens_details") or get(usage, "input_tokens_details")
    cached = get(details, "cached_tokens") or get(usage, "cache_read_input_tokens") or 0
    created = (
        get(usage, "cache_creation_input_tokens")
        or get(details, "cache_creation_tokens")
        or get(details, "cache_write_tokens")
        or 0
    )
    return cached, created


def _provider(response: Any, requested_model: str | None) -> str:
    """LiteLLM's provider for the call; without one, the vendor prefix of the model it routed."""
    hidden = get(response, "_hidden_params") or {}
    label = get(hidden, "custom_llm_provider")
    if isinstance(label, str) and label:
        return normalize_provider(label) or INTEGRATION
    routed = get(hidden, "litellm_model_name") or requested_model
    return router_vendor(INTEGRATION, routed if isinstance(routed, str) else None) or INTEGRATION


def _record(
    interaction: Interaction, response: Any, requested_model: str | None, started: int, request: Any = None
) -> None:
    usage = get(response, "usage")
    hidden = get(response, "_hidden_params") or {}
    choices = get(response, "choices") or []
    cached, created = _cache_usage(usage)
    if choices:
        interaction._note_answer(get(get(choices[0], "message"), "content"))
    cost = reported_cost(get(hidden, "response_cost"))
    tool_calls = [call for choice in choices for call in get(get(choice, "message"), "tool_calls") or []]
    recorded = interaction.record_call(
        provider=_provider(response, requested_model),
        # Behind a LiteLLM proxy the body names the requested alias; the proxy's header the served deployment.
        model=get(get(hidden, "additional_headers"), "llm_provider-x-litellm-model-name")
        or get(response, "model")
        or requested_model,
        requested_model=requested_model,
        input_tokens=get(usage, "prompt_tokens", 0) or 0,  # includes cache reads and writes
        output_tokens=get(usage, "completion_tokens", 0) or 0,
        reasoning_tokens=get(get(usage, "completion_tokens_details"), "reasoning_tokens"),
        cached_input_tokens=cached,
        cache_write_tokens=created,
        cost_usd=cost if cost is not None else reported_cost(get(usage, "cost")),
        response_id=get(response, "id"),
        finish_reason=get(choices[0], "finish_reason") if choices else None,
        usage_known=usage is not None,
        started_ns=started,
        **_content(
            interaction,
            _chat_input_messages,
            request,
            Projection(get(choices[0], "message"), lambda m: get(m, "content")) if choices else None,
            Projection(
                [get(c, "message") for c in choices],
                lambda ms: _chat_tool_calls([t for m in ms for t in get(m, "tool_calls") or []]),
            ),
        ),
    )
    if recorded and tool_calls:  # a repeated response (same ID) must not add its tool calls again
        interaction.record_tool_call(
            tool_call_ids=[get(call, "id") for call in tool_calls],
            tool_names=[_chat_tool_name(call) for call in tool_calls],
            tool_args=[_chat_tool_arguments(call) for call in tool_calls],
            _capture_args=_chat_capture_args([get(c, "message") for c in choices]),
        )


def _request(
    original: Any, args: tuple[Any, ...], kwargs: dict[str, Any], responses: bool = False
) -> dict[str, Any]:
    """Bind positional parameters too, including Responses stream and background options."""
    request = dict(kwargs)
    names = ("input", "model") if responses else ("model", "messages")
    try:
        bound = inspect.signature(original).bind_partial(*args, **kwargs).arguments
    except (TypeError, ValueError):
        bound = dict(zip(names, args, strict=False))
    for name, value in bound.items():
        if name not in ("args", "kwargs") and (responses or name in names):
            request.setdefault(name, value)
    return request


class _StreamObserver(BaseStreamObserver):
    def __init__(
        self,
        interaction: Interaction,
        ephemeral: bool,
        model: str | None,
        started: int,
        injected: bool,
        request: Any = None,
    ) -> None:
        super().__init__(interaction, ephemeral, model, router_vendor(INTEGRATION, model) or INTEGRATION)
        self.input_messages = request_input(interaction, _chat_input_messages, request or {})
        self.requested_model = model
        self.started_ns = started
        self.injected = injected
        # (choice index, tool call index) -> ID, name and arguments, as the OpenAI integration keeps them.
        self.tool_ids: dict[tuple[Any, Any], str | None] = {}
        self.tool_names_by_key: dict[tuple[Any, Any], str | None] = {}
        self.arguments_by_key: dict[tuple[Any, Any], list[str]] = {}
        self.shown_by_key: dict[tuple[Any, Any], list[str]] = {}  # as the tool call's serializer shows it

    def on_chunk(self, chunk: Any) -> bool:
        self.model = get(chunk, "model") or self.model
        self.provider = _provider(chunk, self.requested_model)
        self.response_id = get(chunk, "id") or self.response_id
        usage = get(chunk, "usage")
        if usage is not None:
            self.input_tokens = get(usage, "prompt_tokens", 0) or 0
            self.output_tokens = get(usage, "completion_tokens", 0) or 0
            self.reasoning_tokens = get(get(usage, "completion_tokens_details"), "reasoning_tokens")
            self.cached_input_tokens, self.cache_write_tokens = _cache_usage(usage)
            self.cost_usd = reported_cost(get(usage, "cost"))
        choices = get(chunk, "choices") or []
        for choice in choices:
            text = get(get(choice, "delta"), "content")
            shown_delta = self.shown(get(choice, "delta"))  # one serializer pass for text and tool calls
            if text or get(get(choice, "delta"), "tool_calls"):
                self.note_first_token()
            if text and get(choice, "index", 0) == 0:
                self.add_text(get(shown_delta, "content"))
            for position, tool_call in enumerate(get(get(choice, "delta"), "tool_calls") or []):
                key = (get(choice, "index"), get(tool_call, "index"))
                self.tool_ids[key] = self.tool_ids.get(key) or get(tool_call, "id")
                self.tool_names_by_key[key] = self.tool_names_by_key.get(key) or _chat_tool_name(tool_call)
                piece = get(get(tool_call, "function"), "arguments")
                if piece:
                    self.arguments_by_key.setdefault(key, []).append(piece)
                    shown = shown_child(get(shown_delta, "tool_calls"), tool_call, position, _stream_index)
                    self.shown_by_key.setdefault(key, []).append(
                        get(get(shown, "function"), "arguments") or ""
                    )
            if get(choice, "finish_reason") and get(choice, "index", 0) == 0:
                self.finish_reason = get(choice, "finish_reason")
        # Hide the usage-only chunk we asked for, so the caller sees no difference.
        return not (self.injected and not choices and usage is not None)

    def finish(self, status: str | None, exc: BaseException | None) -> None:
        self.tool_call_ids = list(self.tool_ids.values())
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


def _record_responses(
    interaction: Interaction,
    response: Any,
    requested_model: str | None,
    started: int | None = None,
    request: Any = None,
    headers: Any = None,
) -> None:
    """Reuse OpenAI Responses accounting with LiteLLM's served model, provider and price."""
    hidden = get(response, "_hidden_params") or {}
    cost = reported_cost(get(hidden, "response_cost"))
    usage = get(response, "usage")
    _, created = _cache_usage(usage)
    _record_response(_provider(response, requested_model))(
        interaction,
        response,
        requested_model,
        started,
        request,
        {},
        model_override=get(get(hidden, "additional_headers"), "llm_provider-x-litellm-model-name"),
        cost_override=cost,
        cache_write_tokens=created,
    )


class _LiteResponsesObserver(_ResponsesStreamObserver):
    def __init__(
        self,
        interaction: Interaction,
        ephemeral: bool,
        model: str | None,
        started: int,
        request: Any,
        stream: Any,
    ) -> None:
        super().__init__(
            interaction, ephemeral, model, router_vendor(INTEGRATION, model) or INTEGRATION, request
        )
        self.started_ns = started
        self.record = _record_responses
        self.stream = stream

    def on_chunk(self, chunk: Any) -> bool:
        visible = super().on_chunk(chunk)
        response = get(chunk, "response")
        if response is not None:
            self.provider = _provider(response, self.requested_model)
            hidden = get(response, "_hidden_params") or {}
            self.model = (
                get(get(hidden, "additional_headers"), "llm_provider-x-litellm-model-name") or self.model
            )
            usage = get(response, "usage")
            if usage is not None:
                _, self.cache_write_tokens = _cache_usage(usage)
                cost = reported_cost(get(hidden, "response_cost"))
                self.cost_usd = cost if cost is not None else reported_cost(get(usage, "cost"))
        return visible

    def finish(self, status: str | None, exc: BaseException | None) -> None:
        if status == "error":
            # LiteLLM retains the terminal event before raising instead of yielding response.failed.
            terminal = get(self.stream, "completed_response")
            if terminal is not None:
                if get(terminal, "response") is None:
                    terminal = {"type": f"response.{get(terminal, 'status')}", "response": terminal}
                self.on_chunk(terminal)
        super().finish(status, exc)


class _LiteAsyncResponsesProxy(AsyncStreamProxy):
    async def aclose(self) -> None:
        """Close LiteLLM's HTTP stream and finish its observer."""
        await self.close()


class _InsideStream:
    """Guard lazy provider bridges only while advancing, never across a yield to the caller."""

    def __init__(self, stream: Any, is_async: bool) -> None:
        self.stream = stream
        self.is_async = is_async

    def __getattr__(self, name: str) -> Any:
        return getattr(self.stream, name)

    def close(self) -> Any:
        closer = getattr(self.stream, "aclose" if self.is_async else "close", None)
        if closer is None:
            # Older LiteLLM iterators expose the HTTP response without a close method of their own.
            closer = getattr(get(self.stream, "response"), "aclose" if self.is_async else "close", None)
        return closer() if closer is not None else None

    def __iter__(self) -> Iterator[Any]:
        token = _inside_call.set(_call_owner())
        try:
            iterator = iter(self.stream)
        finally:
            _inside_call.reset(token)
        while True:
            token = _inside_call.set(_call_owner())
            try:
                chunk = next(iterator)
            except StopIteration:
                return
            finally:
                _inside_call.reset(token)
            yield chunk

    async def __aiter__(self) -> AsyncIterator[Any]:
        token = _inside_call.set(_call_owner())
        try:
            iterator = aiter(self.stream)
        finally:
            _inside_call.reset(token)
        while True:
            token = _inside_call.set(_call_owner())
            try:
                chunk = await anext(iterator)
            except StopAsyncIteration:
                return
            finally:
                _inside_call.reset(token)
            yield chunk


def _handle(
    result: Any,
    interaction: Interaction | None,
    ephemeral: bool,
    requested_model: str | None,
    started: int,
    stream: bool,
    injected: bool,
    is_async: bool,
    request: Any = None,
    responses: bool = False,
) -> Any:
    if interaction is None:
        return result
    if stream:

        def observed() -> Any:
            observer = (
                _LiteResponsesObserver(interaction, ephemeral, requested_model, started, request, result)
                if responses
                else _StreamObserver(interaction, ephemeral, requested_model, started, injected, request)
            )
            if request is not None and (capture := request.get("_content_capture")) is not None:
                observer.details["content_capture"] = capture
            # LiteLLM's stream wrapper iterates both ways: proxy the way the call was made.
            proxy = AsyncStreamProxy if is_async else SyncStreamProxy
            if responses and is_async:
                proxy = _LiteAsyncResponsesProxy
            return proxy(
                _InsideStream(result, is_async) if responses else result,
                observer,
                None if ephemeral else interaction,
            )

        proxy = guarded_stream(observed, result, interaction, ephemeral)
        if proxy is result and request is not None:
            release_call_capture({"content_capture": request.pop("_content_capture", None)})
        return proxy
    from ._core import _call_details, call_details

    details = dict(_call_details.get() or {})
    if request is not None:
        details["content_capture"] = request.get("_content_capture")
    try:
        with call_details(details):
            safe_call(
                _record_responses if responses else _record,
                interaction,
                result,
                requested_model,
                started,
                request,
            )
    finally:
        release_call_capture(details)
    if ephemeral:
        safe_call(interaction.end)
    return result


@dataclass
class _Prepared:
    kwargs: dict[str, Any]
    interaction: Interaction | None
    ephemeral: bool
    requested_model: str | None
    stream: bool
    injected: bool
    request: dict[str, Any]


def _prepare(
    original: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    analytics: AnalyticsClient | None,
    responses: bool = False,
) -> _Prepared:
    request = _request(original, args, kwargs, responses)
    stream = request.get("stream") is True
    injected = not responses and stream and request.get("stream_options") is None
    if injected:  # usage arrives only when asked for; never mutate the caller's kwargs
        kwargs = {**kwargs, "stream_options": {"include_usage": True}}
    resolved = safe_call(resolve_interaction_for_call, analytics, INTEGRATION)
    interaction, ephemeral = resolved if resolved else (None, False)
    if interaction is not None:
        safe_call(interaction._note_request, request_messages(request))
        safe_call(
            _record_response_tool_results if responses else _record_chat_tool_results, interaction, request
        )  # results of earlier tool calls
    if interaction is not None:
        from ._call_content import _Pass
        from ._core import call_details

        capture = _Pass()
        with call_details({"content_capture": capture}):
            captured = request_input(
                interaction, _responses_input_messages if responses else _chat_input_messages, request
            )
        request = {
            k: v
            for k, v in request.items()
            if k not in {"messages", "input", "instructions", "system", "contents", "message"}
        }
        request["_captured_input_messages"] = captured
        request["_content_capture"] = capture
    model = request.get("model")
    requested_model = model if isinstance(model, str) else None
    return _Prepared(kwargs, interaction, ephemeral, requested_model, stream, injected, request)


def _wrap(original: Any, analytics: AnalyticsClient | None, responses: bool = False) -> Any:
    @functools.wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        prepared: _Prepared | None = None
        try:
            # Not for a fallback attempt of the call being tracked.
            untracked = responses and _is_background(_request(original, args, kwargs, responses))
            if not (untracked or _inner_call() or _fallback_attempt()):
                prepared = _prepare(original, args, kwargs, analytics, responses)
        except Exception as exc:  # the call still runs, untracked
            report("internal", "litellm.responses" if responses else "litellm.completion", exc)
        if prepared is None:
            return original(*args, **kwargs)
        kwargs, interaction, ephemeral = prepared.kwargs, prepared.interaction, prepared.ephemeral
        requested_model, stream, injected = prepared.requested_model, prepared.stream, prepared.injected
        request = prepared.request
        started = time.time_ns()
        token = _inside_call.set(_call_owner())
        try:
            result = original(*args, **kwargs)
        except BaseException as exc:
            record_error(
                interaction,
                ephemeral,
                INTEGRATION,
                requested_model,
                exc,
                started,
                request_input(
                    interaction, _responses_input_messages if responses else _chat_input_messages, request
                ),
            )
            release_call_capture({"content_capture": request.pop("_content_capture", None)})
            raise
        finally:
            _inside_call.reset(token)
        if inspect.isawaitable(result):

            async def await_result() -> Any:
                token = _inside_call.set(_call_owner())
                try:
                    response = await result
                except BaseException as exc:
                    record_error(
                        interaction,
                        ephemeral,
                        INTEGRATION,
                        requested_model,
                        exc,
                        started,
                        request_input(
                            interaction,
                            _responses_input_messages if responses else _chat_input_messages,
                            request,
                        ),
                    )
                    release_call_capture({"content_capture": request.pop("_content_capture", None)})
                    raise
                finally:
                    _inside_call.reset(token)
                return _handle(
                    response,
                    interaction,
                    ephemeral,
                    requested_model,
                    started,
                    stream,
                    injected,
                    True,
                    request,
                    responses,
                )

            return await_result()
        return _handle(
            result,
            interaction,
            ephemeral,
            requested_model,
            started,
            stream,
            injected,
            False,
            request,
            responses,
        )

    return wrapper


def instrument_litellm(
    module: ModuleType | None = None, *, analytics: AnalyticsClient | None = None
) -> ModuleType:
    """Track ``completion``, ``acompletion``, ``responses`` and ``aresponses`` calls.

    Repeated instrumentation of the same module is a no-op.

    Args:
        module: The imported ``litellm`` module. Imported when omitted.
        analytics: RudderStack client for these calls. Used when neither the interaction nor
            :func:`~rudderstack.ai.ai_context` sets one; falls back to :func:`~rudderstack.ai.configure`.

    Returns:
        The instrumented module.
    """
    target = _module(module)
    api = cast(_LiteLLMModule, target)
    with _lock:
        if target in _states:
            return target
        completion, acompletion = api.completion, api.acompletion
        responses, aresponses = api.responses, api.aresponses
        wrapped_completion = _wrap(completion, analytics)
        wrapped_acompletion = _wrap(acompletion, analytics)
        api.completion, api.acompletion = wrapped_completion, wrapped_acompletion
        wrapped_responses = _wrap(responses, analytics, responses=True)
        wrapped_aresponses = _wrap(aresponses, analytics, responses=True)
        api.responses, api.aresponses = wrapped_responses, wrapped_aresponses
        _states[target] = _State(
            completion,
            acompletion,
            responses,
            aresponses,
            wrapped_completion,
            wrapped_acompletion,
            wrapped_responses,
            wrapped_aresponses,
        )
    return target


def uninstrument_litellm(module: ModuleType | None = None) -> None:
    """Restore the original functions. A function the app replaced since is left alone.

    Args:
        module: The ``litellm`` module passed to :func:`instrument_litellm`. Imported when omitted.
    """
    target = _module(module)
    api = cast(_LiteLLMModule, target)
    with _lock:
        state = _states.pop(target, None)
        if state is None:
            return
        if api.completion is state.wrapped_completion:
            api.completion = state.completion
        if api.acompletion is state.wrapped_acompletion:
            api.acompletion = state.acompletion
        if api.responses is state.wrapped_responses:
            api.responses = state.responses
        if api.aresponses is state.wrapped_aresponses:
            api.aresponses = state.aresponses
