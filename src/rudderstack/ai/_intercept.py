"""Interceptors for provider methods, shared by the OpenAI and Anthropic wrappers.

Sync and async calls share a lifecycle, selected by awaitable results and ``stream=True``.
"""

from __future__ import annotations

import functools
import inspect
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

from ._call_content import release_call_capture, tool_calls
from ._capture import SpanKinds
from ._core import (
    AnalyticsClient,
    Interaction,
    _call_details,
    call_details,
    current_framework_call,
    error_type_for_exception,
    logger,
    mark_recorded,
    resolve_interaction_for_call,
    safe_call,
    status_for_exception,
    was_recorded,
)
from ._proxy import (
    AsyncStreamProxy,
    ClientProxy,
    Interceptor,
    StreamObserver,
    SyncStreamProxy,
    is_async_stream,
)
from ._redact import MAX_CHARS
from ._span import begin_wrapper, finish_wrapper, wrapper_details
from ._tool_results import parse_tool_output

OnResponse = Callable[[Interaction, Any, str | None, int, dict[str, Any]], None]
# input_messages(request_kwargs): the request as GenAI messages, for a call that failed before any answer
InputMessages = Callable[[dict[str, Any]], list[dict[str, Any]]]
MakeObserver = Callable[[Interaction, bool, str | None, Any, dict[str, Any]], StreamObserver]
Prepare = Callable[[dict[str, Any]], Any]


@dataclass
class Prepared:
    """What ``prepare_stream`` returns when it added params a host may reject.

    A request the host refuses (see ``refusal``) is sent once more with ``fallback_kwargs`` (the caller's
    own), observed with ``fallback_state``; ``accepted()`` runs when that works and the error named one of
    ``names``.
    """

    state: Any
    fallback_kwargs: dict[str, Any]
    fallback_state: Any
    accepted: Callable[[], None]
    names: tuple[str, ...] = ()

    def refusal(self, exc: BaseException) -> str | None:
        """How the host refused the request, if it may be over a param we added.

        ``named``: an HTTP 400/422 naming one. ``unclear``: one with no error code, so possibly ours.
        ``None`` otherwise (a coded error such as a content filter is never sent twice).
        """
        if getattr(exc, "status_code", None) not in (400, 422):
            return None
        if any(name in str(exc) for name in self.names):  # the SDKs' message includes the body
            return "named"
        return "unclear" if getattr(exc, "code", None) is None else None


def _prepared(prepare: Prepare | None, kwargs: dict[str, Any]) -> tuple[Any, Prepared | None]:
    """Run ``prepare`` on a streaming call's kwargs: its state, and the fallback if it set one."""
    result = safe_call(prepare, kwargs) if prepare is not None else None
    return (result.state, result) if isinstance(result, Prepared) else (result, None)


def _refusal(fallback: Prepared | None, exc: BaseException) -> str | None:
    return safe_call(fallback.refusal, exc) if fallback is not None else None


OnRequest = Callable[[Interaction, dict[str, Any]], None]
# failed_calls(interaction, call_details): model calls a failed call made, when its SDK sends several requests
FailedCalls = Callable[[Interaction, dict[str, Any]], int]


def get(obj: Any, name: str, default: Any = None) -> Any:
    """Read a field from an SDK model or a plain dict."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def nth(items: Any, index: int) -> Any:
    """``items[index]`` of a list or tuple, or ``None``."""
    return items[index] if isinstance(items, list | tuple) and 0 <= index < len(items) else None


def shown_child(children: Any, native: Any, position: int, ident: Callable[[Any], Any]) -> Any:
    """``native`` as its container's serializer shows it, among the shown ``children``; ``None`` if left out.

    Matched by ``ident`` when the native child has one, else by position.
    """
    key = ident(native)
    if key is None:
        return nth(children, position)
    shown = children if isinstance(children, list | tuple) else ()
    return next((child for child in shown if ident(child) == key), None)


def request_messages(kwargs: dict[str, Any]) -> Any:
    """A request's conversation: ``messages`` (Chat Completions, Anthropic) or ``input`` (Responses)."""
    return kwargs["messages"] if "messages" in kwargs else kwargs.get("input")


def parse_arguments(raw: Any) -> Any:
    """Tool call arguments as sent by the model: a JSON string is decoded, anything else kept."""
    return parse_tool_output(raw)


def shown_arguments(pieces: list[Any]) -> Any:
    """Streamed argument pieces as the chunks' serializers showed them; ``None`` when they showed none.

    A piece shown as anything but text drops the captured arguments, never the call.
    """
    if not all(isinstance(piece, str) for piece in pieces):
        return None
    joined = "".join(pieces)
    return parse_arguments(joined) if joined else None


def tool_result_value(content: Any) -> Any:
    """An Anthropic ``tool_result`` content as tool rules see it.

    A string, or a list of exactly one text block, is decoded like an OpenAI tool output (non-JSON stays
    text); anything else is kept as sent.
    """
    if isinstance(content, list) and len(content) == 1 and get(content[0], "type") == "text":
        content = get(content[0], "text")
    return parse_tool_output(content)


def build_interceptor(
    *,
    provider: str,
    integration: str,
    analytics: AnalyticsClient | None,
    on_response: OnResponse,
    make_observer: MakeObserver,
    prepare_stream: Prepare | None = None,
    forced_tool: Callable[[dict[str, Any]], str | None] | None = None,
    untracked: Callable[[dict[str, Any]], bool] | None = None,
    on_request: OnRequest | None = None,
    is_stream: Callable[[dict[str, Any]], bool] | None = None,
    request: Callable[[dict[str, Any]], Any] | None = None,
    model: Callable[[dict[str, Any]], str | None] | None = None,
    input_messages: InputMessages | None = None,
    raw_response: bool = False,
    failed_calls: FailedCalls | None = None,
) -> Interceptor:
    """Interceptor for provider methods, sync or async, streaming or not.

    Defaults match OpenAI/Anthropic ``create``: ``stream=True``, keyword ``model``, and a
    ``messages`` or ``input`` body. Extractor callbacks adapt other method shapes.

    ``untracked(kwargs)`` returning ``True`` passes the call through without tracking it.
    """

    def interceptor(original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            from ._core import _config, call_owner
            from ._span import _active

            inherited = _call_details.get() or {}
            handle = inherited.get("invocation_span") or inherited.get("wrapper_span")
            owner = call_owner()
            if (
                handle is not None
                and not handle.ended
                and (owner is None or handle.interaction is owner)
                and _active.get() is handle
                and id(wrapper) in inherited.get("wrapper_methods", ())
            ):
                return original(*args, **kwargs)
            if (
                untracked is not None
                and safe_call(untracked, kwargs)
                and not (raw_response and kwargs.get("stream") is True and _config.emit_spans)
            ):
                return original(*args, **kwargs)
            stream_call = (
                safe_call(is_stream, kwargs) if is_stream is not None else kwargs.get("stream") is True
            )
            state, fallback = _prepared(prepare_stream if stream_call else None, kwargs)
            resolved = safe_call(resolve_interaction_for_call, analytics, integration)
            interaction, ephemeral = resolved if resolved else (None, False)
            if not _config.emit_spans and interaction is not None:
                request_value = (
                    safe_call(request, kwargs) if request is not None else request_messages(kwargs)
                )
                safe_call(interaction._note_request, request_value)
            requested_model = safe_call(model, kwargs) if model is not None else kwargs.get("model")
            started = time.time_ns()
            call = _Call(
                interaction,
                ephemeral,
                provider,
                requested_model,
                kwargs,
                on_response,
                started,
                input_messages,
                raw_response and _config.emit_spans,
                failed_calls,
            )
            if _config.emit_spans:
                if not (raw_response and _config.emit_spans) and interaction is not None:
                    request_value = (
                        safe_call(request, kwargs) if request is not None else request_messages(kwargs)
                    )
                    safe_call(interaction._note_request, request_value)
                inherited = _call_details.get() or {}
                call.details.update(
                    {k: v for k, v in inherited.items() if k not in ("wrapper_span", "invocation_span")}
                )
            call.details.pop("content_capture", None)
            call.details.pop("input_messages", None)  # an enclosing call's, not this one's
            if interaction is not None and on_request is not None and not call.raw_response:
                with call_details(call.details):
                    safe_call(on_request, interaction, kwargs)
            # A raw-response span call records no content: its request is never serialized.
            if interaction is not None and input_messages is not None and not call.raw_response:
                with call_details(call.details), interaction._sdk_scope():
                    call.details["input_messages"] = request_input(interaction, input_messages, kwargs)
            from ._structured_output import forced_tool_name

            call.details["forced_tool_name"] = safe_call(forced_tool or forced_tool_name, kwargs)
            # A model call a framework records too (an OpenAI Agents run's): told what this wrapper records.
            # Set only when there is one: an absent key reads as None, and a ``None`` entry would grow
            # the details dict of every call.
            if (framework_call := current_framework_call()) is not None:
                call.details["framework_call"] = framework_call
            methods = []
            method: Any = original
            while method is not None and id(method) not in methods:
                methods.append(id(method))
                method = getattr(method, "__wrapped__", None)
            call.details["wrapper_methods"] = tuple(methods)
            refusal: str | None = None
            try:
                with wrapper_details(call.details):
                    result = original(*args, **kwargs)
            except BaseException as exc:
                # A host that rejects a parameter we added gets the request again as the caller wrote it.
                refusal = _refusal(fallback, exc)
                if refusal is None:
                    call.failed(exc)
                    raise
            if refusal is not None and fallback is not None:
                state, call.kwargs = fallback.fallback_state, fallback.fallback_kwargs
                try:
                    with wrapper_details(call.details):
                        result = original(*args, **fallback.fallback_kwargs)
                except BaseException as exc:
                    call.failed(exc)
                    raise
                if not inspect.isawaitable(result) and refusal == "named":
                    safe_call(fallback.accepted)
            if "input_messages" in call.details:
                call.kwargs = {
                    k: v
                    for k, v in call.kwargs.items()
                    if k not in {"messages", "input", "instructions", "system", "contents", "message"}
                }
            if inspect.isawaitable(result):
                resend_async = (
                    (lambda: original(*args, **fallback.fallback_kwargs))
                    if fallback is not None and refusal is None
                    else None
                )
                return _finish_async(
                    result, call, stream_call, state, make_observer, fallback, resend_async, refusal
                )
            return _handle(result, call, stream_call, state, make_observer)

        wrapper.__wrapped__ = original  # type: ignore[attr-defined]
        wrapper.__doc__ = original.__doc__
        if inspect.iscoroutinefunction(original):

            @functools.wraps(wrapper)
            def deferred(*args: Any, **kwargs: Any) -> Any:
                from ._core import _config

                if not _config.emit_spans:
                    return wrapper(*args, **kwargs)

                async def start() -> Any:
                    return await wrapper(*args, **kwargs)

                return start()

            return deferred
        return wrapper

    return interceptor


class _Call:
    """One intercepted call: where it is reported, and how a failure is recorded."""

    def __init__(
        self,
        interaction: Interaction | None,
        ephemeral: bool,
        provider: str,
        model: str | None,
        kwargs: dict[str, Any],
        on_response: OnResponse,
        started: int,
        input_messages: InputMessages | None = None,
        raw_response: bool = False,
        failed_calls: FailedCalls | None = None,
    ) -> None:
        self.input_messages = input_messages
        self.failed_calls = failed_calls
        self.raw_response = raw_response
        self.interaction = interaction
        self.ephemeral = ephemeral
        self.provider = provider
        self.model = model
        self.kwargs = kwargs
        self.on_response = on_response
        self.started = started
        self.details = {
            **(_call_details.get() or {}),
            "wrapper_span": begin_wrapper(interaction, started, provider=provider, model=model),
        }
        if raw_response:
            self.details["wrapper_span"].capture_content = False
            self.details["wrapper_span"].capture_kinds = SpanKinds()
            if ephemeral and interaction is not None:
                interaction._untracked = True

    def failed(self, exc: BaseException) -> None:
        """Record failure and complete its span without replacing the provider exception."""
        try:
            safe_call(self._complete_failure, exc)
        finally:
            release_call_capture(self.details)

    def _complete_failure(self, exc: BaseException) -> None:
        from ._span import finish_wrapper

        with wrapper_details(self.details, completion=True):
            kind = safe_call(error_type_for_exception, exc) or "api_error"
            handle = self.details.get("wrapper_span")
            if handle is not None:
                handle.error_type = kind
                handle.error = exc
            safe_call(self._failed, exc)
            finish_wrapper(
                handle,
                self.interaction,
                {
                    "provider": self.provider,
                    "model": self.model,
                    "requested_model": self.model,
                    "error_type": kind,
                    "usage_known": False,
                    "input_messages": None
                    if self.raw_response
                    else request_input(self.interaction, self.input_messages, self.kwargs),
                },
            )

    def _failed(self, exc: BaseException) -> None:
        if self.raw_response:
            if self.ephemeral and self.interaction is not None:
                safe_call(self.interaction.end)
            return
        completion = getattr(exc, "completion", None)
        if self.interaction is not None and completion is not None and not was_recorded(exc):
            # The OpenAI SDK's parse helpers raise on a completed (billed) call cut off or filtered:
            # record that call with its usage; the app got an exception, so the answer fails.
            safe_call(self.on_response, self.interaction, completion, self.model, self.started, self.kwargs)
            mark_recorded(exc)
            # Cut off at the output-token limit: incomplete; filtered: error.
            safe_call(self.interaction.note_outcome, status_for_exception(exc), error_type_for_exception(exc))
            if self.ephemeral:
                safe_call(self.interaction.end)
            return
        calls = None
        if self.failed_calls is not None and self.interaction is not None:
            calls = safe_call(self.failed_calls, self.interaction, self.details)
        record_error(
            self.interaction,
            self.ephemeral,
            self.provider,
            self.model,
            exc,
            self.started,
            request_input(self.interaction, self.input_messages, self.kwargs),
            call_count=calls or 1,
        )


async def _finish_async(
    awaitable: Any,
    call: _Call,
    is_stream: bool,
    state: Any,
    make_observer: MakeObserver,
    fallback: Prepared | None,
    resend: Callable[[], Any] | None,
    refusal: str | None,
) -> Any:
    retry = False
    try:
        with wrapper_details(call.details):
            result = await awaitable
    except BaseException as exc:
        if resend is None or (refusal := _refusal(fallback, exc)) is None:
            call.failed(exc)
            raise
        retry = True
    if retry and resend is not None and fallback is not None:
        state, call.kwargs = fallback.fallback_state, fallback.fallback_kwargs
        try:
            with wrapper_details(call.details):
                result = await resend()
        except BaseException as exc:
            call.failed(exc)
            raise
    if refusal == "named" and fallback is not None:
        safe_call(fallback.accepted)
    return _handle(result, call, is_stream, state, make_observer)


def _handle(result: Any, call: _Call, is_stream: bool, state: Any, make_observer: MakeObserver) -> Any:
    observed = result
    try:
        with wrapper_details(call.details, completion=True):
            observed = _handle_scoped(result, call, is_stream, state, make_observer)
            return observed
    finally:
        if not is_stream or observed is result:
            release_call_capture(call.details)


def _handle_scoped(result: Any, call: _Call, is_stream: bool, state: Any, make_observer: MakeObserver) -> Any:
    interaction = call.interaction
    if interaction is None:
        return result
    if call.raw_response:
        _finish_raw(call, result)
        if call.ephemeral:
            safe_call(interaction.end)
        return result
    if is_stream:
        observer = safe_call(make_observer, interaction, call.ephemeral, call.model, state, call.kwargs)
        if observer is None:
            finish_wrapper(
                call.details.get("wrapper_span"),
                interaction,
                {
                    "provider": call.provider,
                    "model": call.model,
                    "error_type": "span_capture_error",
                    "usage_known": False,
                },
            )
            handle = call.details.get("wrapper_span")
            if call.ephemeral and handle is not None and handle.span_id:
                safe_call(interaction.end)
            return result
        if isinstance(observer, BaseStreamObserver):
            observer.started_ns = call.started
            observer.setup_stream(result)
        return guarded_stream(
            lambda: wrap_stream(result, observer, interaction, call.ephemeral),
            result,
            interaction,
            call.ephemeral,
        )

    handle = call.details.get("wrapper_span")
    if result is None and handle is not None:
        handle.error_type = "response_extraction_error"
    try:
        call.on_response(interaction, result, call.model, call.started, call.kwargs)
    except Exception as exc:
        from ._errors import report

        report("internal", "response_extraction", exc)
        finish_wrapper(
            call.details.get("wrapper_span"),
            interaction,
            {
                "provider": call.provider,
                "model": call.model,
                "error_type": "response_extraction_error",
                "usage_known": False,
            },
        )
    else:
        finish_wrapper(
            call.details.get("wrapper_span"),
            interaction,
            {
                "provider": call.provider,
                "model": call.model,
                "usage_known": False,
            },
        )
    if call.ephemeral:
        safe_call(interaction.end)
    return result


def wrap_stream(stream: Any, observer: StreamObserver, interaction: Interaction, ephemeral: bool) -> Any:
    """Wrap a raw provider stream so the observer sees every chunk."""
    proxy_cls = AsyncStreamProxy if is_async_stream(stream) else SyncStreamProxy
    # Ephemeral interactions end with their only stream, so they need no registration.
    return proxy_cls(stream, observer, None if ephemeral else interaction)


def guarded_stream(make: Callable[[], Any], raw: Any, interaction: Interaction, ephemeral: bool) -> Any:
    """The observing proxy ``make()`` builds; the raw stream, untracked, when building it fails."""
    proxy = safe_call(make)
    if proxy is not None:
        return proxy
    handle = (_call_details.get() or {}).get("wrapper_span") or (_call_details.get() or {}).get(
        "invocation_span"
    )
    if handle is not None:
        handle._end("span_capture_error", failed=True)
    if ephemeral:
        safe_call(interaction.end)
    return raw


def request_input(
    interaction: Interaction | None, build: InputMessages | None, kwargs: dict[str, Any]
) -> list[dict[str, Any]] | None:
    """The request's GenAI messages, only when the call's content is captured; never raises."""
    if (
        interaction is None
        or build is None
        or not (interaction.captures_wrapper_content or interaction._wants_text)
    ):
        return None
    if "_captured_input_messages" in kwargs:
        return cast(list[dict[str, Any]] | None, kwargs["_captured_input_messages"])
    details = _call_details.get()
    if details is None:
        details = {}
    if "input_messages" in details:
        return cast(list[dict[str, Any]] | None, details["input_messages"])
    from ._call_content import _Budget, _Pass, _uncut, byte_free, capture_value, whole_budget

    capture = details.setdefault("content_capture", _Pass())

    # Controls retain base's own reads; only message content enters the telemetry pass.
    content = {
        k: v
        for k, v in kwargs.items()
        if k in {"messages", "input", "instructions", "system", "contents", "message"}
    }

    def whole() -> Any:
        return byte_free(build(_uncut(capture, content)), whole_budget())

    with interaction._sdk_scope():
        copied = _Budget()
        built = safe_call(capture_value, content, build, capture=capture, budget=copied)
        if (capture.cut or copied.cut) and interaction._wants_text:
            # A classifier's or evaluator's input isn't captured content: it gets the request main built.
            built = safe_call(whole)
        return cast(list[dict[str, Any]] | None, built)


def record_error(
    interaction: Interaction | None,
    ephemeral: bool,
    provider: str,
    model: str | None,
    exc: BaseException,
    started_ns: int | None = None,
    input_messages: list[dict[str, Any]] | None = None,
    *,
    call_count: int = 1,
) -> None:
    """Record a failed call (and end its ephemeral interaction), unless another wrapper recorded it.

    Never raises, so the caller always gets its own exception.
    """
    details = dict(_call_details.get() or {})
    details["wrapper_span"] = details.get("wrapper_span") or details.get("invocation_span")
    try:
        with call_details(details):
            safe_call(
                _record_error,
                interaction,
                ephemeral,
                provider,
                model,
                exc,
                started_ns,
                input_messages,
                call_count,
            )
    finally:
        release_call_capture(details)


def _record_error(
    interaction: Interaction | None,
    ephemeral: bool,
    provider: str,
    model: str | None,
    exc: BaseException,
    started_ns: int | None,
    input_messages: list[dict[str, Any]] | None = None,
    call_count: int = 1,
) -> None:
    from ._core import _config

    if interaction is None:
        return
    handle = (_call_details.get() or {}).get("wrapper_span")
    if handle is not None and handle.interaction is interaction:
        handle.error = exc
    kind = error_type_for_exception(exc)
    if was_recorded(exc):
        finish_wrapper(
            (_call_details.get() or {}).get("wrapper_span"),
            interaction,
            {
                "provider": provider,
                "model": model,
                "error_type": kind,
                "usage_known": False,
                "input_messages": input_messages,
            },
        )
        if ephemeral and handle is not None and handle.span_id:
            safe_call(interaction.end, status=status_for_exception(exc), error_type=kind)
        return
    safe_call(
        interaction.record_call,
        provider=provider,
        model=model,
        error_type=kind,
        # Known usage avoids holding spans-off error events for a response twin.
        usage_known=not _config.emit_spans,
        started_ns=started_ns,
        input_messages=input_messages,
        call_count=call_count,
        error_count=1,  # only the last of the calls failed
    )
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
    input_messages: InputMessages | None = None,
) -> Interceptor:
    """Interceptor for a ``.stream()`` helper that returns a stream manager.

    The helpers of both SDKs call the real ``create`` internally (not through the proxy)
    and read a private ``_raw_stream``. On enter we swap that raw stream for an observing
    proxy, so iteration, ``text_stream``, ``get_final_*()`` and ``until_done()`` are all
    seen. If a future SDK renames the attribute, the call still works but goes untracked.
    """

    def interceptor(original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            state, fallback = _prepared(prepare_stream, kwargs)
            manager = original(*args, **kwargs)
            if isinstance(manager, _StreamManagerProxy):
                return manager
            from ._core import _config

            if _config.emit_spans:
                interaction, ephemeral = None, False
            else:
                resolved = safe_call(resolve_interaction_for_call, analytics, integration)
                if resolved is None:
                    return manager
                interaction, ephemeral = resolved
                safe_call(interaction._note_request, request_messages(kwargs))
                if on_request is not None:
                    safe_call(on_request, interaction, kwargs)
            reopen = (lambda: original(*args, **fallback.fallback_kwargs)) if fallback is not None else None
            return _StreamManagerProxy(
                manager,
                interaction,
                ephemeral,
                provider,
                kwargs,
                make_observer,
                state,
                fallback,
                reopen,
                input_messages,
                analytics=analytics,
                integration=integration,
                on_request=on_request,
            )

        wrapper.__wrapped__ = original  # type: ignore[attr-defined]
        wrapper.__doc__ = original.__doc__
        return wrapper

    return interceptor


class _StreamManagerProxy:
    def __init__(
        self,
        manager: Any,
        interaction: Interaction | None,
        ephemeral: bool,
        provider: str,
        kwargs: dict[str, Any],
        make_observer: MakeObserver,
        state: Any,
        fallback: Prepared | None = None,
        reopen: Callable[[], Any] | None = None,
        input_messages: InputMessages | None = None,
        *,
        analytics: AnalyticsClient | None = None,
        integration: str = "openai",
        on_request: OnRequest | None = None,
    ) -> None:
        self._input_messages = input_messages
        self._analytics, self._integration, self._on_request = analytics, integration, on_request
        self._details = dict(_call_details.get() or {})
        self._manager = manager
        self._interaction = interaction
        self._ephemeral = ephemeral
        self._provider = provider
        self._kwargs = kwargs
        self._model = kwargs.get("model")
        self._make_observer = make_observer
        self._state = state
        self._fallback = fallback
        self._reopen = reopen
        self._started = time.time_ns()

    def _reopened(self, exc: BaseException) -> str | None:
        """After a refused request: swap in the manager of the caller's own request (the refusal)."""
        refusal = _refusal(self._fallback, exc) if self._reopen is not None else None
        if refusal is None or self._fallback is None or self._reopen is None:
            return None
        self._manager = self._reopen()
        self._state, self._kwargs = self._fallback.fallback_state, self._fallback.fallback_kwargs
        return refusal

    def _observe(self, stream: Any) -> Any:
        if self._interaction is None:
            return stream
        raw = getattr(stream, "_raw_stream", None)
        if raw is None:
            logger.debug(
                "rudderstack.ai: %s stream helper has no _raw_stream; call untracked", self._provider
            )
            self._finish_setup(unknown=True)
            return stream  # not observed, so nothing is emitted for it
        observer = safe_call(
            self._make_observer, self._interaction, self._ephemeral, self._model, self._state, self._kwargs
        )
        if observer is not None:
            if isinstance(observer, BaseStreamObserver):
                observer.started_ns = self._started
                observer.details = dict(self._details)
                observer.setup_stream(raw)
            stream._raw_stream = wrap_stream(raw, observer, self._interaction, self._ephemeral)
            return stream
        self._finish_setup()
        return stream

    def _finish_setup(self, *, unknown: bool = False) -> None:
        finish_wrapper(
            self._details.get("wrapper_span"),
            self._interaction,
            {
                "provider": self._provider,
                "model": self._model,
                "error_type": None if unknown else "span_capture_error",
                "usage_known": False,
            },
        )
        release_call_capture(self._details)

    def _observe_safely(self, stream: Any) -> Any:
        observed = safe_call(self._observe, stream)
        if observed is None:
            self._finish_setup()
        return stream

    def _begin_entry(self) -> None:
        from ._core import _config

        if _config.emit_spans:
            self._details = dict(_call_details.get() or {})
            resolved = safe_call(resolve_interaction_for_call, self._analytics, self._integration)
            self._interaction, self._ephemeral = resolved if resolved else (None, False)
        self._started = time.time_ns()
        self._details["wrapper_span"] = begin_wrapper(
            self._interaction, self._started, provider=self._provider, model=self._model
        )
        if self._interaction is not None:
            self._details.pop("input_messages", None)
            self._details.pop("content_capture", None)
            with call_details(self._details):
                self._details["input_messages"] = request_input(
                    self._interaction, self._input_messages, self._kwargs
                )
        if _config.emit_spans and self._interaction is not None:
            safe_call(self._interaction._note_request, request_messages(self._kwargs))
            if self._on_request is not None:
                with call_details(self._details):
                    safe_call(self._on_request, self._interaction, self._kwargs)

    def __enter__(self) -> Any:
        self._begin_entry()
        with call_details(self._details), wrapper_details(self._details):
            return self._enter_scoped()

    def _enter_scoped(self) -> Any:
        try:
            stream = self._enter()
        except BaseException as exc:
            record_error(
                self._interaction,
                self._ephemeral,
                self._provider,
                self._model,
                exc,
                self._started,
                request_input(self._interaction, self._input_messages, self._kwargs),
            )
            raise
        return self._observe_safely(stream)

    def _enter(self) -> Any:
        try:
            return self._manager.__enter__()
        except BaseException as exc:
            refusal = self._reopened(exc)
            if refusal is None:
                raise
        stream = self._manager.__enter__()
        if refusal == "named":
            safe_call(self._fallback.accepted)  # type: ignore[union-attr]
        return stream

    async def _aenter(self) -> Any:
        try:
            return await self._manager.__aenter__()
        except BaseException as exc:
            refusal = self._reopened(exc)
            if refusal is None:
                raise
        stream = await self._manager.__aenter__()
        if refusal == "named":
            safe_call(self._fallback.accepted)  # type: ignore[union-attr]
        return stream

    def __exit__(self, *exc_info: Any) -> Any:
        return self._manager.__exit__(*exc_info)

    async def __aenter__(self) -> Any:
        self._begin_entry()
        with call_details(self._details), wrapper_details(self._details):
            return await self._aenter_scoped()

    async def _aenter_scoped(self) -> Any:
        try:
            stream = await self._aenter()
        except BaseException as exc:
            record_error(
                self._interaction,
                self._ephemeral,
                self._provider,
                self._model,
                exc,
                self._started,
                request_input(self._interaction, self._input_messages, self._kwargs),
            )
            raise
        return self._observe_safely(stream)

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
        # The request's model; sent only when the response names another (a dated snapshot is the same).
        self.requested_model: str | None = model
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
        self.cost_usd: Any = None
        self.service_tier: str | None = None  # as the provider reports it; the core normalises it
        self.server_tool_calls: dict[str, int] | None = None  # billed per call, by kind
        self.finish_reason: str | None = None
        self.tool_call_ids: list[str | None] = []
        self.tool_names: list[str | None] = []  # aligned with tool_call_ids
        self.tool_args: list[Any] = []  # aligned with tool_call_ids
        self.tool_shown: dict[int, Any] = {}  # position -> arguments as the app's serializers show them
        self.tool_shown_ids: dict[int, Any] = {}  # captured IDs, separate from bookkeeping identities
        self.mcp_servers: list[str | None] = []  # aligned with tool_call_ids when populated
        self._text_chars = 0
        self.text_parts: list[str] = []  # the answer's text, only for a classifier, evaluator or output_text
        self.input_messages: list[dict[str, Any]] | None = None  # set by the integration, for input_messages
        self.started_ns: int | None = None  # set by the interceptor
        self.details = dict(_call_details.get() or {})
        if "wrapper_span" not in self.details:
            self.details["wrapper_span"] = self.details.get("invocation_span")

    def note_first_token(self) -> None:
        """Record the first streamed output for this call and the answer."""
        if self.interaction._paused_at is not None or self.interaction.ended:
            return
        self.details.setdefault("first_token_ns", time.time_ns())
        self.interaction.mark_first_token()

    def add_text(self, text: Any) -> None:
        """Keep a chunk of the answer's text, when a classifier, evaluator or ``output_text`` needs it.

        Observers pass the text read from :meth:`shown`, so the streamed object's serializers decide it.
        """
        if not isinstance(text, str):
            return
        if self.interaction._wants_text:
            self.text_parts.append(text)
        elif self.interaction.captures_wrapper_content and self._text_chars < MAX_CHARS:
            self.text_parts.append(text[: MAX_CHARS - self._text_chars])  # output_text is cut there
            self._text_chars += len(text)

    def shown(self, holder: Any) -> Any:
        """``holder`` as its app serializers show it, for captured content; ``holder`` itself without one.

        Observers resolve each streamed delta, part or item once and read its text and tool arguments here.
        """
        interaction = self.interaction
        if holder is None or not (interaction.captures_wrapper_content or interaction._wants_text):
            return holder
        from ._call_content import _DROP, _Pass, _uncut, null_values, whole_budget

        with interaction._sdk_scope():
            capture = _Pass()
            # The text and arguments are read from this view, so it is read whole, as main read it.
            resolved = _uncut(capture, holder)
        return (
            null_values(resolved, whole_budget()) if capture.serialized and resolved is not _DROP else holder
        )

    def record_tool_results(self) -> None:
        """Results of tools the provider SDK ran during the stream (Google automatic function calling)."""

    def capture_args(self) -> list[Any]:
        """Each tool call's arguments for captured content: the serializer's view where it has one."""
        return [self.tool_shown.get(i, args) for i, args in enumerate(self.tool_args)]

    def output_tool_calls(self) -> list[dict[str, Any]] | None:
        """The tools seen so far as ``output_tool_calls``, only when the call's content is captured."""
        if not self.tool_call_ids or not self.interaction.captures_wrapper_content:
            return None
        return tool_calls(
            [
                {"id": self.tool_shown_ids.get(at), "name": n, "args": a}
                for at, (n, a) in enumerate(zip(self.tool_names, self.capture_args(), strict=False))
            ]
        )

    def on_stream(self, stream: Any) -> None:
        """See the provider's stream object before its first chunk (e.g. its HTTP response headers)."""

    def setup_stream(self, stream: Any) -> None:
        """Contain setup failures and finish only the invocation span with error status."""

        def setup() -> bool:
            self.on_stream(stream)
            return True

        if safe_call(setup) is None:
            finish_wrapper(
                self.details.get("wrapper_span"),
                self.interaction,
                {
                    "provider": self.provider,
                    "model": self.model,
                    "usage_known": False,
                    "error_type": "span_capture_error",
                },
            )

    def stream_complete(self) -> bool:
        """Whether a provider terminal has already been observed."""
        return bool(
            self.finish_reason or getattr(self, "stopped", False) or getattr(self, "final_response", None)
        )

    def finish(self, status: str | None, exc: BaseException | None) -> None:
        handle = self.details.get("wrapper_span")
        if handle is not None and exc is not None:
            handle.error = exc
        if status == "error" and exc is not None:
            kind = error_type_for_exception(exc)
            if kind != "cancelled":  # a task cancelled mid-stream is the consumer going away: see below
                if not was_recorded(exc):  # a wrapper underneath (a client wrapped twice) recorded it
                    # Tokens seen before the failure are reported; partial usage stays unpriced.
                    self.interaction.record_call(
                        provider=self.provider,
                        model=self.model,
                        requested_model=self.requested_model,
                        input_tokens=self.input_tokens or 0,
                        output_tokens=self.output_tokens or 0,
                        reasoning_tokens=self.reasoning_tokens,
                        call_count=self.call_count,  # earlier requests of the stream (Google AFC)
                        error_count=1,
                        cached_input_tokens=self.cached_input_tokens,
                        cache_write_tokens=self.cache_write_tokens,
                        cache_write_1h_tokens=getattr(self, "cache_write_1h", 0),
                        response_id=self.response_id,
                        error_type=kind,
                        usage_known=False,
                        started_ns=self.started_ns,
                        service_tier=self.service_tier,
                        server_tool_calls=self.server_tool_calls,
                        # What arrived before the failure.
                        input_messages=self.input_messages,
                        output_text="".join(self.text_parts) or None,
                        output_tool_calls=self.output_tool_calls(),
                    )
                    mark_recorded(exc)
                else:
                    finish_wrapper(
                        self.details.get("wrapper_span"),
                        self.interaction,
                        {
                            "provider": self.provider,
                            "model": self.model,
                            "requested_model": self.requested_model,
                            "error_type": kind,
                            "usage_known": False,
                            "input_messages": self.input_messages,
                        },
                    )
                if self.tool_call_ids:  # tools the model invoked before the stream failed
                    self.interaction.record_tool_call(
                        tool_call_ids=self.tool_call_ids,
                        tool_names=self.tool_names,
                        tool_args=self.tool_args,
                        _capture_args=self.capture_args(),
                        mcp_servers=self.mcp_servers,
                    )
                    self.record_tool_results()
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
        recorded = self.interaction.record_call(
            error_type="cancelled" if status == "cancelled" else None,
            provider=self.provider,
            model=self.model,
            requested_model=self.requested_model,
            input_tokens=self.input_tokens or 0,
            output_tokens=self.output_tokens or 0,
            reasoning_tokens=self.reasoning_tokens,
            call_count=self.call_count,
            cached_input_tokens=self.cached_input_tokens,
            cache_write_tokens=self.cache_write_tokens,
            cache_write_1h_tokens=getattr(self, "cache_write_1h", 0),
            cost_usd=None if status == "cancelled" else self.cost_usd,
            response_id=self.response_id,
            finish_reason=self.finish_reason,
            usage_known=usage_known,
            started_ns=self.started_ns,
            service_tier=self.service_tier,
            server_tool_calls=self.server_tool_calls,
            input_messages=self.input_messages,
            output_text="".join(self.text_parts) or None,
            output_tool_calls=self.output_tool_calls(),
        )
        self.interaction._note_answer("".join(self.text_parts))
        if recorded and self.tool_call_ids:  # a repeated response (same ID) must not add its tool calls again
            self.interaction.record_tool_call(
                tool_call_ids=self.tool_call_ids,
                tool_names=self.tool_names,
                tool_args=self.tool_args,
                _capture_args=self.capture_args(),
                mcp_servers=self.mcp_servers,
            )
            self.record_tool_results()
        if self.ephemeral:
            self.interaction.end()  # status derived from the recorded call


def scoped_interceptor(interceptor: Interceptor, details: dict[str, Any]) -> Interceptor:
    """Retain app call metadata across sync and async provider calls (internal)."""

    def apply(original: Callable[..., Any]) -> Callable[..., Any]:
        tracked = interceptor(original)

        @functools.wraps(tracked)
        def run(*args: Any, **kwargs: Any) -> Any:
            inherited = _call_details.get() or {}
            effective = {**inherited, **{k: v for k, v in details.items() if v is not None}}
            with call_details(effective):
                result = tracked(*args, **kwargs)
            if inspect.isawaitable(result):

                async def finish() -> Any:
                    with call_details(effective):
                        return await result

                return finish()
            return result

        return run

    return apply


def _finish_raw(call: _Call, result: Any) -> None:
    from ._span import finish_wrapper

    status = get(get(result, "http_response"), "status_code", get(result, "status_code"))
    finish_wrapper(
        call.details.get("wrapper_span"),
        call.interaction,
        {
            "provider": call.provider,
            "model": call.model,
            "requested_model": call.model,
            "usage_known": False,
            **({"error_type": "api_error"} if status and status >= 400 else {}),
        },
        http_status=status,
    )


def build_raw_streaming_interceptor(
    *,
    provider: str,
    integration: str,
    analytics: AnalyticsClient | None,
    make_observer: MakeObserver | None = None,
    input_messages: InputMessages | None = None,
) -> Interceptor:
    """Observe raw HTTP streaming-response managers without consuming their bodies."""

    def interceptor(original: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(original)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            from ._core import _config, framework_stream

            manager = original(*args, **kwargs)
            # None until the Agents integration is imported.
            streamed = kwargs.get("stream") is True and framework_stream is not None
            parsed = make_observer if streamed and safe_call(framework_stream) else None
            if not _config.emit_spans and parsed is None:
                # Untracked, but a framework model call it belongs to still learns whose scope it runs in.
                framework = safe_call(current_framework_call)
                if framework is not None:
                    safe_call(framework.requested_model, kwargs.get("model"))
                return manager
            if isinstance(manager, _RawResponseManager):
                return manager
            return _RawResponseManager(
                manager, provider, integration, analytics, kwargs, parsed, input_messages
            )

        return wrapper

    return interceptor


class _RawResponseManager:
    def __init__(
        self,
        manager: Any,
        provider: str,
        integration: str,
        analytics: AnalyticsClient | None,
        kwargs: Any,
        make_observer: MakeObserver | None = None,
        input_messages: InputMessages | None = None,
    ) -> None:
        self.manager, self.provider, self.integration, self.analytics, self.kwargs = (
            manager,
            provider,
            integration,
            analytics,
            kwargs,
        )
        self.details = dict(_call_details.get() or {})
        self.call: _Call | None = None
        self.make_observer = make_observer
        self.input_messages = input_messages if make_observer is not None else None

    def _begin(self) -> _Call:
        framework = safe_call(current_framework_call)
        if framework is not None:
            safe_call(framework.requested_model, self.kwargs.get("model"))
        resolved = safe_call(resolve_interaction_for_call, self.analytics, self.integration)
        interaction, ephemeral = resolved if resolved else (None, False)
        self.call = _Call(
            interaction,
            ephemeral,
            self.provider,
            self.kwargs.get("model"),
            self.kwargs,
            lambda *args: None,
            time.time_ns(),
            input_messages=self.input_messages,
            raw_response=self.make_observer is None,
        )
        if framework is not None:
            self.call.details["framework_call"] = framework
        self.details = self.call.details
        return self.call

    def _finish(self, call: _Call, raw: Any) -> Any:
        if (make_observer := self.make_observer) is not None:
            # Agents consumes parse()'s typed SSE stream. Observe only that stream; never read
            # a raw body ourselves, and keep ordinary raw HTTP calls span-only.
            def intercept(parse: Callable[..., Any]) -> Callable[..., Any]:
                def wrapped(*args: Any, **kwargs: Any) -> Any:
                    result = parse(*args, **kwargs)
                    if inspect.isawaitable(result):

                        async def observed() -> Any:
                            return _handle(await result, call, True, None, make_observer)

                        return observed()
                    return _handle(result, call, True, None, make_observer)

                return wrapped

            return ClientProxy(raw, {("parse",): intercept})
        if call.interaction is not None:
            _finish_raw(call, raw)
            if call.ephemeral:
                safe_call(call.interaction.end)
        return raw

    def __enter__(self) -> Any:
        call = self._begin()
        with wrapper_details(self.details):
            try:
                result = self.manager.__enter__()
            except BaseException as exc:
                call.failed(exc)
                raise
            return self._finish(call, result)

    async def __aenter__(self) -> Any:
        call = self._begin()
        with wrapper_details(self.details):
            try:
                result = await self.manager.__aenter__()
            except BaseException as exc:
                call.failed(exc)
                raise
            return self._finish(call, result)

    def __exit__(self, *exc: Any) -> Any:
        return self.manager.__exit__(*exc)

    async def __aexit__(self, *exc: Any) -> Any:
        return await self.manager.__aexit__(*exc)

    def __getattr__(self, key: str) -> Any:
        return getattr(self.manager, key)
