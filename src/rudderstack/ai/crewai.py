"""CrewAI event-bus integration, including its default native model providers.

Instrument once at startup. Crew kickoffs open an interaction when none is active and
wait only for SDK event recording before returning. For direct Agent, LiteAgent or Flow runs,
call :func:`flush` inside your ``ai_interaction`` after the run, including on its exception path.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import importlib
import inspect
import re
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from weakref import WeakKeyDictionary

from . import _core
from ._bounded import BoundedDict
from ._call_content import Projection, tool_calls
from ._core import AnalyticsClient, Interaction, current_interaction, safe_call
from ._intercept import get, parse_arguments
from ._providers import gemini_finish_reason, normalize_provider, router_vendor
from ._proxy import ClientProxy
from .anthropic import _input_messages as _anthropic_input_messages
from .openai import _chat_input_messages

__all__ = ["flush", "instrument_crewai", "uninstrument_crewai"]

INTEGRATION = "crewai"
_lock = threading.RLock()
_handler_condition = threading.Condition()
_pending_handlers: WeakKeyDictionary[Interaction, int] = WeakKeyDictionary()


@dataclass
class _Event:
    interaction: Interaction
    timestamp: int
    kind: str
    data: dict[str, Any]


@dataclass
class _RunState:
    starts: BoundedDict[str, tuple[int, dict[str, Any]]] = field(
        default_factory=lambda: BoundedDict("crewai.calls")
    )
    tool_starts: BoundedDict[str, int] = field(default_factory=lambda: BoundedDict("crewai.tool_starts"))
    tools: BoundedDict[tuple[str | int, str], str] = field(
        default_factory=lambda: BoundedDict("crewai.tools")
    )


_run_states: WeakKeyDictionary[Interaction, _RunState] = WeakKeyDictionary()
_event_types: set[type[Any]] = set()
_patches: list[tuple[Any, str, Any, Any]] = []
_bus: Any = None


@dataclass
class _Request:
    source: Any
    asynchronous: bool
    arguments: dict[str, Any]


_request: contextvars.ContextVar[_Request | None] = contextvars.ContextVar("crewai.request", default=None)
_direct_completion: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "crewai.direct_completion", default=False
)


def _patch(target: Any, name: str, wrapped: Any) -> None:
    original = inspect.getattr_static(target, name)
    setattr(target, name, wrapped)
    _patches.append((target, name, original, wrapped))


def _wrap_llm(original: Any, asynchronous: bool) -> Any:
    signature = inspect.signature(original)

    def prepare(args: Any, kwargs: Any) -> Any:
        arguments = signature.bind(*args, **kwargs).arguments
        interaction = current_interaction()
        metadata = {
            "available_functions": bool(arguments.get("available_functions")),
            "from_agent": arguments.get("from_agent"),
            "from_task": arguments.get("from_task"),
            "messages": arguments.get("messages") if interaction and interaction.capture_content else None,
        }
        return _request.set(_Request(args[0], asynchronous, metadata))

    if asynchronous:

        @functools.wraps(original)
        async def awrapper(*args: Any, **kwargs: Any) -> Any:
            token = prepare(args, kwargs)
            try:
                return await original(*args, **kwargs)
            finally:
                _request.reset(token)

        return awrapper

    @functools.wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        token = prepare(args, kwargs)
        try:
            return original(*args, **kwargs)
        finally:
            _request.reset(token)

    return wrapper


def _patch_llm(cls: Any, name: str) -> None:
    if any(target is cls and attr == name for target, attr, _, _ in _patches):
        return
    original = cls.__dict__.get(name)
    if original is None:
        return
    _patch(cls, name, _wrap_llm(original, name == "acall"))
    provider = cls.__module__.split(".providers.")[-1].split(".")[0]
    observers: dict[str, list[tuple[str, str | None, str]]] = {
        "anthropic": [("_extract_finish_reason_and_id", "_extract_anthropic_token_usage", "anthropic")],
        "openai": [
            ("_extract_chat_finish_reason_and_id", "_extract_openai_token_usage", "chat"),
            ("_extract_responses_finish_reason_and_id", "_extract_responses_token_usage", "responses"),
        ],
        "azure": [("_extract_finish_reason_and_id", "_extract_azure_token_usage", "chat")],
        "gemini": [("_extract_finish_reason_and_id", "_extract_token_usage", "gemini")],
        "bedrock": [("_extract_finish_reason_and_id", None, "bedrock")],
    }
    for extractor, usage, shape in observers.get(provider, []):
        if not any(target is cls and attr == extractor for target, attr, _, _ in _patches):
            _observe_response(cls, extractor, usage, shape)


def _response_tools(response: Any, shape: str) -> list[Any]:
    if shape == "anthropic":
        return [c for c in get(response, "content", []) if get(c, "type") == "tool_use"]
    if shape == "responses":
        return [c for c in get(response, "output", []) if get(c, "type") == "function_call"]
    if shape == "bedrock":
        message = get(get(response, "output"), "message")
        return [get(c, "toolUse") for c in get(message, "content", []) if get(c, "toolUse")]
    if shape == "gemini":
        candidates = get(response, "candidates") or []
        content = get(candidates[0], "content") if candidates else None
        return [c for c in get(content, "parts", []) if get(c, "function_call")]
    choices = get(response, "choices") or []
    if not choices:
        return []
    return get(get(choices[0], "message"), "tool_calls", []) or []


def _tool(call: Any, capture: bool) -> dict[str, Any]:
    function = get(call, "function") or get(call, "function_call") or call
    arguments = get(call, "input")
    if arguments is None:
        arguments = get(function, "args", get(function, "arguments"))
    return {
        "id": get(call, "call_id") or get(call, "id") or get(call, "toolUseId") or get(function, "id"),
        "name": get(function, "name"),
        "args": parse_arguments(arguments) if capture else None,
    }


def _shown_tool_calls(requested: list[dict[str, Any]]) -> Callable[[Any], Any]:
    """``requested`` as captured content, each ID as the response's serializers show it."""

    def project(shown: Any) -> Any:
        ids = [_tool(s, False)["id"] for s in shown] if isinstance(shown, list) else []
        return tool_calls(
            [
                {"id": ids[n] if n < len(ids) else None, "name": c["name"], "args": c["args"]}
                for n, c in enumerate(requested)
            ]
        )

    return project


def _observe_response(cls: Any, extractor: str, usage: str | None, shape: str) -> None:
    # Observe native tool metadata before local execution can return without a provider completion.
    extract = getattr(cls, extractor)

    def record_response(response: Any, result: Any) -> None:
        request = _request.get()
        calls = _response_tools(response, shape)
        if request and request.arguments.get("available_functions") and calls:
            events = importlib.import_module("crewai.events")
            event = events.LLMCallCompletedEvent(
                response=calls,
                call_type="tool_call",
                model=request.source.model,
                call_id=importlib.import_module("crewai.llms.base_llm").get_current_call_id(),
                usage=getattr(request.source, usage)(response) if usage else get(response, "usage"),
                finish_reason=result[0],
                response_id=result[1],
                messages=request.arguments.get("messages"),
                from_agent=request.arguments.get("from_agent"),
                from_task=request.arguments.get("from_task"),
            )
            _listen(request.source, event)

    @functools.wraps(extract)
    def response_metadata(response: Any) -> Any:
        result = extract(response)
        safe_call(record_response, response, result)
        return result

    _patch(cls, extractor, staticmethod(response_metadata))


def _instrument_llms() -> None:
    base = importlib.import_module("crewai.llms.base_llm").BaseLLM
    original = base._wrap_call_method.__func__
    emit_completed = base._emit_call_completed_event
    signature = inspect.signature(emit_completed)

    @functools.wraps(emit_completed)
    def completion(source: Any, *args: Any, **kwargs: Any) -> Any:
        # Record tool requests at emit so listener workers cannot execute them before their request event.
        def record() -> None:
            arguments = dict(signature.bind(source, *args, **kwargs).arguments)
            arguments.pop("self", None)
            event = importlib.import_module("crewai.events").LLMCallCompletedEvent(
                **arguments,
                model=source.model,
                call_id=importlib.import_module("crewai.llms.base_llm").get_current_call_id(),
            )
            _listen(source, event)

        safe_call(record)
        token = _direct_completion.set(True)
        try:
            return emit_completed(source, *args, **kwargs)
        finally:
            _direct_completion.reset(token)

    _patch(base, "_emit_call_completed_event", completion)

    def wrap_method(cls: Any, name: str) -> None:
        original(cls, name)
        with _lock:
            _patch_llm(cls, name)

    _patch(base, "_wrap_call_method", classmethod(wrap_method))

    def visit(cls: Any) -> None:
        for child in cls.__subclasses__():
            for name in ("call", "acall"):
                _patch_llm(child, name)
            visit(child)

    visit(base)


def _provider(source: Any, model: str | None) -> str:
    label = get(source, "provider") or get(source, "custom_llm_provider")
    if isinstance(label, str) and label:
        return normalize_provider(label) or label
    module = type(source).__module__
    if ".providers." in module:
        label = module.split(".providers.", 1)[1].split(".", 1)[0]
        return normalize_provider(label) or label
    return router_vendor("litellm", model) or "litellm"


def _error(error: Any) -> str:
    if isinstance(error, BaseException):
        return _core.error_type_for_exception(error)
    # CrewAI drops exceptions; only explicit status/class hints refine the default api_error.
    text = str(error)
    match = re.search(r"(?:Error code:|status(?:_code)?[=: ]+|HTTP)\s*(\d{3})\b", text, re.I)
    status = int(match[1]) if match else None
    return _core.error_type_for(text, status, RuntimeError(text))


def _wrapped_failure(source: Any) -> bool:
    request = _request.get()
    slot = "_async_client" if request and request.asynchronous else "_client"
    if request is not None and request.source is source and isinstance(get(source, slot), ClientProxy):
        return True
    lite = sys.modules.get("rudderstack.ai.litellm")
    module = sys.modules.get("litellm")
    return type(source).__module__ == "crewai.llm" and lite is not None and module in lite._states


def _listen(source: Any, event: Any) -> None:
    interaction = current_interaction()
    if interaction is None or interaction.ended or _core._suppressed.get():
        return
    with _handler_condition:
        _pending_handlers[interaction] = _pending_handlers.get(interaction, 0) + 1
    try:
        _handle_event(source, event)
    finally:
        with _handler_condition:
            remaining = _pending_handlers[interaction] - 1
            if remaining:
                _pending_handlers[interaction] = remaining
            else:
                del _pending_handlers[interaction]
            _handler_condition.notify_all()


def _handle_event(source: Any, event: Any) -> None:
    interaction = current_interaction()
    if interaction is None or interaction.ended or _core._suppressed.get():
        return
    kind = event.type
    if kind == "llm_call_completed" and _direct_completion.get():
        return
    data: dict[str, Any] = {
        "call_id": get(event, "call_id"),
        "agent_name": get(event, "agent_role"),
        "started_event_id": get(event, "started_event_id"),
        "source_key": id(source),
        "agent_key": get(event, "agent_id") or get(event, "agent_key") or get(event, "agent_role"),
    }
    if kind.startswith("llm_call"):
        model = get(event, "model") or get(source, "model")
        data.update(model=model, provider=_provider(source, model))
        if kind == "llm_call_completed":
            # Ignore duplicate local-tool completions, which lack native usage/response metadata.
            if (
                get(get(event, "call_type"), "value", get(event, "call_type")) == "tool_call"
                and get(event, "usage") is None
                and not get(event, "response_id")
            ):
                return
            response = event.response
            calls = response if isinstance(response, list) else []
            data["requested_tools"] = [_tool(c, interaction.capture_content) for c in calls]
            data.update(
                usage_fields=_usage(get(event, "usage"), data["provider"]),
                response_id=get(event, "response_id"),
                finish_reason=get(event, "finish_reason"),
            )
            if interaction.capture_content:
                data["answer"] = event.response if isinstance(event.response, str) else None
            if interaction.captures_wrapper_content:
                response = event.response
                calls = response if isinstance(response, list) else []
                data["content"] = {
                    "input_messages": _input(data["provider"], get(event, "messages")),
                    "output_text": response if isinstance(response, str) else None,
                    # The native IDs stay in requested_tools for tool bookkeeping.
                    "output_tool_calls": Projection(calls, _shown_tool_calls(data["requested_tools"])),
                }
        elif kind == "llm_call_failed":
            if _wrapped_failure(source):
                return  # the wrapper has already recorded the actual exception
            data["error_type"] = _error(event.error)
        elif interaction.capture_content:
            data["prompt"] = get(event, "messages")
            if interaction.captures_wrapper_content:
                data["content"] = {"input_messages": _input(data["provider"], data["prompt"])}
    elif kind.startswith(("tool_usage", "tool_failure")):
        data.update(tool_name=event.tool_name)
        if interaction.capture_content:
            data["tool_args"] = parse_arguments(event.tool_args)
        if kind == "tool_usage_finished":
            data.update(
                duration_ms=max(0, (event.finished_at - event.started_at).total_seconds() * 1000),
                error=event.failure is not None,
                from_cache=event.from_cache,
            )
            if interaction.capture_content:
                data["result"] = event.output
        elif kind in ("tool_usage_error", "tool_failure_detected"):
            data.update(error=True, error_type=_error(get(event, "error")))
    _record(event.event_id, _Event(interaction, int(event.timestamp.timestamp() * 1_000_000_000), kind, data))


def _input(provider: str, value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        value = [{"role": "user", "content": value}]
    build = _anthropic_input_messages if provider == "anthropic" else _chat_input_messages
    return build({"messages": value or []})


def _usage(usage: dict[str, Any] | None, provider: str) -> dict[str, Any]:
    u = usage or {}
    cached = u.get(
        "cached_prompt_tokens", u.get("cacheReadInputTokens", u.get("cacheReadInputTokenCount", 0))
    )
    created = u.get(
        "cache_creation_tokens", u.get("cacheWriteInputTokens", u.get("cacheWriteInputTokenCount", 0))
    )
    input_tokens = u.get(
        "input_tokens", u.get("prompt_tokens", u.get("prompt_token_count", u.get("inputTokens", 0)))
    )
    # Bedrock Converse inputTokens excludes cache reads/writes; CrewAI forwards that raw dict.
    if provider == "aws.bedrock":
        input_tokens += (cached or 0) + (created or 0)
    details = u.get("completion_tokens_details") or {}
    return {
        "input_tokens": input_tokens or 0,
        "output_tokens": u.get("output_tokens", u.get("completion_tokens", u.get("outputTokens", 0))) or 0,
        "cached_input_tokens": cached or get(u.get("prompt_tokens_details"), "cached_tokens", 0) or 0,
        "cache_write_tokens": created or u.get("cache_creation_input_tokens", 0) or 0,
        "reasoning_tokens": u.get("reasoning_tokens", details.get("reasoning_tokens")),
        "usage_known": usage is not None,
    }


def _record(event_id: str, pending: _Event) -> None:
    """Settle pairing state, then report outside the event-bus lock."""
    actions: list[Callable[[], Any]] = []
    with _lock:
        _settle_record(event_id, pending, actions)
    for action in actions:
        action()


def _settle_record(event_id: str, pending: _Event, actions: list[Callable[[], Any]]) -> None:
    """Record accounting immediately; only start/pairing metadata may be evicted."""
    i, kind, d = pending.interaction, pending.kind, pending.data
    if i.ended:
        return
    state = _run_states.setdefault(i, _RunState())
    key = d.get("call_id") or ""
    if kind == "llm_call_started":
        cap = state.starts.set_silent(key, (pending.timestamp, d.get("content", {})))
        actions.append(functools.partial(state.starts.report_eviction, cap))
        if d.get("prompt"):
            actions.append(functools.partial(safe_call, i._note_request, d["prompt"]))
    elif kind in ("llm_call_completed", "llm_call_failed"):
        started, input_content = state.starts.pop(key, (None, {}))
        reason = d.get("finish_reason")
        reason = reason if isinstance(reason, str) else ""
        reason = {
            "end_turn": "stop",
            "stop_sequence": "stop",
            "max_tokens": "length",
            "tool_use": "tool_calls",
            "content_filtered": "content_filter",
        }.get(reason, reason)
        reason = gemini_finish_reason(reason)
        actions.append(
            functools.partial(
                safe_call,
                i.record_call,
                provider=d["provider"],
                model=d["model"],
                response_id=d.get("response_id"),
                finish_reason=reason,
                agent_name=d.get("agent_name"),
                error_type=d.get("error_type"),
                started_ns=started,
                ended_ns=pending.timestamp,
                integration=INTEGRATION,
                **d.get("usage_fields", {"usage_known": False}),
                **d.get("content", input_content),
            )
        )
        for call in d.get("requested_tools", []):
            actions.append(
                functools.partial(
                    safe_call,
                    i.record_tool_call,
                    tool_call_ids=[call["id"] or f"crewai:request:{event_id}:{call['name']}"],
                    tool_names=[call["name"]],
                    tool_args=[call["args"]],
                    agent_name=d.get("agent_name"),
                )
            )
        if d.get("answer"):
            actions.append(functools.partial(safe_call, i._note_answer, d["answer"]))
    elif kind.startswith(("tool_usage", "tool_failure")):
        tool_key = (d.get("agent_key") or d["source_key"], d["tool_name"])
        tool_id = d.get("started_event_id") or state.tools.get(tool_key) or event_id
        tool_id = "span:crewai:" + tool_id.removeprefix("span:crewai:")
        if kind == "tool_usage_started":
            cap = state.tools.set_silent(tool_key, tool_id)
            actions.append(functools.partial(state.tools.report_eviction, cap))
            cap = state.tool_starts.set_silent(tool_id, pending.timestamp)
            actions.append(functools.partial(state.tool_starts.report_eviction, cap))
        actions.append(
            functools.partial(
                safe_call,
                i.record_tool_call,
                tool_call_ids=[tool_id],
                tool_names=[d["tool_name"]],
                tool_args=[d.get("tool_args")],
                agent_name=d.get("agent_name"),
                span=True,
                started_ns=pending.timestamp,
            )
        )
        if kind != "tool_usage_started":
            duration = d.get("duration_ms")
            if kind == "tool_usage_error" and duration is None and tool_id in state.tool_starts:
                duration = max(0, (pending.timestamp - state.tool_starts[tool_id]) / 1_000_000)
            # Cache hits are successful logical uses, with zero execution time.
            actions.append(
                functools.partial(
                    safe_call,
                    i.record_tool_result,
                    tool_id,
                    error=d.get("error"),
                    error_type=d.get("error_type"),
                    duration_ms=0 if d.get("from_cache") else duration,
                    **({"result": d["result"]} if "result" in d else {}),
                )
            )


def _observe_emit(original: Any) -> Any:
    @functools.wraps(original)
    def emit(bus: Any, source: Any, event: Any, *args: Any, **kwargs: Any) -> Any:
        result = original(bus, source, event, *args, **kwargs)
        interaction = current_interaction()
        if type(event) in _event_types and interaction is not None:
            # Record after emit prepares pairing metadata; shared bus handler jobs can block each other.
            safe_call(_listen, source, event)
        return result

    return emit


def flush() -> bool:
    """Wait only for SDK event recording before ending a direct Agent/Flow interaction.

    Events are recorded at emission, so a completed run normally has no pending SDK
    handlers. Concurrent emitters in the current interaction are given up to one second;
    outside an interaction, wait for all SDK handlers. Application handlers are never
    awaited. A timeout never changes the run's outcome.

    Returns:
        Whether SDK handlers completed within one second. Tracking errors are reported
        through the SDK's error handler and never raised into the caller.
    """
    interaction = current_interaction()
    with _handler_condition:
        return _handler_condition.wait_for(
            lambda: not _pending_handlers.get(interaction, 0) if interaction else not _pending_handlers,
            timeout=1.0,
        )


def _begin(analytics: AnalyticsClient | None) -> tuple[Interaction | None, Any]:
    if current_interaction() is not None:
        return None, None
    resolved = _core.resolve_interaction_for_call(analytics, INTEGRATION)
    if resolved is None:
        return None, None
    interaction, _ = resolved
    return interaction, _core._interaction_var.set(interaction)


def _finish(owned: Interaction | None, token: Any, error: BaseException | None, result: Any) -> None:
    interaction = current_interaction()
    if interaction is not None and error is None:
        safe_call(interaction.note_outcome, "success")
        if interaction.capture_content:
            safe_call(interaction._note_answer, get(result, "raw", result))
    if owned is not None:
        if error is not None:
            safe_call(
                owned.note_outcome,
                _core.status_for_exception(error),
                _core.answer_error_type_for_exception(error),
            )
        safe_call(owned.end)
        _core._interaction_var.reset(token)


def _wrap(original: Any, analytics: AnalyticsClient | None) -> Any:
    if inspect.iscoroutinefunction(original):

        @functools.wraps(original)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            if get(args[0], "stream"):
                return await original(*args, **kwargs)
            prepared = safe_call(_begin, analytics)
            owned, token = prepared or (None, None)
            error = None
            result = None
            try:
                result = await original(*args, **kwargs)
                return result
            except BaseException as exc:
                error = exc
                raise
            finally:
                try:
                    await asyncio.to_thread(safe_call, flush)
                finally:
                    _finish(owned, token, error, result)

        return async_wrapper

    @functools.wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        # The streaming iterator's kickoff worker owns the run boundary.
        if get(args[0], "stream"):
            return original(*args, **kwargs)
        prepared = safe_call(_begin, analytics)
        owned, token = prepared or (None, None)
        error = None
        result = None
        try:
            result = original(*args, **kwargs)
            return result
        except BaseException as exc:
            error = exc
            raise
        finally:
            safe_call(flush)
            _finish(owned, token, error, result)

    return wrapper


def instrument_crewai(*, analytics: AnalyticsClient | None = None) -> None:
    """Track CrewAI native and LiteLLM model calls and tool executions; repeated calls are no-ops.

    Args:
        analytics: Client used for automatically opened kickoff interactions, falling back
            to ``ai_context`` and ``configure``. Explicit interactions use their own client.
    """
    global _bus
    events = importlib.import_module("crewai.events")
    crew = importlib.import_module("crewai").Crew
    with _lock:
        if _bus is not None:
            return
        _bus = events.crewai_event_bus
        _instrument_llms()
        for name in (
            "LLMCallStartedEvent",
            "LLMCallCompletedEvent",
            "LLMCallFailedEvent",
            "ToolUsageStartedEvent",
            "ToolUsageFinishedEvent",
            "ToolUsageErrorEvent",
            "ToolFailureDetectedEvent",
        ):
            event_type = getattr(events, name)
            _event_types.add(event_type)
        _patch(type(_bus), "emit", _observe_emit(type(_bus).emit))
        for name in ("kickoff", "akickoff"):
            original = getattr(crew, name)
            wrapped = _wrap(original, analytics)
            setattr(crew, name, wrapped)
            _patches.append((crew, name, original, wrapped))


def uninstrument_crewai() -> None:
    """Wait for SDK recording and restore emit/kickoff methods we still own."""
    global _bus
    flush()
    with _lock:
        if _bus is None:
            return
        _event_types.clear()
        for target, name, original, wrapped in _patches:
            if inspect.getattr_static(target, name) is wrapped:
                setattr(target, name, original)
        _patches.clear()
        _run_states.clear()
        _bus = None
