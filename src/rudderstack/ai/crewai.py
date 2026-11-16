"""CrewAI event-bus integration, including its default native model providers.

Instrument once at startup. Crew kickoffs open an interaction when none is active and
flush the bus before returning. For direct Agent, LiteAgent or Flow runs, call :func:`flush`
inside your ``ai_interaction`` after the run, including on its exception path.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import re
import sys
import threading
from dataclasses import dataclass, field
from typing import Any
from weakref import WeakKeyDictionary

from . import _core
from ._bounded import BoundedDict
from ._call_content import tool_calls
from ._core import AnalyticsClient, Interaction, current_interaction, safe_call
from ._intercept import get, parse_arguments
from ._providers import gemini_finish_reason, normalize_provider, router_vendor
from ._proxy import ClientProxy
from .anthropic import _input_messages as _anthropic_input_messages
from .openai import _chat_input_messages

__all__ = ["flush", "instrument_crewai", "uninstrument_crewai"]

INTEGRATION = "crewai"
_lock = threading.RLock()
_flush_lock = threading.RLock()


@dataclass
class _Pending:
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
    tools: BoundedDict[tuple[int, str | None, str], str] = field(
        default_factory=lambda: BoundedDict("crewai.tools")
    )


_run_states: WeakKeyDictionary[Interaction, _RunState] = WeakKeyDictionary()
_pending: BoundedDict[str, _Pending] = BoundedDict("crewai.events")
_listeners: list[tuple[Any, Any]] = []
_patches: list[tuple[Any, str, Any, Any]] = []
_bus: Any = None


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
    # CrewAI drops the exception on LLM failures. Only explicit status codes or class
    # names in the string survive; arbitrary descriptions remain api_error.
    text = str(error)
    match = re.search(r"(?:Error code:|status(?:_code)?[=: ]+|HTTP)\s*(\d{3})\b", text, re.I)
    status = int(match[1]) if match else None
    return _core.error_type_for(text, status, RuntimeError(text))


def _wrapped_failure(source: Any) -> bool:
    if any(isinstance(get(source, name), ClientProxy) for name in ("_client", "_async_client")):
        return True
    lite = sys.modules.get("rudderstack.ai.litellm")
    module = sys.modules.get("litellm")
    return type(source).__module__ == "crewai.llm" and lite is not None and module in lite._states


def _listen(source: Any, event: Any) -> None:
    interaction = current_interaction()
    if interaction is None or interaction.ended or _core._suppressed.get():
        return
    kind = event.type
    data: dict[str, Any] = {
        "call_id": get(event, "call_id"),
        "agent_name": get(event, "agent_role"),
        "started_event_id": get(event, "started_event_id"),
        "source_key": id(source),
    }
    if kind.startswith("llm_call"):
        model = get(event, "model") or get(source, "model")
        data.update(model=model, provider=_provider(source, model))
        if kind == "llm_call_completed":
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
                    "output_tool_calls": tool_calls(
                        [
                            {
                                "name": get(c, "name") or get(get(c, "function"), "name"),
                                "args": get(c, "input")
                                if get(c, "input") is not None
                                else parse_arguments(get(get(c, "function"), "arguments")),
                            }
                            for c in calls
                        ]
                    ),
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
    elif kind == "crew_kickoff_completed" and interaction.capture_content:
        data["answer"] = get(event.output, "raw")
    with _lock:
        _pending[event.event_id] = _Pending(
            interaction, int(event.timestamp.timestamp() * 1_000_000_000), kind, data
        )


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


def _drain() -> None:
    with _lock:
        events = sorted(_pending.items(), key=lambda item: item[1].timestamp)
        _pending.clear()
    for event_id, pending in events:
        i, kind, d = pending.interaction, pending.kind, pending.data
        if i.ended:
            continue
        state = _run_states.setdefault(i, _RunState())
        key = d.get("call_id") or ""
        if kind == "llm_call_started":
            state.starts[key] = (pending.timestamp, d.get("content", {}))
            if d.get("prompt"):
                safe_call(i._note_request, d["prompt"])
        elif kind in ("llm_call_completed", "llm_call_failed"):
            started, input_content = state.starts.get(key, (None, {}))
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
            safe_call(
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
            if d.get("answer"):
                safe_call(i._note_answer, d["answer"])
        elif kind.startswith(("tool_usage", "tool_failure")):
            tool_key = (d["source_key"], d.get("agent_name"), d["tool_name"])
            tool_id = d.get("started_event_id") or state.tools.get(tool_key) or event_id
            tool_id = "span:crewai:" + tool_id.removeprefix("span:crewai:")
            if kind == "tool_usage_started":
                state.tools[tool_key] = tool_id
                state.tool_starts[tool_id] = pending.timestamp
            safe_call(
                i.record_tool_call,
                tool_call_ids=[tool_id],
                tool_names=[d["tool_name"]],
                tool_args=[d.get("tool_args")],
                agent_name=d.get("agent_name"),
                span=True,
                started_ns=pending.timestamp,
            )
            if kind != "tool_usage_started":
                duration = d.get("duration_ms")
                if kind == "tool_usage_error" and duration is None and tool_id in state.tool_starts:
                    duration = max(0, (pending.timestamp - state.tool_starts[tool_id]) / 1_000_000)
                # Cache hits are successful logical uses, with zero execution time.
                safe_call(
                    i.record_tool_result,
                    tool_id,
                    error=d.get("error"),
                    error_type=d.get("error_type"),
                    duration_ms=0 if d.get("from_cache") else duration,
                    **({"result": d["result"]} if "result" in d else {}),
                )
        elif d.get("answer"):
            safe_call(i._note_answer, d["answer"])


def flush() -> bool:
    """Wait for CrewAI listeners and record their events before ending a direct Agent/Flow interaction.

    Returns:
        Whether the bus drained within CrewAI's default 30-second timeout. Tracking errors
        are reported through the SDK's error handler and never raised into the caller.
    """
    if _bus is None:
        return True
    with _flush_lock:
        done = safe_call(_bus.flush)
        safe_call(_drain)
        return done is True


def _begin(analytics: AnalyticsClient | None) -> tuple[Interaction | None, Any]:
    if current_interaction() is not None:
        return None, None
    resolved = _core.resolve_interaction_for_call(analytics, INTEGRATION)
    if resolved is None:
        return None, None
    interaction, _ = resolved
    return interaction, _core._interaction_var.set(interaction)


def _finish(owned: Interaction | None, token: Any, error: BaseException | None) -> None:
    safe_call(flush)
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
            try:
                return await original(*args, **kwargs)
            except BaseException as exc:
                error = exc
                raise
            finally:
                _finish(owned, token, error)

        return async_wrapper

    @functools.wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        # Crew streaming returns an iterator whose worker calls kickoff again. The worker
        # owns that run's boundary, not the call that merely constructs the iterator.
        if get(args[0], "stream"):
            return original(*args, **kwargs)
        prepared = safe_call(_begin, analytics)
        owned, token = prepared or (None, None)
        error = None
        try:
            return original(*args, **kwargs)
        except BaseException as exc:
            error = exc
            raise
        finally:
            _finish(owned, token, error)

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
        if _listeners:
            return
        _bus = events.crewai_event_bus
        for name in (
            "LLMCallStartedEvent",
            "LLMCallCompletedEvent",
            "LLMCallFailedEvent",
            "ToolUsageStartedEvent",
            "ToolUsageFinishedEvent",
            "ToolUsageErrorEvent",
            "ToolFailureDetectedEvent",
            "CrewKickoffStartedEvent",
            "CrewKickoffCompletedEvent",
            "CrewKickoffFailedEvent",
        ):
            event_type = getattr(events, name)
            handler = functools.partial(safe_call, _listen)
            _bus.on(event_type)(handler)
            _listeners.append((event_type, handler))
        for name in ("kickoff", "akickoff"):
            original = getattr(crew, name)
            wrapped = _wrap(original, analytics)
            setattr(crew, name, wrapped)
            _patches.append((crew, name, original, wrapped))


def uninstrument_crewai() -> None:
    """Flush pending events, remove our listeners and restore kickoff methods we still own."""
    global _bus
    flush()
    with _lock:
        if _bus is None:
            return
        for event_type, handler in _listeners:
            _bus.off(event_type, handler)
        _listeners.clear()
        for target, name, original, wrapped in _patches:
            if getattr(target, name) is wrapped:
                setattr(target, name, original)
        _patches.clear()
        _run_states.clear()
        _bus = None
