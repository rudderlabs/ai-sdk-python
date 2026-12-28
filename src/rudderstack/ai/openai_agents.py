"""RudderStack product events for the OpenAI Agents SDK.

Use :func:`tracked_run`, :func:`tracked_run_sync` or :func:`tracked_run_streamed` in place of
``Runner.run``, ``Runner.run_sync`` or ``Runner.run_streamed``. Each run is one interaction (or
reports into the active one): every model call with the agent that made it, function and hosted tool
calls, handoffs, guardrail trips, failures and the session as ``conversation_id``.

Top-level model calls come from run hooks. Calls of nested runs (agents used as tools) never reach the
parent's hooks, so a process-wide tracing processor records them; that needs Agents SDK tracing on
(the default).

Pass :func:`rudderstack_mcp_tool_meta` as an MCP server's ``tool_meta_resolver`` so the server can join its
``mcp_tool_called`` events to the calling answer.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import functools
import importlib
import inspect
import logging
import re
import time
import weakref
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, TypedDict, cast

from agents import Agent, Model, Runner, RunResult, RunResultStreaming, add_trace_processor
from agents.exceptions import (
    InputGuardrailTripwireTriggered,
    ModelBehaviorError,
    OutputGuardrailTripwireTriggered,
    ToolInputGuardrailTripwireTriggered,
    ToolOutputGuardrailTripwireTriggered,
)
from agents.lifecycle import AgentHooksBase, RunHooksBase
from agents.tracing import TracingProcessor, get_current_span
from agents.tracing.spans import NoOpSpan

try:
    # Newer Agents releases expose a model-only context that also follows spawned tasks.
    from agents.models._run_context import get_model_run_owner as _native_model_owner

except ImportError:  # older supported releases use the observed resolved-model boundary

    def _native_model_owner() -> object | None:
        return None


from . import _core
from ._agents_spans import AgentsIntegrationSpans
from ._bounded import BoundedDict, BoundedSet
from ._call_content import (
    Projection,
    audio_mime,
    blob_part,
    capture_value,
    file_ref_part,
    message,
    messages,
    other_part,
    projected_fields,
    reasoning_part,
    response_of,
    text_part,
    tool_call_part,
    tool_calls,
    tool_response_part,
    uri_part,
)
from ._core import (
    Interaction,
    answer_error_type_for_exception,
    current_interaction,
    error_type_for_exception,
    mark_recorded,
    safe_call,
    start_interaction,
    status_for_exception,
    was_recorded,
)
from ._errors import guard, guarded, report
from ._intercept import get, parse_arguments, shown_child
from ._mcp_meta import mcp_meta
from ._tool_results import parse_tool_output, tool_result_outcome
from .openai import server_tool_calls

__all__ = [
    "RudderStackAgentsTraceProcessor",
    "RudderStackRunHooks",
    "register_openai_agents_tracing",
    "rudderstack_mcp_tool_meta",
    "tracked_run",
    "tracked_run_streamed",
    "tracked_run_sync",
]

logger = logging.getLogger("rudderstack.ai")

INTEGRATION = "openai-agents"
# The Agents SDK's default failure text for a function tool that raised (Python and Node.js alike).
_TOOL_ERROR_PREFIX = "An error occurred while running the tool."
_GUARDRAIL_ERRORS = (
    InputGuardrailTripwireTriggered,
    OutputGuardrailTripwireTriggered,
    ToolInputGuardrailTripwireTriggered,
    ToolOutputGuardrailTripwireTriggered,
)
_TRACKING_ONLY = ("analytics", "interaction", "provider")


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _model_name(agent: Any) -> str | None:
    """The model the agent asked for: a name, or a model object's public ``model``."""
    model = get(agent, "model")
    return _text(model) or _text(get(model, "model"))


class _UsageFields(TypedDict):
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int | None
    cached_input_tokens: int


def _usage_fields(usage: Any) -> _UsageFields:
    details = get(usage, "output_tokens_details") or get(usage, "completion_tokens_details")
    reasoning = get(details, "reasoning_tokens")
    return {
        "input_tokens": int(get(usage, "input_tokens", 0) or 0),
        "output_tokens": int(get(usage, "output_tokens", 0) or 0),
        # None when the provider reports no count; a reported 0 is kept.
        "reasoning_tokens": int(reasoning) if isinstance(reasoning, int) else None,
        "cached_input_tokens": int(get(get(usage, "input_tokens_details"), "cached_tokens", 0) or 0),
    }


def _finish_reason(status: Any, incomplete_reason: Any = None) -> str:
    """Map completed to ``stop`` and incomplete token limits (including absent reasons) to ``length``.

    Otherwise keep the incomplete reason or status.
    """
    if not _text(status) or status == "completed":
        return "stop"
    if status == "incomplete":
        reason = _text(incomplete_reason)
        return "length" if reason in (None, "max_output_tokens") else str(reason)
    return str(status)


def _call_error(finish_reason: str) -> str | None:
    """A ``failed`` response is a failed call, not a finish."""
    return "api_error" if finish_reason == "failed" else None


def _terminal_response(error: BaseException) -> Any:
    """Recover a failed/incomplete response with billed usage from ModelBehaviorError frames, best effort."""
    if not isinstance(error, ModelBehaviorError):
        return None
    tb = error.__traceback__
    while tb is not None:
        local = tb.tb_frame.f_locals
        # Older SDKs ignore the terminal event and raise for a missing final response: it is the last event.
        for response in (
            *(local.get(n) for n in ("response", "terminal_response", "maybe_response")),
            get(local.get("event"), "response"),
        ):
            if get(response, "status") in ("failed", "incomplete") and get(response, "usage") is not None:
                return response
        tb = tb.tb_next
    return None


def _is_truncated(response: Any) -> bool:
    """Cut off at the output-token limit."""
    reason = get(get(response, "incomplete_details"), "reason")
    return get(response, "status") == "incomplete" and _finish_reason("incomplete", reason) == "length"


# The placeholder the Agents SDK gives a streamed Chat Completions response: not an ID, shared by every call.
_FAKE_RESPONSE_ID = "__fake_id__"


def _response_id(response: Any) -> str | None:
    """The Responses ID, or the Chat Completions ID the SDK keeps on its output items."""
    if (value := _text(get(response, "response_id"))) and value != _FAKE_RESPONSE_ID:
        return value
    for item in get(response, "output") or []:
        if (value := _text(get(get(item, "provider_data"), "response_id"))) and value != _FAKE_RESPONSE_ID:
            return value
    return None


def _response_status(response: Any) -> Any:
    for item in get(response, "output") or []:
        if status := get(item, "status"):
            return status
    return None


def _tool_name(item: Any) -> str | None:
    """A function tool's name; a hosted tool's type without ``_call`` (``web_search``)."""
    name = _text(get(item, "name")) or _text(get(item, "type"))
    return name.removesuffix("_call") if name else None


def _tool_calls(output: Any) -> list[Any]:
    return [item for item in output or [] if str(get(item, "type") or "").endswith("_call")]


def _shown_arguments(item: Any, position: int, response: Any) -> Any:
    """``item``'s arguments as the response's serializers show it; ``None`` for an item left out."""
    shown = shown_child(
        _tool_calls(get(response, "output")),
        item,
        position,
        lambda i: _text(get(i, "call_id")) or _text(get(i, "id")),
    )
    return parse_arguments(get(shown, "arguments") or get(shown, "input"))


def _outcome(error: BaseException) -> tuple[str, str]:
    if isinstance(error, _GUARDRAIL_ERRORS):
        return "error", "guardrail_trip"
    return status_for_exception(error), answer_error_type_for_exception(error)


def _role(value: Any) -> str:
    role = _text(value)
    return "system" if role == "developer" else (role or "user")


def _media_part(modality: str, value: Any, kind: str) -> list[dict[str, Any]]:
    """An image or file by URL, or inline as a data URL (kind only, never the bytes); else its type name."""
    url = _text(get(value, "url")) or _text(value)
    if url and re.match(r"^(data:|[a-z][a-z\d+.-]*://)", url, re.I):  # a data: URL becomes a blob part
        return uri_part(modality, url)
    return other_part(kind)


def _content_parts(content: Any) -> list[dict[str, Any]]:
    """Parts of a Responses or Chat Completions message content."""
    if isinstance(content, str):
        return text_part(content)
    parts: list[dict[str, Any]] = []
    for part in content if isinstance(content, list | tuple) else []:
        kind = _text(get(part, "type"))
        if kind is None:
            continue
        if kind in ("input_text", "output_text", "text"):
            parts += text_part(get(part, "text"))
        elif kind in ("input_image", "image"):
            parts += _media_part("image", get(part, "image_url") or get(part, "image"), kind)
        elif kind == "image_url":
            parts += _media_part("image", get(part, "image_url"), kind)
        elif kind in ("input_file", "file"):
            if isinstance(get(part, "file_id"), str):
                parts += file_ref_part("document", get(part, "file_id"))
                continue
            file = get(part, "file_url") or get(part, "file_data") or get(part, "file")
            parts += _media_part("document", file, kind)
        elif kind in ("input_audio", "audio"):
            parts.append(blob_part("audio", audio_mime(get(get(part, "input_audio"), "format"))))
        else:
            parts += other_part(kind)
    return parts


def _tool_output(value: Any) -> Any:
    """A tool result as the Agents SDK holds it: a text wrapper is its string; other kinds keep their type."""
    if isinstance(value, list | tuple):
        return [_tool_output(v) for v in value]
    kind = _text(get(value, "type"))
    if kind is None or isinstance(value, str):
        return value
    text = get(value, "text")
    return text if kind == "text" and isinstance(text, str) else {"type": kind}


def _tool_content(content: Any) -> Any:
    """Chat tool message content: a string as is, content parts as text or parts (never media data)."""
    return response_of(_content_parts(content)) if isinstance(content, list | tuple) else content


def _response_input(system_prompt: Any, items: Any) -> list[dict[str, Any]]:
    """What a model call sent: the agent's instructions, then text or message, tool call and result items."""
    out: list[dict[str, Any] | None] = []
    if isinstance(system_prompt, str):
        out.append(message("system", text_part(system_prompt)))
    if isinstance(items, str):
        out.append(message("user", text_part(items)))
        return messages(out)
    for item in items if isinstance(items, list | tuple) else []:
        kind = _text(get(item, "type"))
        if item is None or isinstance(item, str):
            continue
        call_id = get(item, "call_id") or get(item, "callId")
        if kind in ("function_call", "custom_tool_call"):
            args = get(item, "arguments")
            out.append(
                message(
                    "assistant",
                    tool_call_part(
                        call_id, get(item, "name"), args if args is not None else get(item, "input")
                    ),
                )
            )
        elif kind in ("function_call_result", "function_call_output", "custom_tool_call_output"):
            out.append(message("tool", [tool_response_part(call_id, _tool_output(get(item, "output")))]))
        elif kind == "reasoning":
            texts = [
                p
                for lst in (get(item, "content"), get(item, "summary"))
                for c in (lst if isinstance(lst, list | tuple) else [])
                for p in reasoning_part(get(c, "text"))
            ]
            out.append(message("assistant", texts or other_part(kind)))
        elif kind is None or kind == "message":
            if isinstance(item, dict) or hasattr(item, "content"):
                out.append(message(_role(get(item, "role")), _content_parts(get(item, "content"))))
        else:
            # Hosted and other tool items keep only their kind.
            out.append(
                message("tool" if kind.endswith(("_output", "_result")) else "assistant", other_part(kind))
            )
    return messages(out)


def _chat_input(items: Any) -> list[dict[str, Any]]:
    """The conversation a generation span sent: Chat Completions messages, system prompt first."""
    out: list[dict[str, Any] | None] = []
    for item in items if isinstance(items, list | tuple) else []:
        if not isinstance(item, Mapping):
            continue
        role = _text(item.get("role"))
        if role in ("tool", "function"):
            out.append(
                message(
                    "tool", [tool_response_part(item.get("tool_call_id"), _tool_content(item.get("content")))]
                )
            )
            continue
        calls: list[dict[str, Any]] = []
        for c in item.get("tool_calls") or []:
            fn = get(c, "function") or get(c, "custom")
            args = get(fn, "arguments")
            calls += tool_call_part(
                get(c, "id"), get(fn, "name"), args if args is not None else get(fn, "input")
            )
        out.append(message(_role(role), [*_content_parts(item.get("content")), *calls]))
    return messages(out)


def _output_fields(texts: list[str], calls: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if text := "".join(texts):
        out["output_text"] = text
    if listed := tool_calls(calls):
        out["output_tool_calls"] = listed
    return out


def _call_output(response: Any) -> dict[str, Any]:
    """The model's text and requested tool calls in a Responses ``response`` or ``ModelResponse``."""
    texts = [
        text
        for item in get(response, "output") or []
        if get(item, "type") == "message"
        for c in get(item, "content") or []
        if get(c, "type") == "output_text" and isinstance(text := get(c, "text"), str)
    ]
    calls = [
        {
            "id": _text(get(item, "call_id")) or _text(get(item, "id")),
            "name": _tool_name(item),
            "args": get(item, "arguments") or get(item, "input"),
        }
        for item in _tool_calls(get(response, "output"))
    ]
    return _output_fields(texts, calls)


def _chat_output(output: Any) -> dict[str, Any]:
    """A generation span's output: the Chat Completions message(s) the model returned."""
    texts: list[str] = []
    calls: list[dict[str, Any]] = []
    for item in output if isinstance(output, list | tuple) else []:
        if isinstance(get(item, "content"), str):
            texts.append(get(item, "content"))
        for c in get(item, "tool_calls") or []:
            fn = get(c, "function") or get(c, "custom")
            calls.append(
                {
                    "id": get(c, "id"),
                    "name": get(fn, "name"),
                    "args": get(fn, "arguments") or get(fn, "input"),
                }
            )
    return _output_fields(texts, calls)


@dataclass
class _Run:
    provider: str
    hooks: RudderStackRunHooks | None = None
    in_flight: dict[tuple[int, int], Any] = field(default_factory=dict)
    tool_starts: dict[str, int] = field(default_factory=dict)
    finished: bool = False
    inherited_model_owner: object | None = field(default_factory=_native_model_owner)


# Strong keys: a _Run's hooks hold its interaction, so weak keys never let go. Bounded (oldest go), and
# runs whose interaction ended (also by the TTL sweep) are forgotten when a new run starts.
_runs: BoundedDict[Interaction, _Run] = BoundedDict("openai-agents.runs")
# The interaction of the tracked run executing in this context: its work counts there, even inside a join.
_running: contextvars.ContextVar[Interaction | None] = contextvars.ContextVar(
    "rudderstack_ai_agents_run", default=None
)

# Concurrent tracked runs can share one interaction; their hooks must stay task-local.
_running_state: contextvars.ContextVar[_Run | None] = contextvars.ContextVar(
    "rudderstack_ai_agents_state", default=None
)


def _run_state(interaction: Interaction | None) -> _Run | None:
    state = _running_state.get()
    if state is not None and interaction is _running.get():
        return None if state.finished else state
    return _runs.get(interaction) if interaction is not None else None


def running_interaction() -> Interaction | None:
    """The tracked run's interaction while that run is executing here and has not finished."""
    interaction = _running.get()
    return (
        interaction
        if interaction is not None and _run_state(interaction) is not None and not interaction.ended
        else None
    )


def work_owner(starting: Any = None) -> tuple[Interaction | None, Interaction | None]:
    """``(owner, run)`` of Agents work starting here: who it counts for, and the tracked run it is in.

    The run's own interaction, even inside ``join_interaction``, unless the app activated another one
    inside the run (``ai_interaction``, ``ai_task``, ``activate()``, with or without a join): that one
    owns it, under its own capture policy, and no owner once it ended (never the run's). A plain
    ``Runner`` run started in a tool or guardrail counts in the interaction active when it started (a
    join included), as the run counts in its own. ``starting`` is the Agents span starting, not yet
    current. ``(None, None)`` outside a tracked run.
    """
    run = running_interaction()
    if run is None:
        return None, None
    base, base_activated = (_processor._sub_run(starting) if _processor is not None else None) or (run, run)
    # The run activated its own interaction on entry, and a sub-run found one activated at its start:
    # another one here was activated inside it. A plain Runner a hook started belongs to the ambient
    # scope, a join included, like the hook's own work.
    activated = _core._activated_var.get()
    nested = _nested_hook_owner.get()
    if nested is None and (activated is None or activated is base_activated):
        return (None if base is None or base.ended else base), run
    current = nested if nested is not None else current_interaction()
    return (None if current is None or current.ended else current), run


@dataclass
class _Wrapped:
    """A model call a wrapped client recorded: where, and under which key, so it is counted there once."""

    interaction: weakref.ref[Interaction]
    provider: str | None
    model: str | None
    response_id: str | None

    def defer(self, agent_name: str | None) -> None:
        """Count it nowhere else; the wrapper's report, if it has an ID, gets the agent that made it."""
        interaction = self.interaction()
        if interaction is not None and self.response_id is not None:
            interaction._add_agent(self.provider, self.model, self.response_id, agent_name)


class _ModelCall:
    """A provider call starting inside a model call of a tracked run (``_core.FrameworkCall``).

    The wrapper saw the scopes active at the provider call: what it records is noted on the run's hooks,
    by response ID and by the Agents model span the call ran in, and the hooks and the trace processor
    defer to it. One call, one report, under its owner's client and policy.
    """

    __slots__ = ("hooks", "owner", "span", "top_level")

    def __init__(
        self, owner: Interaction | None, span: tuple[str, str] | None, hooks: RudderStackRunHooks
    ) -> None:
        self.owner = owner
        self.span = span
        self.hooks = hooks
        self.top_level = False

    def agent_name(self) -> str | None:
        # The run's own call in flight; the trace processor names a nested run's calls when they end.
        key = self.hooks._in_flight_key() if self.top_level else None
        return _text(get(self.hooks._in_flight.get(key), "name")) if key is not None else None

    def requested_model(self, model: str | None) -> None:
        model = _text(model)
        if self.top_level and (key := self.hooks._in_flight_key()) is not None and model is not None:
            _put_bounded(self.hooks._models, key, model)

    def recorded(
        self, interaction: Interaction, provider: str | None, model: str | None, response_id: str | None
    ) -> None:
        note = _Wrapped(weakref.ref(interaction), _text(provider), _text(model), _text(response_id))
        if note.response_id is not None:
            _put_bounded(self.hooks._wrapped_ids, note.response_id, note)
        elif self.top_level:
            self.hooks._note_wrapped(note)  # no ID to match it by (nor a span with tracing off): in flight
        if self.span is not None:
            _put_bounded(self.hooks._wrapped_spans, self.span, note)


# Lifecycle callbacks create tasks before returning. Their context must identify independent
# provider work even after the callback's frame is gone.
_hook_execution: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "rudderstack_ai_agents_hook_execution", default=False
)


# The ambient interaction when a plain Runner a hook started reached its model: its calls belong there
# (a join around the Runner included; one entered later, inside its model, does not take them).
_nested_hook_owner: contextvars.ContextVar[Interaction | None] = contextvars.ContextVar(
    "rudderstack_ai_agents_nested_hook_owner", default=None
)

_model_from_hook: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "rudderstack_ai_agents_model_from_hook", default=False
)


async def _call_hook(callback: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    token = _hook_execution.set(True)
    try:
        result = callback(*args, **kwargs)
        return await result if inspect.isawaitable(result) else result
    finally:
        _hook_execution.reset(token)


def _hook_dispatch(original: Callable[..., Any], methods: frozenset[str]) -> Callable[..., Any]:
    def dispatch(hooks: Any, name: str) -> Any:
        callback = original(hooks, name)
        if name not in methods or not callable(callback) or isinstance(hooks, RudderStackRunHooks):
            return callback

        @functools.wraps(callback)
        async def invoke(*args: Any, **kwargs: Any) -> Any:
            return await _call_hook(callback, *args, **kwargs)

        return invoke

    return dispatch


def _observe_hook_dispatch() -> None:
    # The SDK calls lifecycle methods directly, including hooks on handoff/tool agents and
    # nested plain Runner runs. Observe lookup on the two SDK bases without replacing caller
    # hook instances, agents, or subclass methods. Newly defined/overridden hooks work too.
    for base in (RunHooksBase, AgentHooksBase):
        original = base.__getattribute__
        if getattr(original, "_rudderstack_observed", False):
            continue
        methods = frozenset(name for name in dir(base) if name.startswith("on_"))
        dispatch = _hook_dispatch(original, methods)
        dispatch._rudderstack_observed = True  # type: ignore[attr-defined]
        base.__getattribute__ = dispatch  # type: ignore[method-assign]


def _executing_model(state: _Run) -> bool:
    """Recognize actual model execution from task-local model contexts.

    Start hooks run concurrently with agent hooks, before the model is invoked. A pending start
    alone cannot distinguish callbacks from model execution. The resolved-model observation follows
    spawned tasks; a nested run must also exclude its parent's inherited native model context.
    """
    if _hook_execution.get():
        return False
    native = _native_model_owner()
    return _legacy_model_owner.get() is state or (
        native is not None and native is not state.inherited_model_owner
    )


def _model_call() -> _ModelCall | None:
    """The tracked run's model call a provider call starting here belongs to, if any.

    One made in an Agents model span of the run (its own call or a nested run's), or, with no model span,
    during actual model execution: in the agent's span, or anywhere with tracing off.
    It counts where the run's work does (:func:`work_owner`), so a join entered there never takes it; under
    an interaction activated inside the run's own call, the run's hooks count that call there too.
    Calls in tools, guardrails or hooks are not model calls of the run: a join there still wins.
    """
    owner, run = work_owner()
    state = _run_state(run)
    hooks = state.hooks if state is not None else None
    if hooks is None or state is None:
        return None
    if _hook_execution.get():
        span = get_current_span()
        key = (
            (span.trace_id, span.span_id)
            if span is not None and get(get(span, "span_data"), "type") in ("generation", "response")
            else None
        )
        # Independent hook work follows the ambient scope. Keep only the wrapper/span
        # deduplication link; never claim or suppress the run's pending model call.
        return _ModelCall(current_interaction(), key, hooks)
    # An interaction activated inside the run that already ended: the late-call path, never the run.
    owner = owner if owner is not None else _core._activated_var.get()
    span = get_current_span()
    if isinstance(span, NoOpSpan):  # tracing off: no span tells where the call runs
        span = None
    kind = get(get(span, "span_data"), "type") if span is not None else None
    if span is not None and kind in ("generation", "response"):
        if _processor is not None and _processor._in_tool_work(span):
            owner = current_interaction()  # a tool's or guardrail's own provider call: a join there wins
        call = _ModelCall(owner, (span.trace_id, span.span_id), hooks)
        own = _processor is not None and _processor._top_level(span)
    elif (
        (len(hooks._in_flight) > 0 or _model_from_hook.get())
        and (span is None or kind in _RUN_SPANS)
        and _executing_model(state)
    ):
        call, own = _ModelCall(owner, None, hooks), not _model_from_hook.get()
    else:
        return None
    call.top_level = own
    if own and owner is not None and owner is not run:
        hooks._claim(owner)  # the run's own call, under an interaction activated in its model: counted there
    return call


_core.framework_call = _model_call


def _model_stream() -> bool:
    """Recognize a provider model consuming a parsed HTTP stream, including in user hooks."""
    frame = inspect.currentframe()
    try:
        while frame is not None:
            if isinstance(frame.f_locals.get("self"), Model):
                return True
            frame = frame.f_back
        return False
    finally:
        del frame


_core.framework_stream = _model_stream


_legacy_model_owner: contextvars.ContextVar[_Run | None] = contextvars.ContextVar(
    "rudderstack.ai.agents.legacy_model_owner", default=None
)


_run_context: Any = None
with contextlib.suppress(ImportError):
    _run_context = importlib.import_module("agents.models._run_context")
# Older versions charge every turn up front: nothing to hand over.
_take_dispatch: Any = getattr(_run_context, "take_model_dispatch", None)
_defer_dispatch: Any = getattr(_run_context, "defer_model_dispatch", None)


class _ObservedModel(Model):
    """A runner's resolved model: its calls belong to its run, including runs started in hooks."""

    def __init__(self, delegate: Model) -> None:
        self.delegate = delegate
        # A plain Runner started in a hook shares the tracked interaction, but must never
        # claim/suppress its parent's pending call. Tracked runners clear the mark on entry. The same
        # holds for one started under another interaction (joined or activated in a tool or guardrail):
        # with no Agents span to place them, its calls count there, never as the run's call in flight.
        run = running_interaction()
        elsewhere = run is not None and _core._interaction_var.get() is not run
        self.from_hook = _hook_execution.get() or elsewhere

    def __getattr__(self, name: str) -> Any:
        return getattr(self.delegate, name)

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        """The model's class: the runner protects pending input only on models it knows by ``isinstance``."""
        return self.delegate.__class__

    # Model's defaults would shadow ``__getattr__``: these answers are the model's.
    def get_live_input_mode(self) -> Any:
        return cast(Any, self.delegate).get_live_input_mode()

    def _reports_dispatch(self, *, stream: bool) -> bool:
        return _take_dispatch is not None and cast(Any, self.delegate)._reports_dispatch(stream=stream)

    def _pass_dispatch(self) -> None:
        """Hand the runner's turn-charging callback, which only the model it names can claim, to the model."""
        if _take_dispatch is not None and (charge := _take_dispatch(self)) is not None:
            _defer_dispatch(self.delegate, charge)

    def get_retry_advice(self, request: Any) -> Any:
        return self.delegate.get_retry_advice(request)

    async def _cleanup_on_run_end(self, owner: object) -> None:
        await self.delegate._cleanup_on_run_end(owner)

    def get_default_model_settings(self) -> Any:
        return self.delegate.get_default_model_settings()

    def _get_request_settings(self, *args: Any, **kwargs: Any) -> Any:
        return self.delegate._get_request_settings(*args, **kwargs)

    async def get_response(self, *args: Any, **kwargs: Any) -> Any:
        self._pass_dispatch()
        token = _legacy_model_owner.set(_run_state(running_interaction()))
        hook_token = _hook_execution.set(False)
        model_token = _model_from_hook.set(self.from_hook)
        owner_token = _nested_hook_owner.set(current_interaction() if self.from_hook else None)
        try:
            return await self.delegate.get_response(*args, **kwargs)
        finally:
            _nested_hook_owner.reset(owner_token)
            _model_from_hook.reset(model_token)
            _hook_execution.reset(hook_token)
            _legacy_model_owner.reset(token)

    async def stream_response(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        self._pass_dispatch()
        iterator = self.delegate.stream_response(*args, **kwargs)
        try:
            while True:
                token = _legacy_model_owner.set(_run_state(running_interaction()))
                hook_token = _hook_execution.set(False)
                model_token = _model_from_hook.set(self.from_hook)
                owner_token = _nested_hook_owner.set(current_interaction() if self.from_hook else None)
                try:
                    event = await anext(iterator)
                    if get(event, "type") == "response.completed" and _processor is not None:
                        node = _processor._spans.get(get(get_current_span(), "span_id"))
                        if node is not None:
                            # Older Chat models fill their span only after yielding the terminal;
                            # Runner may close them there. Keep the observed result before yielding.
                            node.terminal = get(event, "response")
                except StopAsyncIteration:
                    return
                finally:
                    _nested_hook_owner.reset(owner_token)
                    _model_from_hook.reset(model_token)
                    _hook_execution.reset(hook_token)
                    _legacy_model_owner.reset(token)
                yield event
        finally:
            close = getattr(iterator, "aclose", None)
            if close is not None:
                await close()


def _observe_models() -> None:
    try:
        from agents.run_internal import run_loop
    except ImportError:
        return  # unsupported layouts still use Agents model spans
    original = run_loop.get_model
    if getattr(original, "_rudderstack_observed", False):
        return

    @functools.wraps(original)
    def resolve(*args: Any, **kwargs: Any) -> Model:
        model = original(*args, **kwargs)
        if running_interaction() is None or isinstance(model, _ObservedModel):
            return model
        return _ObservedModel(model)

    resolve._rudderstack_observed = True  # type: ignore[attr-defined]
    run_loop.get_model = resolve


def _forget_ended_runs() -> None:
    for interaction in [i for i in _runs if i.ended]:
        _runs.pop(interaction, None)


class _Sent:
    """What a model call was sent, built when it is captured: by the run, or by the call's own owner."""

    __slots__ = ("_built", "_items", "_system_prompt")

    def __init__(self, system_prompt: Any, items: Any, build: bool) -> None:
        self._system_prompt = system_prompt
        self._items = list(items) if isinstance(items, list) else items
        self._built = None
        if build:
            self._built = self._capture()
            self._system_prompt = self._items = None  # the app's objects are not kept once captured

    def _capture(self) -> Any:
        return capture_value([self._system_prompt, self._items], lambda v: _response_input(*v))

    def messages(self) -> Any:
        if self._built is None:
            self._built = self._capture()
        return self._built


class RudderStackRunHooks(RunHooksBase[Any, Any]):
    """Run hooks that report one run's model and tool calls into ``interaction``.

    The run helpers create these; pass a caller's own hooks as ``hooks=`` to the helper and they
    are called after RudderStack's.

    Args:
        provider: Provider label for every model call. Defaults to ``openai``.
        hooks: The caller's run hooks, forwarded every callback.
    """

    def __init__(self, interaction: Interaction, *, provider: str = "openai", hooks: Any = None) -> None:
        self.interaction = interaction
        self.provider = provider
        self.hooks = hooks
        self._in_flight: BoundedDict[tuple[int, int], Any] = BoundedDict("openai-agents.inFlight")
        self._llm_starts: BoundedDict[tuple[int, int], int] = BoundedDict("openai-agents.llmStarts")
        self._llm_inputs: BoundedDict[tuple[int, int], _Sent] = BoundedDict("openai-agents.llmInputs")
        # A model call made under an interaction the app activated inside the run (in a custom model)
        # counts there, under its policy: claimed by what ran inside the call (its model span's start, a
        # wrapped client, an instrumented span).
        self._models: BoundedDict[tuple[int, int], str] = BoundedDict("openai-agents.llmModels")
        self._owners: BoundedDict[tuple[int, int], Interaction] = BoundedDict("openai-agents.llmOwners")
        # A wrapped client's reports of the run's model calls (its own and nested runs'), by response ID
        # and Agents model span; and of the call in flight, seen in its model span (a call with no ID).
        self._wrapped_ids: BoundedDict[str, _Wrapped] = BoundedDict("openai-agents.wrappedCalls")
        self._wrapped_spans: BoundedDict[tuple[str, str], _Wrapped] = BoundedDict(
            "openai-agents.wrappedSpans"
        )
        self._wrapped: BoundedDict[tuple[int, int], _Wrapped] = BoundedDict("openai-agents.llmWrapped")
        self._tool_starts: BoundedDict[str, int] = BoundedDict("openai-agents.toolStarts")

    async def _forward(self, name: str, *args: Any) -> None:
        callback = get(self.hooks, name)
        if callback is not None:
            await _call_hook(callback, *args)

    async def on_llm_start(self, context: Any, agent: Any, system_prompt: Any, input_items: Any) -> None:
        """Note the model call in flight, then forward."""
        with guard("openai_agents.on_llm_start"):  # the caller's hook stays outside: its errors are its own
            # A steered call never ends: what was noted for it is not this call's.
            for noted in (self._owners, self._wrapped, self._models):
                noted.pop((id(context), id(agent)), None)
            _put_bounded(self._in_flight, (id(context), id(agent)), agent)
            _put_bounded(self._llm_starts, (id(context), id(agent)), time.time_ns())
            # What the model is sent: the Agents SDK passes it after any call_model_input_filter.
            with self.interaction._sdk_scope():
                sent = _Sent(system_prompt, input_items, self.interaction.captures_call_content)
            _put_bounded(self._llm_inputs, (id(context), id(agent)), sent)
            self.interaction.resume()
            self.interaction.flush_prompt()
        try:
            await self._forward("on_llm_start", context, agent, system_prompt, input_items)
        except BaseException:
            self._in_flight.pop((id(context), id(agent)), None)  # the caller's hook failed: no call started
            self._llm_starts.pop((id(context), id(agent)), None)
            self._llm_inputs.pop((id(context), id(agent)), None)
            self._owners.pop((id(context), id(agent)), None)
            self._wrapped.pop((id(context), id(agent)), None)
            self._models.pop((id(context), id(agent)), None)
            raise

    async def on_llm_end(self, context: Any, agent: Any, response: Any) -> None:
        """Record the model call and the tools it asked for, then forward."""
        with guard("openai_agents.on_llm_end"):
            key = (id(context), id(agent))
            self._in_flight.pop(key, None)
            self._record_response(
                agent,
                response,
                self._llm_starts.pop(key, None),
                self._llm_inputs.pop(key, None),
                self._owners.pop(key, None),
                self._wrapped.pop(key, None),
                self._models.pop(key, None),
            )
        await self._forward("on_llm_end", context, agent, response)

    def _in_flight_key(self) -> tuple[int, int] | None:
        """The run's own model call in flight: its calls never overlap, so otherwise it is unknown which."""
        return next(iter(self._in_flight)) if len(self._in_flight) == 1 else None

    def _claim(self, owner: Interaction) -> None:
        """The model call in flight runs under ``owner``, activated inside the run: it counts there."""
        if (key := self._in_flight_key()) is not None:
            _put_bounded(self._owners, key, owner)

    def _note_wrapped(self, note: _Wrapped) -> None:
        """A wrapped client reported the model call in flight: it is not counted again."""
        if (key := self._in_flight_key()) is not None:
            _put_bounded(self._wrapped, key, note)

    def _record_response(
        self,
        agent: Any,
        response: Any,
        started_ns: int | None = None,
        sent: _Sent | None = None,
        owner: Interaction | None = None,
        wrapped: _Wrapped | None = None,
        provider_model: str | None = None,
    ) -> None:
        agent_name = _text(get(agent, "name"))
        response_id = _response_id(response)
        wrapped = (self._wrapped_ids.pop(response_id, None) if response_id else None) or wrapped
        target = self._owner(owner)
        if wrapped is not None:
            wrapped.defer(agent_name)  # a wrapped client already reported it, where it ran
        elif target is not None:
            finish_reason = _finish_reason(_response_status(response))
            error_type = _call_error(finish_reason)
            target.record_call(
                provider=self.provider,
                started_ns=started_ns,
                model=_model_name(agent) or provider_model,
                **_usage_fields(get(response, "usage")),
                response_id=response_id,
                finish_reason=None if error_type else finish_reason,
                error_type=error_type,
                # No output: a failed or incomplete response the SDK (before 0.22) returned without status.
                usage_known=get(response, "usage") is not None and bool(get(response, "output")),
                agent_name=agent_name,
                integration=INTEGRATION,
                server_tool_calls=server_tool_calls(get(response, "output")),
                **(
                    {
                        "input_messages": sent.messages() if sent else None,
                        **projected_fields(response, _call_output),
                    }
                    if target.captures_call_content
                    else {}
                ),
            )
        # The run executes the tools the model asked for: they are the run's.
        tools = _tool_calls(get(response, "output"))
        if tools:
            self.interaction.record_tool_call(
                tool_call_ids=[_text(get(item, "call_id")) or _text(get(item, "id")) for item in tools],
                tool_names=[_tool_name(item) for item in tools],
                tool_args=[parse_arguments(get(item, "arguments") or get(item, "input")) for item in tools],
                _capture_args=[
                    Projection(response, functools.partial(_shown_arguments, item, position))
                    for position, item in enumerate(tools)
                ],
                agent_name=agent_name,
            )

    async def on_agent_start(self, context: Any, agent: Any) -> None:
        """Forward to the caller's hooks."""
        await self._forward("on_agent_start", context, agent)

    async def on_agent_end(self, context: Any, agent: Any, output: Any) -> None:
        """Forward to the caller's hooks."""
        await self._forward("on_agent_end", context, agent, output)

    async def on_handoff(self, context: Any, from_agent: Any, to_agent: Any) -> None:
        """Forward to the caller's hooks."""
        await self._forward("on_handoff", context, from_agent, to_agent)

    async def on_tool_start(self, context: Any, agent: Any, tool: Any) -> None:
        """Record the tool call and start timing it, then forward."""
        with guard("openai_agents.on_tool_start"):
            call_id = _text(get(context, "tool_call_id"))
            if call_id:
                _put_bounded(self._tool_starts, call_id, time.monotonic_ns())
                self.interaction.record_tool_call(
                    tool_call_ids=[call_id],
                    tool_names=[_text(get(context, "tool_name")) or _text(get(tool, "name"))],
                    tool_args=[parse_arguments(get(context, "tool_arguments"))],
                    _capture_args=[Projection(context, lambda c: parse_arguments(get(c, "tool_arguments")))],
                    agent_name=_text(get(agent, "name")),
                )
        await self._forward("on_tool_start", context, agent, tool)

    async def on_tool_end(self, context: Any, agent: Any, tool: Any, result: object) -> None:
        """Record the tool's outcome and duration, then forward."""
        with guard("openai_agents.on_tool_end"):
            call_id = _text(get(context, "tool_call_id"))
            if call_id:
                started = self._tool_starts.pop(call_id, None)
                server = safe_call(_mcp_server_of_current_span)
                if server:
                    self.interaction.record_tool_call(tool_call_ids=[call_id], mcp_servers=[server])
                self.interaction.record_tool_result(
                    call_id,
                    **tool_result_outcome(
                        error=isinstance(result, str) and result.startswith(_TOOL_ERROR_PREFIX),
                        duration_ms=(time.monotonic_ns() - started) / 1e6 if started is not None else None,
                        result=parse_tool_output(result),
                        result_parsed=True,
                    ),
                )
        await self._forward("on_tool_end", context, agent, tool, result)

    def _owner(self, claimed: Interaction | None) -> Interaction | None:
        """Where a model call of the run counts: its claimed owner (never the run once that ended)."""
        if claimed is None:
            return self.interaction
        return None if claimed.ended else claimed

    @staticmethod
    def _content(owner: Interaction, sent: _Sent | None, response: Any = None) -> dict[str, Any]:
        """Per-call content of a call that failed: what it sent, and what its terminal response held."""
        if not owner.captures_call_content:
            return {}
        return {
            "input_messages": sent.messages() if sent is not None else None,
            **(projected_fields(response, _call_output) if response is not None else {}),
        }

    def fail_in_flight(self, error: BaseException) -> bool:
        """Record the model calls the run raised during, unless a wrapped client already did.

        ``True`` when the run raised because its response was cut off at the output-token limit: that
        call is recorded as a billed one with ``finish_reason: length``.
        """
        keys = list(self._in_flight)
        for key in keys:
            self._models.pop(key, None)
        calls = [(agent, self._llm_starts.pop(key, None)) for key, agent in self._in_flight.items()]
        inputs = [self._llm_inputs.pop(key, None) for key in keys]
        owners = [self._owners.pop(key, None) for key in keys]
        notes = [self._wrapped.pop(key, None) for key in keys]
        self._in_flight.clear()
        agents = [agent for agent, _ in calls]
        if isinstance(error, _GUARDRAIL_ERRORS) or was_recorded(error):
            return False
        terminal = _terminal_response(error) if len(agents) == 1 else None
        terminal_id = _text(get(terminal, "id"))
        # A wrapped client reported the terminal response where the call ran: counted there only.
        wrapped = (self._wrapped_ids.pop(terminal_id, None) if terminal_id else None) or (
            notes[0] if len(notes) == 1 else None
        )
        if terminal is not None and _is_truncated(terminal):
            owner = self._owner(owners[0])
            if wrapped is not None:
                wrapped.defer(_text(get(agents[0], "name")))
            elif owner is not None:
                owner.record_call(
                    provider=self.provider,
                    model=_model_name(agents[0]),
                    started_ns=calls[0][1],
                    **_usage_fields(get(terminal, "usage")),
                    response_id=terminal_id,
                    finish_reason="length",
                    agent_name=_text(get(agents[0], "name")),
                    integration=INTEGRATION,
                    service_tier=_text(get(terminal, "service_tier")),
                    server_tool_calls=server_tool_calls(get(terminal, "output")),
                    **self._content(owner, inputs[0], terminal),
                )
            return True
        for (agent, started_ns), sent, claimed in zip(calls, inputs, owners, strict=True):
            owner = self._owner(claimed)
            if wrapped is not None:
                wrapped.defer(_text(get(agent, "name")))
                continue
            if owner is None:
                continue
            # A failed or incomplete response keeps the usage it reported; its ID matches a wrapper's report.
            owner.record_call(
                provider=self.provider,
                model=_model_name(agent),
                started_ns=started_ns,
                **_usage_fields(get(terminal, "usage")),
                response_id=terminal_id,
                error_type=error_type_for_exception(error),
                usage_known=False,
                agent_name=_text(get(agent, "name")),
                integration=INTEGRATION,
                **self._content(owner, sent, terminal),
            )
        if agents:
            mark_recorded(error)  # a model call failed with it: the answer keeps that call's error_type
        return False


def _mcp_server_of_current_span() -> str | None:
    """The MCP server of the tool call in progress: the Agents SDK sets it on the call's function span."""
    data = get(get_current_span(), "span_data")
    mcp_data = get(data, "mcp_data") if get(data, "type") == "function" else None
    server = mcp_data.get("server") if isinstance(mcp_data, dict) else None
    return server if isinstance(server, str) and server.strip() else None


def _put_bounded[K, V](store: BoundedDict[K, V], key: K, value: V) -> None:
    """``store[key] = value``, within ``limits.max_map_entries`` (the oldest dropped).

    Bounds state an SDK that never calls the end hooks (a crash, a cancelled task) would grow.
    """
    store[key] = value


# Spans the Agents SDK opens around a run's own model calls (newer releases add task and turn).
_RUN_SPANS = frozenset({"agent", "task", "turn"})


@dataclass
class _SpanNode:
    parent_id: str | None
    kind: str
    agent_name: str | None
    interaction: Interaction | None
    run: Interaction | None = None
    state: _Run | None = None
    hook: bool = False
    nested_hook_run: bool = False
    sub_run: tuple[Interaction | None, Interaction | None] | None = None
    """On a plain run's first span in a tool or guardrail: the interactions current and activated then."""
    terminal: Any = None
    finished: bool = False
    trace_id: str | None = None
    """The tracked run it executes in, when another interaction activated inside that run owns it."""


class RudderStackAgentsTraceProcessor(TracingProcessor):
    """Records the model calls of nested runs (agents used as tools) from their trace spans.

    A nested run's calls never reach the parent's run hooks: every model span below a ``function`` span
    is recorded into the interaction active when its run started in the tool or guardrail (the tracked
    run's, or one joined or activated there, under its capture policy), attributed to the nearest agent
    span. Top-level spans are left to the hooks, so nothing counts twice. Registered process-wide by the
    run helpers; needs Agents SDK tracing enabled (the default).
    """

    def __init__(self) -> None:
        self._integration_spans: AgentsIntegrationSpans | None = None
        self._spans: BoundedDict[str, _SpanNode] = BoundedDict("openai-agents.spans")
        self._traces: BoundedDict[str, BoundedSet[str]] = BoundedDict("openai-agents.traces")
        # Traces that ended while a hook's model span was still open: that span is recorded when it ends.
        self._ended_traces: BoundedSet[str] = BoundedSet("openai-agents.endedTraces")

    def on_trace_start(self, trace: Any) -> None:
        """Nothing to do: spans are tracked as they start."""

    @guarded("openai_agents.on_trace_end")
    def on_trace_end(self, trace: Any) -> None:
        """Forget the trace's spans."""
        if _core._config.emit_spans and self._integration_spans:
            safe_call(self._integration_spans.close, get(trace, "trace_id"))
        trace_id = get(trace, "trace_id")
        late = False
        for span_id in self._traces.pop(trace_id, None) or ():
            node = self._spans.get(span_id)
            if node is not None and node.hook and not node.finished:
                late = True  # a hook's model call still running: its end records it
            else:
                self._spans.pop(span_id, None)
        if late:
            self._ended_traces.add(trace_id)

    def on_span_start(self, span: Any) -> None:
        """Remember a span of a tracked run, for its children's attribution."""
        if _core._config.emit_spans:
            safe_call(self._start_integration, span)
        safe_call(self._start, span)

    def _start_integration(self, span: Any) -> None:
        if self._integration_spans is None:
            self._integration_spans = AgentsIntegrationSpans()
        self._integration_spans.start(span)

    def _start(self, span: Any) -> None:
        # Work of a tracked run counts for that run, even inside join_interaction; an interaction the app
        # activated inside the run owns the work started in it instead, and a plain run started in a tool
        # or guardrail counts where it started.
        interaction, run = work_owner(span)
        if run is None:
            interaction = run = current_interaction()
        if interaction is None or run is None or _run_state(run) is None:
            return  # only spans of tracked runs are ever recorded or walked
        data = get(span, "span_data")
        kind = str(get(data, "type") or "")
        hook = kind in ("generation", "response") and _hook_execution.get()
        if hook or (kind in ("generation", "response") and self._in_tool_work(span)):
            interaction = current_interaction()
        _put_bounded(
            self._spans,
            span.span_id,
            _SpanNode(
                parent_id=get(span, "parent_id"),
                kind=kind,
                agent_name=_text(get(data, "name")) if kind == "agent" else None,
                interaction=interaction,
                run=run if run is not interaction else None,
                state=_run_state(run),
                hook=hook,
                nested_hook_run=kind in ("generation", "response") and _model_from_hook.get(),
                sub_run=self._sub_run(span) if self._opens_sub_run(span) else None,
                trace_id=get(span, "trace_id"),
            ),
        )
        trace_id = get(span, "trace_id")
        if trace_id not in self._traces:
            _put_bounded(self._traces, trace_id, BoundedSet("openai-agents.traceSpans"))
        self._traces[trace_id].add(span.span_id)
        if (
            interaction is not None
            and kind in ("generation", "response")
            and run is not interaction
            and self._top_level(span)
        ):
            # The run's own model call, made under an interaction activated inside the run: its hooks
            # report the call there, under that interaction's policy.
            state = _run_state(run)
            if state is not None and state.hooks is not None:
                state.hooks._claim(interaction)

    def _in_tool_work(self, span: Any) -> bool:
        """A model span a tool or guardrail opened itself: its nearest such span comes before any agent's."""
        parent_id = get(span, "parent_id")
        while parent_id:
            parent = self._spans.get(parent_id)
            if parent is None or parent.kind == "agent":
                return False
            if parent.kind in ("function", "guardrail"):
                return True
            parent_id = parent.parent_id
        return False

    def _opens_sub_run(self, span: Any) -> bool:
        """A plain run's first span in a tool or guardrail: a run span with that work above any agent."""
        return get(get(span, "span_data"), "type") in _RUN_SPANS and self._in_tool_work(span)

    def _sub_run(self, starting: Any = None) -> tuple[Interaction | None, Interaction | None] | None:
        """The interactions current and activated when work starting here began its plain run.

        Only for a run started in a tool or guardrail; ``None`` outside one.
        """
        if starting is not None and self._opens_sub_run(starting):
            return current_interaction(), _core._activated_var.get()
        span_id = get(starting, "parent_id") if starting is not None else get(get_current_span(), "span_id")
        while span_id:
            node = self._spans.get(span_id)
            if node is None:
                return None
            if node.sub_run is not None:
                return node.sub_run
            span_id = node.parent_id
        return None

    def _top_level(self, span: Any) -> bool:
        """A model span of the run's own call: only its agent, turn and task spans above it.

        Not one of a tool's or a guardrail's sub-run.
        """
        node = self._spans.get(get(span, "span_id"))
        if node is not None and (node.hook or node.nested_hook_run):
            return False
        parent_id = get(span, "parent_id")
        if not parent_id:
            return False
        while parent_id:
            parent = self._spans.get(parent_id)
            if parent is None or parent.kind not in _RUN_SPANS:
                return False
            parent_id = parent.parent_id
        return True

    def on_span_end(self, span: Any) -> None:
        """Record a nested run's model call from its span."""
        if _core._config.emit_spans and self._integration_spans:
            safe_call(self._integration_spans.end, span)
        safe_call(self._record, span)
        node = self._spans.get(span.span_id)
        if node is not None:
            node.finished = True
            if node.trace_id in self._ended_traces:
                self._spans.pop(span.span_id, None)  # its trace ended while it ran

    def shutdown(self) -> None:
        """Forget every span."""
        if self._integration_spans:
            safe_call(self._integration_spans.close)
        self._spans.clear()
        self._traces.clear()

    def force_flush(self) -> None:
        """Nothing to flush: calls are recorded as spans end."""

    def _record(self, span: Any) -> None:
        data = get(span, "span_data")
        kind = get(data, "type")
        if kind not in ("generation", "response"):
            return
        node = self._spans.get(span.span_id)
        interaction = node.interaction if node else None
        # Counted while the run it executes in is tracked; its provider labels the call.
        key = (node.run or interaction) if node else None
        run = node.state or _run_state(key) if node is not None else None
        if (
            node is None
            or interaction is None
            or run is None
            or (run.finished and not node.hook)
            or run.hooks is None
        ):
            return
        hooks = run.hooks
        response = get(data, "response")
        model = _text(get(response, "model")) or _text(get(data, "model"))
        if self._top_level(span) and model and (flight := hooks._in_flight_key()) is not None:
            _put_bounded(hooks._models, flight, model)
        # A wrapped client's report of the call made in this span: the call is counted there only.
        wrapped = hooks._wrapped_spans.pop((get(span, "trace_id"), span.span_id), None)
        if wrapped is not None and self._top_level(span):
            hooks._note_wrapped(wrapped)  # the run's own call: its hooks must not count it again
        if interaction.ended:
            return
        nested = node.nested_hook_run
        agent_name: str | None = None
        parent_id = node.parent_id
        while parent_id:
            parent = self._spans.get(parent_id)
            if parent is None:
                break
            nested = nested or parent.kind in ("function", "guardrail")
            agent_name = agent_name or parent.agent_name
            parent_id = parent.parent_id
        if not nested and not node.hook:
            return
        error = get(span, "error")
        # Response spans carry the response only while sensitive trace data is on (the default); a
        # streamed call's observed terminal still names its model and ID.
        response = get(data, "response") or node.terminal
        response_id = _text(get(response, "id"))
        by_id = hooks._wrapped_ids.pop(response_id, None) if response_id else None
        wrapped = wrapped or by_id
        if wrapped is not None:
            wrapped.defer(agent_name)
            return
        usage = get(response, "usage") or get(data, "usage") or get(node.terminal, "usage")
        if not error and not usage and node.terminal is None:
            return
        model = _text(get(data, "model")) if kind == "generation" else _text(get(response, "model"))
        finish_reason = _finish_reason(
            get(response, "status"), get(get(response, "incomplete_details"), "reason")
        )
        error_type = "api_error" if error else _call_error(finish_reason)
        content: dict[str, Any] = {}
        if interaction.captures_call_content:
            # The span holds the request (only with sensitive trace data on) and what came back.
            sent = (
                Projection(get(data, "input"), lambda v: _response_input(None, v))
                if kind == "response"
                else Projection(get(data, "input"), _chat_input)
            )
            content = {
                "input_messages": sent or None,
                **(
                    projected_fields(response or node.terminal, _call_output)
                    if kind == "response" or node.terminal is not None
                    else projected_fields(get(data, "output"), _chat_output)
                ),
            }
        interaction.record_call(
            provider=run.provider,
            model=model,
            **_usage_fields(usage),
            response_id=_text(get(response, "id")),
            finish_reason=None if error_type else finish_reason,
            error_type=error_type,
            usage_known=usage is not None,
            agent_name=agent_name,
            integration=INTEGRATION,
            service_tier=_text(get(response, "service_tier")),
            server_tool_calls=server_tool_calls(get(response, "output")),
            **content,
        )


_processor: RudderStackAgentsTraceProcessor | None = None


def register_openai_agents_tracing() -> RudderStackAgentsTraceProcessor:
    """Register and return the process-wide RudderStack trace processor. Idempotent."""
    global _processor
    _observe_hook_dispatch()
    _observe_models()
    if _processor is None:
        _processor = RudderStackAgentsTraceProcessor()
        add_trace_processor(_processor)
    if _core._config.emit_spans:
        if _processor._integration_spans is None:
            _processor._integration_spans = AgentsIntegrationSpans()
        _processor._integration_spans.enable()
    return _processor


def _tracking(input: Any, tracking: Mapping[str, Any] | None, run_kwargs: dict[str, Any]) -> _Tracking | None:
    """Start tracking a run; ``None`` (with a warning) when that fails, so the run goes on untracked."""
    original = dict(run_kwargs)
    try:
        return _Tracking(input, tracking, run_kwargs)
    except Exception as exc:
        run_kwargs.clear()
        run_kwargs.update(original)
        report("internal", "openai_agents.start", exc)
        return None


class _Tracking:
    """One tracked run: its interaction, hooks and how it ends."""

    def __init__(self, input: Any, tracking: Mapping[str, Any] | None, run_kwargs: dict[str, Any]) -> None:
        register_openai_agents_tracing()
        options = dict(tracking or {})
        analytics = options.get("analytics")
        given = options.get("interaction")
        provider = _text(options.get("provider")) or "openai"
        active = given if given is not None else current_interaction()
        self.owned = active is None or active.ended
        if self.owned:
            fields = {k: v for k, v in options.items() if k not in _TRACKING_ONLY}
            session_id = _text(get(run_kwargs.get("session"), "session_id"))
            fields["conversation_id"] = (
                _text(fields.get("conversation_id")) or _text(run_kwargs.get("conversation_id")) or session_id
            )
            fields.setdefault("prompt_text", input if isinstance(input, str) else None)
            fields.setdefault("classify", False)
            interaction = start_interaction(analytics=analytics, integration=INTEGRATION, **fields)
        else:
            assert active is not None
            interaction = active
            interaction.adopt_analytics(analytics)
            interaction.note_integration(INTEGRATION)
        self.interaction: Interaction = interaction
        self.hooks = RudderStackRunHooks(interaction, provider=provider, hooks=run_kwargs.get("hooks"))
        run_kwargs["hooks"] = self.hooks
        _forget_ended_runs()
        self.state = _Run(provider=provider, hooks=self.hooks)
        _runs[interaction] = self.state
        self._activation: Any = interaction.activate()
        self._running: contextvars.Token[Interaction | None] | None = None
        self._state_token: contextvars.Token[_Run | None] | None = None
        self._hook_token: contextvars.Token[bool] | None = None
        self._active = False
        self._finished = False

    @guarded("openai_agents.run.enter")
    def enter(self) -> None:
        if not self._active:
            self._activation.__enter__()
            self._hook_token = _hook_execution.set(False)
            self._running = _running.set(self.interaction)
            self._state_token = _running_state.set(self.state)
            self._active = True

    @guarded("openai_agents.run.exit")
    def exit(self) -> None:
        if self._active:
            self._active = False
            if self._state_token is not None:
                try:
                    _running_state.reset(self._state_token)
                except ValueError:
                    _running_state.set(None)
                self._state_token = None
            if self._running is not None:
                try:
                    _running.reset(self._running)
                except ValueError:  # exited in another context than it entered
                    _running.set(None)
                self._running = None
            if self._hook_token is not None:
                try:
                    _hook_execution.reset(self._hook_token)
                except ValueError:
                    _hook_execution.set(False)
                self._hook_token = None
            self._activation.__exit__(None, None, None)

    @guarded("openai_agents.run.cancel")
    def cancel(self) -> None:
        """The caller stopped the stream: a cancelled run, without failing the call in flight."""
        if self._finished:
            return
        self._finished = True
        self.state.finished = True
        if _runs.get(self.interaction) is self.state:
            _runs.pop(self.interaction, None)
        safe_call(self.interaction.note_outcome, "cancelled", "cancelled")
        if self.owned:
            safe_call(self.interaction.end, status="cancelled", error_type="cancelled")

    @guarded("openai_agents.run.finish")
    def finish(self, result: Any = None, error: BaseException | None = None) -> None:
        if self._finished:
            return
        self._finished = True
        self.state.finished = True
        if _runs.get(self.interaction) is self.state:
            _runs.pop(self.interaction, None)
        if error is not None:
            # A run that raised because its last response hit the token limit is incomplete, not an error.
            truncated = safe_call(self.hooks.fail_in_flight, error)
            status, kind = "error", "api_error"
            with guard("openai_agents.run.finish"):  # still ends the interaction when this fails
                status, kind = ("incomplete", "length") if truncated else _outcome(error)
            safe_call(self.interaction.note_outcome, status, kind)
            if self.owned:
                safe_call(self.interaction.end, status=status, error_type=kind)
            return
        if get(result, "interruptions"):
            # Tool calls wait for approval: the run resumes later from its RunState.
            safe_call(self.interaction.note_outcome, "paused", None, "approval")
            if self.owned:
                safe_call(self.interaction.end, status="paused", pause_reason="approval")
            return
        if self.owned:
            output = get(result, "final_output")
            safe_call(self.interaction.end, response_text=output if isinstance(output, str) else None)


async def tracked_run(
    starting_agent: Agent[Any], input: Any, *, tracking: Mapping[str, Any] | None = None, **run_kwargs: Any
) -> RunResult:
    """Run ``Runner.run`` as one RudderStack interaction and return its unmodified ``RunResult``.

    Args:
        starting_agent: The agent to start with.
        input: The run input.
        tracking: Interaction options (``user_id``, ``conversation_id``, ``feature``...), plus
            ``analytics``, ``interaction`` (report into this one) and ``provider`` (default ``openai``).
        **run_kwargs: Passed to ``Runner.run`` unchanged; ``hooks`` are composed with RudderStack's.
    """
    run = _tracking(input, tracking, run_kwargs)
    if run is None:
        return await Runner.run(starting_agent, input, **run_kwargs)
    run.enter()
    try:
        result = await Runner.run(starting_agent, input, **run_kwargs)
    except BaseException as error:
        run.finish(error=error)
        raise
    finally:
        run.exit()
    run.finish(result=result)
    return result


def tracked_run_sync(
    starting_agent: Agent[Any], input: Any, *, tracking: Mapping[str, Any] | None = None, **run_kwargs: Any
) -> RunResult:
    """Synchronous :func:`tracked_run`, using ``Runner.run_sync``."""
    run = _tracking(input, tracking, run_kwargs)
    if run is None:
        return Runner.run_sync(starting_agent, input, **run_kwargs)
    run.enter()
    try:
        result = Runner.run_sync(starting_agent, input, **run_kwargs)
    except BaseException as error:
        run.finish(error=error)
        raise
    finally:
        run.exit()
    run.finish(result=result)
    return result


class _TrackedStreamingResult:
    """Transparent ``RunResultStreaming`` proxy that ends the interaction with the stream."""

    def __init__(self, result: Any, run: _Tracking) -> None:
        object.__setattr__(self, "_result", result)
        object.__setattr__(self, "_run", run)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._result, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._result, name, value)

    def cancel(self, *args: Any, **kwargs: Any) -> Any:
        value = self._result.cancel(*args, **kwargs)
        self._run.cancel()
        return value

    async def stream_events(self) -> AsyncIterator[Any]:
        error: BaseException | None = None
        try:
            async for event in self._result.stream_events():
                with guard("openai_agents.stream_events"):
                    if "delta" in str(get(get(event, "data"), "type") or ""):
                        self._run.interaction.mark_first_token()
                yield event
        except (GeneratorExit, asyncio.CancelledError):
            error = _STOPPED
            raise
        except BaseException as exc:
            error = exc
            raise
        finally:
            if error is _STOPPED or (error is None and not get(self._result, "is_complete", False)):
                safe_call(self._result.cancel)
                self._run.cancel()
            else:
                self._run.finish(result=self._result, error=error)


# The consumer closed or cancelled the stream before it completed.
_STOPPED = Exception("stream stopped")


def tracked_run_streamed(
    starting_agent: Agent[Any], input: Any, *, tracking: Mapping[str, Any] | None = None, **run_kwargs: Any
) -> RunResultStreaming:
    """Start ``Runner.run_streamed`` as one interaction; it ends when ``stream_events()`` ends or closes.

    The run's task starts inside the interaction, so its hooks report into it. Arguments as for
    :func:`tracked_run`.
    """
    run = _tracking(input, tracking, run_kwargs)
    if run is None:
        return Runner.run_streamed(starting_agent, input, **run_kwargs)
    run.enter()
    try:
        result = Runner.run_streamed(starting_agent, input, **run_kwargs)
    except BaseException as error:
        run.finish(error=error)
        raise
    finally:
        run.exit()
    return cast(RunResultStreaming, _TrackedStreamingResult(result, run))  # a transparent proxy


def rudderstack_mcp_tool_meta(
    resolver: Callable[[Any], Any] | None = None,
) -> Callable[[Any], Any]:
    """An MCP server ``tool_meta_resolver`` that joins the server's events to the tracked run.

    It adds ``com.rudderstack/interaction_id`` to the ``_meta`` of each ``tools/call`` made inside a
    tracked run, ``com.rudderstack/trace_id`` when the run has a ``trace_id`` (set by the app or linked
    from spans), and the active span's W3C ``traceparent`` only when a ``link_trace_id=True`` span
    processor linked that ``trace_id`` and the span is in that trace. Keys from ``resolver``, the app's
    own, win. Example:
    ``MCPServerStreamableHttp(params, tool_meta_resolver=rudderstack_mcp_tool_meta())``.

    Args:
        resolver: Your own ``tool_meta_resolver``, sync or async.
    """

    async def resolve(context: Any) -> dict[str, Any] | None:
        existing = resolver(context) if resolver is not None else None
        if inspect.isawaitable(existing):
            existing = await existing
        interaction = current_interaction()
        tracked = interaction is not None and _run_state(interaction) is not None and not interaction.ended
        meta = safe_call(mcp_meta, interaction if tracked else None, existing)
        return meta if meta is not None else existing

    return resolve
