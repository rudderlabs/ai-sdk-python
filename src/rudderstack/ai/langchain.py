"""LangChain integration: one callback handler for LangChain, LangGraph and Deep Agents.

Example:
    >>> from rudderstack.ai.langchain import RudderStackCallbackHandler
    >>> agent.invoke(  # doctest: +SKIP
    ...     {"messages": [...]},
    ...     config={
    ...         "callbacks": [RudderStackCallbackHandler(analytics=rudder_client)],
    ...         "metadata": {"user_id": "user_42", "conversation_id": "conv_123"},
    ...     },
    ... )

Lifecycle:
    * Inside an active :func:`~rudderstack.ai.ai_interaction`, every model call is reported
      into it: the caller owns the answer boundary. The same holds for a run started in a nested
      interaction, :func:`~rudderstack.ai.ai_task`, ``activate()`` or
      :func:`~rudderstack.ai.join_interaction` while its parent run belongs to another
      interaction: it counts in the active one, under that one's capture policy, and its span keeps
      its framework parent.
    * A run started later from a finished run's saved ``config``, outside any active interaction,
      counts in that run's interaction while it is open (after an in-process ``resume()`` or a JSON
      restore too), with spans on or off; once that interaction ended, it is not counted.
    * Otherwise the handler opens an interaction when the root run starts, with identity
      from the run's ``metadata`` (``user_id``, ``anonymous_id``, ``conversation_id``,
      ``interaction_id``, ``feature``, ``intent``, ``trace_id``), and ends it with the root
      run. Metadata propagates to every nested run, including subagents, so this is robust
      for agents that hop threads or tasks. Without ``conversation_id``, a LangGraph
      ``thread_id`` is the conversation. Resuming an interrupted graph
      (``Command(resume=...)``) opens a new interaction without a prompt event.
    * Interactions the handler opens are not classified by default (only app-created ones are).
    * With ``emit_spans``, inline callbacks bind the run context for manual spans and wrapped
      provider calls, including LangChain executors that copy context variables. Without spans,
      wrap ``graph.invoke`` in :func:`~rudderstack.ai.ai_interaction` to join direct provider calls.
    * A model call still running when its interaction ends is a cancelled call with the tokens
      streamed so far.

A streamed LangChain OpenAI call may carry no ``response_id``: langchain-openai replaces the provider's id
of streamed chunks with a run id.

Pass the handler in the run's ``config``, not to a model's constructor: a handler that only sees
model runs never sees the run that ends the answer, so each model call becomes its own interaction
(a warning is logged once).

Agent attribution: ``agent_name`` in ``usage_breakdown`` comes from run metadata
(``agent_name`` or ``lc_agent_name``, which LangChain agents and Deep Agents subagents
set from their ``name``), an ``agent:<name>`` tag, or the root graph/agent run name.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections import deque
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import ToolMessage

from . import _core
from ._bounded import BoundedDict
from ._call_content import (
    Projection,
    blob_part,
    capture_value,
    file_ref_part,
    message,
    messages,
    modality_of,
    other_part,
    parse_tool_value,
    reasoning_part,
    response_of,
    text_part,
    tool_call_part,
    tool_response_part,
    uri_part,
)
from ._core import (
    AnalyticsClient,
    Interaction,
    Trigger,
    _call_details,
    answer_error_type_for_exception,
    call_details,
    continuation,
    continued_interaction,
    current_interaction,
    error_type_for_exception,
    mark_recorded,
    safe_call,
    start_interaction,
    status_for_exception,
    was_recorded,
)
from ._intercept import get, parse_arguments
from ._langchain_spans import callback as span_callback
from ._langchain_spans import close as close_span
from ._langchain_spans import prepare_model as prepare_span
from ._providers import gemini_finish_reason, normalize_provider
from ._redact import MAX_CHARS
from ._span import SpanHandle
from ._tool_results import tool_result_outcome

if TYPE_CHECKING:
    from langchain_core.messages import BaseMessage
    from langchain_core.outputs import LLMResult

__all__ = ["RudderStackCallbackHandler"]

logger = logging.getLogger("rudderstack.ai")
_warned_detached = False


def _warn_detached() -> None:
    """Warn once per process: a model run inside a run the handler never saw (handler on a model)."""
    global _warned_detached
    if not _warned_detached:
        _warned_detached = True
        logger.warning(
            "rudderstack.ai: RudderStackCallbackHandler saw a model run whose parent run it never saw, so "
            "each model call is its own interaction; pass the handler in the invoke/stream config, not to "
            "the model"
        )


INTEGRATION = "langchain"
STALE_S = 10 * 60  # a handler-owned interaction no callback touched this long is ended as cancelled
SWEEP_EVERY_S = 60
_clock = time.time
_IDENTITY_KEYS = (
    "user_id",
    "anonymous_id",
    "conversation_id",
    "interaction_id",
    "feature",
    "intent",
    "trace_id",
)


def _agent_name(metadata: dict[str, Any] | None, tags: Sequence[str] | None) -> str | None:
    metadata = metadata or {}
    for key in ("agent_name", "lc_agent_name"):
        if metadata.get(key):
            return str(metadata[key])
    for tag in tags or []:
        if isinstance(tag, str) and tag.startswith("agent:"):
            return tag.split(":", 1)[1]
    return None


def _identity(metadata: dict[str, Any] | None) -> dict[str, str]:
    ids = {k: str(v) for k in _IDENTITY_KEYS if (v := (metadata or {}).get(k))}
    thread_id = (metadata or {}).get("thread_id")
    if "conversation_id" not in ids and thread_id:
        ids["conversation_id"] = str(thread_id)  # LangGraph's checkpointer thread is the conversation
    return ids


def _text(value: Any) -> str | None:
    """A non-empty string, else ``None``."""
    return value if isinstance(value, str) and value else None


def _is_interrupt(error: BaseException) -> bool:
    """The error a LangGraph node raises at ``interrupt()`` (the graph run itself then ends normally)."""
    return type(error).__name__ in ("GraphInterrupt", "NodeInterrupt") and type(error).__module__.startswith(
        "langgraph"
    )


def _already_recorded(error: BaseException) -> bool:
    """A wrapped provider client may have counted this failure already; LangChain can rethrow it wrapped."""
    return any(
        isinstance(e, BaseException) and was_recorded(e)
        for e in (error, error.__cause__, getattr(error, "error", None))
    )


def _is_resume(inputs: Any) -> bool:
    """A LangGraph ``Command`` (e.g. ``Command(resume=...)`` after an interrupt): no new prompt."""
    return type(inputs).__name__ == "Command" and type(inputs).__module__.startswith("langgraph")


_ROLES = {"human": "user", "ai": "assistant"}


def _as_dict(message: BaseMessage) -> dict[str, Any]:
    """A LangChain message as ``{"role", "content"}``, for intent classification."""
    return {"role": _ROLES.get(message.type, message.type), "content": message.content}


_CONTENT_ROLES = {
    "human": "user",
    "user": "user",
    "ai": "assistant",
    "assistant": "assistant",
    "system": "system",
    "developer": "system",
    "tool": "tool",
    "function": "tool",
}


def _mapping(value: Any) -> dict[str, Any] | None:
    return value if isinstance(value, dict) else None


def _media_part(block: dict[str, Any]) -> list[dict[str, Any]]:
    """A media content block (``image_url``, ``image``, ``audio``, ``file``) as a ``uri`` or ``blob`` part."""
    kind = block.get("type")
    source = _mapping(block.get("source")) or {}
    mime = _text(block.get("mime_type")) or _text(block.get("mimeType")) or _text(source.get("media_type"))
    modality = (
        "image" if kind in ("image_url", "image") else "audio" if kind == "audio" else modality_of(mime)
    )
    if kind == "image_url":
        image = block.get("image_url")
        url = _text(image.get("url") if isinstance(image, dict) else image)
    else:
        url = _text(block.get("url"))
    if url:
        return uri_part(modality, url, mime)  # a data: URL becomes a blob part
    if block.get("source_type") == "id":
        return file_ref_part(modality, block.get("id") or block.get("file_id"), mime)
    return [blob_part(modality, mime)]  # inline base64 / bytes: the kind only


def _content_parts(content: Any, calls_listed: bool) -> list[dict[str, Any]]:
    """Parts of a message's ``content`` (a string or content blocks); its tool calls are listed apart."""
    if isinstance(content, str):
        return text_part(content)
    if not isinstance(content, list):
        return []
    parts: list[dict[str, Any]] = []
    for raw in content:
        block = _mapping(raw)
        if block is None:
            parts += text_part(raw)
            continue
        kind = block.get("type")
        if kind == "text":
            parts += text_part(block.get("text"))
        elif kind in ("thinking", "reasoning"):
            parts += reasoning_part(
                block.get("thinking")
                if block.get("thinking") is not None
                else block.get("reasoning") or block.get("text")
            )
        elif kind in ("image_url", "image", "audio", "file"):
            parts += _media_part(block)
        elif kind in ("tool_use", "tool_call", "function_call"):
            if not calls_listed:
                args = block.get("input")
                args = args if args is not None else block.get("args", block.get("arguments"))
                parts += tool_call_part(block.get("id"), block.get("name"), args)
        elif kind == "tool_result":
            parts.append(tool_response_part(block.get("tool_use_id"), _tool_content(block.get("content"))))
        else:
            parts += other_part(kind)
    return parts


def _tool_content(content: Any) -> Any:
    """A tool message's content: a string as is, content blocks as text or parts (never media data)."""
    return response_of(_content_parts(content, False)) if isinstance(content, list) else content


def _message_tool_calls(msg: Any) -> list[dict[str, Any]]:
    """Tool calls an AI message carries: LangChain's ``tool_calls``, else the OpenAI-shaped kwargs."""
    own = get(msg, "tool_calls", None)
    if isinstance(own, list) and own:
        parts: list[dict[str, Any]] = []
        for c in own:
            c = _mapping(c) or {}
            parts += tool_call_part(c.get("id"), c.get("name"), c.get("args"))
        return parts
    raw = (get(msg, "additional_kwargs", None) or {}).get("tool_calls")
    parts = []
    for c in raw if isinstance(raw, list) else []:
        c = _mapping(c) or {}
        fn = _mapping(c.get("function")) or {}
        parts += tool_call_part(c.get("id"), fn.get("name"), fn.get("arguments"))
    return parts


def _chat_messages(prompt: Any) -> list[dict[str, Any]]:
    """One prompt's chat messages (LangChain message objects) as GenAI messages."""
    if not isinstance(prompt, list):
        return []
    out: list[dict[str, Any] | None] = []
    for msg in prompt:
        kind = _text(get(msg, "type", None))
        # A generic ChatMessage carries its own role.
        role = _CONTENT_ROLES.get(kind or "") or _text(get(msg, "role", None)) or kind or "user"
        content = get(msg, "content", None)
        if role == "tool":
            out.append(
                message("tool", [tool_response_part(get(msg, "tool_call_id", None), _tool_content(content))])
            )
            continue
        calls = _message_tool_calls(msg) if role == "assistant" else []
        out.append(message(role, [*_content_parts(content, bool(calls)), *calls]))
    return messages(out)


def _chunk_index(raw: Any, fallback: int = 0) -> int:
    """A streamed tool-call fragment's index: the call it belongs to."""
    index = (_mapping(raw) or {}).get("index")
    return index if isinstance(index, int) else fallback


def _streamed_chunk_ids(msg: Any, original: list[Any]) -> list[dict[str, Any]]:
    """The tool-call IDs a streamed message chunk carries, by chunk index.

    A serialized fragment that omits its optional index takes the original fragment's index only
    when each holds one fragment, as the match is otherwise uncertain; else its ID is left out.
    """
    out: list[dict[str, Any]] = []
    chunks = list(get(msg, "tool_call_chunks") or [])
    single = len(chunks) == 1 and len(original) == 1
    for raw in chunks:
        c = _mapping(raw) or {}
        index = _chunk_index(c, _chunk_index(original[0]) if single else -1)
        if _text(c.get("id")) and index >= 0:
            out.append({"index": index, "id": c["id"]})
    return out


def _generation_tool_calls(msg: Any) -> list[dict[str, Any]]:
    """Tool calls a generation requested."""
    return [
        {
            **({"id": p["id"]} if "id" in p else {}),
            "name": p["name"],
            **({"arguments": p["arguments"]} if "arguments" in p else {}),
        }
        for p in _message_tool_calls(msg)
    ]


def _streamed_tool_calls(chunks: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    """Streamed tool-call chunks of one run: the ID, the name and the arguments' JSON so far."""
    return [
        {
            **({"id": c["id"]} if c.get("id") else {}),
            "name": c["name"],
            **({"arguments": parse_tool_value(c["args"])} if c["args"] else {}),
        }
        for c in chunks.values()
        if c.get("name")
    ]


class _Content:
    """A model run's per-call content, kept only while its interaction captures it."""

    __slots__ = ("input", "text", "tool_chunks")

    def __init__(self) -> None:
        self.input: Any = None
        self.text = ""
        self.tool_chunks: dict[int, dict[str, Any]] = {}


class _RunInfo:
    __slots__ = (
        "agent_name",
        "capture",
        "content",
        "first_token_ns",
        "interaction",
        "model",
        "open_call",
        "owned",
        "parent_tool",
        "prior_active",
        "provider",
        "seen",
        "span",
        "started_ns",
        "tool_call_id",
        "tool_name",
        "tool_started",
        "usage",
    )

    def __init__(self, interaction: Interaction, owned: bool) -> None:
        self.span: SpanHandle | None = None
        self.prior_active: SpanHandle | None = None  # the SDK span active when its span started
        self.interaction = interaction
        self.owned = owned
        self.provider: str | None = None
        self.model: str | None = None
        self.agent_name: str | None = None
        self.first_token_ns: int | None = None
        self.started_ns: int | None = None  # when the model call started
        self.tool_call_id: str | None = None  # the ID a tool run was counted under
        self.tool_started: int | None = None  # time.monotonic_ns() at the tool run's start
        self.tool_name: str | None = None  # a tool run's tool
        self.parent_tool: str | None = None  # the nearest enclosing tool run's (a Deep Agents task)
        self.usage: dict[str, int] = {}  # a model run's usage streamed so far
        self.open_call: _OpenModelCall | None = None
        self.content: _Content | None = None
        self.capture: Any = None  # the model run's output pass, shared by its span and its call event
        self.seen = _clock()  # the last callback for this run


class _Finished:
    """What a closed run leaves for children started later from its saved callback config.

    Its emitted span identity and agent, and its interaction held weakly; never its content.
    """

    __slots__ = ("agent_name", "interaction", "parent_tool", "span")

    def __init__(self, info: _RunInfo) -> None:
        span = info.span
        self.span = (
            SpanHandle(trace_id=span.trace_id, span_id=span.span_id, ended=True)
            if span is not None and span.span_id
            else None
        )
        self.interaction = continuation(info.interaction)
        self.agent_name = info.agent_name
        self.parent_tool = info.tool_name or info.parent_tool

    def owner(self) -> Interaction | None:
        """Follow only this run's restores, even after old objects are collected or paused again."""
        return self.interaction.current()


class _OpenModelCall:
    """Record cancellation with streamed usage if the interaction ends before this model call."""

    def __init__(self, handler: RudderStackCallbackHandler, run_id: UUID) -> None:
        self.handler = handler
        self.run_id = run_id
        self.reporter: int | None = None  # the thread that detached the run, set under the handler's lock
        self.reported = threading.Event()

    def finish_cancelled(self) -> None:
        # A claimed call skips the handler's lock: user code holding it may wait for this end().
        if self.reporter is not None:
            return
        info = self.handler._detach(self.run_id)
        if info is not None:  # claimed by this thread, which never waits for it
            info.interaction.record_call(**_call_fields(info), error_type="cancelled")

    def wait_for_finish(self, timeout: float) -> None:
        """Wait up to ``timeout`` s for another thread's in-flight report (re-entry never waits)."""
        # Unlocked too: finish_cancelled() on this thread already saw the reporter or took the lock after
        # the detach that set it.
        reporter = self.reporter
        if reporter is not None and reporter != threading.get_ident():
            self.reported.wait(timeout)


def _cache_write(details: dict[str, Any]) -> int:
    """Cache-write tokens; langchain-anthropic zeroes cache_creation when the API splits writes by TTL."""
    return int(
        details.get("cache_creation")
        or sum(details.get(key) or 0 for key in ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens"))
    )


def _reasoning_tokens(usage: dict[str, Any]) -> Any:
    """A provider-exposed reasoning count, preserving an explicit zero."""
    details = usage.get("output_token_details") or {}
    output = usage.get("output_tokens_details") or {}
    completion = usage.get("completion_tokens_details") or {}
    for value in (
        details.get("reasoning"),
        details.get("reasoning_tokens"),
        output.get("reasoning_tokens"),
        completion.get("reasoning_tokens"),
        usage.get("reasoning_tokens"),
    ):
        if value is not None:
            return value
    return None


_GEMINI = frozenset({"gcp.gemini", "gcp.vertex_ai"})


def _finish_reason(provider: str | None, metadata: Any, extra: Any, generation: Any) -> str | None:
    """The provider's finish reason as LangChain passes it; a Gemini model's mapped as Google Gen AI's."""
    info = getattr(generation, "generation_info", None) or {}
    raw = (
        _text(metadata.get("finish_reason"))
        or _text(metadata.get("stop_reason"))
        or _text(extra.get("stop_reason"))
        or _text(info.get("finish_reason"))
        or _text(info.get("finishReason"))
    )
    # Gemini reports its own reasons (MAX_TOKENS, SAFETY): a truncated or filtered answer is incomplete
    # or an error, as with the google-genai integration.
    return gemini_finish_reason(raw) if provider in _GEMINI else raw


def _with_thinking(usage: Any, provider: str | None) -> Any:
    """Restore Gemini's billed thinking gap to output; langchain-google-genai already includes it."""
    if provider not in _GEMINI or not usage:
        return usage
    gap = (
        (usage.get("total_tokens") or 0)
        - (usage.get("input_tokens") or 0)
        - (usage.get("output_tokens") or 0)
    )
    if gap <= 0:
        return usage
    adjusted = {**usage, "output_tokens": (usage.get("output_tokens") or 0) + gap}
    if _reasoning_tokens(usage) is None:
        adjusted["output_token_details"] = {**(usage.get("output_token_details") or {}), "reasoning": gap}
    return adjusted


def _sum_usage(usages: list[Any]) -> dict[str, Any]:
    """``usage_metadata`` of several prompts added up (the fields this handler reads)."""
    details = [u.get("input_token_details") or {} for u in usages]
    summed: dict[str, Any] = {
        "input_tokens": sum(u.get("input_tokens") or 0 for u in usages),
        "output_tokens": sum(u.get("output_tokens") or 0 for u in usages),
        "input_token_details": {
            "cache_read": sum(d.get("cache_read") or 0 for d in details),
            "cache_creation": sum(_cache_write(d) for d in details),
            "ephemeral_1h_input_tokens": sum(d.get("ephemeral_1h_input_tokens") or 0 for d in details),
        },
    }
    # Only a reported count: unreported on every prompt stays absent, never 0.
    reasoning = [r for u in usages if (r := _reasoning_tokens(u)) is not None]
    if reasoning:
        summed["output_token_details"] = {"reasoning": sum(reasoning)}
    return summed


def _call_fields(info: _RunInfo) -> dict[str, Any]:
    """``record_call`` arguments known before the model run ends, with the usage streamed so far."""
    content = info.content
    return {
        "provider": info.provider,
        "model": info.model,
        "agent_name": info.agent_name,
        "started_ns": info.started_ns,
        "first_token_ns": info.first_token_ns,
        "input_tokens": info.usage.get("input", 0),
        "output_tokens": info.usage.get("output", 0),
        "reasoning_tokens": info.usage.get("reasoning"),
        "cached_input_tokens": info.usage.get("cache_read", 0),
        "cache_write_tokens": info.usage.get("cache_write", 0),
        "cache_write_1h_tokens": info.usage.get("cache_write_1h", 0),
        # What a call that never finished (error, cancel) sent and what had streamed in by then.
        **(
            {
                "input_messages": content.input,
                "output_text": content.text or None,
                "output_tool_calls": _streamed_tool_calls(content.tool_chunks),
            }
            if content
            else {}
        ),
    }


class RudderStackCallbackHandler(BaseCallbackHandler):
    """Reports every chat model call and tool call of a run to RudderStack.

    Pass one instance per request or share one: run state is keyed by run ID.

    Args:
        analytics: RudderStack client. Used when neither the interaction nor
            :func:`~rudderstack.ai.ai_context` sets one; falls back to :func:`~rudderstack.ai.configure`.
        emit_prompt: Send ``ai_user_prompt_created`` for interactions the handler opens.
        trigger: ``user``, or ``system`` for background agents.
        agent_name: ``agent_name`` for runs whose metadata and tags don't name an agent.
    """

    raise_error = False  # never let tracking break the chain
    run_inline = True  # no thread hop in async runs: the caller's context stays visible

    def __init__(
        self,
        *,
        analytics: AnalyticsClient | None = None,
        emit_prompt: bool = True,
        trigger: Trigger = "user",
        agent_name: str | None = None,
    ) -> None:
        super().__init__()
        self.analytics = analytics
        self.emit_prompt = emit_prompt
        self.trigger: Trigger = trigger
        self.agent_name = agent_name
        self._runs: BoundedDict[UUID, _RunInfo] = BoundedDict("langchain.runs")
        # Remember detached parents so late descendants cannot open empty root interactions.
        self._closed_runs: set[UUID] = set()
        self._closed_order: deque[UUID] = deque()
        # What a closed run leaves (with spans on or off): a child started later from its saved callback
        # config keeps that framework parent, trace and agent, and counts in the run's interaction (or
        # its continuation) while open. Bounded with the closed IDs; it outlives the interaction, since
        # an active scope can still count the child elsewhere.
        self._finished: dict[UUID, _Finished] = {}
        self._lock = threading.RLock()
        self._swept = 0.0

    def _remember_closed_locked(self, run_id: UUID, info: _RunInfo | None = None) -> None:
        """Remember a detached or ignored run, and what a detached one leaves, while holding ``_lock``."""
        if info is not None:
            self._finished[run_id] = _Finished(info)
        if run_id in self._closed_runs:
            return
        self._closed_runs.add(run_id)
        self._closed_order.append(run_id)
        if len(self._closed_order) > 4096:
            oldest = self._closed_order.popleft()
            self._closed_runs.discard(oldest)
            self._finished.pop(oldest, None)

    def closed_span(self, run_id: Any) -> SpanHandle | None:
        """The span a closed run emitted, for a child started later from its saved config."""
        finished = self._finished.get(run_id) if run_id is not None else None
        return finished.span if finished is not None else None

    def _attach(
        self,
        run_id: UUID,
        parent_run_id: UUID | None,
        metadata: dict[str, Any] | None,
        tags: Sequence[str] | None,
        inputs: Any = None,
        *,
        model_run: bool = False,
        run_name: Any = None,
    ) -> _RunInfo | None:
        self._sweep()
        with self._lock:
            parent = self._runs.get(parent_run_id) if parent_run_id else None
            # A parent run that already closed (a child started later from its saved config) leaves
            # its interaction, followed across a JSON restore, and its span and agent.
            finished = self._finished.get(parent_run_id) if parent is None and parent_run_id else None
            lineage = parent.interaction if parent is not None else finished.owner() if finished else None
            # An explicitly active interaction (join_interaction, a child ai_interaction or ai_task,
            # activate()) owns work started in it, with its own capture policy and client. Framework
            # parentage gives the span its parent and trace, and the owner only without an active scope.
            # A scope entered before a JSON restore in this process follows the restored run.
            current = continued_interaction(current_interaction())
            active = current if current is not None and not current.ended else None
            if active is None and (
                (lineage is None and parent_run_id in self._closed_runs)
                or (lineage is not None and lineage.ended)
            ):
                self._remember_closed_locked(run_id)  # nowhere to count it; its own children are late too
                return None
        # Unlocked: starting an interaction can end others (TTL, max_open_interactions), whose open model
        # calls take the lock to detach; it, str() of metadata and run names, and hooks run user code.
        owner = active or lineage
        if owner is not None:
            info = _RunInfo(owner, owned=False)
        else:
            ids = _identity(metadata)
            interaction = start_interaction(
                emit_prompt=self.emit_prompt and not _is_resume(inputs),
                trigger=self.trigger,
                integration=INTEGRATION,
                user_id=ids.get("user_id"),
                anonymous_id=ids.get("anonymous_id"),
                conversation_id=ids.get("conversation_id"),
                interaction_id=ids.get("interaction_id"),
                feature=ids.get("feature"),
                intent=ids.get("intent"),
                trace_id=ids.get("trace_id"),
                classify=False,  # opened by the integration, not the app: not classified by default
            )
            info = _RunInfo(interaction, owned=True)
            # A model run inside a run the handler never saw (LangGraph still tags its node).
            if model_run and (parent_run_id is not None or "langgraph_node" in (metadata or {})):
                _warn_detached()
        # As for a root run: the handler's client (unless the interaction has one) and integration tag.
        info.interaction.note_integration(INTEGRATION)
        info.interaction.adopt_analytics(self.analytics)
        info.agent_name = (
            _agent_name(metadata, tags)
            or (parent.agent_name if parent else finished.agent_name if finished else None)
            or self.agent_name
            or (str(run_name) if run_name else None)
        )
        if parent is not None:
            info.parent_tool = parent.tool_name or parent.parent_tool
        elif finished is not None:
            info.parent_tool = finished.parent_tool
        with self._lock:
            if info.interaction.ended:  # ended meanwhile: as above, nowhere to count it
                self._remember_closed_locked(run_id)
                return None
            evicted = self._runs.set_silent(run_id, info)
        # Unlocked: its on_error hook may end an interaction, whose open calls take the lock to detach.
        self._runs.report_eviction(evicted)
        return info

    def _sweep(self) -> None:
        """End owned interactions untouched for :data:`STALE_S`; abandoned streams receive no callback."""
        now = _clock()
        with self._lock:
            if now - self._swept < SWEEP_EVERY_S:
                return
            self._swept = now
            # A finalizer or signal handler can detach a run during UUID hashing in the copy.
            while True:
                try:
                    runs = list(self._runs.items())
                    break
                except RuntimeError:
                    continue
            owned = {id(info.interaction) for _, info in runs if info.owned}
            last_seen: dict[int, tuple[Interaction, float]] = {}
            info: _RunInfo | None
            for _, info in runs:
                key = id(info.interaction)
                if key in owned:
                    seen = max(last_seen.get(key, (info.interaction, 0.0))[1], info.seen)
                    last_seen[key] = (info.interaction, seen)
            stale = [interaction for interaction, seen in last_seen.values() if now - seen > STALE_S]
            # Open model calls stay so ending their interactions can record them as cancelled.
            ended_runs = []
            stale_runs = []
            for run_id, info in runs:
                if info.open_call is not None:
                    continue
                if info.interaction.ended:
                    ended_runs.append(run_id)
                elif any(info.interaction is interaction for interaction in stale):
                    stale_runs.append(run_id)
            for run_id in ended_runs + stale_runs:
                info = self._runs.get(run_id)
                if info is not None:
                    # Unlocked readers must find the run either here or in the finished cache.
                    self._remember_closed_locked(run_id, info)
                    self._runs.pop(run_id, None)
        for interaction in stale:
            safe_call(interaction.end, status="cancelled")

    def _detach(self, run_id: UUID) -> _RunInfo | None:
        with self._lock:
            info = self._runs.pop(run_id, None)
            if info is not None:
                self._remember_closed_locked(run_id, info)
                if info.open_call is not None:
                    info.open_call.reporter = threading.get_ident()
            return info

    def _end_owned(self, run_id: UUID, error: BaseException | None = None) -> None:
        info = self._detach(run_id)
        if info is None or not info.owned:
            return
        if error is None or _is_interrupt(error):
            safe_call(info.interaction.end)
        else:
            safe_call(
                info.interaction.end,
                status=status_for_exception(error),
                error_type=answer_error_type_for_exception(error),
            )

    @span_callback
    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Attach the run to an interaction (opening one for a root run)."""
        safe_call(
            self._attach,
            run_id,
            parent_run_id,
            metadata,
            tags,
            inputs,
            run_name=kwargs.get("name"),
        )

    @span_callback
    def on_chain_end(
        self, outputs: Any, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any
    ) -> None:
        """End the interaction if this run opened it."""
        self._end_owned(run_id)

    @span_callback
    def on_chain_error(
        self, error: BaseException, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any
    ) -> None:
        """End the interaction with an error status if this run opened it."""
        if _is_interrupt(error):
            # The graph waits for a human: the answer is paused unless a later call answers it.
            info = self._runs.get(run_id)
            if info is not None:
                safe_call(info.interaction.note_outcome, "paused", None, "human_input")
        self._end_owned(run_id, error)

    @span_callback
    def on_chat_model_start(
        self,
        serialized: dict[str, Any] | None,
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Start tracking a chat model call."""
        safe_call(
            self._on_model_start, run_id, parent_run_id, tags, metadata, kwargs.get("invocation_params")
        )
        info = self._runs.get(run_id)
        if info is not None and messages:
            safe_call(info.interaction._note_request, [_as_dict(m) for m in messages[0]])
            if info.content is not None:
                with info.interaction._sdk_scope():
                    info.content.input = safe_call(capture_value, messages[0], _chat_messages)

    @span_callback
    def on_llm_start(
        self,
        serialized: dict[str, Any] | None,
        prompts: list[str],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Start tracking a completion-style model call."""
        safe_call(
            self._on_model_start, run_id, parent_run_id, tags, metadata, kwargs.get("invocation_params")
        )
        info = self._runs.get(run_id)
        if info is not None and info.content is not None and prompts:
            info.content.input = messages([message("user", text_part(prompts[0]))])

    def _on_model_start(
        self,
        run_id: UUID,
        parent_run_id: UUID | None,
        tags: Sequence[str] | None,
        metadata: dict[str, Any] | None,
        invocation_params: dict[str, Any] | None = None,
    ) -> None:
        info = self._attach(run_id, parent_run_id, metadata, tags, model_run=True)
        if info is None:
            return
        provider = _text((metadata or {}).get("ls_provider"))
        info.provider = normalize_provider(provider)
        params = invocation_params or {}
        info.model = (
            _text(params.get("model"))
            or _text(params.get("model_name"))
            or _text((metadata or {}).get("ls_model_name"))
        )
        info.interaction.resume()
        info.started_ns = time.time_ns()
        info.content = (
            _Content()
            if info.interaction.captures_call_content
            or (_core._config.emit_spans and info.interaction.capture.spans.messages)  # chat span messages
            or info.interaction._wants_text  # a classifier or evaluator reads the serializers' view
            else None
        )
        info.open_call = _OpenModelCall(self, run_id)
        info.interaction.track_stream(info.open_call)
        info.interaction.flush_prompt()  # a model call is starting

    @staticmethod
    def _settle_model(info: _RunInfo, spans: bool, ended_ns: int, span_error: str | None = None) -> None:
        """Untrack a detached model call only once reported, so an end() on another thread waits for it."""
        try:
            if spans:  # its delivery may end the interaction, so only once the call counts
                safe_call(close_span, info.span, info, span_error, ended_ns)
        finally:
            if info.open_call is not None:
                safe_call(info.interaction.untrack_stream, info.open_call)
                info.open_call.reported.set()

    def on_llm_new_token(
        self,
        token: str | list[str | dict[str, Any]],
        *,
        chunk: Any = None,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Record time to first token: the first text or tool call delta, never an empty role chunk."""
        info = self._runs.get(run_id)
        if info is None:
            return
        info.seen = _clock()
        message = getattr(chunk, "message", None)
        tool_chunks = getattr(message, "tool_call_chunks", None)
        # Marked before content capture, which can run the app's serializer.
        if token or tool_chunks:
            if info.first_token_ns is None:
                info.first_token_ns = time.time_ns()
            safe_call(info.interaction.mark_first_token)
        if info.content is not None:
            ids = None
            if tool_chunks and info.interaction.captures_wrapper_content:
                # IDs as the app's serializer shows them, as a finished message's are.
                with info.interaction._sdk_scope():
                    original = tool_chunks if isinstance(tool_chunks, list) else []
                    ids = safe_call(capture_value, message, lambda view: _streamed_chunk_ids(view, original))
            safe_call(self._add_content, info.content, token, tool_chunks, ids)
        safe_call(self._add_usage, info, getattr(message, "usage_metadata", None))

    @staticmethod
    def _add_content(content: _Content, token: Any, tool_chunks: Any, ids: Any) -> None:
        """Streamed text and tool-call chunks (by index), so a stream that breaks keeps what arrived."""
        if isinstance(token, str) and len(content.text) < MAX_CHARS:  # output_text is cut there
            content.text += token[: MAX_CHARS - len(content.text)]
        shown: dict[Any, Any] = {}
        for e in ids if isinstance(ids, list) else []:
            if isinstance(e, dict):
                shown.setdefault(e.get("index"), e.get("id"))  # the first ID, as tool_call_id
        for raw in tool_chunks if isinstance(tool_chunks, list) else []:
            c = _mapping(raw) or {}
            index = _chunk_index(c)
            call = content.tool_chunks.setdefault(index, {"args": ""})
            if not call.get("name") and _text(c.get("name")):
                call["name"] = c["name"]
            if not call.get("id") and _text(shown.get(index)):
                call["id"] = shown[index]
            if isinstance(c.get("args"), str):
                call["args"] += c["args"]

    @staticmethod
    def _add_usage(info: _RunInfo, usage: Any) -> None:
        """Chunk usage adds up (as LangChain merges chunks), so a cut-off stream keeps what it saw."""
        if not usage:
            return
        usage = _with_thinking(usage, info.provider)
        details = usage.get("input_token_details") or {}
        for key, value in (
            ("input", usage.get("input_tokens")),
            ("output", usage.get("output_tokens")),
            ("cache_read", details.get("cache_read")),
            ("cache_write", _cache_write(details)),
            ("cache_write_1h", details.get("ephemeral_1h_input_tokens")),
        ):
            info.usage[key] = info.usage.get(key, 0) + (value or 0)
        # Only a reported count: an unreported one stays absent, never 0.
        reasoning = _reasoning_tokens(usage)
        if reasoning is not None:
            info.usage["reasoning"] = info.usage.get("reasoning", 0) + reasoning

    @span_callback
    def on_llm_end(
        self, response: LLMResult, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any
    ) -> None:
        """Record the model call's usage."""
        info = self._detach(run_id)
        if info is None:
            return
        spans, ended_ns = _core._config.emit_spans, time.time_ns()
        try:
            if spans:
                safe_call(prepare_span, info.span, info, "on_llm_end", (response,), ended_ns)
            safe_call(self._record_llm_result, info, response)
        finally:
            self._settle_model(info, spans, ended_ns)
        if info.owned:  # a bare model call was the root run
            safe_call(info.interaction.end)

    @span_callback
    def on_llm_error(
        self, error: BaseException, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any
    ) -> None:
        """Record a failed model call with the usage streamed so far."""
        info = self._detach(run_id)
        if info is None:
            return
        spans, ended_ns, span_error = _core._config.emit_spans, time.time_ns(), None
        try:
            if spans:
                span_error = safe_call(prepare_span, info.span, info, "on_llm_error", (error,), ended_ns)
            kind = error_type_for_exception(error)
            # Guarded: LangChain logs a callback's exception with repr(), which can hold the provider's body.
            if not safe_call(_already_recorded, error):
                mark_recorded(error)
                safe_call(info.interaction.record_call, **_call_fields(info), error_type=kind)
        finally:
            self._settle_model(info, spans, ended_ns, span_error)
        if info.owned:
            safe_call(info.interaction.end, status=status_for_exception(error), error_type=kind)

    def _record_llm_result(self, info: _RunInfo, response: LLMResult) -> None:
        generations = (response.generations or [[]])[0]
        generation = generations[0] if generations else None
        message = getattr(generation, "message", None)
        if generations:
            info.interaction._note_answer(getattr(generations[0], "text", None))
        # One generation list per prompt; each candidate of a prompt (n > 1) repeats its usage.
        usages = [
            _with_thinking(u, info.provider)
            for prompt in response.generations or []
            if prompt and (u := getattr(getattr(prompt[0], "message", None), "usage_metadata", None))
        ]
        usage: Any = _sum_usage(usages) if usages else None
        metadata: dict[str, Any] = getattr(message, "response_metadata", None) or {}
        extra: dict[str, Any] = getattr(message, "additional_kwargs", None) or {}
        if usage is None:  # older integrations put usage in llm_output
            token_usage = (response.llm_output or {}).get("token_usage") or {}
            if token_usage:
                usage = {
                    "input_tokens": token_usage.get("prompt_tokens", 0),
                    "output_tokens": token_usage.get("completion_tokens", 0),
                    "completion_tokens_details": token_usage.get("completion_tokens_details") or {},
                    "reasoning_tokens": token_usage.get("reasoning_tokens"),
                }
        details = (usage or {}).get("input_token_details") or {}
        # A provider message ID, unless LangChain minted it from the run ID.
        message_id = _text(getattr(message, "id", None))
        if message_id and message_id.startswith(("run-", "lc_run-")):
            message_id = None
        content_fields: dict[str, Any] = (
            {
                "input_messages": info.content.input,
                "output_text": Projection(generation, lambda v: _text(get(v, "text"))),
                "output_tool_calls": Projection(message, _generation_tool_calls),
            }
            if info.content is not None
            else {}
        )
        capture, info.capture = getattr(info, "capture", None), None
        with (
            call_details({**(_call_details.get() or {}), "content_capture": capture})
            if capture is not None
            else contextlib.nullcontext()
        ):
            info.interaction.record_call(
                provider=info.provider,
                model=_text(metadata.get("model_name"))
                or _text(metadata.get("model"))
                or _text(extra.get("model"))
                or info.model,
                # usage_metadata.input_tokens already includes cache reads and writes
                input_tokens=(usage or {}).get("input_tokens", 0) or 0,
                output_tokens=(usage or {}).get("output_tokens", 0) or 0,
                reasoning_tokens=_reasoning_tokens(usage or {}),
                cached_input_tokens=details.get("cache_read", 0) or 0,
                cache_write_tokens=_cache_write(details),
                cache_write_1h_tokens=details.get("ephemeral_1h_input_tokens", 0) or 0,
                agent_name=info.agent_name,
                # provider ID: dedupes with the provider wrappers
                response_id=_text(metadata.get("id"))
                or _text((response.llm_output or {}).get("id"))
                or message_id,
                finish_reason=_finish_reason(info.provider, metadata, extra, generation),
                usage_known=usage is not None,
                started_ns=info.started_ns,
                first_token_ns=info.first_token_ns,
                **content_fields,
            )

    @span_callback
    def on_tool_start(
        self,
        serialized: dict[str, Any] | None,
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Count a tool call."""

        def start() -> None:
            info = self._attach(run_id, parent_run_id, metadata, tags)
            if info is None:
                return
            # The provider's tool call ID: a wrapped provider client may have counted it already.
            # Without one, the run ID keys the call: unique, so it is still always counted.
            info.tool_call_id = kwargs.get("tool_call_id") or f"langchain:{run_id}"
            info.tool_started = time.monotonic_ns()
            name = kwargs.get("name") or (serialized or {}).get("name")  # the run name, else the tool's
            info.tool_name = str(name) if name else None
            args = kwargs.get("inputs")
            meta = metadata or {}
            info.interaction.record_tool_call(
                tool_call_ids=[info.tool_call_id],
                tool_names=[name],
                tool_args=[parse_arguments(input_str) if args is None else args],
                agent_name=info.agent_name,
                parent_tool=_text(meta.get("parent_tool"))
                or _text(meta.get("parent_tool_name"))
                or info.parent_tool,
            )

        safe_call(start)

    @span_callback
    def on_tool_end(
        self, output: Any, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any
    ) -> None:
        """Record the tool call's outcome and duration."""
        # Unwrap ToolMessage content; its error status identifies a handled tool failure.
        result = output.content if isinstance(output, ToolMessage) else output
        failed = getattr(output, "status", None) == "error"
        self._finish_tool(run_id, error=failed, error_type="api_error" if failed else None, result=result)
        self._end_owned(run_id)

    @span_callback
    def on_tool_error(
        self, error: BaseException, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any
    ) -> None:
        """Record the failed tool call."""
        self._finish_tool(run_id, error=True, error_type=error_type_for_exception(error))
        self._end_owned(run_id, error)

    def _finish_tool(self, run_id: UUID, *, error: bool, **result: Any) -> None:
        info = self._runs.get(run_id)
        if info is None or info.tool_call_id is None or info.tool_started is None:
            return
        duration_ms = (time.monotonic_ns() - info.tool_started) / 1e6
        safe_call(
            info.interaction.record_tool_result,
            info.tool_call_id,
            **tool_result_outcome(
                error=error,
                duration_ms=duration_ms,
                **result,
            ),
        )

    @span_callback
    def on_retriever_start(
        self,
        serialized: dict[str, Any] | None,
        query: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Attach the retriever run to its interaction."""
        safe_call(self._attach, run_id, parent_run_id, metadata, tags)

    @span_callback
    def on_retriever_end(
        self, documents: Any, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any
    ) -> None:
        """End the interaction if this run opened it."""
        self._end_owned(run_id)

    @span_callback
    def on_retriever_error(
        self, error: BaseException, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any
    ) -> None:
        """End the interaction if this run opened it."""
        self._end_owned(run_id, error)
