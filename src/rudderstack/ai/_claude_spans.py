"""Claude CLI message observations; provider request timing is unavailable."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from weakref import WeakKeyDictionary

from . import _span
from ._bounded import BoundedDict, BoundedSet
from ._call_content import _DROP, _Pass, null_values
from ._core import Interaction, safe_call
from ._intercept import get


def _shown(interaction: Interaction, capture: _Pass, holder: Any, field: str | None = None) -> Any:
    """What the app's serializers show of ``holder`` (or of its ``field``), from the message's one pass."""
    with interaction._sdk_scope():
        resolved = null_values(capture.resolve(holder))
    if resolved is _DROP:
        return None
    return resolved if field is None else get(resolved, field)


class ClaudeIntegrationSpans:
    """Query turns, tool launches and subagents linked by parent_tool_use_id."""

    def __init__(self, owns_turns: Callable[[], bool] = lambda: False) -> None:
        self.owns_turns = owns_turns
        self.roots: WeakKeyDictionary[Interaction, _span.SpanHandle] = WeakKeyDictionary()
        self.finalizers: WeakKeyDictionary[Interaction, Callable[[], None]] = WeakKeyDictionary()
        self.tools: BoundedDict[str, _span.SpanHandle] = BoundedDict("claude.spans.tools")
        self.models: BoundedDict[str, _span.SpanHandle] = BoundedDict("claude.spans.models")
        self.threads: BoundedDict[str, str] = BoundedDict("claude.spans.threads")
        self.usage: BoundedDict[str, Any] = BoundedDict("claude.spans.usage")
        self.background: BoundedSet[str] = BoundedSet("claude.spans.background")
        self.tasks: BoundedDict[str, str] = BoundedDict("claude.spans.tasks")

    def start(self, interaction: Interaction) -> _span.SpanHandle | None:
        root = self.roots.get(interaction)
        if root is None:
            root = _span.begin_integration(interaction, "Claude query", "invoke_agent")
            if root:
                self.roots[interaction] = root
                if interaction not in self.finalizers:
                    self.finalizers[interaction] = _span.before_interaction_end(
                        interaction,
                        lambda: self._finish_interaction(interaction),
                    )
        return root

    def _finish_interaction(self, interaction: Interaction) -> None:
        self.finish(interaction, "cancelled", final=not self.owns_turns())
        detach = self.finalizers.pop(interaction, None)
        if detach:
            detach()

    def observe(self, interaction: Interaction, message: Any, capture: _Pass | None = None) -> None:
        """``capture`` is the message's pass, shared with the call event built from the same blocks."""
        safe_call(self._observe, interaction, message, capture or _Pass())

    def _observe(self, interaction: Interaction, message: Any, capture: _Pass) -> None:
        self.settle_task(message)
        root = self.start(interaction)
        if root is None:
            return
        kind = get(message, "type") or type(message).__name__.removesuffix("Message").lower()
        if kind == "streamevent":
            kind = "stream_event"
        parent_id = get(message, "parent_tool_use_id") or ""
        parent = self.tools.get(parent_id) or root
        thread = f"{interaction.id}:{parent_id}"
        event = get(message, "event")
        data = (get(message, "message") or message) if kind == "assistant" else get(event, "message")
        if data and (kind == "assistant" or get(event, "type") == "message_start"):
            model_id = get(data, "id") or get(message, "message_id") or thread
            previous = self.threads.get(thread)
            if previous and previous != model_id:
                _span.finish_integration(self.models.get(previous))
            self.threads[thread] = model_id
            model = self.models.get(model_id)
            if model is None:
                model = _span.begin_integration(
                    interaction,
                    f"chat {get(data, 'model') or ''}".strip(),
                    "chat",
                    parent,
                    {"gen_ai.provider.name": "anthropic", "gen_ai.request.model": get(data, "model")},
                )
                if model:
                    if parent_id in self.background:
                        model.detach_from_interaction()
                    self.models[model_id] = model
            usage = get(data, "usage")
            if parent_id and usage:
                self.usage[parent_id] = usage
            if model:
                model.set_attributes(
                    {
                        "gen_ai.usage.input_tokens": get(usage, "input_tokens"),
                        "gen_ai.usage.output_tokens": get(usage, "output_tokens"),
                        **(
                            {"gen_ai.output.messages": _shown(interaction, capture, get(data, "content"))}
                            if interaction.capture.spans.messages
                            else {}
                        ),
                    }
                )
            for block in get(data, "content") or []:
                block_kind = get(block, "type") or type(block).__name__.removesuffix("Block").lower()
                if block_kind not in (
                    "tool_use",
                    "tooluse",
                    "server_tool_use",
                    "servertooluse",
                    "mcp_tool_use",
                ):
                    continue
                tool_id = str(get(block, "id"))
                if tool_id in self.tools:
                    continue
                tool_name = get(block, "name")
                agent = tool_name in ("Task", "Agent")
                tool_input = get(block, "input")
                tool = _span.begin_integration(
                    interaction,
                    str((get(tool_input, "subagent_type") or tool_name) if agent else tool_name),
                    "invoke_agent" if agent else "execute_tool",
                    parent,
                    {
                        "gen_ai.tool.name": tool_name,
                        **({"gen_ai.agent.name": get(tool_input, "subagent_type")} if agent else {}),
                        **(
                            {"gen_ai.tool.call.arguments": _shown(interaction, capture, block, "input")}
                            if interaction.capture.spans.tool_calls
                            else {}
                        ),
                    },
                )
                if tool:
                    self.tools[tool_id] = tool
        if kind == "stream_event" and get(event, "type") == "message_delta":
            model = self.models.get(self.threads.get(thread, ""))
            if model:
                model.set_attributes(
                    {"gen_ai.usage.output_tokens": get(get(event, "usage"), "output_tokens")}
                )
        if kind == "user":
            for block in get(get(message, "message") or message, "content") or []:
                block_kind = get(block, "type") or type(block).__name__.removesuffix("Block").lower()
                if block_kind not in ("tool_result", "toolresult"):
                    continue
                tool_id = str(get(block, "tool_use_id"))
                tool = self.tools.get(tool_id)
                detail = get(message, "tool_use_result")
                if get(detail, "detachedToolCall") or get(detail, "detached_tool_call"):
                    self.background.add(tool_id)
                    if tool:
                        tool.detach_from_interaction()
                        for model in self.models.values():
                            if model.parent is tool:
                                model.detach_from_interaction()
                    continue
                if tool and interaction.capture.spans.tool_calls:
                    tool.set_attributes(
                        {"gen_ai.tool.call.result": _shown(interaction, capture, block, "content")}
                    )
                resolved = get(detail, "resolvedModel") or get(detail, "resolved_model")
                usage = get(detail, "usage")
                if tool and tool.attributes["gen_ai.operation.name"] == "invoke_agent" and resolved and usage:
                    last = self.usage.get(tool_id)
                    same = last and all(
                        (get(last, k) or 0) == (get(usage, k) or 0)
                        for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
                    )
                    if not same:
                        answer = _span.begin_integration(
                            interaction,
                            f"chat {resolved}",
                            "chat",
                            tool,
                            {
                                "gen_ai.provider.name": "anthropic",
                                "gen_ai.request.model": resolved,
                                "gen_ai.usage.input_tokens": get(usage, "input_tokens"),
                                "gen_ai.usage.output_tokens": get(usage, "output_tokens"),
                                **(
                                    {"gen_ai.output.messages": _shown(interaction, capture, block, "content")}
                                    if interaction.capture.spans.messages
                                    else {}
                                ),
                            },
                        )
                        _span.finish_integration(answer)
                for model in self.models.values():
                    if tool and model.parent is tool:
                        _span.finish_integration(model)
                _span.finish_integration(tool, "tool_error" if get(block, "is_error") else None)
                self.background.discard(tool_id)
        if kind == "result":
            self.finish(interaction, "query_error" if get(message, "is_error") else None, final=False)

    def settle_task(self, message: Any) -> None:
        subtype = get(message, "subtype")
        data = get(message, "data")
        task_id = get(message, "task_id") or get(data, "task_id")
        tool_id = get(message, "tool_use_id") or get(data, "tool_use_id")
        if subtype == "task_started":
            if task_id and tool_id:
                self.tasks[str(task_id)] = str(tool_id)
            return
        if subtype not in ("task_updated", "task_notification"):
            return
        patch = get(message, "patch") or get(data, "patch")
        status = get(patch, "status") if subtype == "task_updated" else None
        status = status or get(message, "status") or get(data, "status")
        if status not in ("completed", "failed", "error", "cancelled", "killed", "stopped"):
            return
        tool_id = tool_id or self.tasks.get(str(task_id))
        if not tool_id:
            return
        tool_id = str(tool_id)
        self.background.discard(tool_id)
        if task_id:
            self.tasks.pop(str(task_id), None)
        tool = self.tools.get(tool_id)
        if tool is None or tool.ended:
            return
        error = (
            None
            if status == "completed"
            else "cancelled"
            if status in ("cancelled", "killed", "stopped")
            else status
        )
        for model in self.models.values():
            if model.parent is tool and not model.ended:
                _span.finish_integration(model, error)
        _span.finish_integration(tool, error)

    def finish(self, interaction: Interaction, error: Any = None, *, final: bool = True) -> None:
        for model_id, model in list(self.models.items()):
            if model.interaction is interaction:
                background = any(self.tools.get(task) is model.parent for task in self.background)
                if not final and background:
                    continue
                _span.finish_integration(model, (error or "cancelled") if background else error)
                self.models.pop(model_id, None)
        for tool_id, tool in list(self.tools.items()):
            if tool.interaction is interaction:
                if not final and tool_id in self.background:
                    continue
                _span.finish_integration(
                    tool, (error or "cancelled") if tool_id in self.background else error
                )
                if tool.attributes["gen_ai.operation.name"] != "invoke_agent":
                    self.tools.pop(tool_id, None)
        _span.finish_integration(self.roots.pop(interaction, None), error)
        self.usage.clear()
        for key in list(self.threads):
            if key.startswith(f"{interaction.id}:"):
                self.threads.pop(key, None)

    def close(self, error: Any = None) -> None:
        for interaction in list(self.roots):
            self.finish(interaction, error or "cancelled")
        for model in self.models.values():
            _span.finish_integration(model, error or "cancelled")
        for tool in self.tools.values():
            _span.finish_integration(tool, error or "cancelled")
        for detach in self.finalizers.values():
            detach()
        self.finalizers.clear()
        self.models.clear()
        self.tools.clear()
        self.threads.clear()
        self.usage.clear()
        self.background.clear()
        self.tasks.clear()
