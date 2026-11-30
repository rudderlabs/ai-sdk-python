"""Inline LangChain callback span context, including its context-copying executors."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

from . import _core, _span

_MODEL_ENDS = ("on_llm_end", "on_llm_error")  # these finish their span themselves, once the run is claimed


def callback[F: Callable[..., Any]](fn: F) -> F:
    """Branch once so disabled callbacks execute their original implementation."""
    from typing import cast

    @functools.wraps(fn)
    def call(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not _core._config.emit_spans:
            return fn(self, *args, **kwargs)
        return enabled(self, args, kwargs)

    def enabled(self: Any, args: Any, kwargs: Any) -> Any:
        run_id = kwargs.get("run_id")
        name = fn.__name__
        starting = name.endswith("_start")
        info = self._runs.get(run_id)
        handle = getattr(info, "span", None)
        # Finish before the original callback can end its owned interaction.
        if not starting and name not in _MODEL_ENDS:
            _core.safe_call(finish, handle, info, name, args)
        result = fn(self, *args, **kwargs)
        if starting:
            _core.safe_call(start, self, run_id, name, args, kwargs)
        elif name in _MODEL_ENDS and handle is not None:  # an end() claimed it first: still active here
            _core.safe_call(restore, handle, info)
        return result

    return cast(F, call)


def start(self: Any, run_id: Any, name: str, args: Any, kwargs: Any) -> None:
    info = self._runs.get(run_id)
    if info is None:
        return
    parent_info = self._runs.get(kwargs.get("parent_run_id"))
    # A parent run that already closed keeps its emitted span: the child stays in its trace.
    parent = getattr(parent_info, "span", None) or self.closed_span(kwargs.get("parent_run_id"))
    attrs: dict[str, Any] = {}
    if "model" in name or "llm" in name:
        operation, span_name = "chat", f"chat {info.model or ''}".strip()
        attrs = {"gen_ai.provider.name": info.provider, "gen_ai.request.model": info.model}
        if info.interaction.captures_span_content:
            attrs["gen_ai.input.messages"] = info.content.input if info.content else args[1]
    elif "tool" in name:
        operation, span_name = "execute_tool", info.tool_name or "tool"
        attrs["gen_ai.tool.name"] = info.tool_name
        if info.interaction.captures_span_content:
            attrs["gen_ai.tool.call.arguments"] = args[1]
    elif "retriever" in name:
        operation, span_name = "retrieval", "retrieval"
        if info.interaction.captures_span_content:
            attrs["gen_ai.input.messages"] = args[1]
    else:
        operation, span_name = "invoke_agent", kwargs.get("name") or "chain"
        if info.interaction.captures_span_content:
            attrs["gen_ai.input.messages"] = args[1]
    info.span = _span.begin_integration(info.interaction, span_name, operation, parent, attrs)
    if info.span:
        info.prior_active = _span._active.get()
        _span._active.set(info.span)


def finish(handle: _span.SpanHandle | None, info: Any, name: str, args: Any) -> None:
    close(handle, info, prepare(handle, info, name, args))


def prepare(handle: _span.SpanHandle | None, info: Any, name: str, args: Any) -> str | None:
    """Set a finishing run's span attributes, before its call event reads the shared capture pass."""
    if handle is None:
        return None
    error = _core.error_type_for_exception(args[0]) if name.endswith("_error") else None
    if name == "on_chain_error":
        from .langchain import _is_interrupt

        if _is_interrupt(args[0]):
            error = None
    if name == "on_tool_end" and getattr(args[0], "status", None) == "error":
        error = "api_error"
    attrs: dict[str, Any] = {}
    if name == "on_llm_end":
        response = args[0]
        generation = next((p[0] for p in response.generations if p), None)
        from .langchain import _sum_usage, _with_thinking

        usages = [
            _with_thinking(u, info.provider)
            for prompt in response.generations
            if prompt and (u := getattr(getattr(prompt[0], "message", None), "usage_metadata", None))
        ]
        usage = _sum_usage(usages) if usages else {}
        tokens = (response.llm_output or {}).get("token_usage") or {}
        attrs = {
            "gen_ai.usage.input_tokens": usage.get("input_tokens", tokens.get("prompt_tokens")),
            "gen_ai.usage.output_tokens": usage.get("output_tokens", tokens.get("completion_tokens")),
        }
        if info.interaction.capture.spans.messages:  # a chat span's output is message content
            from ._call_content import _Pass, capture_value
            from ._intercept import get

            # The call event reads this pass too: the generation's serializer runs once.
            info.capture = capture = _Pass()
            with info.interaction._sdk_scope():
                attrs["gen_ai.output.messages"] = capture_value(
                    generation, lambda v: get(v, "text"), capture=capture
                )
    elif info.interaction.captures_span_content and name.endswith("_end"):
        attrs["gen_ai.output.messages"] = args[0]
    handle.set_attributes(attrs)
    return error


def prepare_model(
    handle: _span.SpanHandle | None, info: Any, name: str, args: Any, ended_ns: int
) -> str | None:
    """Set a model span's final attributes and deactivate it, as its call is recorded before it is sent."""
    error = prepare(handle, info, name, args)
    if handle is not None:
        handle.completed = (error, ended_ns)  # an end() during the record sends it completed, not cancelled
        restore(handle, info)
    return error


def close(handle: _span.SpanHandle | None, info: Any, error: str | None, ended_ns: int | None = None) -> None:
    if handle is None:
        return
    _span.finish_integration(handle, error, ended_ns)
    restore(handle, info)


def restore(handle: _span.SpanHandle, info: Any) -> None:
    if _span._active.get() is handle:
        # The span active at its start, not its framework parent: a late child's parent closed elsewhere.
        prior = info.prior_active
        while prior is not None and prior.ended:
            prior = prior.parent
        _span._active.set(prior)
