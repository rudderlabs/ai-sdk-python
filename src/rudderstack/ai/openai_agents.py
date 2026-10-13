"""OpenAI Agents SDK integration: run one agent workflow as one AI interaction.

Use :func:`run_agent`, :func:`run_agent_sync` or :func:`run_agent_streamed` in place of
``Runner.run`` / ``run_sync`` / ``run_streamed``. The helpers return the SDK's result objects
unchanged (streamed results are proxied only to end the RudderStack interaction when consumed) and
use run hooks to report every model and local tool call. For provider errors, give the agent an
OpenAI model built with :func:`rudderstack.ai.openai.wrap_openai`.
"""

from __future__ import annotations

import threading
import warnings
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Mapping
from typing import Any

from agents import RunConfig, RunHooks, Runner

from ._core import (
    AnalyticsClient,
    Interaction,
    ai_interaction,
    current_interaction,
    error_type_for_exception,
    start_interaction,
    status_for_exception,
)
from ._intercept import get, parse_arguments
from .openai import _record_response_object

__all__ = ["RudderStackRunHooks", "run_agent", "run_agent_streamed", "run_agent_sync"]

INTEGRATION = "openai-agents"

_HANDLED_TOOL_ERROR_PREFIXES = (
    "An error occurred while running the tool.",
    "An error occurred while parsing tool arguments.",
    "Tool execution cancelled.",
)


def _provider_data(response: Any) -> Any:
    data = get(response, "provider_data")
    if data is not None:
        return data
    for item in get(response, "output", []) or []:
        data = get(item, "provider_data")
        if data is not None:
            return data
    return None


def _response_id(response: Any) -> str | None:
    direct = get(response, "response_id")
    if isinstance(direct, str) and direct:
        return direct
    from_provider = get(_provider_data(response), "response_id")
    return from_provider if isinstance(from_provider, str) and from_provider else None


def _model_name(agent: Any, response: Any) -> str | None:
    response_model = get(_provider_data(response), "model")
    if isinstance(response_model, str) and response_model:
        return response_model
    model = get(agent, "model")
    if isinstance(model, str):
        return model
    name = get(model, "model")
    return name if isinstance(name, str) else None


def _tool_name(tool: Any) -> str | None:
    name = get(tool, "name")
    return name if isinstance(name, str) and name else None


def _context_tool_call_id(context: Any) -> str | None:
    call_id = get(context, "tool_call_id")
    return call_id if isinstance(call_id, str) and call_id else None


def _context_tool_name(context: Any, tool: Any) -> str | None:
    name = get(context, "tool_name")
    if isinstance(name, str) and name:
        return name
    return _tool_name(tool)


def _context_tool_args(context: Any) -> Any:
    arguments = get(context, "tool_arguments")
    return parse_arguments(arguments) if arguments is not None else None


def _output_tool(item: Any) -> bool:
    return str(get(item, "type") or "").endswith("_call")


def _tool_result_failed(result: object) -> bool:
    if not isinstance(result, str):
        return False
    return result.startswith(_HANDLED_TOOL_ERROR_PREFIXES)


class RudderStackRunHooks(RunHooks[Any]):
    """Report OpenAI Agents SDK model and tool callbacks to the active interaction.

    Usually this is created by :func:`run_agent`, :func:`run_agent_sync` or
    :func:`run_agent_streamed`. It can also be passed directly to ``Runner.run(..., hooks=...)``
    inside an :func:`~rudderstack.ai.ai_interaction`.

    Args:
        analytics: RudderStack client offered to the active interaction.
        provider: Provider label for model calls. Defaults to ``openai``.
    """

    def __init__(self, *, analytics: AnalyticsClient | None = None, provider: str = "openai") -> None:
        self.analytics = analytics
        self.provider = provider
        self._tools: dict[tuple[int, int, int], deque[str]] = defaultdict(deque)
        self._lock = threading.Lock()
        self._sequence = 0

    def _interaction(self) -> Interaction | None:
        interaction = current_interaction()
        if interaction is not None:
            interaction.adopt_analytics(self.analytics)
            interaction.note_integration(INTEGRATION)
        return interaction

    async def on_llm_start(
        self, context: Any, agent: Any, system_prompt: str | None, input_items: list[Any]
    ) -> None:
        """Claim the integration before the wrapped provider call starts."""
        self._interaction()

    async def on_llm_end(self, context: Any, agent: Any, response: Any) -> None:
        """Record one completed model call and the tool calls it requested."""
        interaction = self._interaction()
        if interaction is None:
            return
        _record_response_object(
            interaction,
            response,
            _model_name(agent, response),
            provider=self.provider,
            agent_name=get(agent, "name"),
            integration=INTEGRATION,
        )

    async def on_tool_start(self, context: Any, agent: Any, tool: Any) -> None:
        """Match a local tool execution to its result callback."""
        interaction = self._interaction()
        if interaction is None:
            return
        key = (id(context), id(agent), id(tool))
        call_id = _context_tool_call_id(context)
        if call_id is None:
            with self._lock:
                self._sequence += 1
                call_id = f"span:openai-agents:{self._sequence}"
        with self._lock:
            self._tools[key].append(call_id)
        interaction.record_tool_call(
            tool_call_ids=[call_id],
            tool_names=[_context_tool_name(context, tool)],
            tool_args=[_context_tool_args(context)],
            agent_name=get(agent, "name"),
            span=True,
        )

    async def on_tool_end(self, context: Any, agent: Any, tool: Any, result: object) -> None:
        """Attach a local tool's result."""
        interaction = self._interaction()
        if interaction is None:
            return
        item = self._pop_tool(context, agent, tool) or _context_tool_call_id(context)
        if item is not None:
            interaction.record_tool_result(item, error=_tool_result_failed(result), result=result)

    def mark_pending_tools_failed(self, interaction: Interaction | None = None) -> None:
        """Mark tools that started but never reached ``on_tool_end`` as failed."""
        interaction = interaction or self._interaction()
        if interaction is None:
            return
        with self._lock:
            pending = [item for queue in self._tools.values() for item in queue]
            self._tools.clear()
        for item in pending:
            interaction.record_tool_result(item, error=True)

    def _pop_tool(self, context: Any, agent: Any, tool: Any) -> str | None:
        key = (id(context), id(agent), id(tool))
        with self._lock:
            pending = self._tools.get(key)
            item = pending.popleft() if pending else None
            if pending is not None and not pending:
                self._tools.pop(key, None)
        return item


def _interaction_options(options: Mapping[str, Any] | None, prompt: Any) -> dict[str, Any]:
    fields = dict(options or {})
    fields.setdefault("prompt_text", prompt if isinstance(prompt, str) else None)
    return fields


def _runner_options_with_safe_tracing(options: Mapping[str, Any]) -> dict[str, Any]:
    runner_options = dict(options)
    if runner_options.get("run_config") is None:
        runner_options["run_config"] = RunConfig(tracing_disabled=True)
    return runner_options


async def run_agent(
    starting_agent: Any,
    input: Any,
    *,
    analytics: AnalyticsClient | None = None,
    provider: str = "openai",
    interaction: Mapping[str, Any] | None = None,
    **runner_options: Any,
) -> Any:
    """Run ``Runner.run`` and report the complete workflow as one interaction.

    By default the helper disables the OpenAI Agents SDK's own trace export for this run. Pass an
    explicit ``run_config`` to opt into Agents tracing or to provide your own tracing policy.

    Args:
        starting_agent: OpenAI Agents SDK agent.
        input: Agent input accepted by ``Runner.run``.
        analytics: RudderStack client for this run.
        provider: Provider label for all model calls.
        interaction: Keyword arguments for :func:`~rudderstack.ai.ai_interaction`.
        **runner_options: Remaining ``Runner.run`` keyword arguments, except ``hooks``.

    Returns:
        The unmodified OpenAI Agents SDK ``RunResult``.

    Raises:
        TypeError: If ``hooks`` is passed; use :class:`RudderStackRunHooks` directly to combine hooks.
    """
    if "hooks" in runner_options:
        raise TypeError(
            "run_agent owns Runner.run(hooks=); use RudderStackRunHooks directly to combine hooks"
        )
    hook = RudderStackRunHooks(analytics=analytics, provider=provider)
    options = _runner_options_with_safe_tracing(runner_options)
    with ai_interaction(analytics=analytics, **_interaction_options(interaction, input)) as scope:
        try:
            result = await Runner.run(starting_agent, input, hooks=hook, **options)
        except BaseException:
            hook.mark_pending_tools_failed(scope)
            raise
        scope.end(response_text=str(result.final_output))
        return result


def run_agent_sync(
    starting_agent: Any,
    input: Any,
    *,
    analytics: AnalyticsClient | None = None,
    provider: str = "openai",
    interaction: Mapping[str, Any] | None = None,
    **runner_options: Any,
) -> Any:
    """Synchronous counterpart of :func:`run_agent`, using ``Runner.run_sync``."""
    if "hooks" in runner_options:
        raise TypeError("run_agent_sync owns Runner.run_sync(hooks=); use RudderStackRunHooks directly")
    hook = RudderStackRunHooks(analytics=analytics, provider=provider)
    options = _runner_options_with_safe_tracing(runner_options)
    with ai_interaction(analytics=analytics, **_interaction_options(interaction, input)) as scope:
        with warnings.catch_warnings():
            # OpenAI Agents still calls asyncio.get_event_loop_policy in its Python 3.14 sync path.
            warnings.filterwarnings(
                "ignore",
                message=".*asyncio.get_event_loop_policy.*is deprecated.*",
                category=DeprecationWarning,
                module=r"agents\.run",
            )
            try:
                result = Runner.run_sync(starting_agent, input, hooks=hook, **options)
            except BaseException:
                hook.mark_pending_tools_failed(scope)
                raise
        scope.end(response_text=str(result.final_output))
        return result


class _TrackedAgentStream:
    def __init__(self, result: Any, interaction: Interaction, hook: RudderStackRunHooks) -> None:
        self._result = result
        self._interaction = interaction
        self._hook = hook

    def __getattr__(self, name: str) -> Any:
        return getattr(self._result, name)

    async def stream_events(self) -> AsyncIterator[Any]:
        try:
            async for event in self._result.stream_events():
                yield event
        except BaseException as exc:
            self._hook.mark_pending_tools_failed(self._interaction)
            self._interaction.end(status=status_for_exception(exc), error_type=error_type_for_exception(exc))
            raise
        else:
            self._interaction.end(response_text=str(self._result.final_output))


def run_agent_streamed(
    starting_agent: Any,
    input: Any,
    *,
    analytics: AnalyticsClient | None = None,
    provider: str = "openai",
    interaction: Mapping[str, Any] | None = None,
    **runner_options: Any,
) -> Any:
    """Run ``Runner.run_streamed`` and end the interaction when ``stream_events()`` is consumed.

    The returned object delegates to the OpenAI Agents SDK ``RunResultStreaming``. Applications must
    consume ``stream_events()`` (as the Agents SDK requires) for the final usage, tokens and tool
    outcomes to be emitted.
    """
    if "hooks" in runner_options:
        raise TypeError(
            "run_agent_streamed owns Runner.run_streamed(hooks=); use RudderStackRunHooks directly"
        )
    hook = RudderStackRunHooks(analytics=analytics, provider=provider)
    options = _runner_options_with_safe_tracing(runner_options)
    scope = start_interaction(
        analytics=analytics,
        integration=INTEGRATION,
        **_interaction_options(interaction, input),
    )
    try:
        with scope.activate():
            result = Runner.run_streamed(starting_agent, input, hooks=hook, **options)
    except BaseException as exc:
        hook.mark_pending_tools_failed(scope)
        scope.end(status=status_for_exception(exc), error_type=error_type_for_exception(exc))
        raise
    return _TrackedAgentStream(result, scope, hook)
