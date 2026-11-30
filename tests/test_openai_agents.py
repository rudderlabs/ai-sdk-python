from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import openai
import pytest
from agents import (
    Agent,
    FunctionTool,
    GuardrailFunctionOutput,
    InputGuardrail,
    Model,
    ModelResponse,
    OpenAIProvider,
    RunConfig,
    RunHooks,
    SQLiteSession,
    function_tool,
    set_trace_processors,
    set_tracing_disabled,
)
from agents.exceptions import InputGuardrailTripwireTriggered, UserError
from agents.usage import Usage
from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseFunctionToolCall,
    ResponseFunctionWebSearch,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseTextDeltaEvent,
)
from openai.types.responses.response_usage import InputTokensDetails

from conftest import Recorder
from rudderstack.ai import ai_interaction
from rudderstack.ai.openai import wrap_openai
from rudderstack.ai.openai_agents import (
    RudderStackRunHooks,
    register_openai_agents_tracing,
    tracked_run,
    tracked_run_streamed,
    tracked_run_sync,
)

TRACKING = {"user_id": "user-1", "conversation_id": "conversation-1"}


@pytest.fixture(autouse=True)
def tracing() -> None:
    """Agents SDK tracing on but never exported: only RudderStack's processor."""
    set_tracing_disabled(False)
    set_trace_processors([register_openai_agents_tracing()])
    import rudderstack.ai.openai_agents as module

    module._runs.clear()  # runs a test left unfinished never count against another's cap


class ScriptedModel(Model):
    """Returns scripted responses (or raises scripted errors) in order; streams one text delta."""

    def __init__(self, *responses: ModelResponse | BaseException, name: str = "gpt-test") -> None:
        self.responses = iter(responses)
        self.model = name

    async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
        response = next(self.responses)
        if isinstance(response, BaseException):
            raise response
        return response

    async def stream_response(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        response = await self.get_response(*args, **kwargs)
        yield ResponseTextDeltaEvent(
            content_index=0,
            delta="done",
            item_id="msg",
            logprobs=[],
            output_index=0,
            sequence_number=0,
            type="response.output_text.delta",
        )
        yield ResponseCompletedEvent(
            response=Response(
                id=response.response_id or "resp-stream",
                created_at=0,
                model=self.model,
                object="response",
                output=response.output,
                parallel_tool_calls=False,
                tool_choice="auto",
                tools=[],
                status="completed",
                usage={
                    "input_tokens": response.usage.input_tokens,
                    "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                    "output_tokens": response.usage.output_tokens,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": response.usage.total_tokens,
                },
            ),
            sequence_number=1,
            type="response.completed",
        )


def usage(inp: int = 10, out: int = 4, cached: int = 3) -> Usage:
    return Usage(
        requests=1,
        input_tokens=inp,
        output_tokens=out,
        total_tokens=inp + out,
        input_tokens_details=InputTokensDetails.model_construct(cached_tokens=cached, cache_write_tokens=0),
    )


def message(rid: str, text: str = "done") -> ModelResponse:
    return ModelResponse(
        output=[
            ResponseOutputMessage(
                id=f"msg-{rid}",
                content=[ResponseOutputText(annotations=[], text=text, type="output_text", logprobs=[])],
                role="assistant",
                status="completed",
                type="message",
            )
        ],
        usage=usage(),
        response_id=rid,
    )


def call(rid: str, name: str, call_id: str) -> ModelResponse:
    return ModelResponse(
        output=[ResponseFunctionToolCall(arguments="{}", call_id=call_id, name=name, type="function_call")],
        usage=usage(),
        response_id=rid,
    )


def tool(name: str, *, fail: bool = False) -> FunctionTool:
    def run() -> str:
        if fail:
            raise RuntimeError("database down")
        return "shipped"

    return function_tool(run, name_override=name)


def provider_config(server: Any, *, wrapped: bool = False, use_responses: bool = True) -> RunConfig:
    client = openai.AsyncOpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0)
    return RunConfig(
        model_provider=OpenAIProvider(
            openai_client=wrap_openai(client) if wrapped else client, use_responses=use_responses
        )
    )


async def test_single_run_reports_usage_and_agent(analytics: Recorder) -> None:
    import rudderstack.ai

    rudderstack.ai.configure(analytics=analytics.client, capture_content=True)
    agent = Agent(name="triage", model=ScriptedModel(message("resp-1")))

    result = await tracked_run(agent, "hello", tracking=TRACKING)

    assert result.final_output == "done"
    assert analytics.one("ai_user_prompt_created")["properties"]["prompt_text"] == "hello"
    props = analytics.one("ai_response_received")["properties"]
    assert props["conversation_id"] == "conversation-1"
    assert props["response_status"] == "success"
    assert props["response_text"] == "done"
    assert props["llm_call_count"] == 1
    totals = (props["total_input_tokens"], props["total_output_tokens"], props["total_cached_input_tokens"])
    assert totals == (10, 4, 3)
    assert props["usage_breakdown"][0]["agent_name"] == "triage"
    assert props["usage_breakdown"][0]["model"] == "gpt-test"
    assert analytics.integrations() == ["openai-agents", "openai-agents"]


@pytest.mark.parametrize("use_responses", [False, True])
async def test_wrapped_client_counts_each_call_once(
    analytics: Recorder, server: Any, use_responses: bool
) -> None:
    agent = Agent(name="support", model="gpt-test")

    await tracked_run(
        agent,
        "hello",
        tracking=TRACKING,
        run_config=provider_config(server, wrapped=True, use_responses=use_responses),
    )

    props = analytics.one("ai_response_received")["properties"]
    assert props["llm_call_count"] == 1
    assert props["usage_breakdown"][0]["agent_name"] == "support"
    assert props["usage_breakdown"][0]["call_count"] == 1


async def test_wrapped_client_provider_error_counted_once(analytics: Recorder, server: Any) -> None:
    server.script("responses", {"status": 500, "json": {"error": {"message": "boom"}}})
    agent = Agent(name="support", model="gpt-test")

    with pytest.raises(openai.InternalServerError):
        await tracked_run(agent, "hello", tracking=TRACKING, run_config=provider_config(server, wrapped=True))

    props = analytics.one("ai_response_received")["properties"]
    assert (props["response_status"], props["error_type"]) == ("error", "api_error")
    assert props["llm_call_count"] == 1


async def test_provider_error_maps_status_and_keeps_agent(analytics: Recorder, server: Any) -> None:
    server.script("responses", {"status": 429, "json": {"error": {"message": "slow down"}}})
    agent = Agent(name="support", model="gpt-test")

    with pytest.raises(openai.RateLimitError):
        await tracked_run(agent, "hello", tracking=TRACKING, run_config=provider_config(server))

    props = analytics.one("ai_response_received")["properties"]
    assert (props["response_status"], props["error_type"]) == ("error", "rate_limit")
    assert props["usage_breakdown"][0]["agent_name"] == "support"
    assert props["usage_breakdown"][0]["model"] == "gpt-test"


async def test_handoff_attributes_calls_to_the_specialist(analytics: Recorder) -> None:
    specialist = Agent(name="orders", model=ScriptedModel(message("resp-h2")))
    triage = Agent(
        name="triage",
        model=ScriptedModel(call("resp-h1", "transfer_to_orders", "handoff-1")),
        handoffs=[specialist],
    )

    await tracked_run(triage, "where is order 123?", tracking=TRACKING)

    props = analytics.one("ai_response_received")["properties"]
    assert props["llm_call_count"] == 2
    assert {e["agent_name"]: e["call_count"] for e in props["usage_breakdown"]} == {"triage": 1, "orders": 1}


async def test_function_tools_record_outcome_and_duration(analytics: Recorder) -> None:
    import rudderstack.ai

    rudderstack.ai.configure(analytics=analytics.client, tool_breakdown=True)
    agent = Agent(
        name="orders",
        model=ScriptedModel(
            call("resp-t1", "lookup_order", "call-1"),
            call("resp-t2", "cancel_order", "call-2"),
            message("resp-t3"),
        ),
        tools=[tool("lookup_order"), tool("cancel_order", fail=True)],
    )

    await tracked_run(agent, "help", tracking=TRACKING)

    breakdown = analytics.one("ai_response_received")["properties"]["tool_breakdown"]
    assert [(e["tool_name"], e["call_count"], e["error_count"]) for e in breakdown] == [
        ("cancel_order", 1, 1),
        ("lookup_order", 1, 0),
    ]
    assert all(e["duration_ms"] >= 0 for e in breakdown)


class FakeMCPServer:
    """An in-process Agents SDK MCP server with one tool, ``lookup``."""

    def __new__(cls, name: str) -> Any:
        from agents.mcp.server import MCPServer
        from mcp import Tool
        from mcp.types import CallToolResult, TextContent

        class Server(MCPServer):
            @property
            def name(self) -> str:
                return name

            async def connect(self) -> None:
                pass

            async def cleanup(self) -> None:
                pass

            async def list_tools(self, run_context: Any = None, agent: Any = None) -> list[Any]:
                return [Tool(name="lookup", inputSchema={"type": "object", "properties": {}})]

            async def call_tool(self, tool_name: str, arguments: Any, meta: Any = None) -> Any:
                return CallToolResult(content=[TextContent(type="text", text="found")])

            async def list_prompts(self) -> Any:
                raise NotImplementedError

            async def get_prompt(self, name: str, arguments: Any = None) -> Any:
                raise NotImplementedError

        return Server()


async def test_mcp_tools_carry_the_agent_side_server_name(analytics: Recorder) -> None:
    import rudderstack.ai

    rudderstack.ai.configure(analytics=analytics.client, tool_breakdown=True)
    agent = Agent(
        name="support",
        model=ScriptedModel(
            call("resp-m1", "lookup", "call-m1"),
            call("resp-m2", "lookup_order", "call-m2"),
            message("resp-m3"),
        ),
        tools=[tool("lookup_order")],
        mcp_servers=[FakeMCPServer("workspace-mcp")],
    )

    await tracked_run(agent, "help", tracking=TRACKING)

    breakdown = analytics.one("ai_response_received")["properties"]["tool_breakdown"]
    by_tool = {e["tool_name"]: e for e in breakdown}
    assert by_tool["lookup"]["mcp_server"] == "workspace-mcp"
    assert (by_tool["lookup"]["call_count"], by_tool["lookup"]["error_count"]) == (1, 0)
    assert "mcp_server" not in by_tool["lookup_order"]  # a function tool has none


@pytest.mark.parametrize("mcp_data", [None, "workspace-mcp", {}, {"server": 7}, {"server": " "}])
def test_a_missing_or_malformed_mcp_data_names_no_server(
    monkeypatch: pytest.MonkeyPatch, mcp_data: Any
) -> None:
    from agents.tracing.span_data import FunctionSpanData

    from rudderstack.ai import openai_agents

    span = type("Span", (), {"span_data": FunctionSpanData(name="lookup", input=None, output=None)})()
    span.span_data.mcp_data = mcp_data
    monkeypatch.setattr(openai_agents, "get_current_span", lambda: span)
    assert openai_agents._mcp_server_of_current_span() is None


async def test_hosted_tool_counts(analytics: Recorder) -> None:
    import rudderstack.ai

    rudderstack.ai.configure(analytics=analytics.client, tool_breakdown=True)
    response = message("resp-ws")
    response.output.insert(
        0,
        ResponseFunctionWebSearch(
            id="ws-1", status="completed", type="web_search_call", action={"type": "search", "query": "q"}
        ),
    )
    agent = Agent(name="searcher", model=ScriptedModel(response))

    await tracked_run(agent, "hello", tracking=TRACKING)

    props = analytics.one("ai_response_received")["properties"]
    assert props["tool_breakdown"] == [{"tool_name": "web_search", "call_count": 1, "agent_name": "searcher"}]


async def test_guardrail_trip_is_an_error(analytics: Recorder) -> None:
    async def trip(context: Any, agent: Any, input: Any) -> GuardrailFunctionOutput:
        return GuardrailFunctionOutput(output_info=None, tripwire_triggered=True)

    agent = Agent(
        name="guarded",
        model=ScriptedModel(message("never")),
        input_guardrails=[InputGuardrail(guardrail_function=trip, run_in_parallel=False)],
    )

    with pytest.raises(InputGuardrailTripwireTriggered):
        await tracked_run(agent, "blocked", tracking=TRACKING)

    props = analytics.one("ai_response_received")["properties"]
    assert (props["response_status"], props["error_type"], props["llm_call_count"]) == (
        "error",
        "guardrail_trip",
        0,
    )


async def test_stream_session_and_first_token(analytics: Recorder) -> None:
    agent = Agent(name="streamer", model=ScriptedModel(message("resp-s")))
    session = SQLiteSession("session-42")
    try:
        stream = tracked_run_streamed(agent, "hello", tracking={"user_id": "user-1"}, session=session)
        async for _ in stream.stream_events():
            pass
    finally:
        session.close()

    props = analytics.one("ai_response_received")["properties"]
    assert props["conversation_id"] == "session-42"
    assert props["llm_call_count"] == 1
    assert props["time_to_first_token_ms"] >= 0
    assert stream.final_output == "done"


async def test_stream_joined_interaction_stays_open_until_consumed(analytics: Recorder) -> None:
    agent = Agent(name="streamer", model=ScriptedModel(message("resp-j")))
    async with ai_interaction(**TRACKING) as interaction:
        stream = tracked_run_streamed(agent, "hello")
        async for _ in stream.stream_events():
            pass
        assert not interaction.ended

    props = analytics.one("ai_response_received")["properties"]
    assert (props["llm_call_count"], props["total_input_tokens"]) == (1, 10)


async def test_stream_closed_early_is_cancelled(analytics: Recorder) -> None:
    agent = Agent(name="streamer", model=ScriptedModel(message("resp-c")))
    stream = tracked_run_streamed(agent, "hello", tracking=TRACKING)
    events = stream.stream_events()
    async for _ in events:
        break
    await events.aclose()

    props = analytics.one("ai_response_received")["properties"]
    assert (props["response_status"], props["error_type"]) == ("cancelled", "cancelled")


async def test_stream_cancel_is_cancelled(analytics: Recorder) -> None:
    agent = Agent(name="streamer", model=ScriptedModel(message("resp-x")))
    stream = tracked_run_streamed(agent, "hello", tracking=TRACKING)
    stream.cancel()

    props = analytics.one("ai_response_received")["properties"]
    assert props["response_status"] == "cancelled"


async def test_tracing_disabled_still_counts_top_level_calls(analytics: Recorder) -> None:
    agent = Agent(
        name="triage",
        model=ScriptedModel(call("resp-d1", "lookup_order", "call-d1"), message("resp-d2")),
        tools=[tool("lookup_order")],
    )

    await tracked_run(agent, "hello", tracking=TRACKING, run_config=RunConfig(tracing_disabled=True))

    props = analytics.one("ai_response_received")["properties"]
    assert (props["llm_call_count"], props["total_input_tokens"]) == (2, 20)


async def test_composes_caller_hooks_and_joins_given_interaction(analytics: Recorder) -> None:
    seen: list[str] = []

    class Hooks(RunHooks):
        async def on_llm_start(self, *args: Any) -> None:
            seen.append("llm_start")

        async def on_llm_end(self, *args: Any) -> None:
            seen.append("llm_end")

        async def on_agent_start(self, *args: Any) -> None:
            seen.append("agent_start")

        async def on_agent_end(self, *args: Any) -> None:
            seen.append("agent_end")

        async def on_handoff(self, *args: Any) -> None:
            seen.append("handoff")

        async def on_tool_start(self, *args: Any) -> None:
            seen.append("tool_start")

        async def on_tool_end(self, *args: Any) -> None:
            seen.append("tool_end")

    specialist = Agent(
        name="orders",
        model=ScriptedModel(call("resp-k2", "lookup_order", "call-k"), message("resp-k3")),
        tools=[tool("lookup_order")],
    )
    triage = Agent(
        name="triage",
        model=ScriptedModel(call("resp-k1", "transfer_to_orders", "h-1")),
        handoffs=[specialist],
    )
    async with ai_interaction(**TRACKING) as interaction:
        await tracked_run(triage, "hello", tracking={"interaction": interaction}, hooks=Hooks())

    expected = {"llm_start", "llm_end", "agent_start", "agent_end", "handoff", "tool_start", "tool_end"}
    assert expected <= set(seen)
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 3


async def test_joined_interaction_failure_sets_its_outcome(analytics: Recorder) -> None:
    agent = Agent(name="broken", model=ScriptedModel(RuntimeError("model down")))
    with pytest.raises(RuntimeError):
        async with ai_interaction(**TRACKING):
            await tracked_run(agent, "hello")

    props = analytics.one("ai_response_received")["properties"]
    assert (props["response_status"], props["llm_call_count"]) == ("error", 1)
    assert props["usage_breakdown"][0]["agent_name"] == "broken"


# Runner.run_sync calls asyncio.get_event_loop_policy, deprecated on Python 3.14; not ours to fix.
_SYNC_RUN_WARNING = pytest.mark.filterwarnings(
    "ignore:.*get_event_loop_policy.*is deprecated:DeprecationWarning"
)


@_SYNC_RUN_WARNING
def test_sync_run(analytics: Recorder) -> None:
    agent = Agent(name="triage", model=ScriptedModel(message("resp-sync")))

    result = tracked_run_sync(agent, "hello", tracking=TRACKING)

    assert result.final_output == "done"
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1


@_SYNC_RUN_WARNING
def test_sync_run_error(analytics: Recorder) -> None:
    agent = Agent(name="broken", model=ScriptedModel(RuntimeError("model down")))

    with pytest.raises(RuntimeError):
        tracked_run_sync(agent, "hello", tracking=TRACKING)

    assert analytics.one("ai_response_received")["properties"]["response_status"] == "error"


async def test_a_bad_tracking_option_runs_untracked_with_a_warning(
    analytics: Recorder, caplog: pytest.LogCaptureFixture
) -> None:
    agent = Agent(name="triage", model=ScriptedModel(message("resp-1"), message("resp-2")))
    with caplog.at_level("WARNING", logger="rudderstack.ai"):
        result = await tracked_run(agent, "hello", tracking={"no_such_option": 1})
        streamed = tracked_run_streamed(agent, "hello", tracking={"no_such_option": 1})
        events = [e async for e in streamed.stream_events()]
    assert result.final_output == "done" and events
    assert "openai_agents.start failed (TypeError) [internal]" in caplog.text
    assert analytics.named("ai_response_received") == []


async def test_a_failing_span_start_never_breaks_the_run(
    analytics: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rudderstack.ai.openai_agents as module

    def broken() -> None:
        raise RuntimeError("tracking bug")

    monkeypatch.setattr(module, "current_interaction", broken)
    agent = Agent(name="triage", model=ScriptedModel(message("resp-1")))
    result = await tracked_run(agent, "hello", tracking=TRACKING)
    assert result.final_output == "done"


def test_the_trace_processor_keeps_only_tracked_spans_and_a_bounded_number(
    analytics: Recorder, errors: Any
) -> None:
    import types

    import rudderstack.ai
    import rudderstack.ai.openai_agents as module

    rudderstack.ai.configure(limits={"max_map_entries": 3})
    processor = module.RudderStackAgentsTraceProcessor()

    def span(n: int, trace: str | None = None) -> Any:
        data = types.SimpleNamespace(type="function", name=None)
        return types.SimpleNamespace(
            span_id=f"s{n}", parent_id=None, trace_id=trace or f"t{n}", span_data=data
        )

    processor.on_span_start(span(0))  # outside any tracked run
    assert dict(processor._spans) == {}
    with ai_interaction(user_id="u") as interaction:
        module._runs[interaction] = module._Run(provider="openai")
        for n in range(1, 5):
            processor.on_span_start(span(n))
    assert list(processor._spans) == ["s2", "s3", "s4"]
    assert len(processor._traces) == 3
    assert [i for _, i in errors] == [{"kind": "limit_reached", "where": "openai-agents.spans"}]


def test_the_spans_of_one_trace_are_bounded(analytics: Recorder, errors: Any) -> None:
    import types

    import rudderstack.ai
    import rudderstack.ai.openai_agents as module

    rudderstack.ai.configure(limits={"max_map_entries": 3})
    processor = module.RudderStackAgentsTraceProcessor()
    with ai_interaction(user_id="u") as interaction:
        module._runs[interaction] = module._Run(provider="openai")
        for n in range(4):
            processor._spans.clear()  # only the trace's span set reaches its cap
            data = types.SimpleNamespace(type="function", name=None)
            processor.on_span_start(
                types.SimpleNamespace(span_id=f"s{n}", parent_id=None, trace_id="t", span_data=data)
            )
    assert list(processor._traces["t"]) == ["s1", "s2", "s3"]
    assert [i for _, i in errors] == [{"kind": "limit_reached", "where": "openai-agents.traceSpans"}]


def test_the_trace_ids_are_bounded(analytics: Recorder, errors: Any) -> None:
    import types

    import rudderstack.ai
    import rudderstack.ai.openai_agents as module

    rudderstack.ai.configure(limits={"max_map_entries": 2})
    processor = module.RudderStackAgentsTraceProcessor()
    with ai_interaction(user_id="u") as interaction:
        module._runs[interaction] = module._Run(provider="openai")
        for n in range(3):
            processor._spans.clear()  # only the trace map reaches its cap
            data = types.SimpleNamespace(type="function", name=None)
            processor.on_span_start(
                types.SimpleNamespace(span_id=f"s{n}", parent_id=None, trace_id=f"t{n}", span_data=data)
            )
    assert list(processor._traces) == ["t1", "t2"]
    assert [i for _, i in errors] == [{"kind": "limit_reached", "where": "openai-agents.traces"}]


async def test_run_hooks_bound_calls_that_never_end(errors: Any) -> None:
    import types

    import rudderstack.ai

    rudderstack.ai.configure(limits={"max_map_entries": 2})
    with ai_interaction(user_id="u") as interaction:
        hooks = RudderStackRunHooks(interaction)
        for n in range(3):
            await hooks.on_llm_start(types.SimpleNamespace(), types.SimpleNamespace(name=f"a{n}"), None, [])
    assert len(hooks._in_flight) == 2
    assert [i for _, i in errors] == [{"kind": "limit_reached", "where": "openai-agents.inFlight"}]


async def test_run_hooks_resume_a_paused_interaction_when_the_model_call_starts(analytics: Any) -> None:
    import types

    with ai_interaction(user_id="u") as interaction:
        interaction.pause()
        await RudderStackRunHooks(interaction).on_llm_start(
            types.SimpleNamespace(), types.SimpleNamespace(name="a"), None, []
        )
        assert not interaction.paused


async def test_run_hooks_bound_tools_that_never_end(errors: Any) -> None:
    import types

    import rudderstack.ai

    rudderstack.ai.configure(limits={"max_map_entries": 2})
    with ai_interaction(user_id="u") as interaction:
        hooks = RudderStackRunHooks(interaction)
        for n in range(3):
            context = types.SimpleNamespace(tool_call_id=f"c{n}", tool_name="t", tool_arguments="{}")
            await hooks.on_tool_start(context, None, None)
    assert list(hooks._tool_starts) == ["c1", "c2"]
    assert [i for _, i in errors] == [{"kind": "limit_reached", "where": "openai-agents.toolStarts"}]


def test_runs_never_finished_are_bounded(analytics: Recorder, errors: Any) -> None:
    import rudderstack.ai
    import rudderstack.ai.openai_agents as module

    rudderstack.ai.configure(limits={"max_map_entries": 2})
    module._runs.clear()
    interactions = [rudderstack.ai.start_interaction(user_id="u") for _ in range(3)]
    for interaction in interactions:
        module._runs[interaction] = module._Run(provider="openai")
    assert list(module._runs) == interactions[1:]
    assert [i for _, i in errors] == [{"kind": "limit_reached", "where": "openai-agents.runs"}]
    interactions[1].end()
    module._forget_ended_runs()
    assert list(module._runs) == interactions[2:]
    for interaction in interactions:
        interaction.end()
    module._runs.clear()


def test_hooks_are_public() -> None:
    assert issubclass(RudderStackRunHooks, object)


async def test_a_tool_waiting_for_approval_pauses_the_answer(analytics: Recorder) -> None:
    def deploy() -> str:
        return "deployed"

    agent = Agent(
        name="ops",
        model=ScriptedModel(call("resp-a1", "deploy", "call-a"), message("resp-a2")),
        tools=[function_tool(deploy, name_override="deploy", needs_approval=True)],
    )

    result = await tracked_run(agent, "ship it", tracking=TRACKING)

    assert result.interruptions
    props = analytics.one("ai_response_received")["properties"]
    assert (props["response_status"], props["pause_reason"]) == ("paused", "approval")


async def test_max_turns_is_incomplete(analytics: Recorder) -> None:
    from agents.exceptions import MaxTurnsExceeded

    agent = Agent(
        name="loop",
        model=ScriptedModel(call("resp-m1", "lookup", "call-m1"), call("resp-m2", "lookup", "call-m2")),
        tools=[tool("lookup")],
    )

    with pytest.raises(MaxTurnsExceeded):
        await tracked_run(agent, "loop", tracking=TRACKING, max_turns=1)

    props = analytics.one("ai_response_received")["properties"]
    assert (props["response_status"], props["error_type"]) == ("incomplete", "max_turns")


async def test_hosted_web_searches_are_billed_per_call(analytics: Recorder) -> None:
    import rudderstack.ai

    rudderstack.ai.configure(analytics=analytics.client, emit_llm_calls=True)
    response = message("resp-ws2")
    response.output.insert(
        0,
        ResponseFunctionWebSearch(
            id="ws-2", status="completed", type="web_search_call", action={"type": "search", "query": "q"}
        ),
    )

    await tracked_run(Agent(name="searcher", model=ScriptedModel(response)), "hi", tracking=TRACKING)

    assert analytics.one("ai_llm_response_received")["properties"]["server_tool_call_count"] == 1


async def test_mcp_tool_meta_joins_calls_made_inside_a_tracked_run(analytics: Recorder) -> None:
    from rudderstack.ai.openai_agents import rudderstack_mcp_tool_meta

    seen: list[Any] = []

    async def mine(context: Any) -> dict[str, Any]:
        return {"tenant": "acme"}

    resolve = rudderstack_mcp_tool_meta(mine)

    async def capture() -> None:
        seen.append(await resolve(None))

    class Capturing(ScriptedModel):
        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            await capture()
            return await super().get_response(*args, **kwargs)

    agent = Agent(name="mcp", model=Capturing(message("resp-mcp")), tools=[tool("lookup")])
    await tracked_run(agent, "hi", tracking=TRACKING)

    interaction_id = analytics.one("ai_response_received")["properties"]["interaction_id"]
    assert seen == [{"com.rudderstack/interaction_id": interaction_id, "tenant": "acme"}]
    assert await resolve(None) == {"tenant": "acme"}  # outside a run: the app's keys only
    assert await rudderstack_mcp_tool_meta()(None) is None


async def test_mcp_tool_meta_forwards_the_runs_trace_id(analytics: Recorder) -> None:
    from rudderstack.ai.openai_agents import rudderstack_mcp_tool_meta

    seen: list[Any] = []
    resolve = rudderstack_mcp_tool_meta()

    class Capturing(ScriptedModel):
        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            seen.append(await resolve(None))
            return await super().get_response(*args, **kwargs)

    agent = Agent(name="mcp", model=Capturing(message("resp-mcp")))
    await tracked_run(agent, "hi", tracking={**TRACKING, "trace_id": "app-trace"})

    p = analytics.one("ai_response_received")["properties"]
    assert seen == [
        {"com.rudderstack/interaction_id": p["interaction_id"], "com.rudderstack/trace_id": "app-trace"}
    ]


@pytest.mark.parametrize(
    ("status", "expected"),
    [("incomplete", ("incomplete", "length", "length")), ("failed", ("error", "api_error", None))],
)
async def test_an_incomplete_response_is_cut_off_and_a_failed_one_an_error(
    analytics: Recorder, status: str, expected: tuple[str, str, str | None]
) -> None:
    response = message("resp-cut")
    response.output[0].status = status  # type: ignore[union-attr]
    await tracked_run(Agent(name="writer", model=ScriptedModel(response)), "hi", tracking=TRACKING)

    p = analytics.one("ai_response_received")["properties"]
    assert (p["response_status"], p["error_type"], p.get("finish_reason")) == expected
    assert p["total_output_tokens"] > 0  # billed either way


# --------------------------------------------------------------------------- containment


@pytest.fixture
def errors() -> Any:
    import rudderstack.ai

    seen: list[tuple[BaseException, Any]] = []
    rudderstack.ai.configure(on_error=lambda error, info: seen.append((error, info)))
    yield seen
    rudderstack.ai.configure(on_error=None)


def _tracking_bug(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("tracking bug")


async def test_failing_hook_tracking_never_fails_the_run(
    analytics: Recorder, errors: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rudderstack.ai.openai_agents as module

    monkeypatch.setattr(module, "_put_bounded", _tracking_bug)
    monkeypatch.setattr(module, "parse_arguments", _tracking_bug)
    agent = Agent(
        name="orders",
        model=ScriptedModel(call("resp-f1", "lookup_order", "call-f"), message("resp-f2")),
        tools=[tool("lookup_order")],
    )
    result = await tracked_run(agent, "help", tracking=TRACKING)
    assert result.final_output == "done"
    assert analytics.one("ai_response_received")["properties"]["response_status"] == "success"
    assert errors and errors[0][1]["kind"] == "internal"


@pytest.mark.parametrize(
    ("hook", "args", "where"),
    [
        ("on_llm_start", (None, []), "openai_agents.on_llm_start"),
        ("on_llm_end", (None,), "openai_agents.on_llm_end"),
        ("on_tool_start", (None,), "openai_agents.on_tool_start"),
        ("on_tool_end", (None, "{}"), "openai_agents.on_tool_end"),
    ],
)
async def test_a_failing_hook_still_forwards_to_the_callers_hook(
    analytics: Recorder, errors: Any, monkeypatch: pytest.MonkeyPatch, hook: str, args: Any, where: str
) -> None:
    import types

    import rudderstack.ai.openai_agents as module

    for name in ("_put_bounded", "parse_arguments", "_text"):
        monkeypatch.setattr(module, name, _tracking_bug)
    forwarded: list[str] = []

    class Hooks(RunHooks):
        async def on_llm_start(self, *a: Any) -> None:
            forwarded.append("on_llm_start")

        async def on_llm_end(self, *a: Any) -> None:
            forwarded.append("on_llm_end")

        async def on_tool_start(self, *a: Any) -> None:
            forwarded.append("on_tool_start")

        async def on_tool_end(self, *a: Any) -> None:
            forwarded.append("on_tool_end")

    with ai_interaction(user_id="u") as interaction:
        hooks = RudderStackRunHooks(interaction, hooks=Hooks())
        context = types.SimpleNamespace(tool_call_id="c", tool_name="t", tool_arguments="{}")
        await getattr(hooks, hook)(context, types.SimpleNamespace(name="a"), *args)
    assert forwarded == [hook]
    assert errors[0][1] == {"kind": "internal", "where": where}


async def test_the_callers_hook_error_propagates_unchanged(analytics: Recorder) -> None:
    class Failing(Exception):
        pass

    failure = Failing("the user's")

    class Hooks(RunHooks):
        async def on_tool_start(self, *args: Any) -> None:
            raise failure

    agent = Agent(
        name="orders",
        model=ScriptedModel(call("resp-h1", "lookup_order", "call-h"), message("resp-h2")),
        tools=[tool("lookup_order")],
    )
    # The Agents SDK wraps a tool-time hook error in UserError; RudderStack's hook passes it on untouched.
    with pytest.raises(UserError) as raised:
        await tracked_run(agent, "help", tracking=TRACKING, hooks=Hooks())
    assert raised.value.__cause__ is failure


async def test_a_failing_activation_never_fails_the_run(
    analytics: Recorder, errors: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rudderstack.ai import _core

    class Broken:
        def __enter__(self) -> None:
            raise RuntimeError("tracking bug")

        def __exit__(self, *args: Any) -> None:
            raise RuntimeError("tracking bug")

    monkeypatch.setattr(_core.Interaction, "activate", lambda self: Broken())
    agent = Agent(name="triage", model=ScriptedModel(message("resp-a1")))
    result = await tracked_run(agent, "hello", tracking=TRACKING)
    assert result.final_output == "done"
    assert ("internal", "openai_agents.run.enter") in {(i["kind"], i["where"]) for _, i in errors}


async def test_a_failing_finish_keeps_the_users_error(
    analytics: Recorder, errors: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rudderstack.ai.openai_agents as module

    monkeypatch.setattr(module, "_outcome", _tracking_bug)
    failure = RuntimeError("model down")
    agent = Agent(name="broken", model=ScriptedModel(failure))
    with pytest.raises(RuntimeError) as raised:
        await tracked_run(agent, "hello", tracking=TRACKING)
    assert raised.value is failure
    assert ("internal", "openai_agents.run.finish") in {(i["kind"], i["where"]) for _, i in errors}


def test_a_trace_end_with_a_bad_trace_never_raises(errors: Any) -> None:
    import types

    import rudderstack.ai.openai_agents as module

    processor = module.RudderStackAgentsTraceProcessor()
    processor._traces["t"] = {"s"}  # an empty dict pops an unhashable key without hashing it
    processor.on_trace_end(types.SimpleNamespace(trace_id=["unhashable"]))
    assert errors[0][1] == {"kind": "internal", "where": "openai_agents.on_trace_end"}


FAILED_RESPONSE = {
    "id": "resp_failed",
    "object": "response",
    "created_at": 1,
    "status": "failed",
    "model": "gpt-test",
    "output": [],
    "error": {"code": "server_error", "message": "boom"},
    "usage": {
        "input_tokens": 40,
        "output_tokens": 6,
        "total_tokens": 46,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    },
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
}


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("wrapped", [False, True])
async def test_a_failed_response_keeps_its_usage_on_the_failed_call(
    analytics: Recorder, server: Any, streamed: bool, wrapped: bool
) -> None:
    from agents.exceptions import ModelBehaviorError

    from mock_server import responses_sse

    server.script(
        "responses", {"sse": responses_sse(FAILED_RESPONSE)} if streamed else {"json": FAILED_RESPONSE}
    )
    import rudderstack.ai

    rudderstack.ai.register_price("gpt-test", input_per_mtok=1, output_per_mtok=1)
    agent = Agent(name="support", model="gpt-test")
    config = provider_config(server, wrapped=wrapped)

    async def run() -> None:
        if streamed:
            result = tracked_run_streamed(agent, "hi", tracking=TRACKING, run_config=config)
            async for _ in result.stream_events():
                pass
        else:
            await tracked_run(agent, "hi", tracking=TRACKING, run_config=config)

    raised = False
    try:
        await run()
    except ModelBehaviorError:
        raised = True

    # Older Agents SDK releases (0.20 in the lock) return a failed non-streamed response, not raise.
    assert raised or not streamed
    p = analytics.one("ai_response_received")["properties"]
    if raised:
        assert (p["response_status"], p["error_type"]) == ("error", "api_error")
    assert (p["llm_call_count"], p["total_input_tokens"], p["total_output_tokens"]) == (1, 40, 6)
    assert "total_cost_usd" not in p  # a failed response is never priced, even when the SDK hides it


async def test_a_run_failing_in_app_code_is_app_error_and_in_a_model_call_api_error(
    analytics: Recorder,
) -> None:
    from agents import RunHooks

    class FailingHooks(RunHooks[Any]):
        async def on_agent_end(self, context: Any, agent: Any, output: Any) -> None:
            raise ValueError("post-processing failed")

    agent = Agent(name="writer", model=ScriptedModel(message("resp-app")))
    with pytest.raises(ValueError, match="post-processing"):
        await tracked_run(agent, "hi", tracking=TRACKING, hooks=FailingHooks())
    broken = Agent(name="broken", model=ScriptedModel(RuntimeError("model down")))
    with pytest.raises(RuntimeError):
        async with ai_interaction(**TRACKING):
            await tracked_run(broken, "hello")

    kinds = [e["properties"]["error_type"] for e in analytics.named("ai_response_received")]
    assert kinds == ["app_error", "api_error"]


@pytest.mark.parametrize("failing_call", [1, 2])
async def test_a_failing_on_llm_start_hook_is_an_app_error_not_a_failed_call(
    analytics: Recorder, failing_call: int
) -> None:
    class FailingStart(RunHooks[Any]):
        calls = 0

        async def on_llm_start(self, context: Any, agent: Any, system_prompt: Any, input_items: Any) -> None:
            self.calls += 1
            if self.calls == failing_call:
                raise ValueError("hook failed")

    agent = Agent(
        name="support",
        model=ScriptedModel(call("resp-1", "lookup_order", "call-1"), message("resp-2")),
        tools=[tool("lookup_order")],
    )
    with pytest.raises(ValueError, match="hook failed"):
        await tracked_run(agent, "hi", tracking=TRACKING, hooks=FailingStart())
    p = analytics.one("ai_response_received")["properties"]
    assert (p["response_status"], p["error_type"]) == ("error", "app_error")
    assert p["llm_call_count"] == failing_call - 1


async def test_composio_swallowed_tool_error_counts_as_api_error(analytics: Recorder) -> None:
    import rudderstack.ai

    rudderstack.ai.configure(
        analytics=analytics.client,
        tool_breakdown=True,
        event_rules={"tools": {"lookup_order": "lookup_done"}},
    )

    @function_tool
    def lookup_order() -> dict[str, Any]:
        return {"successful": False, "error": "backend down"}

    agent = Agent(
        name="support",
        model=ScriptedModel(call("resp-1", "lookup_order", "call-1"), message("resp-2")),
        tools=[lookup_order],
    )
    await tracked_run(agent, "help", tracking=TRACKING)

    props = analytics.one("ai_response_received")["properties"]
    assert props["tool_call_count"] == 1
    entry = props["tool_breakdown"][0]
    assert entry["call_count"] == 1
    assert entry["error_count"] == 1
    assert entry["error_types"] == {"api_error": 1}
    event = analytics.one("lookup_done")["properties"]
    assert event["tool_status"] == "error"
    assert event["error_type"] == "api_error"


@pytest.mark.parametrize(
    ("output", "failed"),
    [
        (json.dumps('{"successful":false}'), False),
        # Decoded for event rules as before the convention, so the check reads the decoded object.
        ('{"successful":false,"data":"' + "x" * 65_536 + '"}', True),
    ],
    ids=["double-encoded", "oversized"],
)
async def test_tool_output_is_bounded_and_decoded_once(
    analytics: Recorder, output: str, failed: bool
) -> None:
    from types import SimpleNamespace

    import rudderstack.ai

    rudderstack.ai.configure(
        tool_breakdown=True,
        event_rules={"tools": {"lookup": "lookup_done"}},
    )
    with ai_interaction() as interaction:
        interaction.record_tool_call(tool_call_ids=["call-1"], tool_names=["lookup"])
        hooks = RudderStackRunHooks(interaction)
        await hooks.on_tool_end(SimpleNamespace(tool_call_id="call-1"), None, None, output)
    event = analytics.one("lookup_done")["properties"]
    assert event["tool_status"] == ("error" if failed else "success")
    assert event.get("error_type") == ("api_error" if failed else None)
    entry = analytics.one("ai_response_received")["properties"]["tool_breakdown"][0]
    assert entry["error_count"] == int(failed)


# ------------------------------------------------- an interaction activated inside a tracked run (#123)

PRIVATE_CHILD_INPUT = "private-subagent-request"


async def _run_sub_agent(server: Any, *, streamed: bool, use_responses: bool) -> None:
    """A nested, untracked run of a sub-agent through the real OpenAI provider (mock endpoint)."""
    from agents import Runner

    agent = Agent(name="private-child", model="gpt-test")
    config = provider_config(server, use_responses=use_responses)
    if streamed:
        result = Runner.run_streamed(agent, PRIVATE_CHILD_INPUT, run_config=config)
        async for _event in result.stream_events():
            pass
    else:
        await Runner.run(agent, PRIVATE_CHILD_INPUT, run_config=config)


def _child_scope(scope: str, capture: Any, made: dict[str, Any], **options: Any) -> Any:
    """Enter the child as the app would: activate(), ai_interaction or ai_task; ``made`` gets it."""
    import contextlib

    import rudderstack.ai as ai

    @contextlib.contextmanager
    def enter() -> Any:
        if scope == "activate":
            made["child"] = ai.start_interaction(user_id="child", capture_content=capture, **options)
            with made["child"].activate():
                yield
        elif scope == "ai_interaction":
            with ai.ai_interaction(user_id="child", capture_content=capture, **options) as made["child"]:
                yield
        else:
            with ai.ai_task("delegate", capture_content=capture, **options) as made["child"]:
                yield

    return enter()


async def _delegating_run(
    server: Any,
    outer: Any,
    *,
    scope: str,
    capture: Any,
    target: Any = None,
    streamed: bool = False,
    use_responses: bool = True,
    **options: Any,
) -> Any:
    """A tracked outer run whose function tool runs a sub-agent inside a child scope (and a join)."""
    import contextlib

    import rudderstack.ai as ai

    made: dict[str, Any] = {}

    @function_tool
    async def delegate() -> str:
        """Run a sub-agent with its own privacy setting."""
        joined = ai.join_interaction(target.id) if target is not None else contextlib.nullcontext()
        with joined, _child_scope(scope, capture, made, **options):
            await _run_sub_agent(server, streamed=streamed, use_responses=use_responses)
        return "delegated"

    agent = Agent(
        name="outer-agent",
        model=ScriptedModel(call("outer-1", "delegate", "tool-1"), message("outer-2")),
        tools=[delegate],
    )
    result = await tracked_run(agent, "hello", tracking={"interaction": outer})
    assert result.final_output == "done"
    child = made["child"]
    if not child.ended:
        child.end()
    return child


def _calls_by_interaction(recorder: Recorder) -> dict[str, int]:
    return {
        e["properties"]["interaction_id"]: e["properties"]["llm_call_count"]
        for e in recorder.named("ai_response_received")
    }


@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("use_responses", [True, False], ids=["responses", "chat"])
@pytest.mark.parametrize("joined", [False, True])
@pytest.mark.parametrize("scope", ["activate", "ai_interaction", "ai_task"])
async def test_an_interaction_activated_inside_a_tracked_run_owns_its_sub_agent_under_its_policy(
    analytics: Recorder,
    server: Any,
    scope: str,
    joined: bool,
    use_responses: bool,
    streamed: bool,
    emit_spans: bool,
) -> None:
    import rudderstack.ai as ai

    ai.configure(emit_spans=emit_spans, emit_llm_calls=True)
    register_openai_agents_tracing()  # enables the span half under the setting above
    outer = ai.start_interaction(user_id="outer", capture_content=True)
    target = ai.start_interaction(user_id="joined", capture_content=True) if joined else None
    child = await _delegating_run(
        server,
        outer,
        scope=scope,
        capture=False,
        target=target,
        streamed=streamed,
        use_responses=use_responses,
    )
    if target is not None:
        target.end()
    outer.end()
    # Never under the run's capture policy: not in its per-call events, not in any span.
    assert PRIVATE_CHILD_INPUT not in str(analytics.events)
    # The sub-agent's call counts in the child, the run keeps its own two, the join gets none.
    counts = _calls_by_interaction(analytics)
    assert counts[outer.id] == 2 and counts[child.id] == 1
    assert target is None or counts[target.id] == 0
    calls = analytics.named("ai_llm_response_received")
    child_call = [e["properties"] for e in calls if e["properties"]["interaction_id"] == child.id]
    assert len(child_call) == 1 and "input_messages" not in child_call[0]
    if emit_spans:
        spans = [e["properties"] for e in analytics.named("ai_otel_span")]
        tool_span = next(s for s in spans if s["span_name"] == "delegate")
        assert tool_span["interaction_id"] == outer.id
        below, frontier = [], {tool_span["span_id"]}
        while frontier:
            found = [s for s in spans if s.get("parent_span_id") in frontier]
            below += found
            frontier = {s["span_id"] for s in found}
        # The sub-agent's spans: the child's, under the run's tool span and in its trace.
        assert {s["span_name"] for s in below} >= {"private-child"}
        assert any(s["gen_ai"]["operation_name"] == "chat" for s in below)
        assert all(s["interaction_id"] == child.id for s in below)
        assert all(s["trace_id"] == tool_span["trace_id"] for s in below)
        assert all(s["interaction_id"] == outer.id for s in spans if s not in below)


@pytest.mark.parametrize("use_responses", [True, False], ids=["responses", "chat"])
@pytest.mark.parametrize(
    ("capture", "carrier"),
    [
        ({"llm_calls": True}, "ai_llm_response_received"),
        ({"spans": True}, "ai_otel_span"),
    ],
    ids=["llm_calls", "spans"],
)
async def test_a_child_activated_inside_a_tracked_run_applies_its_own_feature_flags(
    analytics: Recorder, server: Any, capture: Any, carrier: str, use_responses: bool
) -> None:
    """The child's per-feature flags decide, also where the run's capture is off."""
    import rudderstack.ai as ai

    ai.configure(emit_spans=True, emit_llm_calls=True)
    register_openai_agents_tracing()
    outer = ai.start_interaction(user_id="outer", capture_content=False)
    child = await _delegating_run(
        server, outer, scope="activate", capture=capture, use_responses=use_responses
    )
    outer.end()
    holders = {
        (e["event"], e["properties"].get("interaction_id"))
        for e in analytics.events
        if PRIVATE_CHILD_INPUT in str(e)
    }
    assert holders == {(carrier, child.id)}


@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("scope", ["activate", "ai_interaction", "ai_task"])
async def test_a_child_activated_inside_a_tracked_run_reports_to_its_own_client(
    analytics: Recorder, server: Any, make_client: Any, scope: str, emit_spans: bool
) -> None:
    import rudderstack.ai as ai

    ai.configure(emit_spans=emit_spans, emit_llm_calls=True)
    register_openai_agents_tracing()
    own = make_client()
    outer = ai.start_interaction(user_id="outer", capture_content=True)
    child = await _delegating_run(server, outer, scope=scope, capture=True, analytics=own.client)
    outer.end()
    # The sub-agent's call, content and spans go to the child's client, under its capture policy.
    assert PRIVATE_CHILD_INPUT not in str(analytics.events)
    assert {e["properties"]["interaction_id"] for e in analytics.events} == {outer.id}
    assert _calls_by_interaction(own) == {child.id: 1}
    assert PRIVATE_CHILD_INPUT in str(own.named("ai_llm_response_received"))
    assert not emit_spans or {e["properties"]["span_name"] for e in own.named("ai_otel_span")} >= {
        "private-child"
    }


# --------------------------- a provider call of a tracked run's model: once, where the run owns it (#123)

PRIVATE_RUN_INPUT = "private-outer-request"


def _scopes(scopes: str, target: Any, child: Any) -> Any:
    """Enter ``join`` (of ``target``) and ``child`` (``child.activate()``) in the order named."""
    import contextlib

    import rudderstack.ai as ai

    stack = contextlib.ExitStack()
    for part in scopes.split("+"):
        if part == "join":
            stack.enter_context(ai.join_interaction(target.id))
        elif part == "child":
            stack.enter_context(child.activate())
    return stack


class ScopedModel(Model):
    """A custom model that enters scopes, then delegates to a real provider model (as apps compose them)."""

    def __init__(self, delegate: Model, enter: Any) -> None:
        self.delegate, self.enter = delegate, enter

    async def get_response(self, *args: Any, **kwargs: Any) -> Any:
        with self.enter():
            return await self.delegate.get_response(*args, **kwargs)

    async def stream_response(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        with self.enter():
            async for event in self.delegate.stream_response(*args, **kwargs):
                yield event


def _provider_model(server: Any, *, wrapped: bool, use_responses: bool) -> tuple[Any, Model]:
    client = openai.AsyncOpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0)
    provider = OpenAIProvider(
        openai_client=wrap_openai(client) if wrapped else client, use_responses=use_responses
    )
    return client, provider.get_model("gpt-test")


async def _run(agent: Agent[Any], text: str, outer: Any, *, streamed: bool) -> None:
    if streamed:
        result = tracked_run_streamed(agent, text, tracking={"interaction": outer})
        async for _event in result.stream_events():
            pass
    else:
        await tracked_run(agent, text, tracking={"interaction": outer})


def _counts_by_client(recorders: dict[str, Recorder]) -> dict[str, int]:
    return {
        interaction_id: sum(e["properties"]["llm_call_count"] for e in recorder.named("ai_response_received"))
        for interaction_id, recorder in recorders.items()
    }


@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("use_responses", [True, False], ids=["responses", "chat"])
@pytest.mark.parametrize("wrapped", [False, True], ids=["unwrapped", "wrapped"])
@pytest.mark.parametrize(
    ("scopes", "child_capture"),
    [
        ("none", False),
        ("join", False),
        ("child", False),
        ("child", True),
        ("join+child", False),
        ("child+join", True),
    ],
)
async def test_a_tracked_models_provider_call_counts_once_where_the_run_owns_it(
    analytics: Recorder,
    server: Any,
    make_client: Any,
    scopes: str,
    child_capture: bool,
    wrapped: bool,
    use_responses: bool,
    streamed: bool,
    emit_spans: bool,
) -> None:
    """The run's own model call through a (wrapped) provider: a join entered in the model never takes it,
    an interaction activated there does, with its client and capture policy; never counted twice."""
    import rudderstack.ai as ai

    ai.configure(emit_spans=emit_spans, emit_llm_calls=True)
    register_openai_agents_tracing()
    outer = ai.start_interaction(user_id="outer", capture_content=False)
    joined, own = make_client(), make_client()
    target = ai.start_interaction(
        user_id="joined", account_id="joined-tenant", capture_content=True, analytics=joined.client
    )
    child = ai.start_interaction(user_id="child", capture_content=child_capture, analytics=own.client)
    client, delegate = _provider_model(server, wrapped=wrapped, use_responses=use_responses)
    agent = Agent(name="outer-agent", model=ScopedModel(delegate, lambda: _scopes(scopes, target, child)))
    await _run(agent, PRIVATE_RUN_INPUT, outer, streamed=streamed)
    for interaction in (outer, target, child):
        interaction.end()
    await client.close()
    owner, owner_client = (
        (target, joined)
        if scopes == "child+join"
        else (child, own)
        if "child" in scopes
        else (outer, analytics)
    )
    recorders = {outer.id: analytics, target.id: joined, child.id: own}
    assert _counts_by_client(recorders) == {i: int(i == owner.id) for i in recorders}
    # Every client carries its own interaction only: the joined tenant never receives the run's call.
    for interaction_id, recorder in recorders.items():
        assert {e["properties"].get("interaction_id") for e in recorder.events} == {interaction_id}
    holders = {id(r) for r in recorders.values() if PRIVATE_RUN_INPUT in str(r.events)}
    assert holders == (
        {id(joined)} if owner is target else {id(own)} if owner is child and child_capture else set()
    )
    if owner is child and child_capture:  # the child's policy applies to the call it owns
        assert PRIVATE_RUN_INPUT in str(own.named("ai_llm_response_received"))
    [answer] = owner_client.named("ai_response_received")
    assert answer["properties"]["usage_breakdown"][0]["agent_name"] == "outer-agent"
    if emit_spans:  # the call's span is the owner's too
        chat = [
            e
            for e in owner_client.named("ai_otel_span")
            if e["properties"]["gen_ai"]["operation_name"] == "chat"
        ]
        assert len(chat) == 1


@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("use_responses", [True, False], ids=["responses", "chat"])
@pytest.mark.parametrize("scopes", ["none", "join", "child"])
@pytest.mark.parametrize("wrapped", [False, True], ids=["unwrapped", "wrapped"])
async def test_a_tracked_models_provider_call_counts_once_with_agents_tracing_off(
    analytics: Recorder,
    server: Any,
    make_client: Any,
    scopes: str,
    wrapped: bool,
    use_responses: bool,
    streamed: bool,
    emit_spans: bool,
) -> None:
    """Without Agents SDK spans, a wrapped call still tells the run where it ran; an unwrapped one under an
    interaction activated in a custom model stays the run's (a documented limit)."""
    import rudderstack.ai as ai

    ai.configure(emit_spans=emit_spans, emit_llm_calls=True)
    set_tracing_disabled(True)
    outer = ai.start_interaction(user_id="outer", capture_content=False)
    joined, own = make_client(), make_client()
    target = ai.start_interaction(user_id="joined", capture_content=True, analytics=joined.client)
    child = ai.start_interaction(user_id="child", capture_content=False, analytics=own.client)
    client, delegate = _provider_model(server, wrapped=wrapped, use_responses=use_responses)
    agent = Agent(name="outer-agent", model=ScopedModel(delegate, lambda: _scopes(scopes, target, child)))
    await _run(agent, PRIVATE_RUN_INPUT, outer, streamed=streamed)
    for interaction in (outer, target, child):
        interaction.end()
    await client.close()
    owner = child if scopes == "child" and wrapped else outer
    recorders = {outer.id: analytics, target.id: joined, child.id: own}
    assert _counts_by_client(recorders) == {i: int(i == owner.id) for i in recorders}
    assert PRIVATE_RUN_INPUT not in str([r.events for r in recorders.values()])


@_SYNC_RUN_WARNING
def test_a_sync_tracked_models_wrapped_call_inside_a_join_counts_once_in_the_run(
    analytics: Recorder, server: Any, make_client: Any
) -> None:
    import rudderstack.ai as ai

    ai.configure(emit_llm_calls=True)
    outer = ai.start_interaction(user_id="outer", capture_content=False)
    joined = make_client()
    target = ai.start_interaction(user_id="joined", capture_content=True, analytics=joined.client)
    _client, delegate = _provider_model(server, wrapped=True, use_responses=True)
    agent = Agent(name="outer-agent", model=ScopedModel(delegate, lambda: _scopes("join", target, None)))
    tracked_run_sync(agent, PRIVATE_RUN_INPUT, tracking={"interaction": outer})
    outer.end()
    target.end()
    assert _counts_by_client({outer.id: analytics, target.id: joined}) == {outer.id: 1, target.id: 0}
    assert PRIVATE_RUN_INPUT not in str(analytics.events + joined.events)


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("use_responses", [True, False], ids=["responses", "chat"])
@pytest.mark.parametrize("scopes", ["none", "join", "child", "child+join"])
async def test_a_tracked_models_failed_wrapped_call_counts_once_where_the_run_owns_it(
    analytics: Recorder, server: Any, make_client: Any, scopes: str, use_responses: bool, streamed: bool
) -> None:
    import rudderstack.ai as ai

    ai.configure(emit_llm_calls=True)
    server.script(
        "responses" if use_responses else "chat", {"status": 500, "json": {"error": {"message": "boom"}}}
    )
    outer = ai.start_interaction(user_id="outer", capture_content=False)
    joined, own = make_client(), make_client()
    target = ai.start_interaction(user_id="joined", capture_content=True, analytics=joined.client)
    child = ai.start_interaction(user_id="child", capture_content=False, analytics=own.client)
    client, delegate = _provider_model(server, wrapped=True, use_responses=use_responses)
    agent = Agent(name="outer-agent", model=ScopedModel(delegate, lambda: _scopes(scopes, target, child)))
    with pytest.raises(openai.InternalServerError):
        await _run(agent, PRIVATE_RUN_INPUT, outer, streamed=streamed)
    for interaction in (outer, target, child):
        interaction.end()
    await client.close()
    owner, owner_client = (
        (target, joined)
        if scopes == "child+join"
        else (child, own)
        if "child" in scopes
        else (outer, analytics)
    )
    recorders = {outer.id: analytics, target.id: joined, child.id: own}
    assert _counts_by_client(recorders) == {i: int(i == owner.id) for i in recorders}
    [answer] = owner_client.named("ai_response_received")
    assert answer["properties"]["usage_breakdown"][0]["error_count"] == 1
    holders = {id(r) for r in recorders.values() if PRIVATE_RUN_INPUT in str(r.events)}
    assert holders == ({id(joined)} if scopes == "child+join" else set())


@pytest.mark.parametrize("use_responses", [True, False], ids=["responses", "chat"])
@pytest.mark.parametrize(
    ("capture", "carrier"),
    [({"llm_calls": True}, "ai_llm_response_received"), ({"spans": True}, "ai_otel_span")],
    ids=["llm_calls", "spans"],
)
@pytest.mark.parametrize("wrapped", [False, True], ids=["unwrapped", "wrapped"])
async def test_a_child_activated_in_a_tracked_model_applies_its_own_feature_flags(
    analytics: Recorder, server: Any, wrapped: bool, capture: Any, carrier: str, use_responses: bool
) -> None:
    import rudderstack.ai as ai

    ai.configure(emit_spans=True, emit_llm_calls=True)
    register_openai_agents_tracing()
    outer = ai.start_interaction(user_id="outer", capture_content=False)
    child = ai.start_interaction(user_id="child", capture_content=capture)
    client, delegate = _provider_model(server, wrapped=wrapped, use_responses=use_responses)
    agent = Agent(name="outer-agent", model=ScopedModel(delegate, lambda: _scopes("child", None, child)))
    await tracked_run(agent, PRIVATE_RUN_INPUT, tracking={"interaction": outer})
    child.end()
    outer.end()
    await client.close()
    holders = {
        (e["event"], e["properties"].get("interaction_id"))
        for e in analytics.events
        if PRIVATE_RUN_INPUT in str(e)
    }
    assert holders == {(carrier, child.id)}


@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("use_responses", [True, False], ids=["responses", "chat"])
@pytest.mark.parametrize("wrapped", [False, True], ids=["unwrapped", "wrapped"])
@pytest.mark.parametrize("scopes", ["none", "join", "child", "join+child", "child+join"])
async def test_a_sub_agents_provider_call_counts_once_where_the_run_owns_it(
    analytics: Recorder,
    server: Any,
    make_client: Any,
    scopes: str,
    wrapped: bool,
    use_responses: bool,
    streamed: bool,
    emit_spans: bool,
) -> None:
    """A sub-agent run in a tool, through a wrapped provider too: once, where it started (run/join/child)."""
    import contextlib

    from agents import Runner

    import rudderstack.ai as ai

    ai.configure(emit_spans=emit_spans, emit_llm_calls=True)
    register_openai_agents_tracing()
    outer = ai.start_interaction(user_id="outer", capture_content=False)
    joined, own = make_client(), make_client()
    target = ai.start_interaction(user_id="joined", capture_content=True, analytics=joined.client)
    child = ai.start_interaction(user_id="child", capture_content=False, analytics=own.client)
    client = openai.AsyncOpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0)
    config = RunConfig(
        model_provider=OpenAIProvider(
            openai_client=wrap_openai(client) if wrapped else client, use_responses=use_responses
        )
    )

    @function_tool
    async def delegate() -> str:
        """Run a sub-agent."""
        with _scopes(scopes, target, child) if scopes != "none" else contextlib.nullcontext():
            sub = Agent(name="private-child", model="gpt-test")
            if streamed:
                result = Runner.run_streamed(sub, PRIVATE_CHILD_INPUT, run_config=config)
                async for _event in result.stream_events():
                    pass
            else:
                await Runner.run(sub, PRIVATE_CHILD_INPUT, run_config=config)
        return "delegated"

    agent = Agent(
        name="outer-agent",
        model=ScriptedModel(call("outer-1", "delegate", "tool-1"), message("outer-2")),
        tools=[delegate],
    )
    await tracked_run(agent, "hello", tracking={"interaction": outer})
    for interaction in (outer, target, child):
        interaction.end()
    await client.close()
    recorders = {outer.id: analytics, target.id: joined, child.id: own}
    expected = {outer.id: 2, target.id: 0, child.id: 0}
    joins_last = scopes in ("join", "child+join")
    expected[target.id if joins_last else child.id if "child" in scopes else outer.id] += 1
    assert _counts_by_client(recorders) == expected
    holders = {id(r) for r in recorders.values() if PRIVATE_CHILD_INPUT in str(r.events)}
    assert holders == ({id(joined)} if joins_last else set())


@_SYNC_RUN_WARNING
def test_a_wrapped_call_in_a_tool_inside_a_join_still_counts_in_the_joined_interaction(
    analytics: Recorder, server: Any, make_client: Any
) -> None:
    """Not a model call of the run: a direct provider call in a tool follows the join, as documented."""
    import rudderstack.ai as ai

    ai.configure(emit_llm_calls=True)
    joined = make_client()
    target = ai.start_interaction(user_id="joined", analytics=joined.client)
    wrapped = wrap_openai(openai.OpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0))

    @function_tool
    def lookup() -> str:
        """Ask another model directly."""
        with ai.join_interaction(target.id):
            wrapped.chat.completions.create(model="gpt-test", messages=[{"role": "user", "content": "hi"}])
        return "found"

    agent = Agent(
        name="outer-agent",
        model=ScriptedModel(call("outer-1", "lookup", "tool-1"), message("outer-2")),
        tools=[lookup],
    )
    tracked_run_sync(agent, "hello", tracking=TRACKING)
    target.end()
    [run_answer] = analytics.named("ai_response_received")
    assert run_answer["properties"]["llm_call_count"] == 2
    assert _counts_by_client({target.id: joined}) == {target.id: 1}


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("use_responses", [True, False], ids=["responses", "chat"])
@pytest.mark.parametrize("wrapped", [False, True], ids=["unwrapped", "wrapped"])
async def test_each_model_call_of_a_run_counts_once(
    analytics: Recorder, server: Any, wrapped: bool, use_responses: bool, streamed: bool
) -> None:
    """Two model calls (a tool, then the answer): streamed Chat Completions responses share a placeholder
    ID in the Agents SDK, which never merges them, and a wrapped client never adds a second report."""

    @function_tool
    def lookup(query: str) -> str:
        """Look something up."""
        return "found"

    client = openai.AsyncOpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0)
    config = RunConfig(
        model_provider=OpenAIProvider(
            openai_client=wrap_openai(client) if wrapped else client, use_responses=use_responses
        )
    )
    agent = Agent(name="support", model="gpt-test", tools=[lookup])
    if streamed:
        result = tracked_run_streamed(agent, "hello", tracking=TRACKING, run_config=config)
        async for _event in result.stream_events():
            pass
    else:
        await tracked_run(agent, "hello", tracking=TRACKING, run_config=config)
    await client.close()
    props = analytics.one("ai_response_received")["properties"]
    assert props["llm_call_count"] == 2
    assert props["tool_call_count"] == 1


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("use_responses", [False, True])
@pytest.mark.parametrize("finish_first", [False, True])
@pytest.mark.parametrize("emit_spans", [False, True])
async def test_concurrent_tracked_models_sharing_an_interaction_keep_their_own_hooks(
    analytics, make_client, server, streamed, use_responses, emit_spans, finish_first
):
    import asyncio

    import rudderstack.ai as ai

    ai.configure(emit_llm_calls=True, emit_spans=emit_spans, capture_content=True)
    outer = ai.start_interaction(user_id="outer")
    recorders = [make_client(), make_client()]
    children = [
        ai.start_interaction(user_id=f"child-{n}", analytics=r.client) for n, r in enumerate(recorders)
    ]
    ready = [asyncio.Event(), asyncio.Event()]
    finished = asyncio.Event()

    class Together(ScopedModel):
        def __init__(self, delegate, index):
            super().__init__(delegate, children[index].activate)
            self.index = index

        async def get_response(self, *args, **kwargs):
            ready[self.index].set()
            await ready[1 - self.index].wait()
            if finish_first and self.index == 1:
                await finished.wait()
            return await super().get_response(*args, **kwargs)

        async def stream_response(self, *args, **kwargs):
            ready[self.index].set()
            await ready[1 - self.index].wait()
            if finish_first and self.index == 1:
                await finished.wait()
            async for event in super().stream_response(*args, **kwargs):
                yield event

    async def run_one(n):
        try:
            await _run(
                Agent(name=f"worker-{n}", model=Together(delegate, n)),
                f"private-{n}",
                outer,
                streamed=streamed,
            )
        finally:
            if n == 0:
                finished.set()

    client, delegate = _provider_model(server, wrapped=True, use_responses=use_responses)
    try:
        await asyncio.gather(run_one(0), run_one(1))
    finally:
        await client.close()
    for item in [outer, *children]:
        item.end()
    counts = [r.one("ai_response_received")["properties"]["llm_call_count"] for r in [analytics, *recorders]]
    assert counts == [0, 1, 1]
    assert "private-" not in str(analytics.named("ai_llm_response_received"))
    for n, recorder in enumerate(recorders):
        assert f"private-{1 - n}" not in str(recorder.named("ai_llm_response_received"))


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("use_responses", [False, True])
@pytest.mark.parametrize("emit_spans", [False, True])
async def test_wrapped_tracked_provider_preserves_usage_and_cost(
    analytics, server, streamed, use_responses, emit_spans
):
    import rudderstack.ai as ai

    ai.configure(emit_llm_calls=True, emit_spans=emit_spans)
    ai.register_price("gpt-test", input_per_mtok=1, output_per_mtok=2, cached_input_per_mtok=0.5)
    outer = ai.start_interaction(user_id="outer")
    client, delegate = _provider_model(server, wrapped=True, use_responses=use_responses)
    try:
        await _run(
            Agent(name="worker", model=ScopedModel(delegate, lambda: _scopes("none", None, None))),
            "hi",
            outer,
            streamed=streamed,
        )
    finally:
        await client.close()
    outer.end()
    props = analytics.one("ai_response_received")["properties"]
    assert props["llm_call_count"] == 1
    assert props["total_input_tokens"] == 25
    assert props["total_output_tokens"] == 12
    assert props.get("total_cost_usd") == pytest.approx(0.000045), (props, analytics.events)


@pytest.mark.parametrize("use_responses", [False, True])
@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("emit_spans", [False, True])
async def test_scoped_provider_tool_requests_count_only_in_the_executing_run(
    analytics, make_client, server, use_responses, streamed, emit_spans
):
    import rudderstack.ai as ai

    ai.configure(emit_llm_calls=True, tool_breakdown=True, emit_spans=emit_spans)
    outer = ai.start_interaction(user_id="outer")
    child_client = make_client()
    child = ai.start_interaction(user_id="child", analytics=child_client.client)

    @function_tool
    def lookup(query: str) -> str:
        """Look something up."""
        assert ai.current_interaction() is outer
        return "done"

    client, delegate = _provider_model(server, wrapped=True, use_responses=use_responses)
    model = ScopedModel(delegate, child.activate)
    try:
        await _run(Agent(name="worker", model=model, tools=[lookup]), "hello", outer, streamed=streamed)
    finally:
        await client.close()
    child.end()
    outer.end()
    counts = [
        (
            r.one("ai_response_received")["properties"]["llm_call_count"],
            r.one("ai_response_received")["properties"]["tool_call_count"],
        )
        for r in [analytics, child_client]
    ]
    assert counts == [(0, 1), (2, 0)]


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("wrapped", [False, True])
async def test_responses_usage_and_cost(analytics, server, custom, emit_spans, streamed, wrapped):
    import copy

    import rudderstack.ai as ai

    ai.configure(emit_spans=emit_spans, emit_llm_calls=True)
    ai.register_price("gpt-test", input_per_mtok=1, output_per_mtok=2, cached_input_per_mtok=0.5)
    outer = ai.start_interaction(user_id="owner")
    client, delegate = _provider_model(server, wrapped=wrapped, use_responses=True)
    model = ScopedModel(delegate, lambda: _scopes("none", None, None)) if custom else delegate
    inputs = [{"role": "user", "content": "private question"}]
    original = copy.deepcopy(inputs)
    try:
        await _run(Agent(name="worker", model=model), inputs, outer, streamed=streamed)
    finally:
        await client.close()
    outer.end()
    assert inputs == original
    props = analytics.one("ai_response_received")["properties"]
    assert props["llm_call_count"] == 1
    assert props["total_input_tokens"] == 25
    assert props["total_output_tokens"] == 12
    assert props["total_cached_input_tokens"] == 8
    assert props.get("total_cost_usd") == pytest.approx(0.000045), props


@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("use_responses", [False, True], ids=["chat", "responses"])
async def test_nested_tracked_run_keeps_outer_owner(
    analytics, make_client, server, emit_spans, streamed, use_responses
):
    import rudderstack.ai as ai

    ai.configure(emit_spans=emit_spans, emit_llm_calls=True)
    outer = ai.start_interaction(user_id="outer", capture_content=False)
    other = make_client()
    target = ai.start_interaction(user_id="joined", analytics=other.client, capture_content=True)
    client, delegate = _provider_model(server, wrapped=True, use_responses=use_responses)

    @function_tool
    async def lookup(query: str) -> str:
        """Delegate a query to another tracked agent."""
        result = await tracked_run(Agent(name="inner", model=delegate), "inner-request")
        return str(result.final_output)

    model = ScopedModel(delegate, lambda: _scopes("join", target, None))
    await _run(Agent(name="outer", model=model, tools=[lookup]), PRIVATE_RUN_INPUT, outer, streamed=streamed)
    outer.end()
    target.end()
    await client.close()
    counts = _counts_by_client({"outer": analytics, "joined": other})
    assert counts == {"outer": 3, "joined": 0}, (counts, PRIVATE_RUN_INPUT in str(other.events))
    assert PRIVATE_RUN_INPUT not in str(other.events)


@pytest.mark.parametrize("responses", [False, True])
@pytest.mark.parametrize("emit_spans", [False, True])
async def test_direct_wrapped_call_in_on_llm_start_uses_ambient_join(
    analytics, make_client, server, responses, emit_spans
):
    import rudderstack.ai as ai

    ai.configure(emit_llm_calls=True, emit_spans=emit_spans)
    owner = ai.start_interaction(user_id="owner", capture_content=True)
    other = make_client()
    target = ai.start_interaction(user_id="joined", analytics=other.client, capture_content=False)
    client, model = _provider_model(server, wrapped=True, use_responses=responses)
    hook_client = wrap_openai(client)

    class BeforeModel(RunHooks):
        async def on_llm_start(self, context, agent, system_prompt, input_items):
            with ai.join_interaction(target.id):
                if responses:
                    await hook_client.responses.create(model="gpt-test", input="private-hook-request")
                else:
                    await hook_client.chat.completions.create(
                        model="gpt-test", messages=[{"role": "user", "content": "private-hook-request"}]
                    )

    try:
        await tracked_run(
            Agent(name="outer", model=model), "hello", tracking={"interaction": owner}, hooks=BeforeModel()
        )
    finally:
        await client.close()
    owner.end()
    target.end()
    counts = [r.one("ai_response_received")["properties"]["llm_call_count"] for r in (analytics, other)]
    assert counts == [1, 1]
    assert "private-hook-request" not in str(analytics.events + other.events)


@pytest.mark.parametrize(
    "phase", ["llm_start", "llm_end", "agent_start", "agent_end", "tool_start", "tool_end", "handoff"]
)
@pytest.mark.parametrize("agent_hooks", [False, True])
@pytest.mark.parametrize("responses", [False, True])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("agents_tracing", [False, True])
@pytest.mark.parametrize("scope", ["ambient", "join", "activate", "join-activate"])
@pytest.mark.parametrize("streamed", [False, True])
async def test_hook_provider_calls_follow_explicit_scope(
    analytics, make_client, server, phase, agent_hooks, responses, emit_spans, agents_tracing, scope, streamed
):
    import contextlib

    from agents.lifecycle import AgentHooksBase, RunHooksBase

    import rudderstack.ai as ai

    ai.configure(emit_llm_calls=True, emit_spans=emit_spans)
    set_tracing_disabled(not agents_tracing)
    owner = ai.start_interaction(user_id="owner", capture_content=True)
    other = make_client()
    target = ai.start_interaction(user_id="private", analytics=other.client, capture_content=False)
    client = openai.AsyncOpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0)
    wrapped = wrap_openai(client)
    seen = []

    async def callback(*args, **kwargs):
        if seen:
            return
        seen.append(args)
        with contextlib.ExitStack() as stack:
            if "join" in scope:
                stack.enter_context(ai.join_interaction(target.id))
            if "activate" in scope:
                stack.enter_context(target.activate())
            if responses:
                result = await wrapped.responses.create(
                    model="gpt-test", input="private-hook-request", stream=streamed
                )
            else:
                result = await wrapped.chat.completions.create(
                    model="gpt-test",
                    messages=[{"role": "user", "content": "private-hook-request"}],
                    stream=streamed,
                    **({"stream_options": {"include_usage": True}} if streamed else {}),
                )
            if streamed:
                async for _ in result:
                    pass

    hook_name = f"on_{phase}"
    if agent_hooks and phase in ("agent_start", "agent_end"):
        hook_name = "on_start" if phase == "agent_start" else "on_end"
    hooks = type("UserHooks", (AgentHooksBase if agent_hooks else RunHooksBase,), {hook_name: callback})()
    specialist = Agent(
        name="orders",
        model=ScriptedModel(call("hook-tool", "lookup_order", "hook-call"), message("hook-done")),
        tools=[tool("lookup_order")],
        hooks=hooks if agent_hooks else None,
    )
    agent = Agent(
        name="triage",
        model=ScriptedModel(call("hook-handoff", "transfer_to_orders", "hook-transfer")),
        handoffs=[specialist],
        hooks=hooks if agent_hooks else None,
    )
    try:
        kwargs = {"tracking": {"interaction": owner}, "hooks": None if agent_hooks else hooks}
        if streamed:
            result = tracked_run_streamed(agent, "hello", **kwargs)
            async for _ in result.stream_events():
                pass
        else:
            await tracked_run(agent, "hello", **kwargs)
    finally:
        await client.close()
    assert len(seen) == 1
    owner.end()
    target.end()
    counts = [r.one("ai_response_received")["properties"]["llm_call_count"] for r in (analytics, other)]
    assert counts == ([4, 0] if scope == "ambient" else [3, 1])
    calls = (analytics if scope == "ambient" else other).named("ai_llm_response_received")
    assert len(calls) == (4 if scope == "ambient" else 1)
    assert ("private-hook-request" in str(analytics.events + other.events)) == (scope == "ambient")
    assert all(e["userId"] == "private" for e in other.events)


@pytest.mark.parametrize("responses", [False, True])
@pytest.mark.parametrize("agents_tracing", [False, True])
async def test_model_spawned_provider_task_keeps_model_ownership(
    analytics, make_client, server, responses, agents_tracing
):
    import asyncio

    import rudderstack.ai as ai

    ai.configure(emit_llm_calls=True)
    set_tracing_disabled(not agents_tracing)
    owner = ai.start_interaction(user_id="owner", capture_content=False)
    other = make_client()
    target = ai.start_interaction(user_id="other", analytics=other.client, capture_content=True)
    client = openai.AsyncOpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0)
    wrapped = wrap_openai(client)

    async def provider():
        if responses:
            return await wrapped.responses.create(model="gpt-test", input="private-model-request")
        return await wrapped.chat.completions.create(
            model="gpt-test", messages=[{"role": "user", "content": "private-model-request"}]
        )

    class Spawned(ScriptedModel):
        async def get_response(self, *args, **kwargs):
            with ai.join_interaction(target.id):
                response = await asyncio.create_task(provider())
            return message(response.id)

    try:
        await tracked_run(Agent(name="outer", model=Spawned()), "hello", tracking={"interaction": owner})
    finally:
        await client.close()
    owner.end()
    target.end()
    counts = [r.one("ai_response_received")["properties"]["llm_call_count"] for r in (analytics, other)]
    assert counts == [1, 0]
    assert "private-model-request" not in str(analytics.events + other.events)


@pytest.mark.parametrize("agent_hooks", [False, True])
async def test_nested_run_hooks_exclude_inherited_model_scope(analytics, make_client, server, agent_hooks):
    from agents import AgentHooks

    import rudderstack.ai as ai

    ai.configure(emit_llm_calls=True)
    set_tracing_disabled(True)
    outer = ai.start_interaction(user_id="outer", capture_content=False)
    inner_recorder, private_recorder = make_client(), make_client()
    inner = ai.start_interaction(user_id="inner", analytics=inner_recorder.client, capture_content=True)
    private = ai.start_interaction(
        user_id="private", analytics=private_recorder.client, capture_content=False
    )
    client = openai.AsyncOpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0)
    wrapped = wrap_openai(client)

    class Hook(AgentHooks if agent_hooks else RunHooks):
        async def on_llm_start(self, *args):
            with ai.join_interaction(private.id):
                await wrapped.chat.completions.create(
                    model="gpt-test", messages=[{"role": "user", "content": "nested-private-request"}]
                )

    hook = Hook()

    class Parent(ScriptedModel):
        async def get_response(self, *args, **kwargs):
            await tracked_run(
                Agent(
                    name="inner",
                    model=ScriptedModel(message("nested-inner")),
                    hooks=hook if agent_hooks else None,
                ),
                "inner",
                tracking={"interaction": inner},
                hooks=None if agent_hooks else hook,
            )
            return message("nested-outer")

    try:
        await tracked_run(Agent(name="outer", model=Parent()), "outer", tracking={"interaction": outer})
    finally:
        await client.close()
    for interaction in (outer, inner, private):
        interaction.end()
    counts = [
        r.one("ai_response_received")["properties"]["llm_call_count"]
        for r in (analytics, inner_recorder, private_recorder)
    ]
    assert counts == [1, 1, 1]
    assert "nested-private-request" not in str(
        analytics.events + inner_recorder.events + private_recorder.events
    )


@pytest.mark.parametrize("agent_hooks", [False, True])
@pytest.mark.parametrize("phase", ["llm_start", "llm_end"])
@pytest.mark.parametrize("streamed", [False, True])
async def test_hook_spawned_provider_task_follows_explicit_scope(
    analytics, make_client, server, agent_hooks, phase, streamed
):
    import asyncio

    from agents.lifecycle import AgentHooksBase, RunHooksBase

    import rudderstack.ai as ai

    ai.configure(emit_llm_calls=True)
    set_tracing_disabled(True)
    owner = ai.start_interaction(user_id="owner", capture_content=True)
    other = make_client()
    target = ai.start_interaction(user_id="private", analytics=other.client, capture_content=False)
    client = openai.AsyncOpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0)
    wrapped = wrap_openai(client)

    async def provider():
        await wrapped.chat.completions.create(
            model="gpt-test", messages=[{"role": "user", "content": "child-private-request"}]
        )

    async def hook(*args, **kwargs):
        with ai.join_interaction(target.id):
            await asyncio.create_task(provider())

    hooks = type("Hook", (AgentHooksBase if agent_hooks else RunHooksBase,), {f"on_{phase}": hook})()
    agent = Agent(
        name="worker", model=ScriptedModel(message("own-model")), hooks=hooks if agent_hooks else None
    )
    try:
        kwargs = {"tracking": {"interaction": owner}, "hooks": None if agent_hooks else hooks}
        if streamed:
            result = tracked_run_streamed(agent, "hello", **kwargs)
            async for _ in result.stream_events():
                pass
        else:
            await tracked_run(agent, "hello", **kwargs)
    finally:
        await client.close()
    owner.end()
    target.end()
    counts = [r.one("ai_response_received")["properties"]["llm_call_count"] for r in (analytics, other)]
    assert counts == [1, 1]
    assert "child-private-request" not in str(analytics.events + other.events)


@pytest.mark.parametrize("streamed", [False, True])
async def test_tracked_run_keeps_the_models_retry_advice_and_run_end_cleanup(
    analytics: Recorder, streamed: bool
) -> None:
    retry = pytest.importorskip("agents.retry")
    from agents import ModelSettings

    class Advised(ScriptedModel):
        advised = cleaned = 0

        def get_retry_advice(self, request: Any) -> Any:
            self.advised += 1
            return retry.ModelRetryAdvice(suggested=True, replay_safety="safe", reason="provider says retry")

        async def _cleanup_on_run_end(self, owner: object) -> None:
            self.cleaned += 1

    model = Advised(RuntimeError("transient"), message("r1"))
    policy = retry.ModelRetrySettings(max_retries=2, policy=retry.retry_policies.provider_suggested())
    agent = Agent(name="worker", model=model, model_settings=ModelSettings(retry=policy))
    if streamed:
        result: Any = tracked_run_streamed(agent, "hello", tracking=TRACKING)
        async for _ in result.stream_events():
            pass
    else:
        result = await tracked_run(agent, "hello", tracking=TRACKING)
    assert result.final_output == "done"
    assert (model.advised, model.cleaned) == (1, 1)


@pytest.mark.parametrize("streamed", [False, True])
async def test_tracked_run_keeps_the_models_request_settings(analytics: Recorder, streamed: bool) -> None:
    from agents import ModelProvider, ModelSettings, Runner

    class Tuned(ScriptedModel):
        """Sets its own defaults and request settings (Model hooks since openai-agents 0.25)."""

        def __init__(self) -> None:
            super().__init__(message("r1"))
            self.sent: list[Any] = []

        def get_default_model_settings(self) -> Any:
            return ModelSettings(verbosity="high")

        def _get_request_settings(self, settings: Any, **_kwargs: Any) -> Any:
            return settings.resolve(ModelSettings(top_p=0.5))

        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            self.sent.append(kwargs.get("model_settings", args[2] if len(args) > 2 else None))
            return await super().get_response(*args, **kwargs)

    class Provider(ModelProvider):
        def __init__(self, model: Tuned) -> None:
            self.model = model

        def get_model(self, model_name: str | None) -> Model:
            return self.model

    async def sent(tracked: bool) -> Any:
        model = Tuned()
        agent = Agent(name="worker", model="custom/tuned")
        config = RunConfig(model_provider=Provider(model))
        if tracked and streamed:
            async for _ in tracked_run_streamed(
                agent, "hello", run_config=config, tracking=TRACKING
            ).stream_events():
                pass
        elif tracked:
            await tracked_run(agent, "hello", run_config=config, tracking=TRACKING)
        elif streamed:
            async for _ in Runner.run_streamed(agent, "hello", run_config=config).stream_events():
                pass
        else:
            await Runner.run(agent, "hello", run_config=config)
        (settings,) = model.sent
        return settings

    plain = await sent(tracked=False)
    assert await sent(tracked=True) == plain
    if hasattr(Model, "_get_request_settings"):
        assert (plain.verbosity, plain.top_p) == ("high", 0.5)


@pytest.mark.parametrize("sensitive", [True, False])
async def test_streamed_nested_run_keeps_its_model_and_id_without_sensitive_trace_data(
    analytics: Recorder, server: Any, sensitive: bool
) -> None:
    from agents import Runner

    import rudderstack.ai as ai

    ai.configure(emit_llm_calls=True)
    client = openai.AsyncOpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0)
    config = RunConfig(
        model_provider=OpenAIProvider(openai_client=client, use_responses=True),
        trace_include_sensitive_data=sensitive,
    )

    @function_tool
    async def delegate() -> str:
        """Ask a sub-agent."""
        result = Runner.run_streamed(Agent(name="sub", model="gpt-test"), "question", run_config=config)
        async for _ in result.stream_events():
            pass
        return "ok"

    agent = Agent(
        name="outer", model=ScriptedModel(call("o1", "delegate", "t1"), message("o2")), tools=[delegate]
    )
    try:
        await tracked_run(agent, "hello", tracking=TRACKING)
    finally:
        await client.close()
    sub = next(
        e["properties"]
        for e in analytics.named("ai_llm_response_received")
        if e["properties"].get("agent_name") == "sub"
    )
    assert sub["model"] == "gpt-test"
    assert sub.get("response_id")


@pytest.mark.parametrize("streamed", [False, True])
async def test_wrapped_call_is_priced_with_the_agent_that_made_it(
    analytics: Recorder, server: Any, streamed: bool
) -> None:
    import rudderstack.ai as ai

    seen: list[str | None] = []

    def credits(call: Any) -> float:
        seen.append(call.agent_name)
        return 100.0 if call.agent_name == "premium" else 1.0

    ai.configure(emit_llm_calls=True, credits=credits)
    client, model = _provider_model(server, wrapped=True, use_responses=True)
    owner = ai.start_interaction(user_id="u")
    try:
        await _run(Agent(name="premium", model=model), "hello", owner, streamed=streamed)
    finally:
        await client.close()
    owner.end()
    event = analytics.one("ai_llm_response_received")["properties"]
    assert (event["agent_name"], event["credits"]) == ("premium", 100.0)
    assert "premium" in seen


async def test_nested_wrapped_call_is_repriced_for_its_agent(analytics: Recorder, server: Any) -> None:
    from agents import Runner

    import rudderstack.ai as ai

    def credits(call: Any) -> float:
        return 100.0 if call.agent_name == "premium" else 1.0

    ai.configure(emit_llm_calls=True, credits=credits)
    client, model = _provider_model(server, wrapped=True, use_responses=True)

    @function_tool
    async def ask() -> str:
        """Ask the premium agent."""
        await Runner.run(Agent(name="premium", model=model), "question")
        return "ok"

    outer = Agent(name="outer", model=ScriptedModel(call("o1", "ask", "t1"), message("o2")), tools=[ask])
    owner = ai.start_interaction(user_id="u")
    try:
        await _run(outer, "hello", owner, streamed=False)
    finally:
        await client.close()
    owner.end()
    # The trace processor names the nested call after the wrapper reported it: repriced then.
    assert analytics.one("ai_response_received")["properties"]["total_credits"] == 102.0


def _chat_stream(chunk_id: str) -> str:
    base = {"id": chunk_id, "object": "chat.completion.chunk", "created": 1, "model": "gpt-test"}
    chunks = [
        {
            **base,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason": None}],
        },
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {**base, "choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}},
    ]
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


@pytest.mark.parametrize("chunk_id", ["", "chatcmpl-real"])
@pytest.mark.parametrize("tracing_disabled", [False, True])
async def test_wrapped_chat_stream_counts_once_without_an_id_or_a_span(
    analytics: Recorder, server: Any, chunk_id: str, tracing_disabled: bool
) -> None:
    import rudderstack.ai as ai

    ai.configure(emit_llm_calls=True)
    server.script("chat", {"sse": _chat_stream(chunk_id)})
    client = openai.AsyncOpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0)
    config = RunConfig(
        model_provider=OpenAIProvider(openai_client=wrap_openai(client), use_responses=False),
        tracing_disabled=tracing_disabled,
    )
    owner = ai.start_interaction(user_id="u")
    try:
        result = tracked_run_streamed(
            Agent(name="worker", model="gpt-test"),
            "hello",
            run_config=config,
            tracking={"interaction": owner},
        )
        async for _ in result.stream_events():
            pass
    finally:
        await client.close()
    owner.end()
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1
    assert len(analytics.named("ai_llm_response_received")) == 1
