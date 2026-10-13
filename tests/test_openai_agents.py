"""OpenAI Agents SDK orchestration over a wrapped OpenAI Responses client."""

from __future__ import annotations

from types import SimpleNamespace

import openai
import pytest
from agents import Agent, RunConfig, function_tool
from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
from agents.models.openai_responses import OpenAIResponsesModel

from conftest import assert_conforms
from rudderstack.ai import ai_context, ai_interaction
from rudderstack.ai.openai import wrap_openai
from rudderstack.ai.openai_agents import RudderStackRunHooks, run_agent, run_agent_streamed, run_agent_sync


def model(server):
    client = wrap_openai(
        openai.AsyncOpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0),
        stream_usage=True,
    )
    return OpenAIResponsesModel(model="gpt-4.1-mini", openai_client=client)


@function_tool
def get_weather(city: str) -> str:
    """Return deterministic weather."""
    return f"Sunny in {city}"


def test_sync_agent_run_reports_provider_fields_and_local_tool(analytics, server):
    agent = Agent(
        name="weather_agent",
        instructions="Use the tool, then answer.",
        model=model(server),
        tools=[get_weather],
    )
    with ai_context(user_id="user_42", conversation_id="conv_agents"):
        result = run_agent_sync(
            agent,
            "What is the weather in Paris?",
            interaction={"feature": "weather", "tool_breakdown": True},
        )

    assert str(result.final_output).startswith("Mock answer:")
    event = analytics.one("ai_response_received")
    assert_conforms(event)
    p = event["properties"]
    assert p["conversation_id"] == "conv_agents"
    assert p["primary_provider"] == "openai" and p["primary_model"] == "gpt-4.1-mini"
    assert p["llm_call_count"] == 2 and p["tool_call_count"] == 1
    assert p["total_input_tokens"] == 60 and p["total_output_tokens"] == 24
    assert p["total_cached_input_tokens"] == 16
    assert p["usage_breakdown"] == [
        {
            "agent_name": "weather_agent",
            "provider": "openai",
            "model": "gpt-4.1-mini",
            "call_count": 2,
            "input_tokens": 60,
            "output_tokens": 24,
            "total_tokens": 84,
            "cached_input_tokens": 16,
        }
    ]
    assert p["tool_breakdown"][0]["tool_name"] == "get_weather"
    assert p["tool_breakdown"][0]["call_count"] == 1
    assert p["tool_breakdown"][0]["error_count"] == 0
    assert event["context"]["wrapperLibrary"]["integration"] == "openai-agents"


@pytest.mark.asyncio
async def test_async_agent_run_returns_original_result(analytics, server):
    agent = Agent(name="answer_agent", instructions="Answer briefly.", model=model(server))
    result = await run_agent(agent, "Hello", interaction={"conversation_id": "conv_async"})
    assert result.final_output == "Mock answer: Hello"
    p = analytics.one("ai_response_received")["properties"]
    assert p["conversation_id"] == "conv_async" and p["llm_call_count"] == 1
    assert p["usage_breakdown"][0]["agent_name"] == "answer_agent"


def test_run_helper_rejects_competing_hooks():
    agent = SimpleNamespace()
    with pytest.raises(TypeError, match=r"owns Runner\.run_sync"):
        run_agent_sync(agent, "hello", hooks=RudderStackRunHooks())


def test_run_helper_disables_openai_agents_tracing_by_default(monkeypatch):
    seen: dict[str, object] = {}

    def fake_run_sync(*args, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(final_output="ok")

    monkeypatch.setattr("rudderstack.ai.openai_agents.Runner.run_sync", fake_run_sync)
    run_agent_sync(SimpleNamespace(), "hello")

    run_config = seen["run_config"]
    assert isinstance(run_config, RunConfig)
    assert run_config.tracing_disabled is True


def test_run_helper_preserves_explicit_run_config(monkeypatch):
    supplied = RunConfig(tracing_disabled=False, trace_include_sensitive_data=False)
    seen: dict[str, object] = {}

    def fake_run_sync(*args, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(final_output="ok")

    monkeypatch.setattr("rudderstack.ai.openai_agents.Runner.run_sync", fake_run_sync)
    run_agent_sync(SimpleNamespace(), "hello", run_config=supplied)

    assert seen["run_config"] is supplied


@pytest.mark.asyncio
async def test_streamed_agent_run_reports_usage_and_tools(analytics, server):
    agent = Agent(
        name="weather_agent",
        instructions="Use the tool, then answer.",
        model=model(server),
        tools=[get_weather],
    )

    with ai_context(user_id="user_42", conversation_id="conv_streamed_agents"):
        result = run_agent_streamed(
            agent,
            "What is the weather in Paris?",
            interaction={"feature": "weather", "tool_breakdown": True},
        )
        async for _event in result.stream_events():
            pass

    assert str(result.final_output).startswith("Mock answer:")
    event = analytics.one("ai_response_received")
    assert_conforms(event)
    p = event["properties"]
    assert p["conversation_id"] == "conv_streamed_agents"
    assert p["llm_call_count"] == 2 and p["tool_call_count"] == 1
    assert p["total_input_tokens"] == 60 and p["total_output_tokens"] == 24
    assert p["usage_breakdown"][0]["agent_name"] == "weather_agent"
    assert p["tool_breakdown"][0]["tool_name"] == "get_weather"


def test_chat_completions_agents_deduplicate_wrapped_provider_calls(analytics, server):
    client = wrap_openai(
        openai.AsyncOpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0),
        stream_usage=True,
    )
    agent = Agent(
        name="chat_agent",
        instructions="Use the tool, then answer.",
        model=OpenAIChatCompletionsModel(model="gpt-4.1-mini", openai_client=client),
        tools=[get_weather],
    )

    run_agent_sync(agent, "What is the weather in Paris?", interaction={"tool_breakdown": True})

    p = analytics.one("ai_response_received")["properties"]
    assert p["llm_call_count"] == 2
    assert p["total_input_tokens"] == 70 and p["total_output_tokens"] == 24
    assert p["tool_call_count"] == 1
    assert p["usage_breakdown"] == [
        {
            "agent_name": "chat_agent",
            "provider": "openai",
            "model": "gpt-4.1-mini",
            "call_count": 2,
            "input_tokens": 70,
            "output_tokens": 24,
            "total_tokens": 94,
            "cached_input_tokens": 16,
        }
    ]


def test_tool_context_id_and_arguments_reconcile_local_results(analytics):
    hook = RudderStackRunHooks()
    context = SimpleNamespace(
        tool_call_id="call_same_tool_1", tool_name="lookup", tool_arguments='{"city":"Paris"}'
    )
    agent = SimpleNamespace(name="agent")
    tool = SimpleNamespace(name="lookup")

    async def run_hooks():
        with ai_context(user_id="user_42"):
            with ai_interaction(tool_breakdown=True):
                await hook.on_tool_start(context, agent, tool)
                await hook.on_tool_end(context, agent, tool, "Sunny")

    import asyncio

    asyncio.run(run_hooks())
    p = analytics.one("ai_response_received")["properties"]
    assert p["tool_call_count"] == 1
    assert p["tool_breakdown"] == [{"tool_name": "lookup", "call_count": 1, "error_count": 0}]


def test_handled_tool_error_is_reported_as_failed(analytics):
    hook = RudderStackRunHooks()
    context = SimpleNamespace(
        tool_call_id="call_error", tool_name="lookup", tool_arguments='{"city":"Paris"}'
    )
    agent = SimpleNamespace(name="agent")
    tool = SimpleNamespace(name="lookup")

    async def run_hooks():
        with ai_context(user_id="user_42"):
            with ai_interaction(tool_breakdown=True):
                await hook.on_tool_start(context, agent, tool)
                await hook.on_tool_end(
                    context,
                    agent,
                    tool,
                    "An error occurred while running the tool. Please try again. Error: boom",
                )

    import asyncio

    asyncio.run(run_hooks())
    p = analytics.one("ai_response_received")["properties"]
    assert p["tool_breakdown"] == [{"tool_name": "lookup", "call_count": 1, "error_count": 1}]


def test_pending_tool_is_failed_when_run_raises(analytics, monkeypatch):
    hook_box: dict[str, RudderStackRunHooks] = {}

    def fake_run_sync(*args, **kwargs):
        hook = kwargs["hooks"]
        hook_box["hook"] = hook
        from rudderstack.ai import current_interaction

        interaction = current_interaction()
        assert interaction is not None
        interaction.record_tool_call(
            tool_call_ids=["call_pending"],
            tool_names=["lookup"],
            tool_args=[{"city": "Paris"}],
            agent_name="agent",
        )
        hook._tools[(1, 2, 3)].append("call_pending")
        raise RuntimeError("boom")

    monkeypatch.setattr("rudderstack.ai.openai_agents.Runner.run_sync", fake_run_sync)

    with pytest.raises(RuntimeError):
        run_agent_sync(SimpleNamespace(), "hello", interaction={"tool_breakdown": True})

    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "error"
    assert p["tool_breakdown"] == [{"tool_name": "lookup", "call_count": 1, "error_count": 1}]
