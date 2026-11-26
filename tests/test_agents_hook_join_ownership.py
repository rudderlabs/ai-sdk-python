"""Model calls of work a hook starts follow the ambient join, not the tracked run (Node parity)."""

import asyncio
from contextlib import nullcontext

import pytest
from agents import Agent, Runner
from agents.lifecycle import RunHooksBase

import rudderstack.ai as ai
from rudderstack.ai.openai_agents import tracked_run
from test_openai_agents import ScriptedModel, _provider_model, message
from test_openai_agents import tracing as tracing


@pytest.mark.parametrize("scope", ["join", "none"])
@pytest.mark.parametrize("streamed", [False, True])
async def test_nested_runner_in_hook_follows_the_ambient_join(
    analytics, make_client, server, scope, streamed
):
    ai.configure(emit_llm_calls=True, emit_spans=True)
    owner = ai.start_interaction(user_id="owner", capture_content=False)
    other = make_client()
    target = ai.start_interaction(user_id="joined", capture_content=True, analytics=other.client)

    client, provider = _provider_model(server, wrapped=False, use_responses=True)

    class Hook(RunHooksBase):
        async def on_llm_start(self, *args):
            nested = Agent(name="nested", model=provider)
            with ai.join_interaction(target.id) if scope == "join" else nullcontext():
                if streamed:
                    result = Runner.run_streamed(nested, "nested-private-input")
                    async for _ in result.stream_events():
                        pass
                else:
                    await Runner.run(nested, "nested-private-input")

    outer = Agent(name="outer", model=ScriptedModel(message("outer-r")))

    async def run() -> None:
        await tracked_run(outer, "hello", tracking={"interaction": owner}, hooks=Hook())

    try:
        await run()
    finally:
        await client.close()
    owner.end()
    target.end()
    counts = [r.one("ai_response_received")["properties"]["llm_call_count"] for r in (analytics, other)]
    # Without a join the nested run belongs to the outer run; inside one it belongs to the join alone.
    assert counts == ([1, 1] if scope == "join" else [2, 0])
    joined_text = str(other.events)
    assert ("nested-private-input" in joined_text) is (scope == "join")
    assert "nested-private-input" not in str(analytics.events)


@pytest.mark.parametrize("scope", ["join", "none"])
@pytest.mark.parametrize("streamed", [False, True])
async def test_late_hook_model_call_is_recorded_after_the_run_finished(
    analytics, make_client, server, scope, streamed
):
    import httpx
    import openai
    from agents import ModelSettings
    from agents.models.interface import ModelTracing
    from agents.models.openai_provider import OpenAIProvider

    ai.configure(emit_llm_calls=True, emit_spans=True)
    owner = ai.start_interaction(user_id="owner", capture_content=False)
    other = make_client()
    target = ai.start_interaction(user_id="joined", capture_content=True, analytics=other.client)
    gate = asyncio.Event()

    async def hold(request: httpx.Request) -> None:
        await gate.wait()

    client = openai.AsyncOpenAI(
        api_key="test",
        base_url=f"{server.url}/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(event_hooks={"request": [hold]}),
    )
    model = OpenAIProvider(openai_client=client, use_responses=True).get_model("gpt-test")
    pending: list[asyncio.Task[None]] = []

    async def late_call() -> None:
        kwargs = {
            "system_instructions": None,
            "input": "late-hook-request",
            "model_settings": ModelSettings(),
            "tools": [],
            "output_schema": None,
            "handoffs": [],
            "tracing": ModelTracing.ENABLED,
        }
        if streamed:
            async for _ in model.stream_response(**kwargs):
                pass
        else:
            await model.get_response(**kwargs)

    class Hook(RunHooksBase):
        async def on_llm_start(self, *args):
            with ai.join_interaction(target.id) if scope == "join" else nullcontext():
                pending.append(asyncio.create_task(late_call()))

    outer = Agent(name="outer", model=ScriptedModel(message("outer-r")))
    try:
        await tracked_run(outer, "hello", tracking={"interaction": owner}, hooks=Hook())
        await asyncio.sleep(0.05)  # the hook's call is in flight when the run returns
        gate.set()
        await asyncio.gather(*pending)
        await client.close()
    finally:
        gate.set()
    owner.end()
    target.end()
    counts = [r.one("ai_response_received")["properties"]["llm_call_count"] for r in (analytics, other)]
    assert counts == ([1, 1] if scope == "join" else [2, 0])
    assert ("late-hook-request" in str(other.events)) is (scope == "join")
    assert "late-hook-request" not in str(analytics.events)


@pytest.mark.parametrize("where", ["tool", "guardrail"])
@pytest.mark.parametrize("streamed", [False, True])
async def test_wrapped_provider_call_in_a_tool_or_guardrail_belongs_to_the_join(
    analytics, make_client, server, where, streamed
):
    from agents import (
        GuardrailFunctionOutput,
        InputGuardrail,
        ModelSettings,
        function_tool,
    )
    from agents.models.interface import ModelTracing

    from test_openai_agents import call

    ai.configure(emit_llm_calls=True, emit_spans=True)
    owner = ai.start_interaction(user_id="owner", capture_content=False)
    other = make_client()
    target = ai.start_interaction(user_id="joined", capture_content=True, analytics=other.client)
    client, provider = _provider_model(server, wrapped=True, use_responses=True)

    async def direct_call() -> None:
        kwargs = {
            "system_instructions": None,
            "input": "direct-private-request",
            "model_settings": ModelSettings(),
            "tools": [],
            "output_schema": None,
            "handoffs": [],
            "tracing": ModelTracing.ENABLED,
        }
        with ai.join_interaction(target.id):
            if streamed:
                async for _ in provider.stream_response(**kwargs):
                    pass
            else:
                await provider.get_response(**kwargs)

    @function_tool
    async def lookup() -> str:
        """Look something up."""
        await direct_call()
        return "ok"

    async def guard(context, agent, value):
        await direct_call()
        return GuardrailFunctionOutput(output_info=None, tripwire_triggered=False)

    if where == "tool":
        agent = Agent(
            name="outer",
            model=ScriptedModel(call("r1", "lookup", "c1"), message("r2")),
            tools=[lookup],
        )
        expected = [2, 1]
    else:
        agent = Agent(
            name="outer",
            model=ScriptedModel(message("r1")),
            input_guardrails=[InputGuardrail(guardrail_function=guard, run_in_parallel=False)],
        )
        expected = [1, 1]
    try:
        await tracked_run(agent, "hello", tracking={"interaction": owner})
    finally:
        await client.close()
    owner.end()
    target.end()
    counts = [r.one("ai_response_received")["properties"]["llm_call_count"] for r in (analytics, other)]
    assert counts == expected
    assert "direct-private-request" in str(other.events)
    assert "direct-private-request" not in str(analytics.events)


@pytest.mark.parametrize("where", ["tool", "guardrail"])
@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("emit_spans", [False, True])
async def test_direct_provider_call_in_a_tool_or_guardrail_is_counted_and_traced_in_the_join(
    analytics, make_client, server, where, wrapped, emit_spans
):
    """Its call and its Agents span go to the join, never through the run's capture-on client."""
    from agents import GuardrailFunctionOutput, InputGuardrail, ModelSettings, function_tool
    from agents.models.interface import ModelTracing

    from test_openai_agents import call

    ai.configure(emit_llm_calls=True, emit_spans=emit_spans)
    owner = ai.start_interaction(user_id="owner", capture_content=True)
    other = make_client()
    target = ai.start_interaction(user_id="joined", capture_content=False, analytics=other.client)
    client, provider = _provider_model(server, wrapped=wrapped, use_responses=True)

    async def direct_call() -> None:
        kwargs = {
            "system_instructions": None,
            "input": "direct-private-request",
            "model_settings": ModelSettings(),
            "tools": [],
            "output_schema": None,
            "handoffs": [],
            "tracing": ModelTracing.ENABLED,
        }
        with ai.join_interaction(target.id):
            await provider.get_response(**kwargs)

    @function_tool
    async def lookup() -> str:
        """Look something up."""
        await direct_call()
        return "ok"

    async def guard(context, agent, value):
        await direct_call()
        return GuardrailFunctionOutput(output_info=None, tripwire_triggered=False)

    if where == "tool":
        agent = Agent(
            name="outer", model=ScriptedModel(call("r1", "lookup", "c1"), message("r2")), tools=[lookup]
        )
    else:
        agent = Agent(
            name="outer",
            model=ScriptedModel(message("r1")),
            input_guardrails=[InputGuardrail(guardrail_function=guard, run_in_parallel=False)],
        )
    try:
        await tracked_run(agent, "hello", tracking={"interaction": owner})
    finally:
        await client.close()
    owner.end()
    target.end()
    counts = [r.one("ai_response_received")["properties"]["llm_call_count"] for r in (analytics, other)]
    assert counts == ([2, 1] if where == "tool" else [1, 1])
    assert "direct-private-request" not in str(analytics.events + other.events)

    def chat_spans(recorder):
        return [
            e
            for e in recorder.named("ai_otel_span")
            if (e["properties"].get("gen_ai") or {}).get("operation_name") == "chat"
        ]

    # The outer agent's scripted model opens no model span: the one chat span is the direct call's.
    assert [len(chat_spans(r)) for r in (analytics, other)] == ([0, 1] if emit_spans else [0, 0])


@pytest.mark.parametrize("where", ["tool", "guardrail"])
@pytest.mark.parametrize("wrapped", [False, True], ids=["unwrapped", "wrapped"])
@pytest.mark.parametrize("streamed", [False, True], ids=["run", "streamed"])
@pytest.mark.parametrize("emit_spans", [False, True], ids=["spans_off", "spans_on"])
async def test_plain_run_in_a_tool_or_guardrail_belongs_to_the_join_it_starts_in(
    analytics, make_client, server, where, wrapped, streamed, emit_spans
):
    """Its call, policy, client and spans are the join's; the run's own calls stay the run's."""
    from agents import GuardrailFunctionOutput, InputGuardrail, function_tool

    from test_openai_agents import call

    ai.configure(emit_llm_calls=True, emit_spans=emit_spans)
    owner = ai.start_interaction(user_id="owner", capture_content=True)
    other = make_client()
    target = ai.start_interaction(user_id="joined", capture_content=False, analytics=other.client)
    client, provider = _provider_model(server, wrapped=wrapped, use_responses=True)

    async def sub_run() -> None:
        sub = Agent(name="sub", model=provider)
        with ai.join_interaction(target.id):
            if streamed:
                result = Runner.run_streamed(sub, "sub-private-input")
                async for _ in result.stream_events():
                    pass
            else:
                await Runner.run(sub, "sub-private-input")

    @function_tool
    async def lookup() -> str:
        """Ask a sub-agent."""
        await sub_run()
        return "ok"

    async def guard(context, agent, value):
        await sub_run()
        return GuardrailFunctionOutput(output_info=None, tripwire_triggered=False)

    if where == "tool":
        agent = Agent(
            name="outer", model=ScriptedModel(call("r1", "lookup", "c1"), message("r2")), tools=[lookup]
        )
    else:
        agent = Agent(
            name="outer",
            model=ScriptedModel(message("r1")),
            input_guardrails=[InputGuardrail(guardrail_function=guard, run_in_parallel=False)],
        )
    try:
        await tracked_run(agent, "outer-private-input", tracking={"interaction": owner})
    finally:
        await client.close()
    owner.end()
    target.end()
    own_calls = 2 if where == "tool" else 1
    counts = [r.one("ai_response_received")["properties"]["llm_call_count"] for r in (analytics, other)]
    assert counts == [own_calls, 1]
    # Nothing of the sub-run reaches the run's capture-on client; the join's policy keeps its content out.
    assert {e["properties"].get("interaction_id") for e in analytics.events} == {owner.id}
    assert {e["properties"].get("interaction_id") for e in other.events} == {target.id}
    assert "sub-private-input" not in str(analytics.events + other.events)
    [sub_call] = other.named("ai_llm_response_received")
    assert "input_messages" not in sub_call["properties"] and "output_text" not in sub_call["properties"]
    # The run's own model calls stay on its interaction, with their content.
    run_calls = analytics.named("ai_llm_response_received")
    assert len(run_calls) == own_calls
    assert all("outer-private-input" in str(e["properties"]["input_messages"]) for e in run_calls)

    def span_names(recorder):
        return sorted(e["properties"]["span_name"] for e in recorder.named("ai_otel_span"))

    if emit_spans:
        assert "sub" not in span_names(analytics)
        assert "sub" in span_names(other)
        chats = [
            [e for e in r.named("ai_otel_span") if e["properties"]["gen_ai"]["operation_name"] == "chat"]
            for r in (analytics, other)
        ]
        assert [len(c) for c in chats] == [0, 1]
    else:
        assert span_names(analytics) == span_names(other) == []


@pytest.mark.parametrize("scope", ["join", "activate"])
@pytest.mark.parametrize("where", ["tool", "guardrail", "parallel_guardrail"])
@pytest.mark.parametrize("streamed", [False, True], ids=["run", "streamed"])
@pytest.mark.parametrize("tracing_off", ["global", "sub_run"])
async def test_plain_run_in_a_tool_or_guardrail_follows_the_join_with_agents_tracing_off(
    analytics, make_client, server, scope, where, streamed, tracing_off
):
    """With no span to place it, its wrapped call counts in the join or activated scope, not the run."""
    from agents import GuardrailFunctionOutput, InputGuardrail, RunConfig, function_tool, set_tracing_disabled

    from test_openai_agents import call

    ai.configure(emit_llm_calls=True)
    owner = ai.start_interaction(user_id="owner", capture_content=True)
    other = make_client()
    target = ai.start_interaction(user_id="joined", capture_content=False, analytics=other.client)
    client, provider = _provider_model(server, wrapped=True, use_responses=True)
    parallel = where == "parallel_guardrail"
    in_flight, release = asyncio.Event(), asyncio.Event()
    if not parallel:
        release.set()
    config = {"run_config": RunConfig(tracing_disabled=True)} if tracing_off == "sub_run" else {}

    class Gated(ScriptedModel):
        """Holds the run's own call in flight until the guardrail's sub-run is done."""

        async def get_response(self, *args, **kwargs):
            in_flight.set()
            await asyncio.wait_for(release.wait(), 5)
            return await super().get_response(*args, **kwargs)

    async def sub_run() -> None:
        sub = Agent(name="sub", model=provider)
        with ai.join_interaction(target.id) if scope == "join" else target.activate():
            if streamed:
                result = Runner.run_streamed(sub, "sub-private-input", **config)
                async for _ in result.stream_events():
                    pass
            else:
                await Runner.run(sub, "sub-private-input", **config)

    @function_tool
    async def lookup() -> str:
        """Ask a sub-agent."""
        await sub_run()
        return "ok"

    async def guard(context, agent, value):
        if parallel:
            await asyncio.wait_for(in_flight.wait(), 5)
        await sub_run()
        release.set()
        return GuardrailFunctionOutput(output_info=None, tripwire_triggered=False)

    if where == "tool":
        agent = Agent(name="outer", model=Gated(call("r1", "lookup", "c1"), message("r2")), tools=[lookup])
    else:
        agent = Agent(
            name="outer",
            model=Gated(message("r1")),
            input_guardrails=[InputGuardrail(guardrail_function=guard, run_in_parallel=parallel)],
        )
    set_tracing_disabled(tracing_off == "global")
    try:
        await tracked_run(agent, "outer-private-input", tracking={"interaction": owner})
    finally:
        set_tracing_disabled(False)
        await client.close()
    owner.end()
    target.end()
    own_calls = 2 if where == "tool" else 1
    counts = [r.one("ai_response_received")["properties"]["llm_call_count"] for r in (analytics, other)]
    assert counts == [own_calls, 1]
    assert {e["properties"].get("interaction_id") for e in analytics.events} == {owner.id}
    assert "sub-private-input" not in str(analytics.events + other.events)
    # The run's own calls keep their count, agent and content.
    run_calls = analytics.named("ai_llm_response_received")
    assert [e["properties"]["agent_name"] for e in run_calls] == ["outer"] * own_calls
    assert all("outer-private-input" in str(e["properties"]["input_messages"]) for e in run_calls)
