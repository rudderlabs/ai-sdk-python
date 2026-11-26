"""Lifecycle hooks' independent provider models keep their client's ownership and capture policy."""

import asyncio
from contextlib import nullcontext

import pytest
from agents import Agent, ModelSettings, set_tracing_disabled
from agents.lifecycle import AgentHooksBase, RunHooksBase
from agents.models.interface import ModelTracing

import rudderstack.ai as ai
from rudderstack.ai.openai_agents import tracked_run, tracked_run_sync
from test_openai_agents import ScriptedModel, _provider_model, call, message, tool
from test_openai_agents import tracing as tracing


@pytest.mark.filterwarnings("ignore:.*get_event_loop_policy.*is deprecated:DeprecationWarning")
@pytest.mark.parametrize("sync_run", [False, True])
@pytest.mark.parametrize("scope", ["join", "activate", "none"])
@pytest.mark.parametrize("capture", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize(
    "phase", ["llm_start", "llm_end", "start", "end", "handoff", "tool_start", "tool_end"]
)
@pytest.mark.parametrize("agent_hooks", [False, True])
@pytest.mark.parametrize("agents_tracing", [False, True])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("responses", [False, True])
async def test_hook_provider_models(
    analytics,
    make_client,
    server,
    responses,
    streamed,
    emit_spans,
    agents_tracing,
    agent_hooks,
    phase,
    capture,
    scope,
    sync_run,
):
    ai.configure(emit_llm_calls=True, emit_spans=emit_spans)
    set_tracing_disabled(not agents_tracing)
    outer_capture, target_capture = capture
    owner = ai.start_interaction(user_id="owner", capture_content=outer_capture)
    other = make_client()
    target = ai.start_interaction(user_id="private", capture_content=target_capture, analytics=other.client)
    client, model = _provider_model(server, wrapped=True, use_responses=responses)
    called = False

    class Hook(AgentHooksBase if agent_hooks else RunHooksBase):
        async def provider_call(self, *args, **kwargs):
            nonlocal called
            if called:
                return
            called = True
            context = (
                ai.join_interaction(target.id)
                if scope == "join"
                else (target.activate() if scope == "activate" else nullcontext())
            )
            with context:
                kwargs = {
                    "system_instructions": None,
                    "input": "private-hook-model-request",
                    "model_settings": ModelSettings(),
                    "tools": [],
                    "output_schema": None,
                    "handoffs": [],
                    "tracing": ModelTracing.ENABLED if agents_tracing else ModelTracing.DISABLED,
                }
                if streamed:
                    async for _ in model.stream_response(**kwargs):
                        pass
                else:
                    await model.get_response(**kwargs)

    method = f"on_agent_{phase}" if not agent_hooks and phase in ("start", "end") else f"on_{phase}"
    setattr(Hook, method, Hook.provider_call)
    hooks = Hook()
    specialist = Agent(
        name="orders",
        hooks=hooks if agent_hooks else None,
        model=ScriptedModel(call("tool-response", "lookup", "tool-call"), message("own-model")),
        tools=[tool("lookup")],
    )
    agent = Agent(
        name="triage",
        hooks=hooks if agent_hooks else None,
        model=ScriptedModel(call("handoff-response", "transfer_to_orders", "handoff-call")),
        handoffs=[specialist],
    )
    run_kwargs = {"tracking": {"interaction": owner}, "hooks": None if agent_hooks else hooks}
    if sync_run:

        def work():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                tracked_run_sync(agent, "hello", **run_kwargs)
            finally:
                loop.run_until_complete(client.close())
                loop.close()
                asyncio.set_event_loop(None)

        await asyncio.to_thread(work)
    else:
        try:
            await tracked_run(agent, "hello", **run_kwargs)
        finally:
            await client.close()
    assert called
    owner.end()
    target.end()
    expected = [4, 0] if scope == "none" else [3, 1]
    counts = [r.one("ai_response_received")["properties"]["llm_call_count"] for r in (analytics, other)]
    assert counts == expected
    destination, captures = (analytics, outer_capture) if scope == "none" else (other, target_capture)
    wrong = other if scope == "none" else analytics
    assert "private-hook-model-request" not in str(wrong.events)
    calls = destination.named("ai_llm_response_received")
    assert len(calls) == expected[0 if scope == "none" else 1]
    assert ("private-hook-model-request" in str(destination.events)) is captures
    assert not analytics.invalid() and not other.invalid()
