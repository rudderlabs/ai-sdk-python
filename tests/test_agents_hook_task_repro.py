"""An awaited background helper in an ordinary Agents lifecycle callback."""

import asyncio

import pytest
from agents import Agent, ModelSettings, RunHooks, set_tracing_disabled
from agents.models.interface import ModelTracing

import rudderstack.ai as ai
from rudderstack.ai.openai_agents import tracked_run
from test_openai_agents import ScriptedModel, _provider_model, message
from test_openai_agents import tracing as tracing


async def private_request(model, target, scope):
    with ai.join_interaction(target.id) if scope == "join" else target.activate():
        return await model.get_response(
            system_instructions=None,
            input="tenant-B-private-question",
            model_settings=ModelSettings(),
            tools=[],
            output_schema=None,
            handoffs=[],
            tracing=ModelTracing.ENABLED,
        )


@pytest.mark.parametrize("scope", ["join", "activate"])
async def test_hook_task_routes_to_its_tenant(analytics, make_client, server, scope):
    ai.configure(emit_llm_calls=True, emit_spans=True)
    ai.register_price("gpt-test", input_per_mtok=1, output_per_mtok=2)
    set_tracing_disabled(False)
    owner = ai.start_interaction(user_id="tenant-A", capture_content=True)
    other = make_client()
    target = ai.start_interaction(user_id="tenant-B", capture_content=False, analytics=other.client)
    client, model = _provider_model(server, wrapped=True, use_responses=False)

    class Hooks(RunHooks):
        async def on_llm_start(self, *args):
            await asyncio.create_task(private_request(model, target, scope))

    try:
        result = await tracked_run(
            Agent(name="ordinary-agent", model=ScriptedModel(message("ordinary-return"))),
            "ordinary-input",
            tracking={"interaction": owner},
            hooks=Hooks(),
        )
    finally:
        await client.close()
    owner.end()
    target.end()
    summary = [r.one("ai_response_received")["properties"] for r in (analytics, other)]
    observed = {
        "calls": [p["llm_call_count"] for p in summary],
        "input_tokens": [p.get("total_input_tokens") for p in summary],
        "output_tokens": [p.get("total_output_tokens") for p in summary],
        "cost": [p.get("total_cost_usd") for p in summary],
        "outcome": [p.get("response_status") for p in summary],
        "owner_has_private_question": "tenant-B-private-question" in str(analytics.events),
        "target_has_private_question": "tenant-B-private-question" in str(other.events),
        "application_return": result.final_output,
    }
    print(observed)
    assert result.final_output == "done"
    assert observed["calls"] == [1, 1], observed
    assert not observed["owner_has_private_question"], observed
