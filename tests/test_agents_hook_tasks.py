"""Lifecycle hooks' independent provider models keep their client's ownership and capture policy."""

import asyncio
import contextvars
import functools
from contextlib import nullcontext

import pytest
from agents import Agent, ModelSettings, set_tracing_disabled
from agents.lifecycle import AgentHooksBase, RunHooksBase
from agents.models.interface import ModelTracing

import rudderstack.ai as ai
from rudderstack.ai.openai_agents import tracked_run, tracked_run_sync
from test_openai_agents import ScriptedModel, _provider_model, call, message, tool
from test_openai_agents import tracing as tracing


@pytest.mark.parametrize("execution", ["task"])
@pytest.mark.parametrize("sync_hook", [False])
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
async def test_hook_provider_models_in_task(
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
    execution,
    sync_hook,
):
    ai.configure(emit_llm_calls=True, emit_spans=emit_spans)
    set_tracing_disabled(not agents_tracing)
    outer_capture, target_capture = capture
    owner = ai.start_interaction(user_id="owner", capture_content=outer_capture)
    other = make_client()
    target = ai.start_interaction(user_id="private", capture_content=target_capture, analytics=other.client)
    client, model = _provider_model(server, wrapped=True, use_responses=responses)
    called = False
    pending = []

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

            async def independent():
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

            if execution == "fire_and_forget":
                pending.append(asyncio.create_task(independent()))
            elif execution == "gather":
                await asyncio.gather(independent())
            elif execution in ("to_thread", "executor", "executor_context"):

                def work():
                    async def request():
                        try:
                            await independent()
                        finally:
                            await client.close()

                    asyncio.run(request())

                if execution == "to_thread":
                    await asyncio.to_thread(work)
                else:
                    callback = (
                        functools.partial(contextvars.copy_context().run, work)
                        if execution == "executor_context"
                        else work
                    )
                    await asyncio.get_running_loop().run_in_executor(None, callback)
            else:
                await asyncio.create_task(independent())

    method = f"on_agent_{phase}" if not agent_hooks and phase in ("start", "end") else f"on_{phase}"
    if sync_hook:

        def callback(self, *args, **kwargs):
            return self.provider_call(*args, **kwargs)

        setattr(Hook, method, callback)
    else:
        setattr(Hook, method, Hook.provider_call)
    hooks = Hook()

    class RunModel(ScriptedModel):
        async def get_response(self, *args, **kwargs):
            if pending:
                await asyncio.gather(*pending)
                pending.clear()
            return await super().get_response(*args, **kwargs)

    specialist = Agent(
        name="orders",
        hooks=hooks if agent_hooks else None,
        model=RunModel(call("tool-response", "lookup", "tool-call"), message("own-model")),
        tools=[tool("lookup")],
    )
    agent = Agent(
        name="triage",
        hooks=hooks if agent_hooks else None,
        model=RunModel(call("handoff-response", "transfer_to_orders", "handoff-call")),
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
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending))
                    pending.clear()
                loop.run_until_complete(client.close())
                loop.close()
                asyncio.set_event_loop(None)

        await asyncio.to_thread(work)
    else:
        try:
            await tracked_run(agent, "hello", **run_kwargs)
            if pending:
                await asyncio.gather(*pending)
                pending.clear()
        finally:
            await client.close()
    if pending:
        await asyncio.gather(*pending)
    assert called
    owner.end()
    target.end()
    expected = ([3, 0] if execution == "executor" else [4, 0]) if scope == "none" else [3, 1]
    summaries = [
        next(
            event["properties"]
            for event in recorder.named("ai_response_received")
            if event["properties"]["interaction_id"] == interaction.id
        )
        for recorder, interaction in ((analytics, owner), (other, target))
    ]
    counts = [summary["llm_call_count"] for summary in summaries]
    assert counts == expected
    destination, captures = (analytics, outer_capture) if scope == "none" else (other, target_capture)
    wrong = other if scope == "none" else analytics
    assert "private-hook-model-request" not in str(wrong.events)
    calls = [
        event
        for event in destination.named("ai_llm_response_received")
        if event["properties"]["interaction_id"] == (owner.id if scope == "none" else target.id)
    ]
    if execution == "executor" and scope == "none":
        standalone = [
            event
            for event in analytics.named("ai_response_received")
            if event["properties"]["interaction_id"] != owner.id
        ]
        assert len(standalone) == 1
        assert standalone[0]["properties"]["llm_call_count"] == 1
    assert len(calls) == expected[0 if scope == "none" else 1]
    assert ("private-hook-model-request" in str(destination.events)) is (captures and expected != [3, 0])
    assert not analytics.invalid() and not other.invalid()


@pytest.mark.parametrize(
    "execution", ["fire_and_forget", "gather", "to_thread", "executor", "executor_context"]
)
@pytest.mark.parametrize("sync_hook", [False, True])
@pytest.mark.parametrize("scope", ["join", "activate", "none"])
@pytest.mark.parametrize("capture", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize(
    "phase", ["llm_start", "llm_end", "start", "end", "handoff", "tool_start", "tool_end"]
)
@pytest.mark.parametrize("agent_hooks", [False, True])
@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("responses", [False, True])
async def test_hook_provider_execution_siblings(
    analytics,
    make_client,
    server,
    responses,
    streamed,
    agent_hooks,
    phase,
    capture,
    scope,
    execution,
    sync_hook,
):
    await test_hook_provider_models_in_task(
        analytics,
        make_client,
        server,
        responses,
        streamed,
        True,
        True,
        agent_hooks,
        phase,
        capture,
        scope,
        False,
        execution,
        sync_hook,
    )


@pytest.mark.parametrize("phase", ["start", "end", "llm_start", "llm_end"])
@pytest.mark.parametrize("agent_hooks", [False, True])
@pytest.mark.parametrize("tracked", [False, True])
@pytest.mark.parametrize("responses", [False, True])
@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("agents_tracing", [False, True])
async def test_nested_runner_inside_hook(
    analytics, make_client, server, agent_hooks, tracked, responses, streamed, agents_tracing, phase
):
    from agents import Runner

    from rudderstack.ai.openai_agents import tracked_run_streamed

    ai.configure(emit_llm_calls=True, emit_spans=True)
    set_tracing_disabled(not agents_tracing)
    owner = ai.start_interaction(user_id="owner", capture_content=False)
    other = make_client()
    target = ai.start_interaction(user_id="private", capture_content=True, analytics=other.client)
    client, provider = _provider_model(server, wrapped=True, use_responses=responses)

    class NestedModel(ScriptedModel):
        async def get_response(self, *args, **kwargs):
            with ai.join_interaction(target.id):
                return await provider.get_response(
                    system_instructions=None,
                    input="nested-run-model-request",
                    model_settings=ModelSettings(),
                    tools=[],
                    output_schema=None,
                    handoffs=[],
                    tracing=ModelTracing.ENABLED if agents_tracing else ModelTracing.DISABLED,
                )

        async def stream_response(self, *args, **kwargs):
            with ai.join_interaction(target.id):
                async for event in provider.stream_response(
                    system_instructions=None,
                    input="nested-run-model-request",
                    model_settings=ModelSettings(),
                    tools=[],
                    output_schema=None,
                    handoffs=[],
                    tracing=ModelTracing.ENABLED if agents_tracing else ModelTracing.DISABLED,
                ):
                    yield event

    class Hook(AgentHooksBase if agent_hooks else RunHooksBase):
        async def nested(self, *args):
            agent = Agent(name="nested", model=NestedModel(message("nested-result")))
            if streamed:
                result = (tracked_run_streamed if tracked else Runner.run_streamed)(agent, "nested")
                async for _ in result.stream_events():
                    pass
            else:
                result = await (tracked_run if tracked else Runner.run)(agent, "nested")
            assert isinstance(result.final_output, str) and result.final_output

    method = f"on_agent_{phase}" if not agent_hooks and phase in ("start", "end") else f"on_{phase}"
    setattr(Hook, method, Hook.nested)
    hook = Hook()
    try:
        result = await tracked_run(
            Agent(
                name="outer",
                model=ScriptedModel(message("outer-result")),
                hooks=hook if agent_hooks else None,
            ),
            "outer",
            tracking={"interaction": owner},
            hooks=None if agent_hooks else hook,
        )
    finally:
        await client.close()
    assert result.final_output == "done"
    owner.end()
    target.end()
    assert [
        recorder.one("ai_response_received")["properties"]["llm_call_count"]
        for recorder in (analytics, other)
    ] == [2, 0]
    assert "nested-run-model-request" not in str(analytics.events + other.events)
    assert not analytics.invalid() and not other.invalid()


@pytest.mark.parametrize("agent_hooks", [False, True])
@pytest.mark.parametrize("sync_hook", [False, True])
@pytest.mark.parametrize("failure", ["none", "error", "cancel"])
async def test_hook_context_resets_after_callback(analytics, agent_hooks, sync_hook, failure):
    import rudderstack.ai.openai_agents as integration

    seen = []

    async def child():
        seen.append(integration._hook_execution.get())
        if failure == "error":
            raise RuntimeError("hook failed")
        if failure == "cancel":
            raise asyncio.CancelledError

    class Hook(AgentHooksBase if agent_hooks else RunHooksBase):
        def callback(self, *args):
            seen.append(integration._hook_execution.get())
            return asyncio.create_task(child())

    async def callback(self, *args):
        await self.callback(*args)

    Hook.on_llm_start = Hook.callback if sync_hook else callback
    hook = Hook()
    integration.register_openai_agents_tracing()
    integration.register_openai_agents_tracing()
    assert not integration._hook_execution.get()
    if failure == "none":
        await hook.on_llm_start(None, None, None, [])
    else:
        with pytest.raises(RuntimeError if failure == "error" else asyncio.CancelledError):
            await hook.on_llm_start(None, None, None, [])
    assert seen == [True, True]
    assert not integration._hook_execution.get()

    # The synchronous callback returning None is also invoked under the mark.
    def finish(self, *args):
        assert integration._hook_execution.get()

    Hook.on_llm_end = finish
    await hook.on_llm_end(None, None, None)
    assert not integration._hook_execution.get()
