import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from opentelemetry.sdk.trace import TracerProvider

import rudderstack.ai as ai
from rudderstack.ai.tracing import create_span_processor

IDENTITY = {
    "interaction_id": "shared",
    "user_id": "shared-user",
    "anonymous_id": "shared-anonymous",
    "conversation_id": "shared-conversation",
}


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("role", ["model", "tool"])
@pytest.mark.parametrize("other_state", ["open", "paused"])
@pytest.mark.parametrize("explicit_id", [False, True])
@pytest.mark.parametrize("worker", ["thread", "task"])
@pytest.mark.parametrize("scope", ["with", "async-with"])
async def test_ended_context_cannot_reach_live_tenant(
    analytics, make_client, processor, emit_spans, role, other_state, explicit_id, worker, scope
):
    ai.configure(
        emit_spans=emit_spans,
        emit_llm_calls=True,
        capture_content=True,
        redact=False,
        event_rules={
            "tools": {
                "private": {
                    "event": "private_tool",
                    "properties": lambda args, result: {"input": args["input"], "output": result},
                }
            }
        },
    )
    ca, cb = make_client(), make_client()
    provider = TracerProvider()
    provider.add_span_processor(
        create_span_processor(analytics.client, processor=processor, product_events=True)
    )
    ready, release = Event(), Event()
    task_ready, task_release = asyncio.Event(), asyncio.Event()
    other = None
    interaction = ai.ai_interaction(**IDENTITY, analytics=ca.client)

    def emit():
        # The worker retained the actual ended object, not merely the four public IDs.
        assert ai.current_interaction() is owner
        assert owner.ended
        attributes = (
            {
                "openinference.span.kind": "LLM",
                "gen_ai.request.model": "mock",
                "gen_ai.prompt.0.content": "ENDED_PRIVATE_INPUT",
                "gen_ai.completion.0.content": "ENDED_PRIVATE_OUTPUT",
            }
            if role == "model"
            else {
                "openinference.span.kind": "TOOL",
                "gen_ai.tool.name": "private",
                "gen_ai.tool.call.arguments": json.dumps({"input": "ENDED_PRIVATE_INPUT"}),
                "gen_ai.tool.call.result": "ENDED_PRIVATE_OUTPUT",
            }
        )
        if explicit_id:
            attributes["rudderstack.interaction_id"] = IDENTITY["interaction_id"]
        provider.get_tracer("ended-context").start_span("ended private work", attributes=attributes).end()

    def thread_work():
        ready.set()
        assert release.wait(5)
        emit()

    async def task_work():
        task_ready.set()
        await task_release.wait()
        emit()

    async def start_worker(pool):
        if worker == "thread":
            pending = pool.submit(ai.propagate(thread_work))
            assert await asyncio.to_thread(ready.wait, 5)
        else:
            pending = asyncio.create_task(task_work())
            await asyncio.wait_for(task_ready.wait(), 5)
        return pending

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            try:
                if scope == "with":
                    with interaction as owner:
                        pending = await start_worker(pool)
                else:
                    async with interaction as owner:
                        pending = await start_worker(pool)
                assert owner.ended
                other = ai.start_interaction(**IDENTITY, analytics=cb.client)
                if other_state == "paused":
                    other.pause()
                before = json.dumps(cb.events)
                release.set()
                task_release.set()
                if worker == "thread":
                    await asyncio.wait_for(asyncio.wrap_future(pending), 5)
                else:
                    await asyncio.wait_for(pending, 5)
                assert provider.force_flush()
                assert json.dumps(cb.events) == before
                assert other.paused == (other_state == "paused")
                other.end()
                assert provider.force_flush()
                for client in (ca, cb):
                    assert not client.named("ai_llm_response_received")
                    assert not client.named("private_tool")
                    assert "ENDED_PRIVATE" not in json.dumps(client.events)
                response = cb.named("ai_response_received")[-1]["properties"]
                assert response["llm_call_count"] == 0
                assert response["tool_call_count"] == 0
            finally:
                release.set()
                task_release.set()
    finally:
        if other is not None:
            other.end()
        provider.shutdown()
