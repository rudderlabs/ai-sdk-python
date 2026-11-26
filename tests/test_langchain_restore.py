"""Saved LangChain callbacks retain accounting through repeated JSON restores and collection."""

import gc
import json
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

import rudderstack.ai as ai
from rudderstack.ai.langchain import RudderStackCallbackHandler
from test_join_framework_runs import _saved_config as saved_config


@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("repause", [False, True])
@pytest.mark.parametrize("keep_previous", [False, True])
@pytest.mark.parametrize("kind", ["chat", "stream", "tool", "chain", "achat", "astream"])
def test_restored_saved_config_after_original_collection(analytics, emit_spans, repause, keep_previous, kind):
    ai.configure(emit_spans=emit_spans, emit_llm_calls=True)
    original = ai.start_interaction(user_id="owner", conversation_id="conversation")
    handler = RudderStackCallbackHandler()
    with ThreadPoolExecutor(max_workers=1) as pool:
        config = pool.submit(saved_config, handler, original).result()
    restored = ai.start_interaction(resume=json.loads(json.dumps(original.pause())))
    previous_ref = weakref.ref(original)
    if not keep_previous:
        del original
        gc.collect()
        assert previous_ref() is None
    if repause:
        restored.pause()
    model = FakeListChatModel(responses=["done"])
    if kind == "chat":
        assert model.invoke("late", config).content == "done"
    elif kind == "stream":
        assert "".join(chunk.content for chunk in model.stream("late", config)) == "done"
    elif kind == "tool":
        from langchain_core.tools import tool

        @tool
        def echo(text: str) -> str:
            """Echo the argument."""
            return text

        assert echo.invoke({"text": "late"}, config) == "late"
    elif kind == "chain":
        assert (
            RunnableLambda(lambda value, config: model.invoke(value, config)).invoke("late", config).content
            == "done"
        )
    else:
        import asyncio

        async def work():
            if kind == "achat":
                assert (await model.ainvoke("late", config)).content == "done"
            else:
                assert "".join([chunk.content async for chunk in model.astream("late", config)]) == "done"

        asyncio.run(work())
    restored.end()
    field = "tool_call_count" if kind == "tool" else "llm_call_count"
    counts = [e["properties"][field] for e in analytics.named("ai_response_received")]
    assert sum(counts) == 1
    calls = analytics.named("ai_llm_response_received")
    assert kind == "tool" or (len(calls) == 1 and calls[0]["properties"]["interaction_id"] == restored.id)


@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("restore", [False, True])
@pytest.mark.parametrize("repause", [False, True])
def test_saved_config_segment_totals(analytics, emit_spans, restore, repause):
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    ai.configure(emit_spans=emit_spans, emit_llm_calls=True)
    ai.register_price("gpt-test", input_per_mtok=1, output_per_mtok=2)
    original = ai.start_interaction(
        user_id="owner", anonymous_id="anon", account_id="tenant", conversation_id="c"
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        config = pool.submit(saved_config, RudderStackCallbackHandler(), original).result()
    original.record_call(
        provider="openai", model="gpt-test", response_id="first", input_tokens=10, output_tokens=2
    )
    snapshot = json.loads(json.dumps(original.pause()))
    target = ai.start_interaction(resume=snapshot) if restore else original
    if restore:
        del original
        gc.collect()
    else:
        original.resume()
    if repause:
        target.pause()
    model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="done",
                    usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
                    response_metadata={"model_name": "gpt-test", "finish_reason": "stop", "id": "last"},
                )
            ]
        )
    )
    assert model.invoke("late", config).content == "done"
    target.end()
    answers = [e["properties"] for e in analytics.named("ai_response_received")]
    totals = {
        field: sum(p.get(field, 0) for p in answers)
        for field in ("llm_call_count", "total_input_tokens", "total_output_tokens", "total_cost_usd")
    }
    assert totals["llm_call_count"] == 2
    assert totals["total_input_tokens"] == 20 and totals["total_output_tokens"] == 4
    assert totals["total_cost_usd"] == pytest.approx(0.000028)
    assert all(
        e["userId"] == "owner"
        and e["anonymousId"] == "anon"
        and e["properties"]["account_id"] == "tenant"
        and e["properties"]["conversation_id"] == "c"
        for e in analytics.named("ai_response_received")
    )


@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("keep_previous", [False, True])
def test_saved_config_follows_three_restores_with_exact_segment_totals(analytics, emit_spans, keep_previous):
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.tools import tool

    ai.configure(emit_spans=emit_spans, emit_llm_calls=True, tool_breakdown=True)
    ai.register_price("gpt-test", input_per_mtok=1, output_per_mtok=2)
    current = ai.start_interaction(user_id="owner", conversation_id="c")
    with ThreadPoolExecutor(max_workers=1) as pool:
        config = pool.submit(saved_config, RudderStackCallbackHandler(), current).result()
    retained = []

    @tool
    def echo(text: str) -> str:
        """Echo the text."""
        return text

    for cycle in range(3):
        snapshot = json.loads(json.dumps(current.pause()))
        previous = weakref.ref(current)
        if keep_previous:
            retained.append(current)
        current = ai.start_interaction(resume=snapshot)
        gc.collect()
        assert keep_previous or previous() is None
        current.pause()
        model = GenericFakeChatModel(
            messages=iter(
                [
                    AIMessage(
                        content="done",
                        usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
                        response_metadata={"model_name": "gpt-test", "id": f"call-{cycle}"},
                    )
                ]
            )
        )
        assert model.invoke("late", config).content == "done"
        assert echo.invoke({"text": "late"}, config) == "late"
    current.end()
    answers = [e["properties"] for e in analytics.named("ai_response_received")]
    assert sum(p["llm_call_count"] for p in answers) == 3
    assert sum(p["tool_call_count"] for p in answers) == 3
    assert sum(p.get("total_input_tokens", 0) for p in answers) == 30
    assert sum(p.get("total_output_tokens", 0) for p in answers) == 6
    assert sum(p.get("total_cost_usd", 0) for p in answers) == pytest.approx(0.000042)
    assert len(analytics.named("ai_llm_response_received")) == 3


@pytest.mark.parametrize("order", [(0,), (1,), (0, 1), (1, 0)])
@pytest.mark.parametrize("collect", [False, True])
def test_saved_langchain_configs_with_reused_ids_follow_only_their_pause(
    analytics, make_client, order, collect
):
    ai.configure(emit_spans=True, emit_llm_calls=True, capture_content=True)
    recorders = [analytics, make_client()]
    owners, configs, snapshots = [], [], []
    for n, recorder in enumerate(recorders):
        owner = ai.start_interaction(
            interaction_id="shared", user_id=f"tenant-{n}", analytics=recorder.client
        )
        with ThreadPoolExecutor(max_workers=1) as pool:
            config = pool.submit(saved_config, RudderStackCallbackHandler(), owner).result()
        configs.append(config)
        snapshots.append(json.loads(json.dumps(owner.pause())))
        owners.append(owner)
    del owner
    for n in order:
        owners[n] = ai.start_interaction(resume=snapshots[n], analytics=recorders[n].client)
        owners[n].pause()
    if collect:
        gc.collect()
    for n, config in enumerate(configs):
        assert FakeListChatModel(responses=[f"private-{n}"]).invoke("late", config).content == f"private-{n}"
    for owner in owners:
        owner.end()
    for n, recorder in enumerate(recorders):
        assert len(recorder.named("ai_llm_response_received")) == 1
        assert all(e["userId"] == f"tenant-{n}" for e in recorder.events)
        assert f"private-{1 - n}" not in str(recorder.events)


@pytest.mark.parametrize("state", ["open", "paused", "ended"])
@pytest.mark.parametrize("kind", ["chat", "stream", "chain", "tool"])
def test_another_tenants_restored_snapshot_never_claims_saved_callbacks(analytics, make_client, state, kind):
    ai.configure(emit_spans=True, emit_llm_calls=True, capture_content=True)
    tenant_b = make_client()
    a = ai.start_interaction(interaction_id="shared", user_id="tenant-a", conversation_id="conv-a")
    with ThreadPoolExecutor(max_workers=1) as pool:
        config = pool.submit(saved_config, RudderStackCallbackHandler(), a).result()
    b0 = ai.start_interaction(interaction_id="shared", user_id="tenant-b", analytics=tenant_b.client)
    b = ai.start_interaction(resume=json.loads(json.dumps(b0.pause())), analytics=tenant_b.client)
    if state == "paused":
        a.pause()
    elif state == "ended":
        a.end()
    model = FakeListChatModel(responses=["private-a"])
    if kind == "chat":
        model.invoke("late", config)
    elif kind == "stream":
        "".join(chunk.content for chunk in model.stream("late", config))
    elif kind == "chain":
        RunnableLambda(lambda value, config: model.invoke(value, config)).invoke("late", config)
    else:
        from langchain_core.tools import tool

        @tool
        def echo(text: str) -> str:
            """Echo the argument."""
            return "private-a"

        echo.invoke({"text": "late"}, config)
    b.end()
    a.end()
    assert "private-a" not in str(tenant_b.events)
    assert tenant_b.named("ai_llm_response_received") == []
    for event in tenant_b.named("ai_response_received"):
        assert event["properties"]["llm_call_count"] == 0
        assert event["properties"]["tool_call_count"] == 0
    field = "tool_call_count" if kind == "tool" else "llm_call_count"
    counted = sum(e["properties"][field] for e in analytics.named("ai_response_received"))
    assert counted == (0 if state == "ended" else 1)
