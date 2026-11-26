"""Per-pause routing: reused IDs cannot transfer saved work between tenants (Go 08cd259)."""

import contextlib
import contextvars
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import openai
import pytest

import rudderstack.ai as ai
from conftest import has_tracing_extra
from rudderstack.ai import _core
from rudderstack.ai.openai import wrap_openai


@pytest.mark.parametrize("order", [(0,), (1,), (0, 1), (1, 0)])
@pytest.mark.parametrize("joined", [False, True])
@pytest.mark.parametrize("kind", ["provider", "span", "otel-simple", "otel-batch"])
def test_reused_id_saved_contexts_keep_their_own_pause(
    analytics: Any, make_client: Any, server: Any, order: tuple[int, ...], joined: bool, kind: str
) -> None:
    ai.configure(
        emit_spans=True, emit_llm_calls=True, capture_content=True, limits={"max_open_interactions": 10}
    )
    recorders = [analytics, make_client()]
    original, saved, snapshots = [], [], []
    for n, recorder in enumerate(recorders):
        owner = ai.start_interaction(
            interaction_id="shared",
            user_id=f"tenant-{n}",
            account_id=f"account-{n}",
            conversation_id=f"conv-{n}",
            analytics=recorder.client,
            classify=False,
        )
        original.append(owner)
        with owner.activate():
            if joined:
                with ai.join_interaction(owner.id):
                    saved.append(contextvars.copy_context())
            else:
                saved.append(contextvars.copy_context())
    for owner in original:
        snapshots.append(json.loads(json.dumps(owner.pause())))
    target = original.copy()
    for n in order:
        target[n] = ai.start_interaction(resume=snapshots[n], analytics=recorders[n].client, classify=False)
        assert not target[n].ended
    provider = None
    if kind.startswith("otel"):
        if not has_tracing_extra():
            pytest.skip("requires tracing extra")
        from opentelemetry.sdk.trace import TracerProvider

        from rudderstack.ai.tracing import create_span_processor

        provider = TracerProvider()
        provider.add_span_processor(
            create_span_processor(
                analytics.client,
                processor=kind.removeprefix("otel-"),
                product_events=True,
                capture_content=True,
            )
        )
    client = openai.OpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0)
    wrapped = wrap_openai(client)
    try:
        for n, ctx in enumerate(saved):
            assert ctx.run(ai.current_interaction) is target[n]

            def work(n: int = n) -> None:
                if kind == "provider":
                    wrapped.chat.completions.create(
                        model="gpt-test",
                        messages=[{"role": "user", "content": f"private-{n}"}],
                    )
                elif kind == "span":
                    with ai.span(name=f"private-{n}", operation="retrieval"):
                        pass
                else:
                    span = provider.get_tracer("routing").start_span(
                        f"private-{n}",
                        attributes={
                            "gen_ai.operation.name": "chat",
                            "gen_ai.provider.name": "openai",
                            "gen_ai.request.model": "gpt-test",
                            "gen_ai.usage.input_tokens": 5,
                            "gen_ai.usage.output_tokens": 2,
                            "gen_ai.output.messages": f"private-{n}",
                        },
                    )
                    span.end()

            ctx.run(work)
        if provider is not None:
            provider.force_flush()
        for owner in target:
            owner.end()
        # Superseded objects are not independently ended: their saved contexts follow their continuation.
        for n, recorder in enumerate(recorders):
            calls = recorder.named("ai_llm_response_received")
            assert len(calls) == (0 if kind == "span" else 1)
            for event in recorder.events:
                if event["event"] == "ai_otel_span" and kind.startswith("otel"):
                    continue  # The exporter has one configured client; identity is checked below.
                assert event["userId"] == f"tenant-{n}"
                assert event["properties"]["conversation_id"] == f"conv-{n}"
                assert f"private-{1 - n}" not in str(event)
        spans = [
            e
            for r in recorders
            for e in r.named("ai_otel_span")
            if e["properties"]["span_name"].startswith("private-")
        ]
        assert len(spans) == (0 if kind == "provider" else 2)
        for event in spans:
            n = int(event["properties"]["span_name"].removeprefix("private-"))
            assert event["userId"] == f"tenant-{n}"
            assert event["properties"]["conversation_id"] == f"conv-{n}"
    finally:
        client.close()
        if provider is not None:
            provider.shutdown()


@pytest.mark.parametrize("kind", ["legacy", "resumed", "paused-again", "consumed"])
def test_stale_snapshot_never_redirects_contexts(analytics: Any, kind: str) -> None:
    ai.configure(limits={"max_open_interactions": 2})
    source = ai.start_interaction(interaction_id="shared", user_id="a")
    with source.activate():
        saved = contextvars.copy_context()
    snapshot = json.loads(json.dumps(source.pause()))
    owner = source
    if kind == "legacy":
        snapshot.pop("pause_token", None)
    elif kind in ("resumed", "paused-again"):
        source.resume()
        if kind == "paused-again":
            source.pause()
    else:
        owner = ai.start_interaction(resume=snapshot)
        owner.pause()
    copy = ai.start_interaction(resume=snapshot)
    assert not copy.ended
    assert saved.run(ai.current_interaction) is owner
    copy.end()
    owner.end()


def test_another_process_snapshot_cannot_take_local_paused_slot(analytics: Any) -> None:
    # Mint the token in a real different process, then restore beside a local same-ID pause.
    script = """
import json
import rudderstack.ai as ai
ai.configure()
i = ai.start_interaction(interaction_id='shared', user_id='a')
print(json.dumps(i.pause()))
"""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    result = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True
    )
    snapshot = json.loads(result.stdout)
    ai.configure(limits={"max_open_interactions": 1})
    local = ai.start_interaction(interaction_id="shared", user_id="b")
    with local.activate():
        saved = contextvars.copy_context()
    local.pause()
    refused = ai.start_interaction(resume=snapshot)
    assert refused._untracked
    assert saved.run(ai.current_interaction) is local
    local.end()
    restored = ai.start_interaction(resume=snapshot)
    assert not restored.ended and restored.user_id == "a"
    restored.end()


def test_pause_tokens_are_unique_and_never_emitted(analytics: Any) -> None:
    source = ai.start_interaction(user_id="a")
    first = source.pause()
    source.resume()
    second = source.pause()
    assert first is not None and second is not None
    assert first["pause_token"] != second["pause_token"]
    assert "pause_token" not in str(analytics.events)
    source.end()
    assert not _core._pause_slots


@pytest.mark.parametrize("order", [(0,), (1,), (0, 1), (1, 0)])
@pytest.mark.parametrize("processor", ["simple", "batch"])
def test_inflight_otel_spans_follow_pause_bindings_after_collection(analytics, make_client, order, processor):
    import gc

    if not has_tracing_extra():
        pytest.skip("requires tracing extra")
    from opentelemetry.sdk.trace import TracerProvider

    from rudderstack.ai.tracing import create_span_processor

    ai.configure(emit_llm_calls=True, capture_content=True)
    provider = TracerProvider()
    provider.add_span_processor(
        create_span_processor(
            analytics.client,
            processor=processor,
            product_events=True,
        )
    )
    recorders = [analytics, make_client()]
    owners, spans, snapshots = [], [], []
    try:
        for n, recorder in enumerate(recorders):
            owner = ai.start_interaction(
                interaction_id="shared", user_id=f"tenant-{n}", analytics=recorder.client
            )
            with owner.activate():
                span = provider.get_tracer("routing").start_span(
                    f"private-{n}",
                    attributes={
                        "gen_ai.operation.name": "chat",
                        "gen_ai.provider.name": "openai",
                        "gen_ai.request.model": "gpt-test",
                        "gen_ai.usage.input_tokens": 5,
                        "gen_ai.usage.output_tokens": 2,
                        "gen_ai.output.messages": f"private-{n}",
                    },
                )
            spans.append(span)
            snapshots.append(json.loads(json.dumps(owner.pause())))
            owners.append(owner)
        del owner
        for n in order:
            owners[n] = ai.start_interaction(resume=snapshots[n], analytics=recorders[n].client)
            owners[n].pause()
        gc.collect()
        for span in spans:
            span.end()
        for owner in owners:
            owner.end()
        provider.force_flush()
        for n, recorder in enumerate(recorders):
            assert len(recorder.named("ai_llm_response_received")) == 1
            assert all(e["userId"] == f"tenant-{n}" for e in recorder.named("ai_llm_response_received"))
            product_events = [e for e in recorder.events if e["event"] != "ai_otel_span"]
            assert f"private-{1 - n}" not in str(product_events)
    finally:
        provider.shutdown()


def test_same_id_pauses_each_hold_their_own_admission_slot(analytics):
    ai.configure(limits={"max_open_interactions": 2})
    owners = [ai.start_interaction(interaction_id="shared", user_id=user) for user in ("a", "b")]
    snapshots = [owner.pause() for owner in owners]
    assert ai.start_interaction(user_id="third")._untracked
    restored = [ai.start_interaction(resume=snapshot) for snapshot in snapshots]
    assert all(not owner._untracked for owner in restored)
    for owner in owners:
        current = _core.continued_interaction(owner)
        assert current is not None
        current.end()


@pytest.mark.parametrize("order", [(0,), (1,), (0, 1), (1, 0)])
@pytest.mark.parametrize(
    "scenario_name",
    [
        "openai_chat",
        "openai_chat_stream",
        "openai_responses",
        "openai_responses_stream",
        "anthropic_create",
        "anthropic_create_stream",
        "google_generate_plain",
        "google_generate_stream",
        "bedrock_converse_tool_use",
        "bedrock_converse_stream_tools",
    ],
)
async def test_all_provider_wrappers_keep_reused_id_pause_routes(
    analytics, make_client, server, order, scenario_name
):
    from test_conformance import FIXTURE, ROUTES, Driver, to_reply

    ai.configure(emit_spans=True, emit_llm_calls=True, capture_content=True)
    scenario = next(s for s in FIXTURE["scenarios"] if s["name"] == scenario_name)

    def first_call(steps):
        for step in steps:
            if step["op"] == "call":
                return step
            if "steps" in step and (found := first_call(step["steps"])):
                return found
        return None

    call = first_call(scenario["steps"])
    assert call is not None
    recorders = [analytics, make_client()]
    owners, saved, snapshots = [], [], []
    for n, recorder in enumerate(recorders):
        owner = ai.start_interaction(
            interaction_id="shared",
            user_id=f"tenant-{n}",
            conversation_id=f"conv-{n}",
            analytics=recorder.client,
        )
        with owner.activate(), ai.join_interaction(owner.id):
            saved.append(contextvars.copy_context())
        snapshots.append(json.loads(json.dumps(owner.pause())))
        owners.append(owner)
    for n in order:
        owners[n] = ai.start_interaction(resume=snapshots[n], analytics=recorders[n].client)
    driver = Driver(server, "unused")
    try:
        for n, ctx in enumerate(saved):
            for route, replies in scenario.get("replies", {}).items():
                # Keep exactly the provider schema while marking each customer's private text and IDs.
                raw = json.dumps(replies).replace("Mock", f"customer-private-{n}")
                raw = raw.replace("chatcmpl-1", f"chatcmpl-{n}")
                server.script(ROUTES[route], *(to_reply(r) for r in json.loads(raw)))
            assert ctx.run(ai.current_interaction) is owners[n]
            # A Task copies the saved context; just constructing a coroutine does not.
            import asyncio

            await asyncio.create_task(driver.call(call), context=ctx)
        for owner in owners:
            owner.end()
        for n, recorder in enumerate(recorders):
            assert len(recorder.named("ai_llm_response_received")) == 1
            assert sum(e["properties"]["llm_call_count"] for e in recorder.named("ai_response_received")) == 1
            assert all(e["userId"] == f"tenant-{n}" for e in recorder.events)
            assert all(e["properties"]["conversation_id"] == f"conv-{n}" for e in recorder.events)
            assert f"customer-private-{1 - n}" not in str(recorder.events)
    finally:
        await driver.close()


@pytest.mark.parametrize("joined", [False, True])
def test_collected_continuation_never_revives_the_superseded_pause(analytics, server, joined):
    import gc
    import weakref

    ai.configure(emit_llm_calls=True)
    original = ai.start_interaction(user_id="owner")
    with original.activate():
        if joined:
            with ai.join_interaction(original.id):
                saved = contextvars.copy_context()
        else:
            saved = contextvars.copy_context()
    restored = ai.start_interaction(resume=json.loads(json.dumps(original.pause())))
    restored.end()
    assert saved.run(ai.current_interaction) is restored
    reference = weakref.ref(restored)
    del restored
    gc.collect()
    assert reference() is None
    assert saved.run(ai.current_interaction) is None
    client = openai.OpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0)
    try:
        saved.run(
            lambda: wrap_openai(client).chat.completions.create(
                model="gpt-test",
                messages=[{"role": "user", "content": "late"}],
            )
        )
    finally:
        client.close()
    original.end()
    # Late calls retain normal ephemeral-call behavior; the old paused run gets no new work.
    answers = analytics.named("ai_response_received")
    assert (
        sum(
            e["properties"]["llm_call_count"]
            for e in answers
            if e["properties"]["interaction_id"] == original.id
        )
        == 0
    )
    calls = analytics.named("ai_llm_response_received")
    assert len(calls) == 1 and calls[0]["properties"]["interaction_id"] != original.id


def test_collected_pause_releases_its_slot_and_restores_under_normal_admission(analytics):
    import gc
    import weakref

    ai.configure(limits={"max_open_interactions": 1})
    owner = ai.start_interaction(user_id="owner", interaction_id="shared", conversation_id="conversation")
    owner.record_call(provider="openai", model="gpt-test", input_tokens=10, output_tokens=4)
    snapshot = json.loads(json.dumps(owner.pause()))
    # While the paused object is alive it counts, and nothing else is admitted.
    assert ai.start_interaction(user_id="other")._untracked
    reference = weakref.ref(owner)
    del owner
    gc.collect()
    assert reference() is None
    # Collected: the slot is released, and the snapshot restores under normal admission.
    other = ai.start_interaction(user_id="other")
    assert not other._untracked
    assert ai.start_interaction(resume=snapshot)._untracked
    other.end()
    restored = ai.start_interaction(resume=snapshot)
    assert not restored._untracked and restored.user_id == "owner"
    assert restored.record_call(provider="openai", model="gpt-test", input_tokens=5, output_tokens=2)
    restored.end()
    assert sum(e["properties"]["total_input_tokens"] for e in analytics.named("ai_response_received")) == 15


def test_dropped_pauses_release_slots_and_keep_the_token_map_bounded(analytics):
    import gc

    ai.configure(limits={"max_open_interactions": 100})
    for _ in range(20_000):
        ai.start_interaction(user_id="u", emit_prompt=False).pause()
    gc.collect()
    assert len(_core._pause_slots) <= 100
    assert len(_core._open_interactions) + len(_core._paused_interactions) == 0
    fresh = ai.start_interaction(user_id="fresh")
    assert not fresh._untracked and fresh.record_call(provider="openai", model="gpt-test")
    fresh.end()


@pytest.mark.parametrize("evicted", [False, True])
def test_collected_pause_token_continues_saved_work_until_evicted(analytics, make_client, evicted):
    import gc
    from concurrent.futures import ThreadPoolExecutor

    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from rudderstack.ai.langchain import RudderStackCallbackHandler
    from test_join_framework_runs import _saved_config as saved_config

    ai.configure(emit_llm_calls=True, limits={"max_open_interactions": 2})
    tenant_b = make_client()
    owner = ai.start_interaction(interaction_id="shared", user_id="tenant-a")
    with ThreadPoolExecutor(max_workers=1) as pool:
        config = pool.submit(saved_config, RudderStackCallbackHandler(), owner).result()
    snapshot = json.loads(json.dumps(owner.pause()))
    del owner
    gc.collect()
    if evicted:
        # Later collected pauses, each holding saved work, push the first token out of the map.
        keep = []
        for n in range(3):
            later = ai.start_interaction(user_id=f"later-{n}")
            with ThreadPoolExecutor(max_workers=1) as pool:
                keep.append(pool.submit(saved_config, RudderStackCallbackHandler(), later).result())
            later.pause()
            del later
            gc.collect()
        assert snapshot["pause_token"] not in _core._pause_slots
    restored = ai.start_interaction(resume=snapshot)
    # Another tenant's snapshot with the same public ID never reaches that work.
    foreign = ai.start_interaction(resume={**snapshot, "user_id": "tenant-b"}, analytics=tenant_b.client)
    FakeListChatModel(responses=["private-a"]).invoke("late", config)
    foreign.end()
    restored.end()
    assert "private-a" not in str(tenant_b.events)
    counted = sum(e["properties"]["llm_call_count"] for e in analytics.named("ai_response_received"))
    assert counted == (0 if evicted else 1)


def test_live_paused_object_counts_and_restores_at_the_cap(analytics):
    ai.configure(limits={"max_open_interactions": 1})
    owner = ai.start_interaction(user_id="u", emit_prompt=False)
    snapshot = json.loads(json.dumps(owner.pause()))
    assert ai.start_interaction(user_id="other")._untracked
    restored = ai.start_interaction(resume=snapshot)
    assert not restored._untracked
    restored.end()


def test_snapshot_without_a_token_takes_no_paused_slot(analytics):
    ai.configure(limits={"max_open_interactions": 3})
    options = {"interaction_id": "same-id", "user_id": "u", "conversation_id": "c"}
    first = ai.start_interaction(**options)
    second = ai.start_interaction(**options)
    snapshots = []
    for owner in (first, second):
        snapshot = json.loads(json.dumps(owner.pause()))
        snapshot.pop("pause_token")
        snapshots.append(snapshot)
    restored = ai.start_interaction(resume=snapshots[0])
    assert not restored._untracked
    # Neither paused tenant lost its registration; the new run took a third slot.
    assert first.paused and second.paused
    assert id(first) in _core._paused_interactions and id(second) in _core._paused_interactions
    assert ai.start_interaction(user_id="full")._untracked
    restored.end()


def test_concurrent_first_lookups_share_one_continuation(analytics: Any, monkeypatch: Any) -> None:
    """A span start racing a pause binds the run once, so a restore retargets every saved context."""
    owner = ai.start_interaction(user_id="u")
    barrier = threading.Barrier(2)
    build = _core._Continuation.__init__

    def overlapping(self: Any, current: Any) -> None:
        with contextlib.suppress(threading.BrokenBarrierError):
            barrier.wait(timeout=0.2)  # both threads inside creation at once, unless it is atomic
        build(self, current)

    monkeypatch.setattr(_core._Continuation, "__init__", overlapping)
    with ThreadPoolExecutor(2) as pool:
        bindings = list(pool.map(lambda _: _core.continuation(owner), range(2)))
    owner.end()
    assert bindings[0] is bindings[1]
