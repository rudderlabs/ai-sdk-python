import json
from contextvars import Context

import pytest
from opentelemetry.sdk.trace import TracerProvider

import rudderstack.ai as ai
from rudderstack.ai.tracing import create_span_processor
from tracing_support import next_detached_span as next_detached_span

CHAT = {"gen_ai.operation.name": "chat", "gen_ai.provider.name": "openai", "gen_ai.request.model": "gpt-mock"}


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("restore", ["a", "b"])
@pytest.mark.parametrize("capacity", [2, 3])
def test_identical_snapshot_clients(analytics, make_client, processor, emit_spans, restore, capacity):
    ai.configure(
        emit_spans=emit_spans,
        emit_llm_calls=True,
        capture_content=True,
        redact=False,
        limits={"max_open_interactions": capacity},
    )
    ca, cb = make_client(), make_client()
    options = {
        "interaction_id": "same-id",
        "user_id": "user-1",
        "anonymous_id": "anon-1",
        "conversation_id": "conversation-1",
    }
    a = ai.start_interaction(**options, analytics=ca.client)
    snapshot_a = json.loads(json.dumps(a.pause()))
    b = ai.start_interaction(**options, analytics=cb.client)
    snapshot_b = json.loads(json.dumps(b.pause()))
    orders = a._owner_order, b._owner_order
    # Token-less snapshots (old ones, storage that drops unknown keys) keep the ambiguity rule.
    snapshot_a.pop("pause_token")
    snapshot_b.pop("pause_token")
    restored = ai.start_interaction(
        resume=snapshot_a if restore == "a" else snapshot_b,
        analytics=ca.client if restore == "a" else cb.client,
    )
    other = b if restore == "a" else a
    foreign = ca if restore == "a" else cb
    provider = TracerProvider()
    provider.add_span_processor(
        create_span_processor(analytics.client, processor=processor, product_events=True)
    )
    try:
        restored.end()
        with ai._core._registry_lock:
            originals_registered = (
                ai._core._paused_interactions.get(id(a)) is a
                and ai._core._paused_interactions.get(id(b)) is b
            )
            assert (a._owner_order, b._owner_order) == orders
            assert id(restored) not in ai._core._open_interactions
        Context().run(
            lambda: (
                provider.get_tracer("snapshot")
                .start_span(
                    "private follow-up",
                    attributes={
                        **CHAT,
                        "rudderstack.interaction_id": other.id,
                        "gen_ai.completion.0.content": "PRIVATE_IDENTICAL_SNAPSHOT_FIELDS",
                    },
                )
                .end()
            )
        )
        assert a.paused and b.paused
        a.end()
        b.end()
        assert provider.force_flush()
        assert "PRIVATE_IDENTICAL_SNAPSHOT_FIELDS" not in json.dumps(foreign.events)
        assert originals_registered
        # Ambiguous restores use normal admission: a full registry retains both original slots.
        assert restored._untracked is (capacity == 2)
        if capacity == 3:
            assert restored._owner_order > max(orders)
    finally:
        a.end()
        b.end()
        restored.end()
        provider.shutdown()


@pytest.mark.parametrize("state", ["a-open", "b-open", "b-paused"])
@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("foreign", [False, True])
def test_ambiguous_replacement_drops_detached_followup(
    analytics, make_client, state, processor, emit_spans, foreign
):
    ai.configure(emit_spans=emit_spans, emit_llm_calls=True, capture_content=True)
    ca, cb = make_client(), make_client()
    provider = TracerProvider()
    p = create_span_processor(analytics.client, processor=processor, product_events=True)
    provider.add_span_processor(p)
    tracer = provider.get_tracer("check2-parity")
    a = ai.start_interaction(interaction_id="parity-shared", user_id="tenant-a", analytics=ca.client)
    first = Context().run(
        lambda: tracer.start_span(
            "A first",
            attributes={
                **CHAT,
                "rudderstack.interaction_id": a.id,
                "gen_ai.completion.0.content": "A_PRIVATE",
            },
        )
    )
    if state != "a-open":
        a.pause()
    b = ai.start_interaction(interaction_id=a.id, user_id="tenant-b", analytics=cb.client)
    if state == "b-paused":
        b.pause()
    first.end()

    next_b = next_detached_span(tracer, b, CHAT)

    if foreign:
        with ai.ai_interaction(user_id="foreign", analytics=analytics.client):
            next_b()
    else:
        Context().run(next_b)
    b.end()
    a.end()
    assert provider.force_flush()
    provider.shutdown()
    assert not p._owners
    assert "B_PRIVATE" not in json.dumps(ca.events)
    assert "B_PRIVATE" not in json.dumps(cb.events)
    assert len(ca.named("ai_llm_response_received")) == 1
    assert "A_PRIVATE" in json.dumps(ca.events)
    assert not cb.named("ai_llm_response_received")


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("resume_by", ["manual", "pinned"])
@pytest.mark.parametrize("foreign", [False, True])
def test_still_open_owner_after_replacement_ends(
    analytics, make_client, processor, emit_spans, resume_by, foreign
):
    ai.configure(emit_spans=emit_spans, emit_llm_calls=True, capture_content=True)
    ca, cb = make_client(), make_client()
    provider = TracerProvider()
    p = create_span_processor(analytics.client, processor=processor, product_events=True)
    provider.add_span_processor(p)
    tracer = provider.get_tracer("check2-after-end")
    a = ai.start_interaction(interaction_id="after-end-shared", user_id="tenant-a", analytics=ca.client)
    first = None
    if resume_by == "pinned":
        first = Context().run(
            lambda: tracer.start_span("A first", attributes={**CHAT, "rudderstack.interaction_id": a.id})
        )
    a.pause()
    b = ai.start_interaction(interaction_id=a.id, user_id="tenant-b", analytics=cb.client)
    if first is not None:
        first.end()
    else:
        a.resume()
    still_open = not a.paused and not a.ended
    b.end()

    def followup():
        tracer.start_span(
            "A followup",
            attributes={
                **CHAT,
                "rudderstack.interaction_id": a.id,
                "gen_ai.completion.0.content": "A_FOLLOWUP",
            },
        ).end()

    if foreign:
        with ai.ai_interaction(interaction_id="foreign", user_id="foreign"):
            followup()
    else:
        Context().run(followup)
    a.end()
    assert provider.force_flush()
    provider.shutdown()
    assert not p._owners
    assert still_open
    assert "A_FOLLOWUP" in json.dumps(ca.events), "still-open A lost its detached call"
    assert "A_FOLLOWUP" not in json.dumps(cb.events)


def test_shared_id_slots_count_each_object(analytics):
    ai.configure(limits={"max_open_interactions": 2})
    a = ai.start_interaction(interaction_id="shared", user_id="a")
    b = ai.start_interaction(interaction_id="shared", user_id="b")
    a.pause()
    b.pause()
    assert not ai.start_interaction(user_id="c").record_call(provider="openai", model="mock")
    a.resume()
    assert not ai.start_interaction(user_id="c").record_call(provider="openai", model="mock")
    a.end()
    c = ai.start_interaction(user_id="c")
    assert c.record_call(provider="openai", model="mock")
    assert not ai.start_interaction(user_id="d").record_call(provider="openai", model="mock")
    b.end()
    c.end()


@pytest.mark.parametrize("field", ["conversation_id", "user_id", "anonymous_id"])
def test_shared_id_restore_cannot_take_foreign_paused_slot(analytics, field):
    ai.configure(limits={"max_open_interactions": 1})
    a = ai.start_interaction(
        interaction_id="shared", conversation_id="conversation", user_id="a", anonymous_id="anonymous"
    )
    snapshot = a.pause()
    restored = ai.start_interaction(resume={**snapshot, field: "foreign"})
    assert not restored.record_call(provider="openai", model="mock")
    assert a.paused
    a.resume()
    assert a.record_call(provider="openai", model="mock")
    a.end()


@pytest.mark.parametrize("restore", [False, True])
def test_shared_id_restore_preserves_order_and_foreign_entries(analytics, restore):
    ai.configure(limits={"max_open_interactions": 2})
    a = ai.start_interaction(interaction_id="shared", user_id="a")
    snapshot = a.pause()
    b = ai.start_interaction(interaction_id="shared", user_id="b")
    b.pause()
    if restore:
        a = ai.start_interaction(resume=json.loads(json.dumps(snapshot)))
    else:
        a.resume()
    assert ai._core.open_interaction("shared", include_paused=True) is b
    assert ai._core.open_interaction("shared") is None
    b.end()
    assert ai._core.open_interaction("shared") is a
    a.end()


def test_shared_id_registries_remain_weak(analytics):
    import gc
    import weakref

    owners = [ai.start_interaction(interaction_id="shared", user_id=f"tenant-{n}") for n in range(3)]
    for owner in owners[1:]:
        owner.pause()
    refs = [weakref.ref(owner) for owner in owners]
    del owner, owners
    gc.collect()
    assert all(ref() is None for ref in refs)
    assert ai._core.open_interaction("shared", include_paused=True) is None


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
def test_late_route_drops_duplicate_live_owners(analytics, make_client, processor, emit_spans):
    ai.configure(emit_spans=emit_spans, emit_llm_calls=True, capture_content=True)
    clients = [make_client(), make_client()]
    provider = TracerProvider()
    provider.add_span_processor(
        create_span_processor(analytics.client, processor=processor, product_events=True)
    )
    pending = Context().run(lambda: provider.get_tracer("late").start_span("late route"))
    a = ai.start_interaction(interaction_id="shared", user_id="a", analytics=clients[0].client)
    b = ai.start_interaction(interaction_id="shared", user_id="b", analytics=clients[1].client)
    b.pause()
    pending.set_attributes(
        {**CHAT, "rudderstack.interaction_id": "shared", "gen_ai.completion.0.content": "B_PRIVATE"}
    )
    pending.end()
    a.end()
    b.end()
    assert provider.force_flush()
    provider.shutdown()
    assert "B_PRIVATE" not in json.dumps(clients[0].events)
    assert not clients[1].named("ai_llm_response_received")
    assert "B_PRIVATE" not in json.dumps(clients[1].events)


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("capacity", [2, 3])
def test_tokened_restore_takes_only_its_own_slot_among_identical_twins(
    analytics, make_client, processor, emit_spans, capacity
):
    ai.configure(
        emit_spans=emit_spans,
        emit_llm_calls=True,
        capture_content=True,
        redact=False,
        limits={"max_open_interactions": capacity},
    )
    ca, cb = make_client(), make_client()
    options = {
        "interaction_id": "same-id",
        "user_id": "user-1",
        "anonymous_id": "anon-1",
        "conversation_id": "conversation-1",
    }
    a = ai.start_interaction(**options, analytics=ca.client)
    snapshot_a = json.loads(json.dumps(a.pause()))
    b = ai.start_interaction(**options, analytics=cb.client)
    b.pause()
    assert snapshot_a["pause_token"]
    order_b = b._owner_order
    restored = ai.start_interaction(resume=snapshot_a, analytics=ca.client)
    provider = TracerProvider()
    provider.add_span_processor(
        create_span_processor(analytics.client, processor=processor, product_events=True)
    )
    try:
        assert not restored._untracked
        with ai._core._registry_lock:
            assert id(a) not in ai._core._paused_interactions  # A's slot was taken
            assert ai._core._paused_interactions.get(id(b)) is b  # B keeps its own
            assert ai._core._open_interactions.get(id(restored)) is restored
            assert b._owner_order == order_b
            assert len(ai._core._open_interactions) + len(ai._core._paused_interactions) == 2
        Context().run(next_detached_span(provider.get_tracer("snapshot"), b, CHAT))
        assert provider.force_flush()
        assert "B_PRIVATE" not in json.dumps(ca.events)
        assert "B_PRIVATE" not in json.dumps(cb.events)
        assert not ca.named("ai_llm_response_received")
        assert not cb.named("ai_llm_response_received")
        assert b.paused
        restored.end()
        b.end()
        assert len(ca.named("ai_response_received")) == 2  # pause segment + final
        assert len(cb.named("ai_response_received")) == 2  # pause segment + final
    finally:
        a.end()
        b.end()
        restored.end()
        provider.shutdown()
