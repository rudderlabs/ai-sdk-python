"""Detached spans naming a reused interaction ID after a snapshot restore, or given it late (SDK-7017).

Tenants A, B and C each have their own client and share every ID. A detached span starts with no
interaction in its context. Dropping it is accepted; reaching a tenant whose work it is not never is.
"""

import gc
import json
import threading
import weakref
from contextvars import Context

import pytest
from opentelemetry.sdk.trace import TracerProvider

import rudderstack.ai as ai
from rudderstack.ai import _core
from rudderstack.ai.tracing import create_span_processor

IDENTITY = {
    "interaction_id": "shared",
    "user_id": "shared-user",
    "anonymous_id": "shared-anonymous",
    "conversation_id": "shared-conversation",
}
ID_KEY = "rudderstack.interaction_id"


def setup(analytics, processor, emit_spans):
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
    provider = TracerProvider()
    span_processor = create_span_processor(analytics.client, processor=processor, product_events=True)
    provider.add_span_processor(span_processor)
    return provider, span_processor


def start(client):
    return ai.start_interaction(**IDENTITY, analytics=client.client)


def detached(provider, tenant, role, late=None):
    """Start ``tenant``'s span outside any interaction; return it with the attributes still to set.

    ``late``: None names the ID at start; "kind" adds the AI attributes later; "id" the ID later;
    "id-kind" both later.
    """
    marker = f"{tenant}_PRIVATE"
    ai_attributes = (
        {
            "openinference.span.kind": "LLM",
            "gen_ai.request.model": "mock",
            "gen_ai.prompt.0.content": marker + "_INPUT",
            "gen_ai.completion.0.content": marker + "_OUTPUT",
        }
        if role == "model"
        else {
            "openinference.span.kind": "TOOL",
            "gen_ai.tool.name": "private",
            "gen_ai.tool.call.arguments": json.dumps({"input": marker + "_INPUT"}),
            "gen_ai.tool.call.result": marker + "_OUTPUT",
        }
    )
    named = {ID_KEY: IDENTITY["interaction_id"]}
    initial, rest = {
        None: ({**ai_attributes, **named}, {}),
        "kind": (named, ai_attributes),
        "id": (ai_attributes, named),
        "id-kind": ({}, {**ai_attributes, **named}),
    }[late]
    span = Context().run(provider.get_tracer("sdk-7017").start_span, f"{tenant} detached", attributes=initial)
    return span, rest


def recorded(client, role):
    """How many of the span's calls ``client`` received: its events and its answer's accounting."""
    events = len(client.named("ai_llm_response_received" if role == "model" else "private_tool"))
    key = "llm_call_count" if role == "model" else "tool_call_count"
    counted = sum(e["properties"].get(key, 0) for e in client.named("ai_response_received"))
    return events, counted


def assert_not_foreign(clients, role, owner):
    """Only ``owner``'s tenant may hold the span; every other tenant has none of it."""
    for label, client in clients.items():
        if label == owner:
            continue
        text = json.dumps(client.events)
        assert f"{owner}_PRIVATE" not in text, f"{owner}'s span reached {label}: {text}"
        assert recorded(client, role) == (0, 0), f"{owner}'s span was counted in {label}"


def assert_delivered(client, tenant, role):
    assert recorded(client, role) == (1, 1), client.events
    text = json.dumps(client.events)
    assert f"{tenant}_PRIVATE_INPUT" in text
    assert f"{tenant}_PRIVATE_OUTPUT" in text


def snapshot_of(owner, kind):
    snapshot = owner.pause()
    return json.loads(json.dumps(snapshot)) if kind == "json" else snapshot


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("order", ["AB", "BA"])
@pytest.mark.parametrize("twin", ["open", "paused-resumed"])
@pytest.mark.parametrize("snapshot_kind", ["in-process", "json"])
@pytest.mark.parametrize("role", ["model", "tool"])
def test_s1_restore_beside_an_open_twin_never_hands_it_the_span(
    analytics, make_client, processor, emit_spans, order, twin, snapshot_kind, role
):
    provider, span_processor = setup(analytics, processor, emit_spans)
    clients = {label: make_client() for label in "AB"}
    owners = {label: start(clients[label]) for label in order}
    a, b = owners["A"], owners["B"]
    restored = None
    try:
        snapshot = snapshot_of(a, snapshot_kind)
        if twin == "paused-resumed":
            b.pause()
            b.resume()
        restored = ai.start_interaction(resume=snapshot, analytics=clients["A"].client)
        restored.end()
        assert a.paused and not a.ended and not b.paused
        span, rest = detached(provider, "A", role)
        span.set_attributes(rest)
        span.end()
        a.end()
        b.end()
        assert provider.force_flush()
        assert_not_foreign(clients, role, "A")
        assert not span_processor._owners
    finally:
        for owner in [*owners.values(), restored]:
            if owner is not None:
                owner.end()
        provider.shutdown()


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("b_starts", ["after-restore", "before-restore"])
@pytest.mark.parametrize("snapshot_kind", ["in-process", "json"])
@pytest.mark.parametrize("role", ["model", "tool"])
@pytest.mark.parametrize("late", [None, "kind"])
def test_s2_restored_original_still_held_blocks_a_same_id_tenant(
    analytics, make_client, processor, emit_spans, b_starts, snapshot_kind, role, late
):
    provider, span_processor = setup(analytics, processor, emit_spans)
    clients = {label: make_client() for label in "AB"}
    a = start(clients["A"])
    b = restored = None
    try:
        snapshot = snapshot_of(a, snapshot_kind)
        if b_starts == "before-restore":
            b = start(clients["B"])
        restored = ai.start_interaction(resume=snapshot, analytics=clients["A"].client)
        restored.end()
        if b is None:
            b = start(clients["B"])
        assert a.paused and not a.ended  # the app still holds the original
        span, rest = detached(provider, "A", role, late)
        span.set_attributes(rest)
        span.end()
        a.end()
        b.end()
        assert provider.force_flush()
        assert_not_foreign(clients, role, "A")
        assert not span_processor._owners
    finally:
        for owner in (a, b, restored):
            if owner is not None:
                owner.end()
        provider.shutdown()


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("path", ["restored-twice", "restored-run-paused-and-restored"])
@pytest.mark.parametrize("role", ["model", "tool"])
def test_s2_every_held_object_of_a_restored_run_blocks_a_same_id_tenant(
    analytics, make_client, processor, emit_spans, path, role
):
    provider, span_processor = setup(analytics, processor, emit_spans)
    clients = {label: make_client() for label in "AB"}
    a = start(clients["A"])
    held = [a]
    b = None
    try:
        snapshot = snapshot_of(a, "json")
        first = ai.start_interaction(resume=snapshot, analytics=clients["A"].client)
        held.append(first)
        if path == "restored-twice":
            first.end()
            # The pause's slot went to the first restore: the second is admitted as a new object.
            again = ai.start_interaction(resume=snapshot, analytics=clients["A"].client)
        else:
            again = ai.start_interaction(resume=snapshot_of(first, "json"), analytics=clients["A"].client)
        held.append(again)
        again.end()
        b = start(clients["B"])
        span, _ = detached(provider, "A", role)
        span.end()
        for owner in held:
            owner.end()
        b.end()
        assert provider.force_flush()
        assert_not_foreign(clients, role, "A")
        assert not span_processor._owners
    finally:
        for owner in (*held, b):
            if owner is not None:
                owner.end()
        provider.shutdown()


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("snapshot_kind", ["in-process", "json"])
@pytest.mark.parametrize("original", ["held", "collected"])
@pytest.mark.parametrize("restored_state", ["open", "ended"])
@pytest.mark.parametrize("role", ["model", "tool"])
def test_single_tenant_restore_routing_is_unchanged(
    analytics, make_client, processor, emit_spans, snapshot_kind, original, restored_state, role
):
    provider, span_processor = setup(analytics, processor, emit_spans)
    clients = {"A": make_client()}
    a = start(clients["A"])
    snapshot = snapshot_of(a, snapshot_kind)
    restored = ai.start_interaction(resume=snapshot, analytics=clients["A"].client)
    ref = weakref.ref(a)
    if original == "collected":
        del a
        gc.collect()
        assert ref() is None
    try:
        if restored_state == "ended":
            restored.end()
        span, _ = detached(provider, "A", role)
        span.end()
        restored.end()
        if ref() is not None:
            ref().end()
        assert provider.force_flush()
        if restored_state == "open":
            assert_delivered(clients["A"], "A", role)  # main: the restored run is the only owner
        else:
            assert recorded(clients["A"], role) == (0, 0)  # main: no live owner, dropped
        assert not span_processor._owners
    finally:
        restored.end()
        if ref() is not None:
            ref().end()
        provider.shutdown()


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("live_at_start", ["AB", "A"])
@pytest.mark.parametrize("released", ["ended", "dropped"])
@pytest.mark.parametrize("role", ["model", "tool"])
@pytest.mark.parametrize("late", ["id", "id-kind"])
def test_s3_late_id_never_reaches_a_tenant_created_after_the_span_started(
    analytics, make_client, processor, emit_spans, live_at_start, released, role, late
):
    provider, span_processor = setup(analytics, processor, emit_spans)
    clients = {label: make_client() for label in "ABC"}
    owners = {label: start(clients[label]) for label in live_at_start}
    c = None
    try:
        span, rest = detached(provider, "A", role, late)
        span.set_attributes(rest)  # the ID arrives while every start-time owner is live
        if released == "dropped":  # the app lets them go without ending them
            refs = [weakref.ref(owner) for owner in owners.values()]
            owners.clear()
            gc.collect()
            assert all(ref() is None for ref in refs)
        for owner in owners.values():
            owner.end()
        c = start(clients["C"])
        span.end()
        c.end()
        assert provider.force_flush()
        assert_not_foreign(clients, role, "A")
        assert not span_processor._owners
    finally:
        for owner in [*owners.values(), c]:
            if owner is not None:
                owner.end()
        provider.shutdown()


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("released", ["ended", "dropped"])
@pytest.mark.parametrize("role", ["model", "tool"])
@pytest.mark.parametrize("late", ["id", "id-kind"])
def test_s3_late_id_set_while_shared_never_reaches_the_twin_left(
    analytics, make_client, processor, emit_spans, released, role, late
):
    provider, span_processor = setup(analytics, processor, emit_spans)
    clients = {label: make_client() for label in "AB"}
    a, b = start(clients["A"]), start(clients["B"])
    try:
        span, rest = detached(provider, "B", role, late)
        span.set_attributes(rest)  # while A and B are both live: the span may be B's work
        if released == "dropped":
            ref = weakref.ref(b)
            del b
            gc.collect()
            assert ref() is None
        else:
            b.end()
        span.end()
        a.end()
        assert provider.force_flush()
        assert_not_foreign(clients, role, "B")
        assert not span_processor._owners
    finally:
        a.end()
        provider.shutdown()


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("role", ["model", "tool"])
@pytest.mark.parametrize("late", ["id", "id-kind"])
def test_s3_late_id_across_one_tenants_consecutive_turns_is_dropped(
    analytics, make_client, processor, emit_spans, role, late
):
    # Known limit, single tenant: the span may be the first turn's work, so it reaches neither turn.
    provider, span_processor = setup(analytics, processor, emit_spans)
    client = make_client()
    first = start(client)
    second = None
    try:
        span, rest = detached(provider, "A", role, late)
        first.end()
        second = start(client)
        span.set_attributes(rest)
        span.end()
        second.end()
        assert provider.force_flush()
        assert recorded(client, role) == (0, 0), client.events
        assert "A_PRIVATE" not in json.dumps(client.events)
        assert not span_processor._owners
    finally:
        first.end()
        if second is not None:
            second.end()
        provider.shutdown()


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("snapshot_kind", ["in-process", "json"])
@pytest.mark.parametrize(
    "original", ["held", "ended-by-app", "collected-after-restore", "collected-before-restore"]
)
@pytest.mark.parametrize("role", ["model", "tool"])
def test_s3_late_id_follows_its_owner_through_a_restore(
    analytics, make_client, processor, emit_spans, snapshot_kind, original, role
):
    provider, span_processor = setup(analytics, processor, emit_spans)
    clients = {"A": make_client()}
    a = start(clients["A"])
    ref = weakref.ref(a)
    restored = None
    try:
        span, rest = detached(provider, "A", role, "id")
        snapshot = snapshot_of(a, snapshot_kind)
        if original == "collected-before-restore":
            del a
            gc.collect()
            assert ref() is None
        restored = ai.start_interaction(resume=snapshot, analytics=clients["A"].client)
        if original == "ended-by-app":
            a.end()
        elif original == "collected-after-restore":
            del a
            gc.collect()
            assert ref() is None
        span.set_attributes(rest)
        span.end()
        restored.end()
        if ref() is not None:
            ref().end()
        assert provider.force_flush()
        if original == "collected-before-restore":
            # Known limit: the pause was collected (a retirement) before its restore continued it.
            assert recorded(clients["A"], role) == (0, 0)
        else:
            # A superseded original leaving while its restore runs is not a retirement.
            assert_delivered(clients["A"], "A", role)
        assert not span_processor._owners
    finally:
        if restored is not None:
            restored.end()
        if ref() is not None:
            ref().end()
        provider.shutdown()


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("collected", ["after-each-restore", "before-each-restore"])
@pytest.mark.parametrize("role", ["model", "tool"])
def test_s3_late_id_through_a_restore_chain(analytics, make_client, processor, emit_spans, collected, role):
    provider, span_processor = setup(analytics, processor, emit_spans)
    clients = {"A": make_client()}
    refs = []
    held = [start(clients["A"])]
    try:
        span, rest = detached(provider, "A", role, "id")
        for _ in range(2):  # A -> R -> R2, each link restored from the previous one's JSON snapshot
            snapshot = snapshot_of(held[-1], "json")
            refs.append(weakref.ref(held[-1]))
            if collected == "before-each-restore":
                held.pop()
                gc.collect()
            held.append(ai.start_interaction(resume=snapshot, analytics=clients["A"].client))
            if collected == "after-each-restore":
                del held[-2]
                gc.collect()
            assert refs[-1]() is None
        span.set_attributes(rest)
        span.end()
        held[-1].end()
        assert provider.force_flush()
        if collected == "before-each-restore":
            # Known limit: each pause was collected (a retirement) before its restore continued it.
            assert recorded(clients["A"], role) == (0, 0)
        else:
            assert_delivered(clients["A"], "A", role)
        assert not span_processor._owners
    finally:
        for owner in held:
            owner.end()
        provider.shutdown()


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("owner_starts", ["before-span", "after-span"])
@pytest.mark.parametrize("role", ["model", "tool"])
@pytest.mark.parametrize("late", ["id", "id-kind"])
def test_s3_late_id_still_reaches_its_single_owner(
    analytics, make_client, processor, emit_spans, owner_starts, role, late
):
    provider, span_processor = setup(analytics, processor, emit_spans)
    clients = {"A": make_client()}
    a = start(clients["A"]) if owner_starts == "before-span" else None
    try:
        span, rest = detached(provider, "A", role, late)
        # After the span: no owner had the ID when it started (also pinned by
        # test_only_span_without_start_id_resolves_late_ai_attributes and Node's "unrouted" case).
        a = a or start(clients["A"])
        span.set_attributes(rest)
        span.end()
        a.end()
        assert provider.force_flush()
        assert_delivered(clients["A"], "A", role)
        assert not span_processor._owners
    finally:
        if a is not None:
            a.end()
        provider.shutdown()


def test_never_ended_spans_leave_no_processor_state(analytics):
    provider, span_processor = setup(analytics, "simple", False)
    tracer = provider.get_tracer("never-ended")
    try:
        for _ in range(3000):
            Context().run(tracer.start_span, "http GET")  # the app drops it without ending it
        gc.collect()
        assert not span_processor._marks
        assert not span_processor._owners
    finally:
        provider.shutdown()


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("id_at", ["start", "late"])
def test_span_end_racing_the_other_runs_end(analytics, make_client, monkeypatch, processor, id_at):
    # B's end is half done on another thread: ended, still registered, no retirement yet.
    provider, span_processor = setup(analytics, processor, False)
    clients = {label: make_client() for label in "AB"}
    a, b = start(clients["A"]), start(clients["B"])
    unregister = _core.Interaction._unregister
    entered, gate = threading.Event(), threading.Event()

    def slow_unregister(self):
        if self is b:
            entered.set()
            gate.wait(5)
        return unregister(self)

    monkeypatch.setattr(_core.Interaction, "_unregister", slow_unregister)
    ending = threading.Thread(target=b.end)
    try:
        span = rest = None
        if id_at == "late":
            span, rest = detached(provider, "B", "model", "id")
            span.set_attributes(rest)
        ending.start()
        assert entered.wait(5)
        if id_at == "start":
            span, _ = detached(provider, "B", "model")
        span.end()
        gate.set()
        ending.join(5)
        a.end()
        assert provider.force_flush()
        assert_not_foreign(clients, "model", "B")
        assert not span_processor._owners
    finally:
        gate.set()
        ending.join(5)
        a.end()
        provider.shutdown()


def test_late_id_span_ending_before_a_collected_runs_callback_drops(analytics, make_client):
    # The collector clears a dropped run's weakrefs before its callbacks run; a span may end between.
    provider, span_processor = setup(analytics, "simple", False)
    clients = {label: make_client() for label in "AB"}
    a, b = start(clients["A"]), start(clients["B"])
    try:
        span, rest = detached(provider, "B", "model", "id")
        span.set_attributes(rest)
        dead = weakref.ref(threading.Event())  # collected at once
        with _core._registry_lock:  # what the gap looks like: B unreachable, its retirement not queued
            _core._open_interactions.pop(id(b))
            _core._watched[id(b)].ref = dead
        span.end()
        a.end()
        assert provider.force_flush()
        assert_not_foreign(clients, "model", "B")
        assert not span_processor._owners
    finally:
        a.end()
        b.end()
        provider.shutdown()
