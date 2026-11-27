"""Bounded retirement history fails closed for old spans and reports its memory limit."""

import gc
import threading
import weakref
from contextvars import Context

import pytest
from opentelemetry.sdk.trace import TracerProvider

import rudderstack.ai as ai
from rudderstack.ai import _core, _errors
from rudderstack.ai.tracing import create_span_processor

ID_KEY = "rudderstack.interaction_id"


def late_span(provider, role):
    attributes = (
        {"openinference.span.kind": "LLM", "gen_ai.request.model": "mock"}
        if role == "model"
        else {"openinference.span.kind": "TOOL", "gen_ai.tool.name": "lookup"}
    )
    return Context().run(provider.get_tracer("retirement").start_span, role, attributes=attributes)


def retire(interaction_id):
    ai.start_interaction(interaction_id=interaction_id, user_id="retiring-user").end()


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("role", ["model", "tool"])
@pytest.mark.parametrize("released", ["ended", "collected"])
def test_evicted_target_drops_old_span_but_new_span_reaches_unique_owner(
    analytics, make_client, processor, emit_spans, role, released
):
    errors = []
    ai.configure(
        limits={"max_map_entries": 2},
        emit_spans=emit_spans,
        emit_llm_calls=True,
        on_error=lambda error, info: errors.append((error, info)),
    )
    provider = TracerProvider()
    span_processor = create_span_processor(analytics.client, processor=processor, product_events=True)
    provider.add_span_processor(span_processor)
    first_client, live_client = make_client(), make_client()
    first = ai.start_interaction(interaction_id="target", user_id="first", analytics=first_client.client)
    live = None
    try:
        old = late_span(provider, role)
        if released == "ended":
            first.end()
        else:
            ref = weakref.ref(first)
            del first
            gc.collect()
            assert ref() is None
        retire("other-1")
        retire("other-2")
        assert list(_core._retired) == ["other-1", "other-2"]
        assert len(errors) == 1
        error, info = errors[0]
        assert isinstance(error, ai.RudderStackAIError)
        assert info == {"kind": "limit_reached", "where": "interaction.retired"}
        assert "limits.max_map_entries (2)" in str(error)

        live = ai.start_interaction(interaction_id="target", user_id="live", analytics=live_client.client)
        old.set_attribute(ID_KEY, "target")
        old.end()
        assert provider.force_flush()
        assert not live._calls and not live._tool_calls
        assert not live_client.named("ai_llm_response_received")

        fresh = late_span(provider, role)
        fresh.set_attribute(ID_KEY, "target")
        fresh.end()
        assert provider.force_flush()
        live.end()
        assert provider.force_flush()
        response = live_client.one("ai_response_received")["properties"]
        assert response["llm_call_count" if role == "model" else "tool_call_count"] == 1
        assert not first_client.named("ai_llm_response_received")
        assert not span_processor._owners and not span_processor._marks
    finally:
        if released == "ended":
            first.end()
        if live is not None:
            live.end()
        provider.shutdown()


def test_repeated_retirement_moves_id_to_end_and_evicts_oldest(analytics):
    errors = []
    ai.configure(limits={"max_map_entries": 2}, on_error=lambda error, info: errors.append(info))
    _core.registry_mark()
    retire("target")
    retire("other")
    previous_tick = _core._retired["target"]
    for _ in range(3):
        retire("target")
        assert list(_core._retired) == ["other", "target"]
        assert _core._retired["target"] > previous_tick
        previous_tick = _core._retired["target"]
    assert not errors
    oldest_tick = _core._retired["other"]
    retire("third")
    assert list(_core._retired) == ["target", "third"]
    assert _core._retired_floor == oldest_tick
    retire("fourth")
    assert list(_core._retired) == ["third", "fourth"]
    assert _core._retired_floor == previous_tick
    assert errors == [{"kind": "limit_reached", "where": "interaction.retired"}]


def test_eviction_uses_shared_limit_rate_and_reports_outside_locks(analytics, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(_errors.time, "monotonic", lambda: clock[0])
    errors = []
    probes = []
    owner = None

    def on_error(error, info):
        errors.append(info)
        acquired = []

        def probe():
            for lock in (_core._registry_lock, owner._lock):
                locked = lock.acquire(timeout=1)
                acquired.append(locked)
                if locked:
                    lock.release()

        thread = threading.Thread(target=probe)
        thread.start()
        thread.join(3)
        probes.append((thread.is_alive(), acquired))

    ai.configure(limits={"max_map_entries": 1}, on_error=on_error)
    _core.registry_mark()
    retire("first")

    def end_owner(interaction_id):
        nonlocal owner
        owner = ai.start_interaction(interaction_id=interaction_id, user_id="owner")
        owner.end()

    end_owner("second")
    clock[0] += 59
    end_owner("third")
    assert len(errors) == 1
    clock[0] += 1
    end_owner("fourth")
    assert len(errors) == 2
    assert probes == [(False, [True, True]), (False, [True, True])]
    # Other max_map_entries maps share the same per-kind rate limit.
    bounded = _core.BoundedDict("test.map", max_entries=1)
    bounded["first"] = 1
    bounded["second"] = 2
    assert len(errors) == 2


@pytest.mark.parametrize("state", ["open", "paused", "restored", "refused"])
def test_first_late_span_watches_existing_runs(analytics, make_client, monkeypatch, state):
    monkeypatch.setattr(_core, "_watching", False)
    ai.configure(limits={"max_open_interactions": 1}, emit_llm_calls=True)
    provider = TracerProvider()
    provider.add_span_processor(
        create_span_processor(analytics.client, processor="simple", product_events=True)
    )
    client = make_client()
    original = ai.start_interaction(interaction_id="target", user_id="owner", analytics=client.client)
    owner = original
    refused = None
    try:
        if state in ("paused", "restored"):
            snapshot = original.pause()
        if state == "restored":
            owner = ai.start_interaction(resume=snapshot, analytics=client.client)
        elif state == "refused":
            refused = ai.start_interaction(interaction_id="target", user_id="other")
            assert refused._untracked
        assert not _core._watched
        span = late_span(provider, "model")
        assert id(owner) in _core._watched
        if state == "restored":
            assert id(original) in _core._watched
            ref = weakref.ref(original)
            del original
            gc.collect()
            assert ref() is None
        if refused is not None:
            assert id(refused) in _core._watched
            refused.end()
        span.set_attribute(ID_KEY, "target")
        span.end()
        owner.end()
        assert provider.force_flush()
        count = sum(e["properties"].get("llm_call_count", 0) for e in client.named("ai_response_received"))
        assert count == (0 if state == "refused" else 1)
    finally:
        owner.end()
        if state != "restored":
            original.end()
        if refused is not None:
            refused.end()
        provider.shutdown()
