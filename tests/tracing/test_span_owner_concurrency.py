import gc
import inspect
import json
import sys
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextvars import Context

import pytest
from opentelemetry.sdk.trace import TracerProvider

import rudderstack.ai as ai
from rudderstack.ai import _core
from rudderstack.ai.tracing import create_span_processor

CHAT = {
    "gen_ai.operation.name": "chat",
    "gen_ai.provider.name": "openai",
    "gen_ai.request.model": "gpt-mock",
}


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("foreign", [False, True])
@pytest.mark.parametrize("window", ["paused_pop", "open_insert", "weak_setdefault"])
def test_replacement_registry_race(analytics, make_client, processor, emit_spans, window, foreign):
    """Only the scheduler is controlled; source and public operations are unmodified."""
    ai.configure(emit_spans=emit_spans, emit_llm_calls=True, capture_content=True)
    client_a, client_b = make_client(), make_client()
    provider = TracerProvider()
    p = create_span_processor(analytics.client, processor=processor, product_events=True)
    provider.add_span_processor(p)
    tracer = provider.get_tracer("check2-race")
    a = ai.start_interaction(interaction_id="race-shared", user_id="tenant-a", analytics=client_a.client)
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
    a.pause()
    b = None
    if window != "weak_setdefault":
        b = ai.start_interaction(interaction_id=a.id, user_id="tenant-b", analytics=client_b.client)

    gate, proceed = threading.Event(), threading.Event()
    failures = []
    converged = hasattr(type(a), "_reopen")
    if window == "weak_setdefault":
        target = (
            weakref.WeakValueDictionary.__setitem__ if converged else weakref.WeakValueDictionary.setdefault
        )
        needle = "self.data[key] = KeyedRef"
    else:
        target = type(a)._reopen if converged else type(a)._register_resumed
        needle = (
            "_paused_interactions.pop"
            if window == "paused_pop"
            else ("_open_interactions[id(self)]" if converged else "_open_interactions.setdefault")
        )
    target_line = None
    if target is not None:
        lines, start = inspect.getsourcelines(target)
        target_line = next(start + i for i, line in enumerate(lines) if needle in line)

    def schedule(frame, event, arg):
        if (
            event == "line"
            and target is not None
            and frame.f_code is target.__code__
            and frame.f_lineno == target_line
        ):
            relevant = frame.f_locals.get("self") is (
                _core._open_interactions if window == "weak_setdefault" else a
            )
            if relevant:
                gate.set()
                if not proceed.wait(5):
                    failures.append("scheduler timed out")
        return schedule

    def finish():
        sys.settrace(schedule)
        try:
            first.end()
        except BaseException as exc:
            failures.append(repr(exc))
        finally:
            sys.settrace(None)

    thread = threading.Thread(target=finish, daemon=True)
    thread.start()
    assert gate.wait(5), "registration window was not reached"
    attempted, replaced = threading.Event(), threading.Event()

    def replace():
        nonlocal b
        attempted.set()
        try:
            if window == "weak_setdefault":
                b = ai.start_interaction(interaction_id=a.id, user_id="tenant-b", analytics=client_b.client)
            else:
                b.pause()
        except BaseException as exc:
            failures.append(repr(exc))
        finally:
            replaced.set()

    replacement_thread = threading.Thread(target=replace, daemon=True)
    replacement_thread.start()
    try:
        assert attempted.wait(5)
        if converged:
            # A owns the shared registry lock at each former read/write race window.
            acquired = _core._registry_lock.acquire(blocking=False)
            if acquired:
                _core._registry_lock.release()
            assert not acquired
        else:
            assert replaced.wait(5)
    finally:
        proceed.set()
        thread.join(5)
        replacement_thread.join(5)
    assert not replacement_thread.is_alive(), "replacement deadlocked"
    assert not thread.is_alive(), "deadlock"
    assert not failures

    def next_b():
        tracer.start_span(
            "B next detached",
            attributes={
                **CHAT,
                "rudderstack.interaction_id": b.id,
                "gen_ai.completion.0.content": "B_PRIVATE",
            },
        ).end()

    if foreign:
        with ai.ai_interaction(interaction_id="foreign", user_id="foreign"):
            next_b()
    else:
        Context().run(next_b)
    b.end()
    a.end()
    assert provider.force_flush()
    provider.shutdown()
    assert not p._owners
    assert "B_PRIVATE" not in json.dumps(client_a.events), "B output leaked to A: " + json.dumps(
        client_a.events
    )
    assert not client_b.named("ai_llm_response_received")
    assert "B_PRIVATE" not in json.dumps(client_b.events)
    assert len(client_a.named("ai_llm_response_received")) == 1


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("late_role", [False, True])
def test_paused_before_start_owner_lifetime(analytics, make_client, processor, emit_spans, late_role):
    ai.configure(
        emit_spans=emit_spans, emit_llm_calls=True, capture_content=True, limits={"max_map_entries": 1}
    )
    client_a, client_b = make_client(), make_client()
    provider = TracerProvider()
    p = create_span_processor(analytics.client, processor=processor, product_events=True)
    provider.add_span_processor(p)
    tracer = provider.get_tracer("check2-lifetime")
    a = ai.start_interaction(interaction_id="lifetime-shared", user_id="tenant-a", analytics=client_a.client)
    a.pause()
    attrs = {"rudderstack.interaction_id": a.id}
    if not late_role:
        attrs.update(CHAT)
    first = Context().run(lambda: tracer.start_span("first", attributes=attrs))
    second = Context().run(lambda: tracer.start_span("second", attributes=attrs))
    reference = weakref.ref(a)
    del a
    gc.collect()
    assert reference() is not None
    b = ai.start_interaction(interaction_id="lifetime-shared", user_id="tenant-b", analytics=client_b.client)
    for span in [first, second]:
        span.set_attributes({**CHAT, "gen_ai.completion.0.content": "A_PRIVATE"})
    first.end()
    gc.collect()
    assert reference() is not None
    # Product calls flush at a segment boundary, so briefly keep A to pause after completion.
    active = reference()
    second.end()
    assert not p._owners
    assert active._call_count == 2
    active.pause()
    del active
    gc.collect()
    assert reference() is None, "completed spans retained their owner"
    assert not p._owners
    b.end()
    assert provider.force_flush()
    provider.shutdown()
    assert "A_PRIVATE" not in json.dumps(client_b.events)
    assert len(client_a.named("ai_llm_response_received")) == 2


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("callback", ["redact", "credits"])
def test_pinned_span_callbacks_release_both_locks(analytics, processor, callback):
    ai.configure(emit_llm_calls=True, capture_content=True)
    provider = TracerProvider()
    p = create_span_processor(analytics.client, processor=processor, product_events=True)
    provider.add_span_processor(p)
    tracer = provider.get_tracer("review-locks")
    owner = ai.start_interaction(user_id="u")
    observed = []

    def hook(*args):
        def acquire():
            locks = [p._lock, owner._lock]
            if hasattr(_core, "_registry_lock"):
                locks.append(_core._registry_lock)
            for lock in locks:
                acquired = lock.acquire(timeout=2)
                observed.append(acquired)
                if not acquired:
                    return
                lock.release()
            probe = tracer.start_span("callback probe")
            probe.end()

        worker = threading.Thread(target=acquire, daemon=True)
        worker.start()
        worker.join(5)
        assert not worker.is_alive()
        return args[0] if callback == "redact" else 1

    ai.configure(**{callback: hook})
    pending = tracer.start_span(
        "pinned",
        attributes={
            **CHAT,
            "rudderstack.interaction_id": owner.id,
            "user.id": "u",
            "gen_ai.usage.input_tokens": 1,
            "gen_ai.usage.output_tokens": 1,
            "gen_ai.completion.0.content": "secret",
        },
    )
    assert list(p._owners.values()) == [owner]
    pending.end()
    owner.end()
    assert provider.force_flush()
    provider.shutdown()
    assert observed and all(observed)
    assert not p._owners


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
def test_concurrent_ends_keep_owners_and_release_them(analytics, make_client, processor, emit_spans):
    ai.configure(emit_spans=emit_spans, emit_llm_calls=True, capture_content=True)
    a, b = make_client(), make_client()
    provider = TracerProvider()
    p = create_span_processor(analytics.client, processor=processor, product_events=True)
    provider.add_span_processor(p)
    tracer = provider.get_tracer("review-threads")
    owner = ai.start_interaction(interaction_id="shared", user_id="tenant-a", analytics=a.client)
    spans = [
        Context().run(
            lambda i=i: tracer.start_span(
                str(i),
                attributes={
                    **CHAT,
                    "rudderstack.interaction_id": "shared",
                    "gen_ai.response.id": str(i),
                    "gen_ai.completion.0.content": "A_PRIVATE",
                },
            )
        )
        for i in range(40)
    ]
    owner.pause()
    with ai.ai_interaction(interaction_id="shared", user_id="tenant-b", analytics=b.client):
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(s.end) for s in spans]
            for future in futures:
                future.result(timeout=10)
    owner.end()
    assert provider.force_flush()
    provider.shutdown()
    assert len(a.named("ai_llm_response_received")) == 40
    assert b.named("ai_llm_response_received") == []
    assert "A_PRIVATE" not in json.dumps(b.events)
    assert not p._owners


@pytest.mark.parametrize("same_id", [False, True])
def test_concurrent_admission_reserves_each_slot_atomically(analytics, same_id):
    ai.configure(limits={"max_open_interactions": 1})
    gate, proceed = threading.Event(), threading.Event()
    target = weakref.WeakValueDictionary.__setitem__
    lines, start = inspect.getsourcelines(target)
    target_line = next(start + i for i, line in enumerate(lines) if "self.data[key] = KeyedRef" in line)
    owners, failures = [], []

    def schedule(frame, event, arg):
        if (
            event == "line"
            and frame.f_code is target.__code__
            and frame.f_lineno == target_line
            and frame.f_locals.get("self") is _core._open_interactions
        ):
            gate.set()
            if not proceed.wait(5):
                failures.append("scheduler timed out")
        return schedule

    def start_first():
        sys.settrace(schedule)
        try:
            owners.append(ai.start_interaction(interaction_id="first", user_id="a"))
        finally:
            sys.settrace(None)

    first = threading.Thread(target=start_first, daemon=True)
    first.start()
    assert gate.wait(5)
    attempted, finished = threading.Event(), threading.Event()

    def start_second():
        attempted.set()
        try:
            owners.append(ai.start_interaction(interaction_id="first" if same_id else "second", user_id="b"))
        finally:
            finished.set()

    second = threading.Thread(target=start_second, daemon=True)
    second.start()
    try:
        assert attempted.wait(5)
        if hasattr(_core, "_registry_lock"):
            acquired = _core._registry_lock.acquire(blocking=False)
            if acquired:
                _core._registry_lock.release()
            assert not acquired
        else:
            assert finished.wait(5)
    finally:
        proceed.set()
        first.join(5)
        second.join(5)
    assert not first.is_alive() and not second.is_alive()
    assert not failures
    accepted = sum(owner.record_call(provider="openai", model="mock") for owner in owners)
    for owner in owners:
        owner.end()
    assert accepted == 1


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
def test_lifecycle_and_span_exports_release_registry_lock(analytics, monkeypatch, processor, emit_spans):
    ai.configure(emit_spans=emit_spans, emit_llm_calls=True, capture_content=True)
    original = analytics.client.track
    observed = []
    registry_lock = getattr(_core, "_registry_lock", threading.RLock())

    def track(*args, **kwargs):
        def probe():
            acquired = registry_lock.acquire(timeout=2)
            observed.append(acquired)
            if acquired:
                registry_lock.release()

        worker = threading.Thread(target=probe, daemon=True)
        worker.start()
        worker.join(5)
        assert not worker.is_alive()
        return original(*args, **kwargs)

    monkeypatch.setattr(analytics.client, "track", track)
    provider = TracerProvider()
    provider.add_span_processor(
        create_span_processor(analytics.client, processor=processor, product_events=True)
    )
    owner = ai.start_interaction(user_id="a", prompt_text="prompt")
    owner.pause()
    owner.resume()
    pending = Context().run(
        lambda: provider.get_tracer("exports").start_span(
            "model", attributes={**CHAT, "rudderstack.interaction_id": owner.id}
        )
    )
    pending.end()
    owner.end()
    assert provider.force_flush()
    provider.shutdown()
    assert observed and all(observed)
