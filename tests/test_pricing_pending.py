"""Pricing revisions remain held until the segment that publishes their final credits."""

import json
import threading

import pytest

from rudderstack.ai import _core, configure, start_interaction

CALL = {
    "provider": "openai",
    "model": "gpt-4o",
    "input_tokens": 10,
    "response_id": "pricing-pending",
    "started_ns": 100_000_000,
    "ended_ns": 110_000_000,
}


@pytest.mark.parametrize("origin", ["segment", "in-process", "json"])
@pytest.mark.parametrize("threaded", [False, True])
@pytest.mark.parametrize("restore", [False, True])
def test_pause_inflight_pricing(analytics, origin, threaded, restore):
    entered, release = threading.Event(), threading.Event()
    snapshot = None
    armed = False

    def credits(basis):
        nonlocal armed, snapshot
        if armed:
            armed = False
            if threaded:
                entered.set()
                assert release.wait(5)
            else:
                snapshot = interaction.pause()
        return 20 if basis.byok else 10

    configure(analytics=analytics, emit_llm_calls=True, credits=credits)
    interaction = start_interaction(user_id="u")
    if origin == "segment":
        interaction.record_span_call(**CALL, byok=False)
    else:
        track = analytics.track

        def on_pause(*args, **kwargs):
            track(*args, **kwargs)
            if kwargs["event"] == "ai_response_received":
                interaction.record_span_call(**CALL, byok=False)

        analytics.track = on_pause
        pending = interaction.pause()
        analytics.track = track
        if origin == "json":
            interaction = start_interaction(resume=json.loads(json.dumps(pending)))
        else:
            interaction.resume()
    armed = True
    if threaded:
        thread = threading.Thread(target=lambda: interaction.record_span_call(**CALL, byok=True))
        thread.start()
        try:
            assert entered.wait(5)
            snapshot = interaction.pause()
            if not restore:
                interaction.resume()
        finally:
            release.set()
            thread.join(5)
        assert not thread.is_alive()
    else:
        interaction.record_span_call(**CALL, byok=True)
    assert snapshot["pending_calls"][0]["pricing_pending"] is True
    assert snapshot["pending_calls"][0]["byok"] is True
    assert "credits" not in snapshot["pending_calls"][0]
    assert analytics.named("ai_response_received")[-1]["properties"]["llm_call_count"] == 0
    assert not analytics.named("ai_llm_response_received")
    if restore:
        interaction = start_interaction(resume=json.loads(json.dumps(snapshot)))
    else:
        interaction.resume()
    interaction.end()
    segments = [event["properties"] for event in analytics.named("ai_response_received")]
    assert sum(segment.get("total_credits", 0) for segment in segments) == 20
    assert sum(segment["llm_call_count"] for segment in segments) == 1
    events = analytics.named("ai_llm_response_received")
    assert len(events) == 1
    assert events[0]["properties"]["byok"] is True
    assert events[0]["properties"]["credits"] == 20


def test_pricing_pending_second_pause_after_restore(analytics):
    snapshot = None
    armed = False

    def credits(basis):
        nonlocal snapshot, armed
        if armed:
            armed = False
            snapshot = interaction.pause()
        return 20 if basis.byok else 10

    configure(analytics=analytics, emit_llm_calls=True, credits=credits)
    interaction = start_interaction(user_id="u")
    interaction.record_span_call(**CALL, byok=False)
    armed = True
    interaction.record_span_call(**CALL, byok=True)

    def restored_credits(basis):
        nonlocal snapshot
        snapshot = _core._open_interactions[snapshot["interaction_id"]].pause()
        return 20 if basis.byok else 10

    configure(credits=restored_credits)
    start_interaction(resume=json.loads(json.dumps(snapshot)))
    assert snapshot["pending_calls"][0]["pricing_pending"] is True
    configure(credits=lambda basis: 20 if basis.byok else 10)
    start_interaction(resume=json.loads(json.dumps(snapshot))).end()
    segments = [event["properties"] for event in analytics.named("ai_response_received")]
    assert sum(segment.get("total_credits", 0) for segment in segments) == 20
    assert len(analytics.named("ai_llm_response_received")) == 1


@pytest.mark.parametrize("resume", [False, True])
def test_end_during_inflight_pricing(analytics, resume):
    entered, release = threading.Event(), threading.Event()

    def credits(basis):
        if basis.byok:
            entered.set()
            assert release.wait(5)
        return 20 if basis.byok else 10

    configure(emit_llm_calls=True, credits=credits)
    interaction = start_interaction(user_id="u")
    interaction.record_span_call(**CALL, byok=False)
    thread = threading.Thread(target=lambda: interaction.record_span_call(**CALL, byok=True))
    thread.start()
    try:
        assert entered.wait(5)
        interaction.pause()
        if resume:
            interaction.resume()
        interaction.end()
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
    segments = [event["properties"] for event in analytics.named("ai_response_received")]
    assert [segment["llm_call_count"] for segment in segments] == [0, 1]
    assert all("total_credits" not in segment for segment in segments)
    event = analytics.one("ai_llm_response_received")["properties"]
    assert event["byok"] is True
    assert "credits" not in event


@pytest.mark.parametrize("mode", ["retry", "unstable", "throw"])
def test_restored_pricing_revision_rules(analytics, mode):
    snapshot = None
    armed = False

    def credits(basis):
        nonlocal armed, snapshot
        if armed:
            armed = False
            snapshot = interaction.pause()
        return 20 if basis.byok else 10

    configure(emit_llm_calls=True, credits=credits)
    interaction = start_interaction(user_id="u")
    interaction.record_span_call(**CALL, byok=False)
    armed = True
    interaction.record_span_call(**CALL, byok=True)
    attempts = 0
    errors = []

    def restored_credits(basis):
        nonlocal attempts
        attempts += 1
        if mode != "retry" or attempts == 1:
            _core._open_interactions[snapshot["interaction_id"]].record_span_call(**CALL, byok=not basis.byok)
        if mode == "throw":
            raise RuntimeError("credits callback failed")
        return 20 if basis.byok else 10

    configure(credits=restored_credits, on_error=lambda _error, info: errors.append(info["kind"]))
    start_interaction(resume=json.loads(json.dumps(snapshot))).end()
    assert attempts == {"retry": 2, "unstable": 3, "throw": 1}[mode]
    assert errors == (
        [] if mode == "retry" else ["credits_unstable" if mode == "unstable" else "user_callback"]
    )
    event = analytics.one("ai_llm_response_received")["properties"]
    assert event["byok"] is False
    assert event.get("credits") == (10 if mode == "retry" else None)
    assert analytics.named("ai_response_received")[-1]["properties"].get("total_credits") == (
        10 if mode == "retry" else None
    )


def test_another_thread_pauses_restored_pricing(analytics):
    armed = False
    snapshot = None

    def credits(basis):
        nonlocal armed, snapshot
        if armed:
            armed = False
            snapshot = interaction.pause()
        return 20 if basis.byok else 10

    configure(emit_llm_calls=True, credits=credits)
    interaction = start_interaction(user_id="u")
    interaction.record_span_call(**CALL, byok=False)
    armed = True
    interaction.record_span_call(**CALL, byok=True)
    entered, release = threading.Event(), threading.Event()

    def restored_credits(basis):
        entered.set()
        assert release.wait(5)
        return 20 if basis.byok else 10

    configure(credits=restored_credits)
    stored = json.loads(json.dumps(snapshot))
    restored = []
    thread = threading.Thread(target=lambda: restored.append(start_interaction(resume=stored)))
    thread.start()
    try:
        assert entered.wait(5)
        pending = _core._open_interactions[stored["interaction_id"]].pause()
        assert pending["pending_calls"][0]["pricing_pending"] is True
        assert not analytics.named("ai_llm_response_received")
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
    restored[0].resume()
    restored[0].end()
    assert (
        sum(event["properties"].get("total_credits", 0) for event in analytics.named("ai_response_received"))
        == 20
    )
    assert analytics.one("ai_llm_response_received")["properties"]["credits"] == 20
