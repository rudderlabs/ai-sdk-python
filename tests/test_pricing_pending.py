"""Callback refusal and bounded pricing waits replace in-flight pricing snapshots."""

import asyncio
import json
import threading
from datetime import datetime

import pytest

from rudderstack.ai import configure, start_interaction

CALL = {
    "provider": "openai",
    "model": "gpt-4o",
    "input_tokens": 10,
    "response_id": "r",
    "started_ns": 100_000_000,
    "ended_ns": 110_000_000,
}


@pytest.mark.parametrize(
    "kind", ["credits", "retry", "redact", "track", "getter", "serializer", "when", "properties"]
)
def test_callback_refusal(analytics, kind):
    armed = False
    attempts = 0
    errors = []

    def pause():
        nonlocal armed
        if armed:
            armed = False
            assert interaction.pause() is None
            assert not interaction.paused

    def credits(basis):
        nonlocal attempts
        attempts += 1
        if kind == "credits":
            pause()
        if kind == "retry" and armed:
            if attempts == 2:
                interaction.record_span_call(**CALL, byok=True)
            else:
                pause()
        return basis.input_tokens * (2 if basis.byok else 1)

    def redact(text):
        if kind == "redact":
            pause()
        return text

    def when(*_args):
        if kind == "when":
            pause()
        return True

    def properties(*_args):
        if kind == "properties":
            pause()
        return {}

    configure(
        analytics=analytics,
        emit_llm_calls=True,
        capture_content=True,
        credits=credits,
        redact=redact,
        on_error=lambda _e, info: errors.append(info),
        event_rules={"tools": {"lookup": {"event": "Looked Up", "when": when, "properties": properties}}},
    )
    interaction = start_interaction(user_id="u")
    track = analytics.track

    def transport(*args, **kwargs):
        if kind == "track":
            pause()
        return track(*args, **kwargs)

    analytics.track = transport
    if kind == "retry":
        interaction.record_span_call(**CALL, byok=False)
    armed = True

    class Message(dict):
        def items(self):
            pause()
            return super().items()

    class Content(datetime):
        __slots__ = ()

        def isoformat(self, *args, **kwargs):
            pause()
            return super().isoformat(*args, **kwargs)

    incoming = dict(CALL, output_text="answer")
    if kind == "getter":
        incoming["input_messages"] = [Message(role="user", parts=[{"type": "text", "content": "question"}])]
    if kind == "serializer":
        incoming["output_tool_calls"] = [{"name": "lookup", "arguments": Content(2026, 1, 1)}]
    if kind == "retry":
        interaction.record_span_call(**CALL, agent_name="enriched")
    else:
        interaction.record_call(**incoming)
    if kind in ("when", "properties"):
        interaction.record_tool_call(tool_names=["lookup"], tool_call_ids=["t"])
        interaction.record_tool_result("t", result="done")
    interaction.end()
    assert [(e["kind"], e.get("reason")) for e in errors] == [("pause_refused", "in_callback")]
    assert len(analytics.named("ai_response_received")) == 1
    props = analytics.one("ai_response_received")["properties"]
    assert props["llm_call_count"] == 1
    assert props["total_credits"] == (20 if kind == "retry" else 10)


@pytest.mark.parametrize("stage", ["credits", "capture"])
@pytest.mark.parametrize("release_before_bound", [True, False])
@pytest.mark.parametrize("repeat", [True, False])
def test_pricing_wait_and_json_roundtrip(analytics, release_before_bound, repeat, stage):
    entered, release, pause_started, pause_done = (threading.Event() for _ in range(4))
    armed = False
    errors = []
    snapshots = []

    def credits(_basis):
        if armed and stage == "credits":
            entered.set()
            assert release.wait(2)
        return 20 if armed else 10

    def redact(text):
        if armed and stage == "capture" and not entered.is_set():
            entered.set()
            assert release.wait(2)
        return text

    configure(
        analytics=analytics,
        credits=credits,
        redact=redact,
        capture_content=True,
        emit_llm_calls=True,
        on_error=lambda _e, info: errors.append(info),
    )
    interaction = start_interaction(user_id="u")
    interaction._pause_pricing_wait_s = 0.05
    if repeat:
        interaction.record_span_call(**CALL, byok=False)
    armed = True
    worker = threading.Thread(
        target=lambda: interaction.record_span_call(**CALL, byok=True, output_text="answer")
    )
    worker.start()
    assert entered.wait(1)

    def pauser():
        pause_started.set()
        snapshots.append(interaction.pause())
        pause_done.set()

    waiter = threading.Thread(target=pauser)
    waiter.start()
    assert pause_started.wait(1)
    assert not pause_done.wait(0.005)
    if release_before_bound:
        release.set()
        assert pause_done.wait(1)
        assert snapshots[0] is not None
        assert not errors
        wire = json.loads(json.dumps(snapshots[0]))
        assert "pricing_pending" not in json.dumps(wire)
        restored = start_interaction(resume=wire)
        restored.end()
    else:
        assert pause_done.wait(1)
        assert snapshots == [None]
        assert not interaction.paused
        assert errors[0]["reason"] == "pricing_in_flight"
        release.set()
    worker.join(1)
    waiter.join(1)
    assert not worker.is_alive() and not waiter.is_alive()
    if not release_before_bound:
        interaction.end()
    segments = analytics.named("ai_response_received")
    assert sum(e["properties"]["llm_call_count"] for e in segments) == 1
    assert sum(e["properties"].get("total_credits", 0) for e in segments) == 20


@pytest.mark.asyncio
async def test_task_identity_and_loop_wait_refusal(analytics):
    errors = []
    configure(
        analytics=analytics, credits=lambda _c: same_task(), on_error=lambda _e, info: errors.append(info)
    )
    interaction = start_interaction(user_id="u")

    def same_task():
        assert interaction.pause() is None
        return 10

    interaction.record_call(**CALL)
    assert errors[-1]["reason"] == "in_callback"
    errors.clear()
    configure(on_error=lambda _e, info: errors.append(info))
    entered, release = asyncio.Event(), asyncio.Event()

    async def pricing_task():
        # No async credits API exists; hold the private pricing scope across a task switch
        # to verify task identity and ensure a future async hook cannot deadlock the loop.
        with interaction._sdk_scope(pricing=True):
            entered.set()
            await release.wait()

    task = asyncio.create_task(pricing_task())
    await entered.wait()
    assert interaction.pause() is None
    assert errors[-1]["reason"] == "pricing_in_flight"
    assert not interaction.paused
    release.set()
    await task
    assert interaction.pause() is not None
    interaction.end()


def test_error_handler_and_other_interaction_can_pause(analytics):
    errors = []
    configure(analytics=analytics)
    other = start_interaction(user_id="other")

    def credits(_c):
        assert other.pause() is not None
        assert interaction.pause() is None
        return 10

    def on_error(_e, info):
        errors.append(info)
        assert interaction.pause() is not None

    configure(credits=credits, on_error=on_error)
    interaction = start_interaction(user_id="u")
    interaction.record_call(**CALL)
    assert other.paused
    assert errors[0]["reason"] == "in_callback"
    interaction.end()
    other.end()


def test_end_does_not_wait_and_ignores_late_credits(analytics):
    entered, release = threading.Event(), threading.Event()
    armed = False

    def credits(_c):
        if armed:
            entered.set()
            assert release.wait(1)
        return 10

    configure(analytics=analytics, credits=credits, emit_llm_calls=True)
    interaction = start_interaction(user_id="u")
    interaction.record_span_call(**CALL, byok=False)
    armed = True
    worker = threading.Thread(target=lambda: interaction.record_span_call(**CALL, byok=True))
    worker.start()
    assert entered.wait(1)
    interaction.end()
    props = analytics.one("ai_response_received")["properties"]
    assert props["llm_call_count"] == 1
    assert "total_credits" not in props
    release.set()
    worker.join(1)
    assert not worker.is_alive()
    assert len(analytics.named("ai_llm_response_received")) == 1


def test_pause_waits_through_every_retry(analytics):
    first, second, release_first, release_second, done = (threading.Event() for _ in range(5))
    armed = False
    attempts = 0
    snapshots = []
    errors = []

    def credits(basis):
        nonlocal attempts
        if armed:
            attempts += 1
            if attempts == 1:
                first.set()
                assert release_first.wait(1)
            else:
                second.set()
                assert release_second.wait(1)
        return 20 if basis.byok else 10

    configure(analytics=analytics, credits=credits, on_error=lambda _e, info: errors.append(info))
    interaction = start_interaction(user_id="u")
    interaction._pause_pricing_wait_s = 0.2
    interaction.record_span_call(**CALL, byok=False)
    armed = True
    worker = threading.Thread(target=lambda: interaction.record_span_call(**CALL, byok=True))
    worker.start()
    assert first.wait(1)

    def pause():
        snapshots.append(interaction.pause())
        done.set()

    waiter = threading.Thread(target=pause)
    waiter.start()
    assert not done.wait(0.005)
    # Another caller may enrich the retained report while the pricing lock is released.
    interaction.record_span_call(**CALL, byok=False)
    release_first.set()
    assert second.wait(1)
    assert not done.wait(0.005)
    release_second.set()
    assert done.wait(1)
    worker.join(1)
    waiter.join(1)
    assert not worker.is_alive() and not waiter.is_alive()
    assert snapshots[0] is not None
    assert attempts == 2 and not errors
    props = analytics.one("ai_response_received")["properties"]
    assert props["llm_call_count"] == 1 and props["total_credits"] == 10
    interaction.end()


def test_legacy_pricing_extension_is_ignored_without_repricing(analytics):
    prices = []
    configure(analytics=analytics, emit_llm_calls=True, credits=lambda basis: prices.append(basis) or 10)
    interaction = start_interaction(user_id="u")
    track = analytics.track

    def during_pause(*args, **kwargs):
        track(*args, **kwargs)
        if kwargs["event"] == "ai_response_received":
            interaction.record_span_call(**CALL)

    analytics.track = during_pause
    snapshot = interaction.pause()
    analytics.track = track
    snapshot["pending_calls"][0]["pricing_pending"] = "ignored extension"
    before = len(prices)
    restored = start_interaction(resume=json.loads(json.dumps(snapshot)))
    assert restored.id == interaction.id and len(prices) == before
    restored.end()
    props = analytics.named("ai_response_received")[-1]["properties"]
    assert props["llm_call_count"] == 1 and props["total_credits"] == 10


def test_error_handler_exemption_does_not_cover_new_sdk_callbacks(analytics):
    errors = []

    def credits(basis):
        if basis.model == "outer":
            raise RuntimeError("credits failed")
        assert interaction.pause() is None
        return 10

    def error(_exc, info):
        errors.append(info)
        if info["kind"] == "user_callback":
            assert interaction.pause() is not None
            interaction.record_call(provider="openai", model="nested", response_id="nested", input_tokens=10)

    configure(analytics=analytics, credits=credits, on_error=error)
    interaction = start_interaction(user_id="u")
    interaction.record_call(provider="openai", model="outer", response_id="outer", input_tokens=10)
    interaction.end()
    assert [info["kind"] for info in errors] == ["user_callback", "pause_refused"]
    assert errors[1]["reason"] == "in_callback"
    paused, final = [event["properties"] for event in analytics.named("ai_response_received")]
    assert paused["llm_call_count"] == 0
    assert "total_credits" not in paused
    assert final["llm_call_count"] == 2 and "total_credits" not in final
    assert [(row["model"], row.get("credits")) for row in final["usage_breakdown"]] == [
        ("nested", 10),
        ("outer", None),
    ]
