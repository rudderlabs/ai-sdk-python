"""Runs that pause more than once (pause / resume, in process and from a snapshot) and ai_task_started."""

import json
import logging
import threading
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

import rudderstack.ai
from callback_support import reentrant_redactor as reentrant_redactor
from rudderstack.ai import _core, ai_context, ai_interaction, ai_task, configure, shutdown, start_interaction
from rudderstack.ai._pricing import _set_default_prices
from stream_support import buffered_stream as buffered_stream


def record(interaction: rudderstack.ai.Interaction) -> None:
    interaction.record_call(provider="openai", model="gpt-4o-mini", input_tokens=10, output_tokens=2)


def last(analytics: Any) -> dict[str, Any]:
    return analytics.named("ai_response_received")[-1]["properties"]


@pytest.mark.parametrize("legacy", [True, False])
def test_pending_failed_cost_restores_only_if_reported(analytics, monkeypatch, legacy):
    interaction = start_interaction(user_id="u", emit_prompt=False)
    send = interaction._send

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if props.get("response_status") == "paused":
            interaction.record_call(provider="openai", model="m", error_type="api_error", cost_usd=3)

    monkeypatch.setattr(interaction, "_send", deliver)
    snapshot = json.loads(json.dumps(interaction.pause()))
    [pending] = snapshot["pending_calls"]
    if legacy:
        del pending["cost_explicit"], pending["cost_source"]
    else:
        pending.update(cost_explicit=False, cost_source="default")
    restored = start_interaction(resume=snapshot)
    restored.resume()
    restored.end()

    props = last(analytics)
    [entry] = props["usage_breakdown"]
    assert entry["error_count"] == 1
    if legacy:
        assert props["total_cost_usd"] == entry["cost_usd"] == 3
        assert props["total_cost_source"] == entry["cost_source"] == "reported"
    else:
        assert "total_cost_usd" not in props and "total_cost_source" not in props
        assert "cost_usd" not in entry and "cost_source" not in entry


@pytest.mark.parametrize("stored", ["default", "invalid", None])
@pytest.mark.parametrize("reported", [False, True])
def test_pending_cost_source_restores_folded_estimates(analytics, monkeypatch, stored, reported):
    _set_default_prices([{"provider": "openai", "model": "m", "input_per_mtok": 2, "output_per_mtok": 0}])
    configure(limits={"max_calls_per_interaction": 1})
    interaction = start_interaction(user_id="u", emit_prompt=False)
    send = interaction._send

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if event == "ai_response_received":
            interaction.record_call(provider="openai", model="first", cost_usd=1)
            interaction.record_call(
                provider="openai", model="m", input_tokens=1_000_000, cost_usd=3 if reported else None
            )
            interaction.record_call(provider="openai", model="m", input_tokens=1_000_000)

    monkeypatch.setattr(interaction, "_send", deliver)
    snapshot = json.loads(json.dumps(interaction.pause()))
    monkeypatch.setattr(interaction, "_send", send)
    folded = next(call for call in snapshot["pending_calls"] if call["model"] == "m")
    assert folded["call_count"] == 2
    assert folded["cost_source"] == "default"
    assert folded.get("cost_explicit", False) is reported
    if stored is None:
        del folded["cost_source"]
    else:
        folded["cost_source"] = stored
    _set_default_prices([])
    restored = start_interaction(resume=snapshot)
    restored.resume()
    restored.end()
    expected = "default" if stored == "default" else "reported" if reported else "registered"
    props = last(analytics)
    assert props["total_cost_usd"] == (6 if reported else 5)
    assert props["total_cost_source"] == expected
    entry = next(entry for entry in props["usage_breakdown"] if entry["model"] == "m")
    assert entry["cost_source"] == expected


@pytest.mark.parametrize("from_span", [False, True])
@pytest.mark.parametrize("with_twin", [False, True])
def test_pending_call_event_survives_json_restore(analytics, monkeypatch, from_span, with_twin):
    configure(emit_llm_calls=True)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    send = interaction._send
    window = {"started_ns": 1_000_000_000, "ended_ns": 1_100_000_000}
    call = {"provider": "openai", "model": "m", "input_tokens": 5, "output_tokens": 2}

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if event == "ai_response_received":
            interaction._record(**call, **window, from_span=from_span, usage_known=from_span)

    monkeypatch.setattr(interaction, "_send", deliver)
    snapshot = json.loads(json.dumps(interaction.pause()))
    monkeypatch.setattr(interaction, "_send", send)
    restored = start_interaction(resume=snapshot)
    restored.resume()
    if with_twin:
        assert restored._record(**call, **window, from_span=not from_span)
    restored.end()
    assert last(analytics)["llm_call_count"] == 1
    assert last(analytics)["total_tokens"] == 7
    assert len(analytics.named("ai_llm_response_received")) == 1


@pytest.mark.parametrize("callback", ["when", "properties"])
@pytest.mark.parametrize("from_span", [False, True])
def test_pause_drains_call_events_recorded_by_tool_rules(analytics, callback, from_span):
    def record_from_rule(_tool, _context):
        interaction._record(
            provider="openai",
            model="m",
            input_tokens=5,
            output_tokens=2,
            started_ns=1_000_000_000,
            ended_ns=1_100_000_000,
            from_span=from_span,
            usage_known=from_span,
        )
        return True if callback == "when" else {"ok": True}

    configure(
        emit_llm_calls=True,
        event_rules={"tools": {"lookup": {"event": "lookup_done", callback: record_from_rule}}},
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_names=["lookup"])
    interaction.pause()
    assert last(analytics)["llm_call_count"] == 1
    assert last(analytics)["total_tokens"] == 7
    assert len(analytics.named("ai_llm_response_received")) == 1


@pytest.mark.parametrize("span_first", [False, True])
def test_overlapping_reports_from_different_agents_remain_separate(analytics, span_first):
    configure(emit_llm_calls=True)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    for agent, from_span in [("a", span_first), ("b", not span_first)]:
        assert interaction._record(
            provider="openai",
            model="m",
            agent_name=agent,
            input_tokens=5,
            output_tokens=2,
            started_ns=1_000_000_000,
            ended_ns=1_100_000_000,
            from_span=from_span,
        )
    interaction.end()
    assert last(analytics)["llm_call_count"] == 2
    assert last(analytics)["total_tokens"] == 14
    assert {c["agent_name"] for c in last(analytics)["usage_breakdown"]} == {"a", "b"}
    assert len(analytics.named("ai_llm_response_received")) == 2


@pytest.mark.parametrize("from_span", [False, True])
@pytest.mark.parametrize("matched", [False, True])
@pytest.mark.parametrize("usage_known", [False, True])
def test_json_pending_calls_preserve_span_deduplication(
    analytics, monkeypatch, from_span, matched, usage_known
):
    interaction = start_interaction(user_id="u", emit_prompt=False)
    send = interaction._send
    window = {"started_ns": 1_000_000_000, "ended_ns": 1_100_000_000}
    call = {"provider": "openai", "model": "m", "input_tokens": 5, "output_tokens": 2}

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if event == "ai_response_received":
            interaction._record(**call, **window, from_span=from_span, usage_known=usage_known)
            if matched:
                assert interaction._record(**call, **window, from_span=not from_span)

    monkeypatch.setattr(interaction, "_send", deliver)
    snapshot = json.loads(json.dumps(interaction.pause()))
    monkeypatch.setattr(interaction, "_send", send)
    restored = start_interaction(resume=snapshot)
    results = []
    for segment in (interaction, restored):
        segment.resume()
        results.append(segment._record(**call, **window, from_span=not from_span))
        segment.end()
    assert results == [True, True]
    segments = [e["properties"] for e in analytics.named("ai_response_received")][1:]
    assert [p["llm_call_count"] for p in segments] == [1 + matched, 1 + matched]
    assert [p["total_tokens"] for p in segments] == [7 * (1 + matched), 7 * (1 + matched)]
    assert restored._calls[0].usage_known == interaction._calls[0].usage_known


@pytest.mark.parametrize("span_matched", [False, True])
def test_json_pending_tools_preserve_span_deduplication(analytics, monkeypatch, span_matched):
    interaction = start_interaction(user_id="u", emit_prompt=False)
    send = interaction._send

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if event == "ai_response_received":
            interaction.record_tool_call(tool_names=["lookup"], span=span_matched)

    monkeypatch.setattr(interaction, "_send", deliver)
    snapshot = json.loads(json.dumps(interaction.pause()))
    monkeypatch.setattr(interaction, "_send", send)
    restored = start_interaction(resume=snapshot)
    for segment in (interaction, restored):
        segment.resume()
        segment.record_tool_call(tool_names=["lookup"], span=True)
        segment.end()
    segments = [e["properties"] for e in analytics.named("ai_response_received")][1:]
    assert [p["tool_call_count"] for p in segments] == [1 + span_matched, 1 + span_matched]


def test_finalizer_supplied_pause_remains_resumable(analytics):
    interaction = start_interaction(user_id="u", emit_prompt=False)

    class BufferedStream:
        def finish_cancelled(self):
            record(interaction)
            interaction.note_outcome("paused", pause_reason="approval")

    interaction.track_stream(BufferedStream())
    props = interaction.end()
    assert props["response_status"] == "paused"
    assert props["pause_reason"] == "approval"
    assert interaction.paused and not interaction.ended
    interaction.resume()
    record(interaction)
    interaction.end()
    segments = [e["properties"] for e in analytics.named("ai_response_received")]
    assert [p["response_status"] for p in segments] == ["paused", "success"]
    assert [p["llm_call_count"] for p in segments] == [1, 1]
    assert segments[1]["pause_count"] == 1


def test_pause_redactor_added_tools_emit_before_segment_is_cleared(analytics):
    def redact(text):
        # With an ID the pause would wait on it; without one it is counted now.
        interaction.record_tool_call(tool_names=["lookup"])
        return text

    configure(
        capture_content=True,
        redact=redact,
        event_rules={"tools": {"lookup": {"event": "lookup_done"}}},
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.pause(response_text="approval")
    assert analytics.names() == ["lookup_done", "ai_response_received"]
    assert analytics.one("lookup_done")["properties"]["tool_status"] == "unknown"
    assert last(analytics)["tool_call_count"] == 1
    interaction.resume()
    interaction.end()
    assert last(analytics)["tool_call_count"] == 0
    assert len(analytics.named("lookup_done")) == 1


def test_snapshot_preserves_outcome_and_integration(analytics):
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.set_outcome("escalated")
    interaction.record_call(provider="openai", model="m", integration="openai")
    snapshot = json.loads(json.dumps(interaction.pause()))
    restored = start_interaction(resume=snapshot, integration="anthropic")
    restored.end()
    assert [e["properties"]["outcome"] for e in analytics.named("ai_response_received")] == [
        "escalated",
        "escalated",
    ]
    assert analytics.integrations() == ["openai", "openai"]


@pytest.mark.parametrize("mode", ["pause", "paused_end", "finalizer_hint"])
def test_pause_clock_starts_after_finalization(analytics, monkeypatch, mode):
    clock = [1000.0]
    monkeypatch.setattr(_core.time, "time", lambda: clock[0])
    monkeypatch.setattr(_core.time, "monotonic", lambda: clock[0])
    interaction = start_interaction(user_id="u", emit_prompt=False)

    class BufferedStream:
        def finish_cancelled(self):
            clock[0] += 1
            if mode == "finalizer_hint":
                interaction.note_outcome("paused", pause_reason="approval")

    interaction.track_stream(BufferedStream())
    if mode == "pause":
        snapshot = interaction.pause()
    else:
        interaction.end(status="paused" if mode == "paused_end" else None)
        snapshot = interaction.pause()
    assert snapshot["paused_at"] == 1_001_000
    assert last(analytics)["latency_ms"] == 1000
    restored = start_interaction(resume=json.loads(json.dumps(snapshot)))
    interaction.resume()
    interaction.end()
    restored.end()
    segments = [e["properties"] for e in analytics.named("ai_response_received")][1:]
    assert [p["total_paused_ms"] for p in segments] == [0, 0]
    assert [p["latency_ms"] for p in segments] == [0, 0]


@pytest.mark.parametrize("unpriced", [False, True])
def test_restores_shared_pending_usage_without_replaying_call_events(analytics, unpriced):
    def unexpected_rule(args, result):
        pytest.fail("restored rule_outcome must replace rule evaluation")

    configure(
        emit_llm_calls=True,
        tool_breakdown=True,
        event_rules={
            "tools": {
                "late-tool": {
                    "event": "late_tool_done",
                    "when": unexpected_rule,
                    "properties": unexpected_rule,
                },
                "overflow-tool": "overflow_tool_done",
            }
        },
    )
    fixture = json.loads(
        (Path(__file__).parents[1] / "spec/fixtures/pause-pending-usage-v0.1.json").read_text()
    )
    if unpriced:
        fixture["snapshot"]["pending_calls"][0]["unpriced"] = True
        fixture["expected"].pop("total_cost_usd")
        fixture["expected"].pop("total_cost_source")
    interaction = start_interaction(resume=fixture["snapshot"])
    assert analytics.events == []
    assert not interaction.record_call(provider="openai", model="m", response_id="late")
    interaction.end()
    assert {key: last(analytics)[key] for key in fixture["expected"]} == fixture["expected"]
    if unpriced:
        assert "total_cost_usd" not in last(analytics)
        assert "total_cost_source" not in last(analytics)
    assert analytics.named("ai_llm_response_received") == []
    assert last(analytics)["tool_call_count"] == 3
    assert last(analytics)["compaction_count"] == 1
    assert analytics.named("overflow_tool_done") == []
    tool = analytics.one("late_tool_done")["properties"]
    assert tool["result_kind"] == "list"
    assert tool["result_size_bytes"] == 42


@pytest.mark.parametrize("source", ["finalizer", "redactor"])
def test_pause_callback_reentry_returns_immediately(analytics, source):
    nested = []

    def reenter():
        nested.append(interaction.pause())
        interaction.record_call(provider="openai", model="m", response_id="buffered")

    redact = reentrant_redactor(source, reenter)

    configure(capture_content=True, redact=redact)
    interaction = start_interaction(user_id="u", emit_prompt=False)

    BufferedStream = buffered_stream(source, reenter)

    interaction.track_stream(BufferedStream())
    snapshot = interaction.pause(response_text="approval")
    assert nested == [None]
    assert snapshot["seen_response_ids"] == [["openai", "buffered"]]
    assert last(analytics)["llm_call_count"] == 1


@pytest.mark.parametrize("restore", [False, True])
def test_pause_delivery_carries_late_usage_into_next_segment(analytics, monkeypatch, restore):
    interaction = start_interaction(user_id="u")
    interaction.record_call(
        provider="openai", model="m", response_id="first", input_tokens=10, output_tokens=2
    )
    delivering, release, second_done = threading.Event(), threading.Event(), threading.Event()
    snapshots = []
    send = interaction._send

    def blocked_send(event, props, timestamp=None):
        if event == "ai_response_received" and props["response_status"] == "paused":
            delivering.set()
            assert release.wait(timeout=3)
        return send(event, props, timestamp)

    monkeypatch.setattr(interaction, "_send", blocked_send)
    first = threading.Thread(target=lambda: snapshots.append(interaction.pause()))
    first.start()
    assert delivering.wait(timeout=3)

    def pause_again():
        assert interaction.pause() is None
        second_done.set()

    second = threading.Thread(target=pause_again)
    second.start()
    assert second_done.wait(timeout=1)
    try:
        assert interaction.record_call(
            provider="openai", model="m", response_id="late", input_tokens=5, output_tokens=2, cost_usd=0.01
        )
        interaction.record_tool_call(tool_names=["late-tool"], tool_call_ids=["late-tool"])
    finally:
        release.set()
        first.join(timeout=3)
        second.join(timeout=3)
    assert not first.is_alive() and not second.is_alive()
    assert snapshots[0] == interaction.pause()
    assert snapshots[0]["seen_response_ids"] == [["openai", "first"], ["openai", "late"]]
    if restore:
        interaction = start_interaction(resume=json.loads(json.dumps(snapshots[0])))
    interaction.resume()
    assert _core._open_interactions.get(id(interaction)) is interaction
    assert not interaction.record_call(provider="openai", model="m", response_id="late")
    interaction.end()
    segments = [e["properties"] for e in analytics.named("ai_response_received")]
    assert [p["llm_call_count"] for p in segments] == [1, 1]
    assert [p["total_tokens"] for p in segments] == [12, 7]
    assert [p["tool_call_count"] for p in segments] == [0, 1]
    assert segments[1]["total_cost_usd"] == 0.01


@pytest.mark.parametrize("mode", ["pause", "paused_end", "hinted_pause", "sdk_end"])
def test_finalization_releases_interaction_lock_before_langchain_handler(analytics, monkeypatch, mode):
    from rudderstack.ai.langchain import RudderStackCallbackHandler

    interaction = start_interaction(user_id="u")
    handler = RudderStackCallbackHandler()
    with interaction.activate():
        handler.on_chat_model_start({}, [[]], run_id=uuid4(), metadata={"ls_provider": "openai"})
    callback_locked = threading.Event()
    finalizing = threading.Event()
    acquired = []
    detach = handler._detach

    def bounded_detach(run_id):
        finalizing.set()
        available = handler._lock.acquire(timeout=1)
        acquired.append(available)
        if not available:
            raise TimeoutError("interaction/handler lock inversion")
        handler._lock.release()
        return detach(run_id)

    monkeypatch.setattr(handler, "_detach", bounded_detach)

    def callback():
        with handler._lock:
            callback_locked.set()
            assert finalizing.wait(timeout=3)
            interaction.adopt_analytics(analytics)

    worker = threading.Thread(target=callback)
    worker.start()
    assert callback_locked.wait(timeout=3)
    if mode == "pause":
        interaction.pause()
    elif mode == "paused_end":
        interaction.end(status="paused")
    elif mode == "hinted_pause":
        interaction.note_outcome("paused", pause_reason="approval")
        interaction.end()
    else:
        interaction._end_by_sdk("shutdown")
    worker.join(timeout=3)
    assert not worker.is_alive()
    assert acquired == [True]
    assert last(analytics)["llm_call_count"] == 1


def test_concurrent_pause_reports_in_progress_until_buffered_response_ids_are_ready(analytics):
    interaction = start_interaction(user_id="u")
    finalizing = threading.Event()
    release = threading.Event()
    second_started = threading.Event()
    second_done = threading.Event()
    snapshots = []

    class BufferedStream:
        def finish_cancelled(self):
            finalizing.set()
            assert release.wait(timeout=3)
            interaction.record_call(provider="openai", model="m", response_id="buffered")

    interaction.track_stream(BufferedStream())
    first = threading.Thread(target=lambda: snapshots.append(interaction.pause()))

    def pause_again():
        second_started.set()
        assert interaction.pause() is None
        second_done.set()

    second = threading.Thread(target=pause_again)
    first.start()
    assert finalizing.wait(timeout=3)
    second.start()
    assert second_started.wait(timeout=3)
    try:
        assert second_done.wait(timeout=1)
    finally:
        release.set()
        first.join(timeout=3)
        second.join(timeout=3)
    assert not first.is_alive() and not second.is_alive()
    assert snapshots[0] == interaction.pause()
    assert snapshots[0]["seen_response_ids"] == [["openai", "buffered"]]
    assert len(analytics.named("ai_response_received")) == 1
    resumed = start_interaction(resume=json.loads(json.dumps(snapshots[0])))
    assert not resumed.record_call(provider="openai", model="m", response_id="buffered")


def test_langchain_handler_rearms_buffered_calls_across_pauses(analytics):
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk

    from rudderstack.ai.langchain import RudderStackCallbackHandler

    interaction = start_interaction(user_id="u")
    handler = RudderStackCallbackHandler()
    for _ in range(2):
        run_id = uuid4()
        with interaction.activate():
            handler.on_chat_model_start({}, [[]], run_id=run_id)
            handler.on_llm_new_token(
                "",
                run_id=run_id,
                chunk=ChatGenerationChunk(
                    message=AIMessageChunk(
                        content="",
                        usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
                    )
                ),
            )
        interaction.pause()
        interaction.resume()
    interaction.end()
    segments = [e["properties"] for e in analytics.named("ai_response_received")]
    assert [p["llm_call_count"] for p in segments] == [1, 1, 0]
    assert [p["total_tokens"] for p in segments] == [12, 12, 0]


def test_snapshot_orders_lone_surrogates_through_json_restoration(analytics):
    interaction = start_interaction(user_id="u")
    for response_id in ["\ue000", "\U00010000", "\ud800", "a", "\udfff"]:
        interaction.record_call(provider="openai", model="m", response_id=response_id)
    snapshot = json.loads(json.dumps(interaction.pause()))
    assert snapshot["seen_response_ids"] == [
        ["openai", value] for value in ["a", "\ud800", "\U00010000", "\udfff", "\ue000"]
    ]
    assert start_interaction(resume=snapshot).pause()["seen_response_ids"] == snapshot["seen_response_ids"]


def test_shared_snapshot_response_id_order(analytics):
    fixture = json.loads((Path(__file__).parents[1] / "spec/fixtures/pause-snapshot-v0.1.json").read_text())
    interaction = start_interaction(user_id="u")
    for provider, response_id in fixture["calls"]:
        interaction.record_call(provider=provider, model="m", response_id=response_id)
    snapshot = json.loads(json.dumps(interaction.pause()))
    assert snapshot["seen_response_ids"] == fixture["seen_response_ids"]
    resumed = start_interaction(resume=snapshot)
    assert resumed.pause()["seen_response_ids"] == fixture["seen_response_ids"]


@pytest.mark.parametrize("restore", [False, True])
def test_deduplicates_across_pauses(analytics, restore):
    interaction = start_interaction(user_id="u")
    call = {
        "provider": "openai",
        "model": "gpt-4o-mini",
        "response_id": "same",
        "input_tokens": 10,
        "output_tokens": 2,
        "cost_usd": 0.01,
    }
    interaction.record_call(**call)
    for _ in range(2):
        snapshot = json.loads(json.dumps(interaction.pause()))
        if restore:
            interaction = start_interaction(resume=snapshot)
        else:
            interaction.resume()
        assert not interaction.record_call(**call)
    interaction.record_call(**{**call, "response_id": "fresh"})
    interaction.end()
    segments = [e["properties"] for e in analytics.named("ai_response_received")]
    assert [p["llm_call_count"] for p in segments] == [1, 0, 1]
    assert [p["total_tokens"] for p in segments] == [12, 0, 12]
    assert [p.get("total_cost_usd") for p in segments] == [0.01, None, 0.01]


@pytest.mark.parametrize("via_end", [False, True])
def test_pause_flushes_adapter_finalization_before_json_handoff(analytics, via_end):
    interaction = start_interaction(user_id="u")
    finished = []

    class BufferedStream:
        def finish_cancelled(self):
            finished.append(True)
            record(interaction)
            interaction.end(status="error")

    interaction.track_stream(BufferedStream())
    if via_end:
        interaction.end(status="paused")
    snapshot = json.loads(json.dumps(interaction.pause()))
    assert finished == [True]
    assert last(analytics)["llm_call_count"] == 1
    assert interaction.paused and not interaction.ended
    start_interaction(resume=snapshot).end()
    assert last(analytics)["llm_call_count"] == 0
    assert finished == [True]


def test_bound_sync_completion_leaves_pause_resumable(analytics):
    interaction = start_interaction(user_id="u")

    def source() -> Iterator[str]:
        interaction.pause()
        yield "approval"

    assert list(interaction.bind(source())) == ["approval"]
    assert interaction.paused and not interaction.ended
    assert len(analytics.named("ai_response_received")) == 1
    interaction.resume()
    interaction.end()


async def test_bound_async_completion_leaves_pause_resumable(analytics):
    interaction = start_interaction(user_id="u")

    async def source() -> AsyncIterator[str]:
        interaction.pause()
        yield "approval"

    assert [v async for v in interaction.bind(source())] == ["approval"]
    assert interaction.paused and not interaction.ended
    assert len(analytics.named("ai_response_received")) == 1
    interaction.resume()
    interaction.end()


def test_pause_marks_state_before_redactor_reentry(analytics):
    observed = []

    def redact(text):
        observed.append(interaction.paused)
        interaction.end(status="error")
        interaction.pause()
        return text

    configure(capture_content=True, redact=redact)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    record(interaction)
    interaction.pause(response_text="approval")
    assert observed == [True]
    assert interaction.paused and not interaction.ended
    assert len(analytics.named("ai_response_received")) == 1
    assert last(analytics)["llm_call_count"] == 1


@pytest.mark.parametrize("reason", ["ttl_expired", "shutdown"])
def test_sdk_end_rechecks_pause_after_selection(analytics, reason):
    interaction = start_interaction(user_id="u")
    selected = list(_core._open_interactions.values())
    interaction.pause()
    for item in selected:
        item._end_by_sdk(reason)
    assert interaction.paused and not interaction.ended
    assert len(analytics.named("ai_response_received")) == 1


def test_paused_end_applies_client_disconnection(analytics):
    interaction = start_interaction(user_id="u")
    interaction.end(status="paused", client_disconnected=True)
    assert last(analytics)["client_disconnected"] is True


def test_pause_returns_a_json_snapshot(analytics):
    interaction = start_interaction(
        user_id="u", conversation_id="c", feature="f", account_id="acme", intent="refund", trace_id="t"
    )
    record(interaction)
    paused = interaction.pause(reason="approval")
    assert paused is not None
    assert isinstance(paused.pop("paused_at"), int)
    assert isinstance(paused.pop("pause_token"), str)
    assert paused == {
        "interaction_id": interaction.id,
        "conversation_id": "c",
        "user_id": "u",
        "feature": "f",
        "trigger": "user",
        "account_id": "acme",
        "intent": "refund",
        "trace_id": "t",
        "pause_count": 1,
        "total_paused_ms": 0,
    }
    assert json.loads(json.dumps(paused)) == paused
    assert interaction.paused and not interaction.ended
    interaction.end()


def test_pause_sends_the_response_text_and_extra_properties(analytics):
    configure(capture_content=True)
    interaction = start_interaction(user_id="u")
    interaction.pause(
        reason="human_input",
        response_text="Which account?",
        extra_properties={"step": "ask", "response_status": "success"},
    )
    props = last(analytics)
    assert props["response_status"] == "paused"
    assert props["pause_reason"] == "human_input"
    assert props["response_text"] == "Which account?"
    assert props["step"] == "ask"
    interaction.end()


def test_a_paused_run_outlives_the_ttl_and_shutdown(analytics):
    configure(limits={"interaction_ttl_ms": 1000})
    interaction = start_interaction(user_id="u")
    interaction.pause()
    assert id(interaction) not in _core._open_interactions
    interaction._started -= 1.001
    _core._next_sweep = 0.0
    start_interaction(user_id="u").end()
    shutdown()
    assert not interaction.ended
    assert [e["properties"]["response_status"] for e in analytics.named("ai_response_received")] == [
        "paused",
        "success",
    ]
    interaction.resume()
    assert _core._open_interactions.get(id(interaction)) is interaction
    interaction.end()


async def test_ai_interaction_and_ai_task_leave_a_paused_run_open(analytics):
    with ai_interaction(user_id="u") as a:
        a.pause()
    async with ai_task("job") as t:
        t.pause()
    assert not a.ended and not t.ended
    assert len(analytics.named("ai_response_received")) == 2


def test_a_paused_run_ends_when_its_body_raises(analytics):
    def run() -> None:
        with ai_interaction(user_id="u") as interaction:
            interaction.pause()
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        run()
    props = last(analytics)
    assert props["response_status"] == "error"
    assert props["error_type"] == "app_error"
    assert props["pause_count"] == 1


def test_paused_time_is_not_latency(analytics):
    interaction = start_interaction(user_id="u")
    interaction.pause()
    interaction._paused_at -= 5.0  # paused five seconds ago
    interaction.resume()
    record(interaction)
    interaction.end()
    props = last(analytics)
    assert props["total_paused_ms"] >= 5000
    assert props["latency_ms"] < 5000


def test_resume_from_a_snapshot(analytics):
    first = start_interaction(user_id="u", conversation_id="c", task_name="loop")
    record(first)
    paused = json.loads(json.dumps(first.pause()))
    paused["paused_at"] -= 3000  # paused three seconds ago, in another process
    resumed = start_interaction(resume=paused, user_id="other", prompt_text="ignored")
    assert resumed.id == first.id
    record(resumed)
    resumed.end()
    assert len(analytics.named("ai_user_prompt_created")) == 1
    final = analytics.named("ai_response_received")[-1]
    props = final["properties"]
    assert final["userId"] == "u"
    assert props["interaction_id"] == first.id
    assert props["conversation_id"] == "c"
    assert props["task_name"] == "loop"
    assert props["pause_count"] == 1
    assert props["llm_call_count"] == 1
    assert props["total_paused_ms"] >= 3000


def test_resume_from_an_unusable_snapshot_starts_a_new_interaction(analytics, caplog):
    with caplog.at_level(logging.WARNING, logger="rudderstack.ai"):
        interaction = start_interaction(user_id="u", resume={"pause_count": 1})
    assert interaction.id
    assert "resume" in caplog.text
    interaction.end()


def test_ai_task_started_is_off_by_default(analytics):
    with ai_task("job"):
        pass
    assert not analytics.named("ai_task_started")


def test_ai_task_started_is_sent_when_a_task_starts(analytics):
    configure(emit_task_started=True)
    with ai_task("job", trigger_source="schedule", account_id="acme"):
        assert len(analytics.named("ai_task_started")) == 1
    props = analytics.one("ai_task_started")["properties"]
    assert set(props) == {"conversation_id", "interaction_id", "account_id", "trigger_source", "task_name"}
    assert props["account_id"] == "acme"
    assert props["trigger_source"] == "schedule"
    assert props["task_name"] == "job"


def test_end_paused_is_resumable_and_counts_segments_once(analytics):
    interaction = start_interaction(user_id="u")
    for _ in range(2):
        interaction.record_call(
            provider="openai", model="gpt-4o-mini", input_tokens=10, output_tokens=2, cost_usd=0.01
        )
        assert interaction.end(status="paused", pause_reason="approval")["response_status"] == "paused"
        assert interaction.paused and not interaction.ended
        interaction.resume()
    interaction.record_call(
        provider="openai", model="gpt-4o-mini", input_tokens=10, output_tokens=2, cost_usd=0.01
    )
    interaction.end()
    segments = [e["properties"] for e in analytics.named("ai_response_received")]
    assert [s["response_status"] for s in segments] == ["paused", "paused", "success"]
    assert [s["llm_call_count"] for s in segments] == [1, 1, 1]
    assert [s["total_cost_usd"] for s in segments] == [0.01, 0.01, 0.01]
    assert all(s["interaction_id"] == interaction.id for s in segments)
    assert segments[-1]["pause_count"] == 2


def test_resume_does_not_inherit_another_actor_or_account(analytics):
    first = start_interaction(anonymous_id="visitor")
    snapshot = first.pause()
    with ai_context(user_id="other", account_id="other-account", feature="other-feature"):
        resumed = start_interaction(resume=snapshot)
        resumed.end()
    final = analytics.named("ai_response_received")[-1]
    assert not final.get("userId") and final["anonymousId"] == "visitor"
    assert "account_id" not in final["properties"] and "feature" not in final["properties"]


def test_rejects_a_snapshot_without_pause_timestamps_and_counters(analytics, caplog):
    first = start_interaction(user_id="u")
    with caplog.at_level(logging.WARNING, logger="rudderstack.ai"):
        resumed = start_interaction(
            user_id="u", resume={"interaction_id": first.id, "conversation_id": first.conversation_id}
        )
    assert resumed.id != first.id and "resume" in caplog.text
    first.end()
    resumed.end()


def test_concurrent_pauses_emit_one_segment(analytics, monkeypatch):
    import concurrent.futures
    import threading
    import time

    interaction = start_interaction(user_id="u")
    build = interaction._build_response_properties

    def slow_build(*args, **kwargs):
        time.sleep(0.02)
        return build(*args, **kwargs)

    monkeypatch.setattr(interaction, "_build_response_properties", slow_build)
    ready = threading.Barrier(2)

    def pause():
        ready.wait(timeout=5)
        return interaction.pause()

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        snapshots = list(pool.map(lambda _: pause(), range(2)))
    assert len(analytics.named("ai_response_received")) == 1
    completed = [snapshot for snapshot in snapshots if snapshot is not None]
    assert len(completed) == 1
    assert completed[0] == interaction.pause()


@pytest.mark.parametrize(
    "source", ["onError-call", "onError-tool", "redactor", "finalizer", "when", "properties", "delivery"]
)
def test_all_callback_types_release_lock_and_allow_lifecycle_reentry(analytics, monkeypatch, source):
    entered = []
    lock_available = []
    results = []

    def reenter():
        if entered:
            return
        entered.append(True)

        # A different thread must acquire it: RLock reentry alone hides callbacks under the lock.
        def probe():
            available = interaction._lock.acquire(timeout=1)
            lock_available.append(available)
            if available:
                interaction._lock.release()

        worker = threading.Thread(target=probe)
        worker.start()
        worker.join(timeout=2)
        results.extend(
            [
                interaction.pause(),
                interaction.end(),
                interaction.record_call(
                    provider="openai", model="m", response_id="callback", input_tokens=10, output_tokens=2
                ),
            ]
        )

    redact = reentrant_redactor(source, reenter)

    def when(args, result):
        if source == "when":
            reenter()
        return True

    def properties(args, result):
        if source == "properties":
            reenter()
        return {}

    configure(
        emit_llm_calls=True,
        capture_content=True,
        tool_breakdown=True,
        limits={"max_calls_per_interaction": 1},
        redact=redact,
        on_error=lambda error, info: reenter() if source.startswith("onError") else None,
        event_rules={"tools": {"lookup": {"event": "lookup_done", "when": when, "properties": properties}}},
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_call(
        provider="openai", model="m", response_id="initial", input_tokens=10, output_tokens=2
    )
    # No ID: the pause does not wait on it, so its rules run at pause.
    interaction.record_tool_call(tool_names=["lookup"])

    class BufferedStream:
        def finish_cancelled(self):
            if source == "finalizer":
                reenter()
            if source == "onError-call":
                interaction.record_call(
                    provider="openai", model="m", response_id="overflow", input_tokens=10, output_tokens=2
                )
            if source == "onError-tool":
                interaction.record_tool_call(tool_call_ids=["overflow"], tool_names=["other"])

    interaction.track_stream(BufferedStream())
    send = interaction._send

    def delivery(event, props, timestamp=None):
        send(event, props, timestamp)
        if source == "delivery" and event == "ai_response_received":
            reenter()

    monkeypatch.setattr(interaction, "_send", delivery)
    assert interaction.pause(response_text="approval") is not None
    assert entered == [True]
    assert lock_available == [True]
    assert results == [None, None, True]
    interaction.resume()
    interaction.end()
    segments = [e["properties"] for e in analytics.named("ai_response_received")]
    calls = 3 if source == "onError-call" else 2
    assert len(segments) == 2
    assert sum(p["llm_call_count"] for p in segments) == calls
    assert sum(p["total_tokens"] for p in segments) == calls * 12
    assert len(analytics.named("ai_llm_response_received")) == calls
    assert len(analytics.named("lookup_done")) == 1


@pytest.mark.parametrize("source", ["classifier", "evaluator"])
def test_background_callback_types_allow_lifecycle_reentry(analytics, source):
    results = []
    available = []

    def reenter():
        unlocked = interaction._lock.acquire(timeout=1)
        available.append(unlocked)
        if unlocked:
            interaction._lock.release()
        results.extend(
            [interaction.pause(), interaction.end(), interaction.record_call(provider="openai", model="m")]
        )

    def classify(turn):
        reenter()
        return {"intent": "other", "outcome": "resolved"}

    def evaluate(turn):
        reenter()
        return {"evaluation_name": "quality", "evaluator": "code", "score_value": 1}

    configure(
        classifier={"classify": classify} if source == "classifier" else None,
        evaluator=evaluate if source == "evaluator" else None,
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    record(interaction)
    interaction.end(response_text="done")
    assert rudderstack.ai.flush(5)
    assert available == [True]
    assert results == [None, None, False]
    assert len(analytics.named("ai_response_received")) == 1
    assert last(analytics)["total_tokens"] == 12
    assert (
        len(
            analytics.named(
                "ai_interaction_classified" if source == "classifier" else "ai_interaction_scored"
            )
        )
        == 1
    )


@pytest.mark.parametrize("kind", ["call", "tool"])
def test_capped_usage_is_published_before_on_error_can_pause(analytics, kind):
    snapshots = []
    configure(
        limits={"max_calls_per_interaction": 1},
        tool_breakdown=True,
        on_error=lambda error, info: snapshots.append(interaction.pause()),
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    if kind == "call":
        record(interaction)
        record(interaction)
    else:
        interaction.record_tool_call(tool_call_ids=["a"], tool_names=["a"])
        # Ran already: the pause does not wait on it.
        interaction.record_tool_result("a", error=False)
        # No ID: the pause does not wait on it either, so it is folded past the cap and counted now.
        interaction.record_tool_call(tool_names=["b"])
    assert len(snapshots) == 1 and snapshots[0] is not None
    key = "llm_call_count" if kind == "call" else "tool_call_count"
    assert last(analytics)[key] == 2
    interaction.resume()
    interaction.end()
    assert last(analytics)[key] == 0


@pytest.mark.parametrize("source", ["finalizer", "delivery"])
def test_callback_delegating_pause_to_another_thread_gets_in_progress(analytics, monkeypatch, source):
    nested = []

    def reenter():
        worker = threading.Thread(target=lambda: nested.append(interaction.pause()))
        worker.start()
        worker.join(timeout=1)
        assert not worker.is_alive(), "callback waited on its own pause flight"
        interaction.end()
        assert interaction.record_call(
            provider="openai", model="m", response_id="callback", input_tokens=10, output_tokens=2
        )
        assert interaction.pause() is None

    interaction = start_interaction(user_id="u", emit_prompt=False)
    record(interaction)

    BufferedStream = buffered_stream(source, reenter)

    interaction.track_stream(BufferedStream())
    send = interaction._send

    def delivery(event, props, timestamp=None):
        send(event, props, timestamp)
        if source == "delivery" and event == "ai_response_received" and props["response_status"] == "paused":
            reenter()

    monkeypatch.setattr(interaction, "_send", delivery)
    snapshot = interaction.pause()
    assert nested == [None]
    assert snapshot == interaction.pause()
    interaction.resume()
    interaction.end()
    segments = [e["properties"] for e in analytics.named("ai_response_received")]
    assert [p["llm_call_count"] for p in segments] == ([2, 0] if source == "finalizer" else [1, 1])
    assert sum(p["total_tokens"] for p in segments) == 24


@pytest.mark.parametrize("cap", [1, 1000])
@pytest.mark.parametrize("aggregate", [1, 3])
@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize("suffix", ["none", "failure", "success"])
def test_mixed_emitted_events_match_after_json_restoration(
    analytics, monkeypatch, cap, aggregate, failed, suffix
):
    def run(restore):
        start = len(analytics.events)
        configure(emit_llm_calls=True, tool_breakdown=True, limits={"max_calls_per_interaction": cap})
        interaction = start_interaction(
            user_id="u", interaction_id="round-trip", conversation_id="conversation", emit_prompt=False
        )
        interaction.record_call(
            provider="openai",
            model="gpt-4o-mini",
            response_id="first",
            input_tokens=10,
            output_tokens=2,
            cost_usd=0.01,
        )
        interaction.set_primary_model("initial-choice", "chosen")
        interaction.record_tool_call(tool_call_ids=["first-tool"], tool_names=["first-tool"])
        send = interaction._send

        def delivery(event, props, timestamp=None):
            send(event, props, timestamp)
            if event != "ai_response_received" or props.get("response_status") != "paused":
                return
            interaction.record_call(
                provider="openai",
                model="actual",
                response_id="pending-a",
                input_tokens=10,
                output_tokens=2,
                call_count=aggregate,
                cost_usd=0.02,
            )
            interaction.record_call(
                provider="openai",
                model="actual",
                response_id="pending-b",
                input_tokens=10,
                output_tokens=2,
                call_count=aggregate,
                cost_usd=0.03,
            )
            if failed:
                interaction.record_call(
                    provider="openai",
                    model="failed",
                    response_id="pending-fail",
                    input_tokens=10,
                    output_tokens=2,
                    error_type="api_error",
                    cost_usd=0.04,
                )
            interaction.record_tool_call(
                tool_call_ids=["pending-a", "pending-b"], tool_names=["tool-a", "tool-b"]
            )

        monkeypatch.setattr(interaction, "_send", delivery)
        snapshot = interaction.pause(reason="approval")
        monkeypatch.setattr(interaction, "_send", send)
        if restore:
            interaction = start_interaction(resume=json.loads(json.dumps(snapshot)))
        interaction.resume()
        interaction.set_primary_model("override", "chosen")
        assert not interaction.record_call(provider="openai", model="actual", response_id="first")
        if suffix != "none":
            interaction.record_call(
                provider="openai",
                model="later",
                response_id="suffix",
                input_tokens=10,
                output_tokens=2,
                error_type="api_error" if suffix == "failure" else None,
                cost_usd=0.05,
            )
        second = interaction.pause(reason="human_input")
        if restore:
            interaction = start_interaction(resume=json.loads(json.dumps(second)))
        interaction.resume()
        interaction.record_call(
            provider="openai",
            model="final",
            response_id="final",
            input_tokens=10,
            output_tokens=2,
            cost_usd=0.06,
        )
        interaction.record_tool_call(tool_call_ids=["final-tool"], tool_names=["final-tool"])
        interaction.end()
        return [
            {
                "event": e["event"],
                "properties": {
                    key: value
                    for key, value in e["properties"].items()
                    if key not in ("latency_ms", "total_paused_ms")
                },
            }
            for e in analytics.events[start:]
        ]

    expected = run(False)
    restored = run(True)
    assert restored == expected
    responses = [e["properties"] for e in restored if e["event"] == "ai_response_received"]
    assert len(responses) == 3
    assert responses[1]["primary_model"] == ("later" if suffix == "success" else "override")
    assert responses[1]["primary_provider"] == ("openai" if suffix == "success" else "chosen")


@pytest.mark.parametrize("restore", [False, True])
@pytest.mark.parametrize("cap", [1, 1000])
def test_pause_preserves_server_fields_and_pending_credits(analytics, monkeypatch, restore, cap):
    configure(emit_llm_calls=True, credits=lambda call: 2, limits={"max_calls_per_interaction": cap})
    interaction = start_interaction(
        user_id="u", one_shot=True, agent_version="v2", variant="control", emit_prompt=False
    )
    interaction.set_confidence("high")
    interaction.record_compaction()
    interaction.record_call(provider="openai", model="m", input_tokens=5, output_tokens=2)
    send = interaction._send

    def delivery(event, props, timestamp=None):
        send(event, props, timestamp)
        if event != "ai_response_received" or props.get("response_status") != "paused":
            return
        interaction.record_compaction(2)
        for purpose in ("answer", "reasoning", "reasoning"):
            interaction.record_call(
                provider="openai",
                model="m",
                input_tokens=5,
                output_tokens=2,
                call_purpose=purpose,
                fallback_used=True,
                byok=False,
                started_ns=1_000_000_000,
                ended_ns=1_010_000_000,
                first_token_ns=1_003_000_000,
            )

    monkeypatch.setattr(interaction, "_send", delivery)
    snapshot = interaction.pause(reason="approval")
    assert snapshot is not None
    monkeypatch.setattr(interaction, "_send", send)
    if restore:
        interaction = start_interaction(resume=json.loads(json.dumps(snapshot)), agent_version="wrong")
    interaction.resume()
    interaction.end(status="blocked", block_reason="policy")
    responses = [e["properties"] for e in analytics.named("ai_response_received")]
    assert [p["llm_call_count"] for p in responses] == [1, 3]
    assert [p["total_credits"] for p in responses] == [2, 6]
    assert [p["compaction_count"] for p in responses] == [1, 2]
    assert responses[-1]["block_reason"] == "policy"
    for properties in responses:
        assert properties["agent_version"] == "v2"
        assert properties["variant"] == "control"
        assert properties["confidence"] == "high"
        assert properties["conversation_id"] == properties["interaction_id"]
    entries = responses[-1]["usage_breakdown"]
    assert {p["call_purpose"]: p["credits"] for p in entries} == {"answer": 2, "reasoning": 4}
    for pending in snapshot["pending_calls"]:
        assert pending["fallback_used"] is True
        assert pending["byok"] is False
        assert pending["latency_ms"] == 10
        assert pending["time_to_first_token_ms"] == 3


@pytest.mark.parametrize("threaded", [False, True])
def test_review_credit_hook_pause_refused_keeps_accepted_call(analytics, threaded):
    def credits(call):
        if threaded:
            thread = threading.Thread(target=interaction.pause)
            thread.start()
            thread.join(timeout=1)
            assert not thread.is_alive()
        else:
            interaction.pause()
        return 2

    configure(credits=credits)
    with ai_interaction(user_id="u") as interaction:
        interaction._pause_pricing_wait_s = 0.01
        assert interaction.record_call(provider="openai", model="m", input_tokens=5)
        assert not interaction.paused
    assert [p["properties"]["llm_call_count"] for p in analytics.named("ai_response_received")] == [1]
    assert last(analytics)["total_credits"] == 2


def test_review_duplicate_does_not_resume_pause(analytics):
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="m", response_id="same")
        interaction.pause()
        assert not interaction.record_call(provider="openai", model="m", response_id="same")
        assert interaction.paused
    assert len(analytics.named("ai_response_received")) == 1


def test_counterpart_of_usage_accepted_during_pause_delivery_does_not_resume(analytics, monkeypatch):
    interaction = start_interaction(user_id="u")
    send = interaction._send

    def delivering(event, props, timestamp=None):
        if event == "ai_response_received" and props["response_status"] == "paused":
            interaction.record_call(provider="openai", model="m", response_id="late", input_tokens=5)
        return send(event, props, timestamp)

    monkeypatch.setattr(interaction, "_send", delivering)
    interaction.pause()
    assert interaction.paused
    assert interaction.record_span_call(
        provider="openai", model="m", response_id="late", started_ns=100, ended_ns=200
    )
    assert interaction.paused


@pytest.mark.parametrize("reason", [["approval"], {"a": 1}, 3])
def test_pause_with_a_non_string_reason_sends_other(analytics, reason):
    interaction = start_interaction(user_id="u")
    assert interaction.pause(reason=reason) is not None
    assert analytics.one("ai_response_received")["properties"]["pause_reason"] == "other"


def test_snapshot_is_taken_with_the_last_pending_tool_check(analytics, monkeypatch):
    configure(event_rules={"tools": {"late": {"event": "late_done"}}})
    interaction = start_interaction(user_id="u", emit_prompt=False)
    prepare = interaction._prepare_pending_tool_rules

    def prepare_then_race(**kwargs):
        snapshot = prepare(**kwargs)
        interaction.record_tool_call(tool_names=["late"], tool_call_ids=["raced"])  # after the check
        return snapshot

    monkeypatch.setattr(interaction, "_prepare_pending_tool_rules", prepare_then_race)
    snapshot = interaction.pause()
    assert "pending_tools" not in snapshot


@pytest.mark.parametrize("task", [False, True])
@pytest.mark.parametrize("ambient", [False, True])
def test_review_resumed_body_uses_snapshot_scope(analytics, task, ambient):
    first = start_interaction(
        user_id="saved", conversation_id="saved-conversation", feature="chat", surface="web"
    )
    snapshot = json.loads(json.dumps(first.pause()))
    scope = (
        {"user_id": "other", "conversation_id": "other-conversation", "feature": "other", "surface": "ide"}
        if ambient
        else {}
    )
    with ai_context(**scope):
        run = (
            ai_task("worker", resume=snapshot, user_id="wrong", flush=False)
            if task
            else ai_interaction(resume=snapshot)
        )
        with run as interaction:
            assert rudderstack.ai.current_context().feature == "chat"
            rudderstack.ai.track_action("accepted", interaction_id=interaction.id)
    event = analytics.one("ai_user_action")
    assert event["userId"] == "saved"
    assert event["properties"]["conversation_id"] == "saved-conversation"
    assert event["properties"]["surface"] == "web"


@pytest.mark.parametrize("later_call", [False, True])
def test_review_json_pending_selections_match_in_process(analytics, monkeypatch, later_call):
    interaction = start_interaction(user_id="u", emit_prompt=False)
    send = interaction._send

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if event == "ai_response_received":
            record(interaction)
            interaction.set_primary_model("chosen", "custom")
            interaction.note_outcome("blocked")

    monkeypatch.setattr(interaction, "_send", deliver)
    snapshot = json.loads(json.dumps(interaction.pause()))
    monkeypatch.setattr(interaction, "_send", send)
    restored = start_interaction(resume=snapshot)
    for segment in (interaction, restored):
        segment.resume()
        if later_call:
            record(segment)
        segment.end()
    responses = [e["properties"] for e in analytics.named("ai_response_received")][1:]
    for field in ("response_status", "primary_model", "primary_provider"):
        assert responses[0].get(field) == responses[1].get(field)


def test_review_langchain_resumes_before_first_token(analytics, monkeypatch):
    from rudderstack.ai.langchain import RudderStackCallbackHandler

    clock = [100.0]
    monkeypatch.setattr(_core.time, "monotonic", lambda: clock[0])
    with ai_interaction(user_id="u") as interaction:
        interaction.pause()
        clock[0] = 110.0
        handler = RudderStackCallbackHandler()
        run_id = uuid4()
        handler.on_llm_start({}, ["hello"], run_id=run_id)
        assert not interaction.paused
        clock[0] = 110.05
        handler.on_llm_new_token("hello", run_id=run_id)
        clock[0] = 111.0
        interaction.record_call(provider="openai", model="m")
    assert last(analytics)["time_to_first_token_ms"] == 50
    assert last(analytics)["total_paused_ms"] >= 0


def test_review_task_started_catalog_fields():
    catalog = (Path(__file__).parents[1] / "spec/rudderstack-catalog/tracking-plan.yaml").read_text()
    rule = catalog.split("id: ai_task_started_rule", 1)[1].split("- type: event_rule", 1)[0]
    for field in ("sample_rate", "agent_version", "variant"):
        assert f"#property:{field}" in rule


def test_span_output_is_published_before_on_error_can_pause(analytics):
    configure(limits={"max_calls_per_interaction": 1}, on_error=lambda error, info: interaction.pause())
    interaction = start_interaction(user_id="u", emit_prompt=False, capture_content=True)
    for n, text in enumerate(("one", "two")):
        interaction.record_span_call(
            provider="openai",
            model="m",
            response_id=f"r{n}",
            input_tokens=5,
            output_tokens=1,
            started_ns=n * 10**9,
            ended_ns=n * 10**9 + 10**8,
            output_text=text,
        )
    paused = last(analytics)
    assert paused["response_status"] == "paused"
    assert paused["llm_call_count"] == 2
    assert paused["response_text"] == "two"


def test_repeated_pending_tool_id_resumes_a_paused_run(analytics, monkeypatch):
    """A tool record resumes a paused run even when its ID is already known."""
    interaction = start_interaction(user_id="u", emit_prompt=False)
    send = interaction._send

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if event == "ai_response_received":
            interaction.record_tool_call(tool_call_ids=["a"], tool_names=["a"])

    monkeypatch.setattr(interaction, "_send", deliver)
    assert interaction.pause() is not None
    monkeypatch.setattr(interaction, "_send", send)
    assert interaction.paused
    interaction.record_tool_call(tool_call_ids=["a"], tool_names=["a"])
    assert not interaction.paused


def test_finished_pause_does_not_clear_a_later_pause_guard(analytics, monkeypatch):
    interaction = start_interaction(user_id="u", emit_prompt=False)
    prepare = interaction._prepare_pending_tool_rules

    def prepare_then_race(**kwargs):
        snapshot = prepare(**kwargs)
        interaction.resume()
        with interaction._lock:  # a second pause begins before the first returns
            interaction._pausing = True
        return snapshot

    monkeypatch.setattr(interaction, "_prepare_pending_tool_rules", prepare_then_race)
    interaction.pause()
    assert interaction._pausing


def test_recorded_answer_text_is_published_before_on_error_can_end(analytics):
    seen = []

    def classify(turn):
        seen.append(turn.answer)
        return {"intent": "other", "outcome": "resolved"}

    configure(
        limits={"max_calls_per_interaction": 1},
        classifier={"classify": classify},
        on_error=lambda error, info: interaction.end(),
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_call(provider="openai", model="m", output_text="first")
    interaction.record_call(provider="openai", model="m", output_text="second")
    assert interaction.ended
    assert rudderstack.ai.flush(5)
    assert seen == ["second"]


def test_oversized_pause_extras_are_dropped_to_keep_the_segment_usage(analytics):
    interaction = start_interaction(user_id="u", emit_prompt=False)
    record(interaction)
    interaction.pause(extra_properties={"blob": "x" * 40000})
    sent = last(analytics)
    assert "blob" not in sent
    assert sent["total_tokens"] == 12
    interaction.end()


@pytest.mark.parametrize("via_json", [False, True])
def test_restore_ignores_unknown_snapshot_keys(analytics, via_json):
    """A snapshot from an SDK that adds fields (``counted_tool_ids``) restores with the same totals."""

    def totals(extra: dict[str, Any]) -> dict[str, Any]:
        analytics.events.clear()
        interaction = start_interaction(user_id="u", emit_prompt=False)
        record(interaction)
        snapshot = interaction.pause()
        assert snapshot is not None
        snapshot = {**snapshot, **extra}
        restored = start_interaction(resume=json.loads(json.dumps(snapshot)) if via_json else snapshot)
        assert not restored._untracked
        record(restored)
        restored.end()
        props = last(analytics)
        return {
            k: props[k]
            for k in ("llm_call_count", "total_input_tokens", "total_output_tokens", "pause_count")
        }

    assert totals({"counted_tool_ids": ["call_1"]}) == totals({})
