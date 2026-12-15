"""Concurrent call enrichment preserves authoritative usage, flags and pricing."""

import json
import threading
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from rudderstack.ai import configure, start_interaction
from test_pending_call_accounting import review_pending

CALL = {
    "provider": "openai",
    "model": "gpt-4o",
    "response_id": "r",
    "started_ns": 100_000_000,
    "ended_ns": 110_000_000,
    "input_tokens": 10,
}


@pytest.mark.parametrize("mode", ["segment", "in-process", "json"])
@pytest.mark.parametrize("threaded", [False, True])
@pytest.mark.parametrize("same_credits", [False, True])
def test_blocked_repeat_preserves_authoritative_twin(analytics, monkeypatch, mode, threaded, same_credits):
    entered = threading.Event()
    release = threading.Event()
    nested = False

    def hook(c):
        nonlocal nested
        if c.agent_name == "planner" and c.input_tokens == 10 and not nested:
            nested = True
            if threaded:
                entered.set()
                assert release.wait(3)
            else:
                i.record_call(**{**CALL, "input_tokens": 100, "call_purpose": "answer"})
        return 10 if same_credits and c.input_tokens == 100 else c.input_tokens

    configure(credits=hook, emit_llm_calls=True)
    i = review_pending(monkeypatch, mode, lambda target: target.record_span_call(**CALL))
    if threaded:
        thread = threading.Thread(target=lambda: i.record_span_call(**CALL, agent_name="planner"))
        thread.start()
        assert entered.wait(3)
        try:
            i.record_call(**{**CALL, "input_tokens": 100, "call_purpose": "answer"})
        finally:
            release.set()
            thread.join(3)
        assert not thread.is_alive()
    else:
        i.record_span_call(**CALL, agent_name="planner")
    i.end()
    p = analytics.named("ai_response_received")[-1]["properties"]
    assert p["total_input_tokens"] == 100
    assert p["total_credits"] == (10 if same_credits else 100)
    assert p["usage_breakdown"][0]["call_purpose"] == "answer"
    assert p["usage_breakdown"][0]["agent_name"] == "planner"


@pytest.mark.parametrize("mode", ["segment", "in-process", "json"])
@pytest.mark.parametrize("matched", [False, True])
@pytest.mark.parametrize("initial", [False, True])
@pytest.mark.parametrize("field", ["byok", "fallback_used"])
def test_repeat_flags_update_held_events(analytics, monkeypatch, mode, matched, initial, field):
    configure(emit_llm_calls=True, credits=lambda c: 20 if getattr(c, field) else 10)

    def record(i):
        i.record_span_call(
            **{
                **CALL,
                "response_id": "barrier",
                "model": "barrier",
                "input_tokens": 0,
                "cost_usd": 0,
                "credits": 0,
                "started_ns": 50_000_000,
                "ended_ns": 60_000_000,
            }
        )
        i.record_span_call(**CALL, **{field: initial})
        if matched:
            i.record_call(**CALL, **{field: initial})

    i = review_pending(monkeypatch, mode, record)
    i.record_span_call(**CALL, **{field: not initial})
    i.end()
    p = analytics.named("ai_response_received")[-1]["properties"]
    assert p["total_credits"] == (10 if initial else 20)
    event = next(
        e["properties"]
        for e in analytics.named("ai_llm_response_received")
        if e["properties"].get("response_id") == "r"
    )
    assert event[field] is not initial


def test_aggregate_pending_snapshots_rank_reports(analytics):
    fixture = json.loads(
        (Path(__file__).parents[1] / "spec/fixtures/pause-pending-usage-v0.1.json").read_text()
    )["cross_sdk"]["aggregate_report_order"]
    configure(emit_llm_calls=True)
    for entry in fixture["snapshots"]:
        i = start_interaction(resume=entry["snapshot"])
        i.record_call(
            **{
                **CALL,
                "model": "gpt-4.1",
                "response_id": "second",
                "started_ns": 200_000_000,
                "ended_ns": 210_000_000,
            }
        )
        i.record_call(
            **{
                **CALL,
                "model": "gpt-4o-mini",
                "response_id": "third",
                "input_tokens": 20,
                "started_ns": 300_000_000,
                "ended_ns": 310_000_000,
            }
        )
        i.end()
        p = analytics.named("ai_response_received")[-1]["properties"]
        assert {k: p.get(k) for k in fixture["expected"]} == fixture["expected"]


@pytest.mark.parametrize("response_id", [None, "r"])
def test_authoritative_usage_keeps_explicit_twin_credits(analytics, response_id):
    priced = []
    configure(credits=lambda c: priced.append(c.input_tokens) or c.input_tokens)
    i = start_interaction(user_id="u", emit_prompt=False)
    i.record_span_call(**{**CALL, "response_id": response_id, "input_tokens": 3}, credits=7)
    i.record_call(**{**CALL, "response_id": response_id})
    i.end()
    assert analytics.named("ai_response_received")[-1]["properties"]["total_credits"] == 7
    assert priced == []


def test_credit_callback_is_immutable(analytics):
    def hook(c):
        for field, value in [
            ("cost_usd", 900),
            ("reasoning_tokens", 900),
            ("byok", True),
            ("fallback_used", True),
        ]:
            with pytest.raises(FrozenInstanceError):
                setattr(c, field, value)
        return

    configure(credits=hook)
    i = start_interaction(user_id="u", emit_prompt=False)
    i.record_span_call(
        **CALL, output_tokens=10, cost_usd=0.01, reasoning_tokens=2, byok=False, fallback_used=False
    )
    i.record_span_call(**CALL, call_purpose="answer")
    i.end()
    p = analytics.named("ai_response_received")[-1]["properties"]
    assert p["total_cost_usd"] == 0.01 and p["total_reasoning_tokens"] == 2


@pytest.mark.parametrize("mode", ["segment", "in-process", "json"])
def test_pricing_revision_rejects_stale_equal_credits(analytics, monkeypatch, mode):
    nested = False

    def hook(c):
        nonlocal nested
        if c.input_tokens == 10 and c.agent_name == "planner" and not nested:
            nested = True
            i.record_call(**{**CALL, "input_tokens": 100})
            return 10
        return 5

    configure(emit_llm_calls=True, credits=hook)
    i = review_pending(monkeypatch, mode, lambda target: target.record_span_call(**CALL))
    i.record_span_call(**CALL, agent_name="planner")
    i.end()
    p = analytics.named("ai_response_received")[-1]["properties"]
    assert p["total_input_tokens"] == 100 and p["total_credits"] == 5
