"""Second-review variants for SDK-6942."""

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from rudderstack.ai import configure, start_interaction

CALL = {
    "provider": "openai",
    "model": "gpt-4o",
    "response_id": "r",
    "started_ns": 100_000_000,
    "ended_ns": 110_000_000,
    "input_tokens": 10,
}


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
def test_authoritative_twins_reprice(analytics, response_id):
    priced = []
    configure(credits=lambda c: priced.append(c.input_tokens) or c.input_tokens)
    i = start_interaction(user_id="u", emit_prompt=False)
    i.record_span_call(**{**CALL, "response_id": response_id, "input_tokens": 3}, credits=7)
    i.record_call(**{**CALL, "response_id": response_id})
    i.end()
    assert analytics.named("ai_response_received")[-1]["properties"]["total_credits"] == 10
    assert priced == [10]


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
