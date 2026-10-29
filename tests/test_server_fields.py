import math

import pytest

from rudderstack.ai import (
    ai_interaction,
    configure,
    error_type_for_exception,
    track_limit_reached,
)


def test_credits_invalid_missing_and_overflow_never_emit_partial_totals(analytics):
    configure(
        analytics=analytics,
        credits=lambda c: 2 if c.model == "priced" else None,
        limits={"max_calls_per_interaction": 1},
    )
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="priced", call_purpose="plan")
        interaction.record_call(provider="openai", model="priced", call_purpose="answer", credits=3)
        interaction.record_call(provider="openai", model="priced", call_purpose="answer", credits=4)
    response = analytics.one("ai_response_received")["properties"]
    assert response["total_credits"] == 9
    assert [entry["credits"] for entry in response["usage_breakdown"]] == [2, 7]


@pytest.mark.parametrize("amount", [-1, math.inf, math.nan, True])
def test_invalid_credits_are_omitted(analytics, amount):
    configure(analytics=analytics, credits=lambda c: amount)
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="m")
    assert "total_credits" not in analytics.one("ai_response_received")["properties"]


def test_credit_hook_skips_failed_cancelled_unknown_usage(analytics):
    seen = []

    def price(call):
        seen.append(call)
        return 5

    configure(analytics=analytics, credits=price)
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="m")
        interaction.record_call(provider="openai", model="m", error_type="rate_limit")
        interaction.record_call(provider="openai", model="m", error_type="cancelled", credits=9)
        interaction.record_call(provider="openai", model="m", usage_known=False)
    assert len(seen) == 1
    assert "total_credits" not in analytics.one("ai_response_received")["properties"]


def test_zero_timing_false_flags_and_unknown_timing(analytics):
    configure(analytics=analytics, emit_llm_calls=True)
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(
            provider="openai",
            model="m",
            started_ns=100,
            ended_ns=100,
            first_token_ns=100,
            fallback_used=False,
            byok=False,
        )
        interaction.record_call(provider="openai", model="m")
    first, second = [event["properties"] for event in analytics.named("ai_llm_response_received")]
    assert first["latency_ms"] == first["time_to_first_token_ms"] == 0
    assert first["byok"] is first["fallback_used"] is False
    assert "latency_ms" not in second
    assert "time_to_first_token_ms" not in second


def test_context_limit_message_cannot_override_http_auth_error():
    error = Exception("context window is unavailable")
    error.status_code = 403
    assert error_type_for_exception(error) == "auth_error"


def test_limit_event_schema_and_identity(analytics):
    configure(analytics=analytics)
    track_limit_reached("credits", user_id="u", feature="chat")
    event = analytics.one("ai_limit_reached")
    assert event["properties"] == {"limit_type": "credits", "feature": "chat"}
