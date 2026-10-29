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


@pytest.mark.parametrize("adapter_first", [False, True])
def test_twin_credits_follow_authoritative_usage(analytics, adapter_first):
    configure(analytics=analytics, credits=lambda c: c.input_tokens)
    with ai_interaction(user_id="u") as interaction:
        fields = {"provider": "openai", "model": "m", "started_ns": 100, "ended_ns": 200}
        reports = [(interaction.record_span_call, 1), (interaction.record_call, 10)]
        if adapter_first:
            reports.reverse()
        for record, tokens in reports:
            record(**fields, input_tokens=tokens)
    response = analytics.one("ai_response_received")["properties"]
    assert response["llm_call_count"] == 1
    assert response["total_input_tokens"] == response["total_credits"] == 10
    assert response["usage_breakdown"][0]["credits"] == 10


def test_twin_unknown_credits_clear_stale_amount(analytics):
    configure(analytics=analytics, credits=lambda c: 1 if c.input_tokens == 1 else None)
    with ai_interaction(user_id="u") as interaction:
        fields = {"provider": "openai", "model": "m", "started_ns": 100, "ended_ns": 200}
        interaction.record_span_call(**fields, input_tokens=1)
        interaction.record_call(**fields, input_tokens=10)
    response = analytics.one("ai_response_received")["properties"]
    assert "total_credits" not in response
    assert "credits" not in response["usage_breakdown"][0]


def test_credit_hook_can_wait_for_interaction_update_from_thread(analytics):
    import threading

    blocked = []
    threads = []

    def price(call):
        done = threading.Event()

        def update():
            interaction.record_tool_call()
            interaction.set_confidence("high")
            done.set()

        thread = threading.Thread(target=update)
        threads.append(thread)
        thread.start()
        if not done.wait(0.1):
            blocked.append(True)
        return 2

    configure(analytics=analytics, credits=price)
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="m")
        for thread in threads:
            thread.join(timeout=1)
    assert not blocked
    assert analytics.one("ai_response_received")["properties"]["confidence"] == "high"
