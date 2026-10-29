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


def _twin_credits():
    import json
    from pathlib import Path

    return json.loads((Path(__file__).parents[1] / "spec/fixtures/twin-credits-v0.1.json").read_text())[
        "cases"
    ]


@pytest.mark.parametrize("fixture", _twin_credits(), ids=lambda c: c["name"])
def test_shared_twin_credits(analytics, fixture):
    configure(analytics=analytics, credits=lambda c: fixture["hook"].get(str(c.input_tokens)))
    with ai_interaction(user_id="u") as interaction:
        for report in fixture["reports"]:
            fields = {k: v for k, v in report.items() if k != "from_span"}
            record = interaction.record_span_call if report["from_span"] else interaction.record_call
            record(provider="openai", model="m", started_ns=100, ended_ns=200, **fields)
    response = analytics.one("ai_response_received")["properties"]
    assert response["llm_call_count"] == 1
    assert response["total_input_tokens"] == fixture["input_tokens"]
    group = response["usage_breakdown"][0]
    if "credits" in fixture:
        assert response["total_credits"] == group["credits"] == fixture["credits"]
    else:
        assert "total_credits" not in response
        assert "credits" not in group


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
        if not done.wait(1):
            blocked.append(True)
        return 2

    configure(analytics=analytics, credits=price)
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="m")
        for thread in threads:
            thread.join(timeout=1)
    assert not blocked
    assert analytics.one("ai_response_received")["properties"]["confidence"] == "high"


def _context_errors():
    import json
    from pathlib import Path

    return json.loads((Path(__file__).parents[1] / "spec/fixtures/context-errors-v0.1.json").read_text())[
        "cases"
    ]


@pytest.mark.parametrize("fixture", _context_errors(), ids=lambda c: c["name"])
def test_shared_context_signals(fixture):
    error = Exception(fixture["message"])
    error.status_code = fixture["status"]
    error.code = fixture.get("code")
    assert error_type_for_exception(error) == fixture["expected"]


def test_credit_hook_reentrant_response_keeps_agent_and_counts_once(analytics):
    def price(call):
        interaction.record_call(provider="openai", model="m", response_id="same", credits=0)
        return 2

    configure(analytics=analytics, credits=price)
    with ai_interaction(user_id="u") as interaction:
        assert not interaction.record_call(
            provider="openai", model="m", response_id="same", agent_name="planner"
        )
    response = analytics.one("ai_response_received")["properties"]
    assert response["llm_call_count"] == 1
    assert response["total_credits"] == 0
    assert response["usage_breakdown"][0]["agent_name"] == "planner"


def test_credit_hook_can_end_the_interaction(analytics):
    def price(call):
        interaction.end()
        return 2

    configure(analytics=analytics, credits=price)
    with ai_interaction(user_id="u") as interaction:
        assert not interaction.record_call(provider="openai", model="m")
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 0


@pytest.mark.parametrize("from_span", [False, True], ids=["outer-wrapper", "outer-span"])
def test_credit_hook_reentrant_twin_counts_once_with_authoritative_usage(analytics, from_span):
    hook_calls = []

    def price(call):
        hook_calls.append(call)
        inner = interaction.record_call if from_span else interaction.record_span_call
        input_tokens = 10 if from_span else 1
        assert inner(
            provider="openai",
            model="m",
            started_ns=100,
            ended_ns=100,
            input_tokens=input_tokens,
            credits=input_tokens / 5,
        )
        return call.input_tokens / 5

    configure(analytics=analytics, emit_llm_calls=True, credits=price)
    with ai_interaction(user_id="u") as interaction:
        outer = interaction.record_span_call if from_span else interaction.record_call
        assert not outer(
            provider="openai",
            model="m",
            started_ns=100,
            ended_ns=100,
            input_tokens=1 if from_span else 10,
        )
    assert len(hook_calls) == 1
    assert len(analytics.named("ai_llm_response_received")) == 1
    response = analytics.one("ai_response_received")["properties"]
    assert response["llm_call_count"] == 1
    assert response["total_input_tokens"] == response["total_tokens"] == 10
    assert response["total_credits"] == 2
    group = response["usage_breakdown"][0]
    assert group["call_count"] == 1
    assert group["input_tokens"] == 10
    assert group["credits"] == 2


@pytest.mark.parametrize("amounts", [[1e308], [1e308, 1e308]])
def test_review_unrepresentable_credits_keep_response(analytics, amounts):
    with ai_interaction(user_id="u") as interaction:
        for amount in amounts:
            interaction.record_call(provider="openai", model="m", credits=amount)
    props = analytics.one("ai_response_received")["properties"]
    assert props["llm_call_count"] == len(amounts)
    assert "total_credits" not in props
    assert all("credits" not in group for group in props["usage_breakdown"])


def test_review_context_code_without_http_status():
    error = Exception("")
    error.code = "context_window_exceeded"
    assert error_type_for_exception(error) == "context_limit"


@pytest.mark.parametrize("amount", [-1, math.nan, math.inf, True, "bad"])
def test_review_invalid_credit_hook_reports_callback_error(analytics, amount):
    errors = []
    configure(credits=lambda call: amount, on_error=lambda error, info: errors.append(info))
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="m")
    assert errors == [{"kind": "user_callback", "where": "credits"}]
    assert "total_credits" not in analytics.one("ai_response_received")["properties"]


def test_review_client_limit_has_browser_diff_row():
    from rudderstack.ai.check._what_changes import _row_key

    assert (
        _row_key({"event": "ai_limit_reached", "properties": {"source": "client"}})
        == "ai_limit_reached (browser)"
    )
