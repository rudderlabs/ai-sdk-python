import pytest

from rudderstack.ai import clear_prices, configure, register_price, start_interaction


@pytest.mark.parametrize("span_first", [False, True])
@pytest.mark.parametrize("priced_wrapper", [False, True])
def test_dated_twin_amounts_follow_kept_usage(analytics, span_first, priced_wrapper):
    configure(emit_llm_calls=True, credits=lambda c: c.input_tokens)
    clear_prices()
    register_price("gpt-4o-2024-08-06", input_per_mtok=1000000, output_per_mtok=0)
    if priced_wrapper:
        register_price("gpt-4o", input_per_mtok=2000000, output_per_mtok=0)
    i = start_interaction(user_id="u")
    s = {
        "provider": "openai",
        "model": "gpt-4o-2024-08-06",
        "input_tokens": 10,
        "started_ns": 100000000,
        "ended_ns": 110000000,
    }
    w = dict(s, model="gpt-4o", input_tokens=100)
    reports = [(i.record_span_call, s), (i.record_call, w)]
    for record, call in reports if span_first else reversed(reports):
        record(**call)
    i.end()
    response = analytics.one("ai_response_received")["properties"]
    call = analytics.one("ai_llm_response_received")["properties"]
    assert response["total_input_tokens"] == 100
    assert response["total_credits"] == call["credits"] == 100
    if priced_wrapper:
        assert response["total_cost_usd"] == call["cost_usd"] == 200
    else:
        assert "total_cost_usd" not in response
        assert "cost_usd" not in call


@pytest.mark.parametrize("terminal", ["cancelled", "timeout", "api_error"])
def test_unset_span_preserves_wrapper_failure(analytics, terminal):
    configure(emit_llm_calls=True)
    i = start_interaction(user_id="u")
    w = {
        "provider": "openai",
        "model": "gpt-4o",
        "response_id": "unset",
        "input_tokens": 10,
        "started_ns": 100000000,
        "ended_ns": 110000000,
    }
    i.record_call(**w, error_type=terminal)
    i.record_span_call(**w)
    i.end()
    response = analytics.one("ai_response_received")["properties"]
    call = analytics.one("ai_llm_response_received")["properties"]
    assert response["error_type"] == call["error_type"] == terminal
    assert response["usage_breakdown"][0]["error_count"] == 1


@pytest.mark.parametrize("error", ["api_error", "timeout", "rate_limit", "cancelled"])
@pytest.mark.parametrize("span_first", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_failed_twin_pricing_provenance_survives_json(analytics, monkeypatch, error, span_first, explicit):
    from test_pending_call_accounting import review_pending

    configure(emit_llm_calls=True, credits=lambda _: 7)
    register_price("gpt-4o", input_per_mtok=1_000_000, output_per_mtok=0)
    common = {"provider": "openai", "model": "gpt-4o", "started_ns": 100_000_000, "ended_ns": 110_000_000}
    span = {
        **common,
        "from_span": True,
        "input_tokens": 10,
        **({"cost_usd": 3, "credits": 5} if explicit else {}),
    }
    wrapper = {**common, "error_type": error, "usage_known": False}
    first, second = (span, wrapper) if span_first else (wrapper, span)
    interaction = review_pending(monkeypatch, "json", lambda i: i._record(**first))
    interaction._record(**second)
    interaction.end()
    response = analytics.named("ai_response_received")[-1]["properties"]
    call = analytics.one("ai_llm_response_received")["properties"]
    assert response["error_type"] == call["error_type"] == error
    if explicit:
        assert response["total_cost_usd"] == call["cost_usd"] == 3
        assert response["total_credits"] == call["credits"] == 5
    else:
        assert "total_cost_usd" not in response and "cost_usd" not in call
        assert "total_credits" not in response and "credits" not in call


@pytest.mark.parametrize("span_first", [False, True])
@pytest.mark.parametrize("wrapper_cost", [0.10, None])
def test_failed_twins_prefer_wrapper_cost_and_credits_independently(analytics, span_first, wrapper_cost):
    configure(emit_llm_calls=True)
    interaction = start_interaction(user_id="u")
    common = {
        "provider": "openai",
        "model": "gpt-4o",
        "error_type": "api_error",
        "usage_known": False,
        "started_ns": 100_000_000,
        "ended_ns": 110_000_000,
    }
    reports = [(interaction.record_call, wrapper_cost, 0), (interaction.record_span_call, 0.50, 7)]
    for record, cost, credits in reversed(reports) if span_first else reports:
        record(**common, cost_usd=cost, credits=credits)
    interaction.end()

    response = analytics.one("ai_response_received")["properties"]
    call = analytics.one("ai_llm_response_received")["properties"]
    group = response["usage_breakdown"][0]
    assert response["llm_call_count"] == 1
    assert response["total_cost_usd"] == group["cost_usd"] == call["cost_usd"] == (wrapper_cost or 0.50)
    assert response["total_credits"] == group["credits"] == call["credits"] == 0


@pytest.mark.parametrize("span_first", [False, True])
def test_failed_twins_keep_explicit_credits_when_only_the_other_report_has_cost(analytics, span_first):
    configure(emit_llm_calls=True)
    interaction = start_interaction(user_id="u")
    common = {
        "provider": "openai",
        "model": "gpt-4o",
        "response_id": "failed-twin",
        "error_type": "api_error",
        "usage_known": False,
        "started_ns": 100_000_000,
        "ended_ns": 110_000_000,
    }
    reports = [(interaction.record_call, {"credits": 5}), (interaction.record_span_call, {"cost_usd": 3})]
    for record, amounts in reversed(reports) if span_first else reports:
        record(**common, **amounts)
    interaction.end()

    response = analytics.one("ai_response_received")["properties"]
    call = analytics.one("ai_llm_response_received")["properties"]
    group = response["usage_breakdown"][0]
    assert response["llm_call_count"] == 1
    assert response["total_cost_usd"] == group["cost_usd"] == call["cost_usd"] == 3
    assert response["total_credits"] == group["credits"] == call["credits"] == 5
