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
