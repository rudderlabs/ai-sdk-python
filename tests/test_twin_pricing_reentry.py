import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from rudderstack.ai import configure, start_interaction
from test_twin_pricing_metadata import CALL, Recorder, pending


@pytest.mark.parametrize("mode", ["segment", "in-process", "json"])
@pytest.mark.parametrize("blocked", [False, True])
def test_reentrant_enrichment_prices_authoritative_usage(mode, blocked):
    a = Recorder()
    inject = False
    entered = threading.Event()
    release = threading.Event()

    def hook(c):
        nonlocal inject
        if inject:
            inject = False
            if blocked:
                entered.set()
                assert release.wait(3)
            else:
                i.record_span_call(**CALL, call_purpose="answer")
        return None if c.input_tokens == 10 and c.call_purpose is None else c.input_tokens

    configure(analytics=a, emit_llm_calls=True, credits=hook)
    i = pending(a, mode, CALL)
    inject = True
    if blocked:
        t = threading.Thread(target=lambda: i.record_call(**{**CALL, "input_tokens": 100}))
        t.start()
        assert entered.wait(3)
        try:
            i.record_span_call(**CALL, call_purpose="answer")
        finally:
            release.set()
            t.join(3)
        assert not t.is_alive()
    else:
        i.record_call(**{**CALL, "input_tokens": 100})
    i.end()
    p = a.response()
    assert p["total_input_tokens"] == 100
    assert p["total_credits"] == 100, p


@pytest.mark.parametrize("reported_cost", [None, 0.5])
def test_overlapping_span_first_twins_price_wrapper_usage(analytics, reported_cost):
    barrier = threading.Barrier(2, timeout=3)
    bases = []

    def hook(basis):
        bases.append((basis.input_tokens, basis.cost_usd, basis.cost_source))
        if basis.input_tokens == 10:
            barrier.wait()
            barrier.wait()
        return basis.input_tokens

    configure(emit_llm_calls=True, credits=hook, default_prices=False)
    interaction = start_interaction(user_id="u")
    with ThreadPoolExecutor(max_workers=1) as pool:
        span = pool.submit(interaction.record_span_call, **CALL, cost_usd=reported_cost)
        barrier.wait()
        try:
            assert interaction.record_call(**{**CALL, "input_tokens": 100})
        finally:
            barrier.wait()
        assert span.result(timeout=3)
    interaction.end()

    response = analytics.one("ai_response_received")["properties"]
    call = analytics.one("ai_llm_response_received")["properties"]
    group = response["usage_breakdown"][0]
    assert response["llm_call_count"] == 1
    assert response["total_input_tokens"] == group["input_tokens"] == call["input_tokens"] == 100
    assert response["total_credits"] == group["credits"] == call["credits"] == 100
    assert response.get("total_cost_usd") == group.get("cost_usd") == reported_cost
    if reported_cost is None:
        assert "cost_usd" not in call
    cost_source = "reported" if reported_cost is not None else None
    assert bases == [(10, reported_cost, cost_source), (100, None, None), (100, reported_cost, cost_source)]


def test_reentrant_reported_span_prices_the_merged_basis(analytics):
    bases = []
    interaction = start_interaction(user_id="u")

    def hook(basis):
        bases.append((basis.input_tokens, basis.cost_usd, basis.cost_source))
        if len(bases) == 1:
            assert interaction.record_span_call(**CALL, cost_usd=0.5)
        return basis.input_tokens

    configure(emit_llm_calls=True, credits=hook, default_prices=False)
    assert interaction.record_call(**{**CALL, "input_tokens": 100})
    interaction.end()

    response = analytics.one("ai_response_received")["properties"]
    call = analytics.one("ai_llm_response_received")["properties"]
    group = response["usage_breakdown"][0]
    assert response["llm_call_count"] == 1
    assert response["total_credits"] == group["credits"] == call["credits"] == 100
    assert response["total_cost_usd"] == group["cost_usd"] == call["cost_usd"] == 0.5
    assert response["total_cost_source"] == group["cost_source"] == call["cost_source"] == "reported"
    assert bases[-1] == (100, 0.5, "reported")


@pytest.mark.parametrize("span_credits", [None, 0])
def test_failed_wrapper_hook_drops_only_calculated_span_credits(analytics, span_credits):
    bases = []

    def hook(basis):
        bases.append((basis.input_tokens, basis.cost_usd, basis.cost_source))
        if basis.input_tokens == 100:
            raise ValueError("cannot price wrapper usage")
        return basis.input_tokens

    configure(emit_llm_calls=True, credits=hook, default_prices=False)
    interaction = start_interaction(user_id="u")
    assert interaction.record_span_call(**CALL, cost_usd=3, credits=span_credits)
    assert interaction.record_call(**{**CALL, "input_tokens": 100})
    interaction.end()

    response = analytics.one("ai_response_received")["properties"]
    call = analytics.one("ai_llm_response_received")["properties"]
    group = response["usage_breakdown"][0]
    assert response["total_input_tokens"] == group["input_tokens"] == call["input_tokens"] == 100
    assert response["total_cost_usd"] == group["cost_usd"] == call["cost_usd"] == 3
    if span_credits is None:
        assert bases == [(10, 3, "reported"), (100, 3, "reported")]
        assert "total_credits" not in response and "credits" not in group and "credits" not in call
    else:
        assert not bases
        assert response["total_credits"] == group["credits"] == call["credits"] == span_credits


@pytest.mark.parametrize("late_span", [False, True])
def test_twin_pricing_shares_credits_attempt_limit(analytics, late_span):
    bases = []
    errors = []
    interaction = start_interaction(user_id="u")
    wrapper = {**CALL, "input_tokens": 100}

    def hook(basis):
        if basis.input_tokens == 10:
            return 10
        bases.append((basis.cost_usd, basis.byok))
        if late_span and len(bases) == 1:
            assert interaction.record_span_call(**CALL, cost_usd=0.5)
        elif len(bases) <= 3:
            assert not interaction.record_span_call(**CALL, byok=basis.byok is not True)
        return basis.input_tokens

    configure(
        emit_llm_calls=True,
        credits=hook,
        default_prices=False,
        on_error=lambda _error, info: errors.append((info["kind"], info["where"])),
    )
    if not late_span:
        assert interaction.record_span_call(**CALL, cost_usd=0.5)
    assert interaction.record_call(**wrapper)
    interaction.end()

    response = analytics.one("ai_response_received")["properties"]
    call = analytics.one("ai_llm_response_received")["properties"]
    group = response["usage_breakdown"][0]
    expected_bases = (
        [(None, None), (0.5, None), (0.5, True)] if late_span else [(0.5, None), (0.5, True), (0.5, False)]
    )
    assert bases == expected_bases
    assert errors == [("credits_unstable", "credits")]
    assert response["total_cost_usd"] == group["cost_usd"] == call["cost_usd"] == 0.5
    assert "total_credits" not in response and "credits" not in group and "credits" not in call
