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


def test_overlapping_unpriced_twins_keep_wrapper_credits(analytics):
    barrier = threading.Barrier(2, timeout=3)
    tokens = []

    def hook(basis):
        tokens.append(basis.input_tokens)
        if basis.input_tokens == 10:
            barrier.wait()
            barrier.wait()
        return basis.input_tokens

    configure(emit_llm_calls=True, credits=hook, default_prices=False)
    interaction = start_interaction(user_id="u")
    with ThreadPoolExecutor(max_workers=1) as pool:
        span = pool.submit(interaction.record_span_call, **CALL)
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
    assert response["total_credits"] == group["credits"] == call["credits"] == 100
    assert "total_cost_usd" not in response and "cost_usd" not in call
    assert tokens == [10, 100, 100]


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
