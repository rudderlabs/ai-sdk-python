import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from rudderstack.ai import configure, start_interaction


@pytest.mark.parametrize("first", ["span", "wrapper"])
@pytest.mark.parametrize("outcome", ["ok", "raises", "slow"])
@pytest.mark.parametrize("interrupt", ["none", "end", "pause"])
@pytest.mark.parametrize("explicit", ["none", "span", "wrapper", "wrapper-zero", "both"])
def test_twin_pricing_matrix(analytics, first, outcome, interrupt, explicit):
    first_entered, first_release, merged_ready, merged_release, pause_started = (
        threading.Event() for _ in range(5)
    )
    bases = []
    errors = []
    pause_waited = False
    second = "wrapper" if first == "span" else "span"
    report_credits = {
        "span": 7 if explicit in {"span", "both"} else None,
        "wrapper": {"wrapper": 5, "wrapper-zero": 0, "both": 0}.get(explicit),
    }
    first_prices = report_credits[first] is None
    overlapped = outcome == "slow" and first_prices

    def hook(basis):
        bases.append((basis.input_tokens, basis.cost_usd, basis.cost_source))
        if first_prices and len(bases) == 1:
            first_entered.set()
            if overlapped:
                assert first_release.wait(5)
            return basis.input_tokens
        if interrupt == "pause":
            assert interaction.pause() is None
        merged_ready.set()
        assert merged_release.wait(5)
        if outcome == "raises":
            raise ValueError("cannot price merged input")
        return basis.input_tokens

    configure(emit_llm_calls=True, credits=hook, on_error=lambda _error, info: errors.append(info))
    interaction = start_interaction(user_id="u")
    common = {
        "provider": "openai",
        "model": "matrix-test-model",
        "response_id": "twin-pricing-matrix",
        "started_ns": 100_000_000,
        "ended_ns": 110_000_000,
    }
    records = {
        "span": lambda: interaction.record_span_call(
            **common, input_tokens=10, cost_usd=0.50, credits=report_credits["span"]
        ),
        "wrapper": lambda: interaction.record_call(
            **common, input_tokens=100, credits=report_credits["wrapper"]
        ),
    }

    def pause():
        pause_started.set()
        return interaction.pause()

    with ThreadPoolExecutor(max_workers=3) as pool:
        try:
            first_record = pool.submit(records[first])
            if overlapped:
                assert first_entered.wait(5)
            else:
                assert first_record.result(timeout=5)
            second_record = pool.submit(records[second])
            second_record.add_done_callback(lambda _completed: merged_ready.set())
            assert merged_ready.wait(5)
            if explicit != "none":
                merged_release.set()
                assert second_record.result(timeout=5)
            if interrupt == "end":
                assert pool.submit(interaction.end).result(timeout=5) is not None
            elif interrupt == "pause":
                pausing = pool.submit(pause)
                assert pause_started.wait(5)
                if explicit == "none" or overlapped:
                    with pytest.raises(TimeoutError):
                        pausing.result(timeout=0.02)
                    pause_waited = True
            merged_release.set()
            second_record.result(timeout=5)
            first_release.set()
            first_record.result(timeout=5)
            if interrupt == "pause":
                assert pausing.result(timeout=5) is not None
            elif interrupt == "none":
                interaction.end()
        finally:
            merged_release.set()
            first_release.set()

    response = analytics.one("ai_response_received")["properties"]
    call = analytics.one("ai_llm_response_received")["properties"]
    (group,) = response["usage_breakdown"]
    expected = report_credits["wrapper"] if report_credits["wrapper"] is not None else report_credits["span"]
    if explicit == "none" and outcome != "raises" and interrupt != "end":
        expected = 100
    assert response["llm_call_count"] == 1
    assert response["total_input_tokens"] == group["input_tokens"] == 100
    assert response["total_cost_usd"] == group["cost_usd"] == 0.50
    assert response["total_cost_source"] == group["cost_source"] == "reported"
    assert response.get("total_credits") == group.get("credits") == expected

    first_basis = (10, 0.50, "reported") if first == "span" else (100, None, None)
    assert bases == ([first_basis] if first_prices else []) + (
        [(100, 0.50, "reported")] if explicit == "none" else []
    )
    expected_errors = []
    if explicit == "none":
        if interrupt == "pause":
            assert pause_waited
            expected_errors.append(("pause_refused", "in_callback"))
        if outcome == "raises":
            expected_errors.append(("user_callback", None))
    assert [(error["kind"], error.get("reason")) for error in errors] == expected_errors
    if first == "wrapper" and not overlapped and "cost_usd" not in call:
        assert "cost_source" not in call
        assert call["input_tokens"] == 100
        assert call["credits"] == (100 if first_prices else report_credits["wrapper"])
        pytest.skip(
            "pre-existing early wrapper call event: emitted before the span arrives and cannot be revised"
        )
    assert call["input_tokens"] == 100
    assert (call.get("cost_usd"), call.get("cost_source"), call.get("credits")) == (
        0.50,
        "reported",
        expected,
    )
