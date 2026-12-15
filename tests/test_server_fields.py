import math

import pytest

from rudderstack.ai import (
    ai_interaction,
    configure,
    error_type_for_exception,
    track_limit_reached,
)


def test_round3_litellm_stream_records_per_call_first_token(analytics, monkeypatch):
    from rudderstack.ai import _core
    from rudderstack.ai.litellm import _StreamObserver

    configure(emit_llm_calls=True)
    with ai_interaction(user_id="u") as interaction:
        observer = _StreamObserver(interaction, False, "m", 1_000_000_000, False)
        monkeypatch.setattr(_core.time, "time_ns", lambda: 1_050_000_000)
        observer.on_chunk({"choices": [{"index": 0, "delta": {"content": "hi"}}]})
        observer.input_tokens, observer.output_tokens = 1, 1
        with _core.call_details(observer.details):
            observer.finish(None, None)
    props = analytics.one("ai_llm_response_received")["properties"]
    assert props["time_to_first_token_ms"] == 50


@pytest.mark.parametrize("async_stream", [False, True])
async def test_round3_span_on_stream_exhaustion_inherits_metadata(analytics, async_stream):
    from rudderstack.ai._intercept import BaseStreamObserver
    from rudderstack.ai._proxy import AsyncStreamProxy, SyncStreamProxy

    configure(emit_llm_calls=True)
    with ai_interaction(user_id="u") as interaction:
        observer = BaseStreamObserver(interaction, False, "m", "openai")
        observer.details = {"call_purpose": "answer", "byok": False, "fallback_used": True}
        observer.started_ns = 100
        observer.response_id = "r"

        def finish_provider():
            interaction.record_span_call(
                provider="openai", model="m", response_id="r", started_ns=100, ended_ns=200
            )

        def chunks():
            yield {}
            finish_provider()

        async def async_chunks():
            yield {}
            finish_provider()

        if async_stream:
            async for _ in AsyncStreamProxy(async_chunks(), observer, interaction):
                pass
        else:
            list(SyncStreamProxy(chunks(), observer, interaction))
    props = analytics.one("ai_llm_response_received")["properties"]
    assert props["call_purpose"] == "answer"
    assert props["byok"] is False
    assert props["fallback_used"] is True


def test_round3_same_response_wrapper_enriches_span_without_counting(analytics):
    with ai_interaction(user_id="u") as interaction:
        interaction.record_span_call(
            provider="openai",
            model="m",
            response_id="r",
            started_ns=100,
            ended_ns=200,
            usage_known=False,
            credits=9,
        )
        assert interaction.record_call(
            provider="openai",
            model="m",
            response_id="r",
            input_tokens=5,
            credits=2,
            call_purpose="answer",
            byok=False,
            fallback_used=True,
        )
    props = analytics.one("ai_response_received")["properties"]
    assert props["llm_call_count"] == 1
    assert props["total_input_tokens"] == 5
    assert props["total_credits"] == 2
    assert props["usage_breakdown"][0]["call_purpose"] == "answer"
    assert interaction._calls[0].byok is False
    assert interaction._calls[0].fallback_used is True


def test_wrapper_usage_preserves_explicit_span_credits(analytics):
    with ai_interaction(user_id="u") as interaction:
        interaction.record_span_call(
            provider="openai",
            model="m",
            response_id="r",
            started_ns=100,
            ended_ns=200,
            usage_known=False,
            credits=9,
        )
        interaction.record_call(provider="openai", model="m", response_id="r", input_tokens=5)
    props = analytics.one("ai_response_received")["properties"]
    assert props["total_credits"] == props["usage_breakdown"][0]["credits"] == 9


@pytest.mark.parametrize("span_first", [True, False])
def test_wrapper_usage_wins_over_span_with_same_response_id(analytics, span_first):
    span = {"started_ns": 100, "ended_ns": 200, "input_tokens": 9, "output_tokens": 9, "credits": 9}
    wrapper = {"input_tokens": 5, "output_tokens": 1, "credits": 0, "call_purpose": "answer"}
    ids = {"provider": "openai", "model": "m", "response_id": "r"}
    with ai_interaction(user_id="u") as interaction:
        if span_first:
            interaction.record_span_call(**ids, **span)
            assert interaction.record_call(**ids, **wrapper)
        else:
            interaction.record_call(**ids, **wrapper)
            assert interaction.record_span_call(**ids, **span)
    props = analytics.one("ai_response_received")["properties"]
    assert props["llm_call_count"] == 1
    assert (props["total_input_tokens"], props["total_output_tokens"]) == (5, 1)
    assert props["total_credits"] == 0
    assert props["usage_breakdown"][0]["call_purpose"] == "answer"


def test_span_reported_during_the_credits_hook_is_enriched_by_the_wrapper(analytics):
    def price(call):
        interaction.record_span_call(
            provider="openai", model="m", response_id="r", started_ns=100, ended_ns=200, usage_known=False
        )
        return 2

    configure(analytics=analytics, credits=price)
    with ai_interaction(user_id="u") as interaction:
        assert interaction.record_call(
            provider="openai", model="m", response_id="r", input_tokens=5, call_purpose="answer"
        )
    props = analytics.one("ai_response_received")["properties"]
    assert props["llm_call_count"] == 1
    assert props["total_input_tokens"] == 5
    assert props["total_credits"] == 2
    assert props["usage_breakdown"][0]["call_purpose"] == "answer"


@pytest.mark.parametrize("value", [["high"], {"a": 1}, 3])
@pytest.mark.parametrize("status", ["paused", "blocked"])
def test_invalid_pause_and_block_reasons_fall_back_to_other(analytics, status, value):
    with ai_interaction(user_id="u") as interaction:
        interaction.end(status=status, **{f"{'pause' if status == 'paused' else 'block'}_reason": value})
    props = analytics.one("ai_response_received")["properties"]
    assert props["pause_reason" if status == "paused" else "block_reason"] == "other"


@pytest.mark.parametrize("value", [["high"], {"a": 1}, 3])
def test_set_confidence_ignores_unhashable_and_non_string(analytics, value):
    with ai_interaction(user_id="u") as interaction:
        interaction.set_confidence(value)
    assert "confidence" not in analytics.one("ai_response_received")["properties"]


def test_http_500_with_a_wrapped_context_message_stays_api_error():
    error = Exception("upstream failed")
    error.status_code = 500
    error.body = {"error": {"message": "prompt is too long"}}
    assert error_type_for_exception(error) == "api_error"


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


def test_record_call_first_token_marks_the_answers_first_token_earliest_wins(analytics):
    configure(analytics=analytics)
    with ai_interaction(user_id="u") as interaction:
        start = interaction._started_ns
        for first_token_ms in (60, 30):
            interaction.record_call(
                provider="openai",
                model="m",
                started_ns=start,
                ended_ns=start + 90_000_000,
                first_token_ns=start + first_token_ms * 1_000_000,
            )
    assert analytics.one("ai_response_received")["properties"]["time_to_first_token_ms"] == 30


@pytest.mark.parametrize("case", ["before_the_interaction", "failed_call"])
def test_record_call_first_token_that_is_not_the_answers(analytics, case):
    configure(analytics=analytics, emit_llm_calls=True)
    with ai_interaction(user_id="u") as interaction:
        start = interaction._started_ns
        before = case == "before_the_interaction"
        interaction.record_call(
            provider="openai",
            model="m",
            started_ns=start - 60_000_000 if before else start,
            ended_ns=start + 90_000_000,
            first_token_ns=start - 30_000_000 if before else start + 30_000_000,
            error_type=None if before else "rate_limit",
        )
    assert analytics.one("ai_llm_response_received")["properties"]["time_to_first_token_ms"] == 30
    assert "time_to_first_token_ms" not in analytics.one("ai_response_received")["properties"]


def test_record_call_with_reversed_boundaries_is_not_the_answers_first_token(analytics):
    configure(analytics=analytics)
    with ai_interaction(user_id="u") as interaction:
        start = interaction._started_ns
        interaction.record_call(
            provider="openai",
            model="m",
            started_ns=start + 90_000_000,
            ended_ns=start + 30_000_000,
            first_token_ns=start + 30_000_000,
        )
    assert "time_to_first_token_ms" not in analytics.one("ai_response_received")["properties"]


def test_record_call_first_token_is_dropped_when_a_span_twin_fails_the_call(analytics):
    configure(analytics=analytics)
    with ai_interaction(user_id="u") as interaction:
        start = interaction._started_ns
        call = {"provider": "openai", "model": "m", "started_ns": start, "ended_ns": start + 90_000_000}
        interaction.record_call(**call, response_id="r1", first_token_ns=start + 5_000_000)
        # The tracing report of the same response corrects it to a failure.
        assert interaction.record_span_call(**call, response_id="r1", error_type="timeout")
        interaction.record_call(**call, response_id="retry", first_token_ns=start + 30_000_000)
    props = analytics.one("ai_response_received")["properties"]
    assert (props["llm_call_count"], props["usage_breakdown"][0]["error_count"]) == (2, 1)
    assert props["time_to_first_token_ms"] == 30


def test_span_twin_first_token_does_not_mark_a_call_that_stays_failed(analytics):
    configure(analytics=analytics)
    with ai_interaction(user_id="u") as interaction:
        start = interaction._started_ns
        call = {"provider": "openai", "model": "m", "started_ns": start, "ended_ns": start + 90_000_000}
        interaction.record_call(**call, response_id="r2", error_type="timeout")
        # _record, not record_span_call: the tracing path's own mark ignores the call's outcome.
        assert interaction._record(**call, response_id="r2", from_span=True, first_token_ns=start + 5_000_000)
    props = analytics.one("ai_response_received")["properties"]
    assert (props["llm_call_count"], props["usage_breakdown"][0]["error_count"]) == (1, 1)
    assert "time_to_first_token_ms" not in props


@pytest.mark.parametrize("span_first", [False, True])
def test_twin_first_token_before_the_start_keeps_the_others(analytics, span_first):
    configure(analytics=analytics)
    with ai_interaction(user_id="u") as interaction:
        start = interaction._started_ns
        call = {"provider": "openai", "model": "m", "response_id": "r1"}
        call |= {"started_ns": start - 10_000_000, "ended_ns": start + 90_000_000}
        reports = [
            lambda: interaction.record_call(**call, first_token_ns=start - 5_000_000),
            lambda: interaction._record(**call, from_span=True, first_token_ns=start + 5_000_000),
        ]
        for report in reversed(reports) if span_first else reports:
            report()
    assert analytics.one("ai_response_received")["properties"]["time_to_first_token_ms"] == 5


def test_record_call_first_token_past_the_call_cap_marks_the_answer(analytics):
    configure(analytics=analytics, limits={"max_calls_per_interaction": 1})
    with ai_interaction(user_id="u") as interaction:
        start = interaction._started_ns
        call = {"provider": "openai", "model": "m", "started_ns": start, "ended_ns": start + 90_000_000}
        interaction.record_call(**call)
        interaction.record_call(**call, first_token_ns=start + 30_000_000)
    assert analytics.one("ai_response_received")["properties"]["time_to_first_token_ms"] == 30


@pytest.mark.parametrize(
    "boundary",
    [
        "valid",
        "default_end",
        "missing_start",
        "invalid_start",
        "invalid_end",
        "token_before_start",
        "token_after_end",
    ],
)
@pytest.mark.parametrize("error_type", [None, "api_error", "timeout", "cancelled"])
def test_documented_answer_ttft_requires_valid_call_timing(analytics, monkeypatch, boundary, error_type):
    from rudderstack.ai import _core

    configure(emit_llm_calls=True)
    with ai_interaction(user_id="u") as interaction:
        start = interaction._started_ns
        monkeypatch.setattr(_core.time, "time_ns", lambda: start + 90_000_000)
        started = None if boundary == "missing_start" else math.nan if boundary == "invalid_start" else start
        ended = (
            None
            if boundary == "default_end"
            else math.nan
            if boundary == "invalid_end"
            else start + 90_000_000
        )
        token_ms = -30 if boundary == "token_before_start" else 120 if boundary == "token_after_end" else 30
        interaction.record_call(
            provider="openai",
            model="m",
            started_ns=started,
            ended_ns=ended,
            first_token_ns=start + token_ms * 1_000_000,
            error_type=error_type,
        )
    answer = analytics.one("ai_response_received")["properties"]
    call = analytics.one("ai_llm_response_received")["properties"]
    valid = boundary in ("valid", "default_end")
    assert call.get("time_to_first_token_ms") == (30 if valid else None)
    assert answer.get("time_to_first_token_ms") == (30 if valid and error_type is None else None)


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
        assert interaction.record_call(provider="openai", model="m", response_id="same", credits=0)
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
        assert outer(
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
    expected_credits = 2 if from_span else 0.2
    assert response["total_credits"] == expected_credits
    group = response["usage_breakdown"][0]
    assert group["call_count"] == 1
    assert group["input_tokens"] == 10
    assert group["credits"] == expected_credits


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


@pytest.mark.parametrize("content", ["missing", None])
@pytest.mark.parametrize("object_block", [False, True])
def test_anthropic_tool_result_preserves_content_presence(analytics, content, object_block):
    from types import SimpleNamespace

    from rudderstack.ai.anthropic import _record_tool_results

    configure(analytics=analytics, event_rules={"tools": {"lookup": "lookup_done"}})
    block = {"type": "tool_result", "tool_use_id": "tool"}
    if content != "missing":
        block["content"] = content
    if object_block:
        block = SimpleNamespace(**block)
    with ai_interaction(user_id="u") as interaction:
        interaction.record_tool_call(tool_call_ids=["tool"], tool_names=["lookup"])
        _record_tool_results(interaction, {"messages": [{"content": [block]}]})
    props = analytics.one("lookup_done")["properties"]
    if content == "missing":
        assert "result_size_bytes" not in props
    else:
        assert props["result_size_bytes"] == 4


@pytest.mark.parametrize("async_call", [False, True])
async def test_nested_interceptors_inherit_unset_metadata(analytics, async_call):
    from rudderstack.ai._intercept import scoped_interceptor

    def record():
        interaction.record_call(provider="openai", model="m", response_id="r")

    async def async_record():
        record()

    configure(analytics=analytics, emit_llm_calls=True)
    inner = scoped_interceptor(lambda f: f, {"call_purpose": None, "byok": None})
    outer = scoped_interceptor(lambda f: f, {"call_purpose": "answer", "byok": False})
    with ai_interaction(user_id="u") as interaction:
        call = outer(inner(async_record if async_call else record))
        if async_call:
            await call()
        else:
            call()
    group = analytics.one("ai_response_received")["properties"]["usage_breakdown"][0]
    assert group["call_purpose"] == "answer"
    assert analytics.one("ai_llm_response_received")["properties"]["byok"] is False


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_nested_async_wrapper_is_detected_by_classifier(provider):
    import anthropic
    import openai

    from rudderstack.ai import Classifier
    from rudderstack.ai._classify import is_async
    from rudderstack.ai.anthropic import wrap_anthropic
    from rudderstack.ai.openai import wrap_openai

    raw = (
        openai.AsyncOpenAI(api_key="test")
        if provider == "openai"
        else anthropic.AsyncAnthropic(api_key="test")
    )
    wrap = wrap_openai if provider == "openai" else wrap_anthropic
    assert is_async(Classifier(client=wrap(wrap(raw)), model="m"))


@pytest.mark.parametrize("truncated", [False, True])
async def test_agents_failure_retains_started_timestamp(analytics, monkeypatch, truncated):
    from types import SimpleNamespace

    from rudderstack.ai import openai_agents

    configure(analytics=analytics, emit_llm_calls=True)
    terminal = (
        SimpleNamespace(status="incomplete", incomplete_details=SimpleNamespace(reason="max_output_tokens"))
        if truncated
        else None
    )
    monkeypatch.setattr(openai_agents, "_terminal_response", lambda error: terminal)
    with ai_interaction(user_id="u") as interaction:
        hooks = openai_agents.RudderStackRunHooks(interaction)
        context, agent = object(), SimpleNamespace(name="planner", model="m")
        await hooks.on_llm_start(context, agent, None, [])
        hooks.fail_in_flight(Exception("failed"))
        assert not hooks._llm_starts
    props = analytics.one("ai_llm_response_received")["properties"]
    assert props["latency_ms"] >= 0


@pytest.mark.parametrize(
    ("started", "ended"), [(math.nan, 100), (math.inf, 100), (100, math.nan), (100, math.inf)]
)
def test_nonfinite_call_timing_is_omitted(analytics, started, ended):
    configure(analytics=analytics, emit_llm_calls=True)
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="m", started_ns=started, ended_ns=ended)
    props = analytics.one("ai_llm_response_received")["properties"]
    assert "latency_ms" not in props
