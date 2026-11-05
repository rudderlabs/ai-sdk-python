"""Twin-report regressions shared with Go's call_matching_test.go."""

import json
import threading

import pytest

from rudderstack.ai import ai_interaction, configure, register_price, start_interaction


def report(interaction, *, span=False, **fields):
    return interaction._record(
        **{
            "provider": "openai",
            "model": "gpt-4.1",
            "from_span": span,
            "started_ns": 100_000_000,
            "ended_ns": 110_000_000,
            **fields,
        }
    )


@pytest.mark.parametrize("response_id", [None, "same-response"])
def test_twin_removed_by_another_threads_pause_during_credits_hook(analytics, response_id):
    hook_entered = threading.Event()
    pause_done = threading.Event()
    hook_calls = []
    pauses = []

    def credits(call):
        hook_calls.append(call.input_tokens)
        hook_entered.set()
        if not pause_done.wait(5):
            raise RuntimeError("pause did not complete while the credits hook waited")
        return 7

    configure(emit_llm_calls=True, credits=credits)
    with ai_interaction(user_id="u") as interaction:
        assert report(interaction, span=True, usage_known=False, response_id=response_id)

        def pause():
            if hook_entered.wait(5):
                pauses.append(interaction.pause())
            pause_done.set()

        thread = threading.Thread(target=pause)
        thread.start()
        try:
            accepted = report(interaction, input_tokens=100, response_id=response_id)
        finally:
            thread.join(timeout=5)
        assert not thread.is_alive()
        assert len(pauses) == 1 and pauses[0] is not None
        assert accepted
        assert not interaction.paused

    responses = [event["properties"] for event in analytics.named("ai_response_received")]
    assert [props["response_status"] for props in responses] == ["paused", "success"]
    assert [props["total_input_tokens"] for props in responses] == [0, 100]
    assert sum(props.get("total_credits", 0) for props in responses) == 7
    assert responses[1]["llm_call_count"] == 1
    assert responses[1]["usage_breakdown"][0]["credits"] == 7
    calls = [event["properties"] for event in analytics.named("ai_llm_response_received")]
    assert sum(call["input_tokens"] for call in calls) == 100
    assert sum(call.get("credits", 0) for call in calls) == 7
    assert hook_calls == [100]


@pytest.mark.parametrize("span_first", [False, True])
@pytest.mark.parametrize("span_known", [False, True])
def test_call_matching_wrapper_usage_wins_in_both_orders(analytics, span_first, span_known):
    configure(emit_llm_calls=True)
    with ai_interaction(user_id="u") as interaction:

        def span():
            report(interaction, span=True, usage_known=span_known, input_tokens=10, output_tokens=5)

        def wrapper():
            report(interaction, input_tokens=1000, output_tokens=500, cost_usd=0.004, credits=7)

        if span_first:
            span()
            assert not analytics.named("ai_llm_response_received")
            wrapper()
        else:
            wrapper()
            assert len(analytics.named("ai_llm_response_received")) == 1
            span()
        assert len(analytics.named("ai_llm_response_received")) == 1
    props = analytics.one("ai_response_received")["properties"]
    assert (props["llm_call_count"], props["total_input_tokens"], props["total_output_tokens"]) == (
        1,
        1000,
        500,
    )
    assert (props["total_cost_usd"], props["total_credits"]) == (0.004, 7)
    event = analytics.one("ai_llm_response_received")["properties"]
    assert (event["input_tokens"], event["output_tokens"], event["cost_usd"], event["credits"]) == (
        1000,
        500,
        0.004,
        7,
    )


@pytest.mark.parametrize("app_error", [False, True])
@pytest.mark.parametrize(
    ("first_error", "later_error", "finish", "status", "error_type"),
    [
        ("api_error", "timeout", None, "timeout", "timeout"),
        ("timeout", "rate_limit", None, "error", "rate_limit"),
        ("timeout", None, "stop", "success", None),
        (None, "timeout", None, "timeout", "timeout"),
        ("timeout", None, "length", "incomplete", "length"),
    ],
)
def test_call_matching_latest_outcome_wins(
    analytics, first_error, later_error, finish, status, error_type, app_error
):
    with ai_interaction(user_id="u") as interaction:
        report(interaction, span=True, error_type=first_error)
        assert report(interaction, error_type=later_error, finish_reason=finish)
        assert interaction._last_call.error_type == later_error
        assert (interaction._last_ok is not None) == (later_error is None)
        if app_error:
            interaction.end(status="error", error_type="app_error")
    if app_error and error_type is None:
        status, error_type = "error", "app_error"
    props = analytics.one("ai_response_received")["properties"]
    assert props["llm_call_count"] == 1
    assert (props["response_status"], props.get("error_type")) == (status, error_type)


def test_call_matching_registers_merged_response_id(analytics):
    configure(emit_llm_calls=True)
    with ai_interaction(user_id="u") as interaction:
        report(interaction, span=True, usage_known=False, input_tokens=10)
        for replay in [False, True]:
            assert report(
                interaction, response_id="response-1", input_tokens=1000, cost_usd=0.004, credits=7
            ) is (not replay)
    props = analytics.one("ai_response_received")["properties"]
    assert (
        props["llm_call_count"],
        props["total_input_tokens"],
        props["total_cost_usd"],
        props["total_credits"],
    ) == (1, 1000, 0.004, 7)
    assert analytics.one("ai_llm_response_received")["properties"]["response_id"] == "response-1"


@pytest.mark.parametrize("finish", [False, True])
def test_call_matching_specific_hint_supersedes_generic_app_error(analytics, finish):
    with ai_interaction(user_id="u") as interaction:
        report(interaction, span=True)
        interaction.note_outcome("error", "app_error")
        report(
            interaction, error_type=None if finish else "timeout", finish_reason="length" if finish else None
        )
    props = analytics.one("ai_response_received")["properties"]
    assert (props["response_status"], props["error_type"]) == (
        ("incomplete", "length") if finish else ("timeout", "timeout")
    )


@pytest.mark.parametrize("pause", [False, True])
@pytest.mark.parametrize("span", [False, True])
def test_call_matching_unmatched_events_flush_at_segment_end(analytics, pause, span):
    configure(emit_llm_calls=True)
    with ai_interaction(user_id="u") as interaction:
        report(interaction, span=span, usage_known=False, input_tokens=10, cost_usd=0.004)
        # A later known wrapper waits behind the provisional call.
        report(
            interaction, started_ns=200_000_000, ended_ns=210_000_000, response_id="second", input_tokens=20
        )
        assert not analytics.named("ai_llm_response_received")
        if pause:
            assert interaction.pause() is not None
        else:
            interaction.end()
        assert [e["properties"]["input_tokens"] for e in analytics.named("ai_llm_response_received")] == [
            10,
            20,
        ]
        assert analytics.named("ai_llm_response_received")[0]["properties"]["cost_usd"] == 0.004
        interaction.end()
    assert len(analytics.named("ai_llm_response_received")) == 2


@pytest.mark.parametrize("folded", [False, True])
def test_call_matching_unknown_reports_without_retained_timing_emit_immediately(analytics, folded):
    configure(emit_llm_calls=True, limits={"max_calls_per_interaction": 1})
    with ai_interaction(user_id="u") as interaction:
        if folded:
            interaction.record_call(provider="openai", model="gpt-4.1", response_id="first")
        report(
            interaction,
            usage_known=False,
            started_ns=100_000_000 if folded else None,
            ended_ns=110_000_000 if folded else None,
            input_tokens=10,
        )
        assert analytics.named("ai_llm_response_received")[-1]["properties"]["input_tokens"] == 10
    assert len(analytics.named("ai_llm_response_received")) == (2 if folded else 1)


def test_call_matching_ready_events_wait_for_the_earliest_twin(analytics):
    configure(emit_llm_calls=True)
    with ai_interaction(user_id="u") as interaction:
        report(interaction, span=True, usage_known=False, input_tokens=1)
        report(interaction, span=True, started_ns=200_000_000, ended_ns=210_000_000, input_tokens=2)
        report(interaction, started_ns=200_000_000, ended_ns=210_000_000, input_tokens=20)
        assert not analytics.named("ai_llm_response_received")
        report(interaction, input_tokens=10)
        assert [e["properties"]["input_tokens"] for e in analytics.named("ai_llm_response_received")] == [
            10,
            20,
        ]
    assert len(analytics.named("ai_llm_response_received")) == 2


def test_call_matching_failed_twin_restores_prior_success(analytics):
    with ai_interaction(user_id="u") as interaction:
        report(interaction, model="earlier", started_ns=10_000_000, ended_ns=20_000_000)
        prior = interaction._last_call
        report(interaction, span=True)
        report(interaction, error_type="timeout")
        assert interaction._last_ok == (prior, 0)
    props = analytics.one("ai_response_received")["properties"]
    assert (props["response_status"], props["primary_model"]) == ("timeout", "earlier")


@pytest.mark.parametrize("app_error", [False, True])
def test_merge_outcome_follows_report_order(analytics, app_error):
    with ai_interaction(user_id="u") as interaction:
        report(interaction, finish_reason="stop")
        report(interaction, started_ns=200_000_000, ended_ns=210_000_000, error_type="timeout")
        report(interaction, span=True, finish_reason="stop")
        if app_error:
            interaction.end(status="error", error_type="app_error")
    props = analytics.one("ai_response_received")["properties"]
    assert (props["response_status"], props.get("error_type")) == ("timeout", "timeout")
    assert props["llm_call_count"] == 2


def test_merged_wrapper_records_tools(analytics, monkeypatch):
    from rudderstack.ai.anthropic import _record_message

    configure(tool_breakdown=True, event_rules={"tools": {"lookup": "lookup_done"}})
    accepted = []
    with ai_interaction(user_id="u") as interaction:
        report(interaction, span=True, provider="anthropic", model="claude-opus-5")
        original = interaction.record_call

        def record(**fields):
            result = original(**fields, ended_ns=110_000_000)
            accepted.append(result)
            return result

        monkeypatch.setattr(interaction, "record_call", record)
        _record_message("anthropic")(
            interaction,
            {
                "id": "message-1",
                "model": "claude-opus-5",
                "usage": {"input_tokens": 10, "output_tokens": 5},
                "content": [{"type": "tool_use", "id": "tool-1", "name": "lookup", "input": {}}],
            },
            "claude-opus-5",
            100_000_000,
        )
        interaction.record_tool_result("tool-1", duration_ms=1)
        interaction.record_tool_result("tool-1", duration_ms=1)
    props = analytics.one("ai_response_received")["properties"]
    assert props["llm_call_count"] == props["tool_call_count"] == 1
    assert props["tool_breakdown"][0]["call_count"] == 1
    assert len(analytics.named("lookup_done")) == 1
    assert accepted == [True]


@pytest.mark.parametrize("span_first", [False, True])
@pytest.mark.parametrize("response_id", [None, "deployed-aggregate"])
def test_merged_usage_uses_deployed_wrapper_model(analytics, span_first, response_id):
    model = "us.anthropic.claude-opus-5-20261101-v1:0"
    register_price(model, input_per_mtok=2, output_per_mtok=4)
    register_price("claude-opus-5", input_per_mtok=20, output_per_mtok=40)
    configure(emit_llm_calls=True, credits=lambda call: 7 * call.call_count if call.model == model else 0)
    with ai_interaction(user_id="u") as interaction:
        for span in [span_first, not span_first]:
            report(
                interaction,
                span=span,
                provider="aws.bedrock",
                model="claude-opus-5" if span else model,
                response_id=response_id,
                call_count=3 if span else 1,
                input_tokens=10 if span else 300,
                output_tokens=0 if span else 30,
            )
    props = analytics.one("ai_response_received")["properties"]
    assert props["primary_model"] == "claude-opus-5"
    assert props["llm_call_count"] == 3
    assert (props["total_input_tokens"], props["total_output_tokens"]) == (300, 30)
    assert props["total_cost_usd"] == pytest.approx(0.00072)
    assert props["total_credits"] == 21
    usage = props["usage_breakdown"][0]
    assert (usage["model"], usage["call_count"], usage["credits"]) == ("claude-opus-5", 3, 21)
    assert usage["cost_usd"] == pytest.approx(0.00072)
    event = analytics.one("ai_llm_response_received")["properties"]
    assert event["model"] == "claude-opus-5"
    assert event["cost_usd"] == pytest.approx(0.00072)


@pytest.mark.parametrize("span_first", [False, True])
def test_merged_wrapper_credits_survive_metadata_enrichment(analytics, span_first):
    model = "us.anthropic.claude-opus-5-20261101-v1:0"
    configure(credits=lambda call: 7 * call.call_count if call.model == model else 0)
    with ai_interaction(user_id="u") as interaction:
        for span in [span_first, not span_first]:
            report(
                interaction,
                span=span,
                provider="aws.bedrock",
                model="claude-opus-5" if span else model,
                response_id="enriched-aggregate",
                call_count=3 if span else 1,
                input_tokens=10 if span else 300,
            )
        report(
            interaction,
            span=True,
            provider="aws.bedrock",
            model="claude-opus-5",
            response_id="enriched-aggregate",
            call_count=3,
            input_tokens=10,
            call_purpose="answer",
        )
    props = analytics.one("ai_response_received")["properties"]
    assert props["primary_model"] == "claude-opus-5"
    assert props["llm_call_count"] == 3
    assert props["total_credits"] == 21


def test_pending_wrapper_keeps_deployed_model_after_json_restore(analytics, monkeypatch):
    model = "us.anthropic.claude-opus-5-20261101-v1:0"
    register_price(model, input_per_mtok=2, output_per_mtok=4)
    register_price("claude-opus-5", input_per_mtok=20, output_per_mtok=40)
    configure(credits=lambda call: 7 * call.call_count if call.model == model else 0)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    send = interaction._send

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if event == "ai_response_received":
            report(interaction, provider="aws.bedrock", model=model, input_tokens=300, output_tokens=30)

    monkeypatch.setattr(interaction, "_send", deliver)
    snapshot = json.loads(json.dumps(interaction.pause()))
    monkeypatch.setattr(interaction, "_send", send)
    restored = start_interaction(resume=snapshot)
    for segment in (interaction, restored):
        report(segment, span=True, provider="aws.bedrock", model="claude-opus-5", call_count=3)
        segment.end()
    segments = [event["properties"] for event in analytics.named("ai_response_received")][1:]
    assert len(segments) == 2
    for props in segments:
        assert props["primary_model"] == "claude-opus-5"
        assert props["llm_call_count"] == 3
        assert props["total_credits"] == 21
        assert props["total_cost_usd"] == pytest.approx(0.00072)


@pytest.mark.parametrize(("span_count", "wrapper_count"), [(1, 3), (3, 1), (2, 3)])
@pytest.mark.parametrize("span_first", [False, True])
def test_merge_keeps_aggregate_call_count(analytics, span_count, wrapper_count, span_first):
    configure(credits=lambda call: call.call_count)
    with ai_interaction(user_id="u") as interaction:
        for span in [span_first, not span_first]:
            report(
                interaction,
                span=span,
                call_count=span_count if span else wrapper_count,
                input_tokens=30,
                output_tokens=15,
            )
    props = analytics.one("ai_response_received")["properties"]
    count = max(span_count, wrapper_count)
    assert props["llm_call_count"] == props["usage_breakdown"][0]["call_count"] == count
    assert props["total_credits"] == props["usage_breakdown"][0]["credits"] == count
    assert (props["total_input_tokens"], props["total_output_tokens"]) == (30, 15)


@pytest.mark.parametrize("known", ["max_tokens", "length", "content_filter"])
@pytest.mark.parametrize("later", [None, "", "stop"])
@pytest.mark.parametrize("span_first", [False, True])
def test_merge_keeps_known_finish_reason(analytics, known, later, span_first):
    with ai_interaction(user_id="u") as interaction:
        report(interaction, span=span_first, finish_reason=known)
        report(interaction, span=not span_first, finish_reason=later)
    props = analytics.one("ai_response_received")["properties"]
    expected = later if later and known == "content_filter" else known
    assert props["finish_reason"] == expected
    if expected in {"length", "max_tokens"}:
        assert (props["response_status"], props["error_type"]) == ("incomplete", "length")


@pytest.mark.parametrize("flush", ["merge", "end", "pause"])
def test_overflow_waits_for_pending_calls(analytics, flush):
    configure(emit_llm_calls=True, limits={"max_calls_per_interaction": 1})
    with ai_interaction(user_id="u") as interaction:
        report(interaction, span=True, input_tokens=1)
        for tokens in [2, 3]:
            report(interaction, started_ns=200_000_000, ended_ns=210_000_000, input_tokens=tokens)
        assert not analytics.named("ai_llm_response_received")
        if flush == "merge":
            report(interaction, input_tokens=10)
        elif flush == "pause":
            interaction.pause()
        else:
            interaction.end()
        events = [e["properties"] for e in analytics.named("ai_llm_response_received")]
        assert [e["input_tokens"] for e in events] == [10 if flush == "merge" else 1, 5]
        interaction.end()
    assert len(analytics.named("ai_llm_response_received")) == 2
