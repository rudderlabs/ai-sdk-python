import json

import pytest

from rudderstack.ai import _core, configure, start_interaction


def test_empty_tool_reports_leave_run_paused(analytics):
    run = start_interaction(user_id="u", emit_prompt=False)
    run.pause()
    run.record_tool_call(count=0)
    assert run.paused
    run.record_tool_call(tool_call_ids=[])
    assert run.paused
    run.record_tool_call(tool_names=[])
    assert run.paused


def test_delivery_hooks_cannot_set_next_segment_text_or_first_token(analytics, monkeypatch):
    from rudderstack.ai._intercept import BaseStreamObserver

    configure(evaluator=lambda turn: {"score": 1})
    run = start_interaction(user_id="u", emit_prompt=False)
    send = run._send
    observer = BaseStreamObserver(run, False, "m", "openai")
    clock_ns = _core.time.time_ns()

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if event == "ai_response_received":
            run.mark_first_token()
            observer.note_first_token()
            observer.add_text("stale")
            run.record_call(provider="openai", model="m", output_text="stale")
            run.record_span_call(
                provider="openai",
                model="m",
                started_ns=clock_ns,
                ended_ns=clock_ns,
                first_token_ns=clock_ns,
                output_text="stale span",
            )

    monkeypatch.setattr(run, "_send", deliver)
    run.pause()
    monkeypatch.setattr(run, "_send", send)
    assert run._first_token is None
    assert run._answer_text is None
    assert run._span_response_text is None
    assert observer.text_parts == []
    assert "first_token_ns" not in observer.details
    run.resume()
    run.end()
    assert "time_to_first_token_ms" not in responses(analytics)[-1]


def test_credit_hook_pause_preserves_accepted_span_output(analytics):
    configure(capture_content=True)
    run = start_interaction(user_id="u", emit_prompt=False)

    def credits(call):
        run.pause()
        return 1

    configure(credits=credits)
    assert run.record_span_call(
        provider="openai", model="m", started_ns=100, ended_ns=200, output_text="accepted answer"
    )
    run.end()
    assert responses(analytics)[-1]["response_text"] == "accepted answer"


def test_ttl_selection_cannot_end_a_run_resumed_by_an_earlier_callback(analytics, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(_core.time, "monotonic", lambda: clock[0])
    configure(limits={"interaction_ttl_ms": 1000})
    first = start_interaction(user_id="u", emit_prompt=False)
    second = start_interaction(user_id="u", emit_prompt=False)
    send = first._send

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        second.pause()
        second.resume()

    monkeypatch.setattr(first, "_send", deliver)
    clock[0] = 102.0
    _core._sweep_open(force=True)
    assert first.ended
    assert not second.ended
    second.end()


@pytest.mark.parametrize("role_at_start", [False, True])
def test_spans_keep_owner_across_pause_and_exclude_paused_time(analytics, monkeypatch, role_at_start):
    pytest.importorskip("opentelemetry.sdk", reason="needs the tracing extra")
    from opentelemetry.sdk.trace import TracerProvider

    from rudderstack.ai.tracing import create_span_processor

    clock = [100.0]
    monkeypatch.setattr(_core.time, "time", lambda: clock[0])
    monkeypatch.setattr(_core.time, "time_ns", lambda: int(clock[0] * 1e9))
    monkeypatch.setattr(_core.time, "monotonic", lambda: clock[0])
    provider = TracerProvider()
    provider.add_span_processor(create_span_processor(processor="simple", product_events=True))
    tracer = provider.get_tracer("round3")
    run = start_interaction(user_id="u", emit_prompt=False)
    attrs = {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": "openai",
        "gen_ai.request.model": "m",
        "gen_ai.usage.input_tokens": 1,
    }
    try:
        with run.activate():
            if role_at_start:
                span = tracer.start_span("chat", attributes=attrs, start_time=int(clock[0] * 1e9))
            run.pause()
            clock[0] = 110.0
            if not role_at_start:
                span = tracer.start_span("chat", start_time=int(clock[0] * 1e9))
                assert run.paused
                span.set_attributes(attrs)
            clock[0] = 112.0
            span.end(end_time=int(clock[0] * 1e9))
            assert not run.paused
        run.end()
        assert responses(analytics)[-1]["llm_call_count"] == 1
        if not role_at_start:
            assert responses(analytics)[-1]["latency_ms"] == 2000
            assert responses(analytics)[-1]["total_paused_ms"] == 10000
    finally:
        provider.shutdown()


def responses(analytics):
    return [event["properties"] for event in analytics.named("ai_response_received")]


@pytest.mark.parametrize("folded", [False, True])
def test_report_sequences_survive_json_resume(analytics, monkeypatch, folded):
    configure(limits={"max_calls_per_interaction": 1 if folded else 100})
    run = start_interaction(user_id="u", emit_prompt=False)
    send = run._send

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if event == "ai_response_received":
            run.record_call(provider="openai", model="original", call_count=3)
            if folded:
                run.record_call(provider="openai", model="original", call_count=2)
                run.record_call(provider="openai", model="original", call_count=4, error_type="length")
            run.set_primary_model("chosen", "custom")
            run.note_outcome("incomplete", "length")

    monkeypatch.setattr(run, "_send", deliver)
    snapshot = json.loads(json.dumps(run.pause()))
    monkeypatch.setattr(run, "_send", send)
    restored = start_interaction(resume=snapshot)
    for segment in (run, restored):
        segment.resume()
        segment.end()
    first, second = responses(analytics)[1:]
    for field in ("response_status", "error_type", "primary_model", "primary_provider", "llm_call_count"):
        assert first.get(field) == second.get(field)
    assert second["response_status"] == "incomplete"
    assert second["primary_model"] == "chosen"
    assert second["llm_call_count"] == (9 if folded else 3)
    assert snapshot["report_count"] == (3 if folded else 1)
    assert snapshot["successful_call_sequence"] == (2 if folded else 1)
    if folded:
        assert any(call.get("history_only") for call in snapshot["pending_calls"])


def test_pending_compactions_survive_json_resume(analytics, monkeypatch):
    run = start_interaction(user_id="u", emit_prompt=False)
    send = run._send

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if event == "ai_response_received":
            run.record_compaction()

    monkeypatch.setattr(run, "_send", deliver)
    snapshot = json.loads(json.dumps(run.pause()))
    monkeypatch.setattr(run, "_send", send)
    restored = start_interaction(resume=snapshot)
    for segment in (run, restored):
        segment.resume()
        segment.end()
    assert [props["compaction_count"] for props in responses(analytics)[1:]] == [1, 1]
    assert snapshot["pending_compactions"] == 1


def test_overflow_pending_tools_never_emit_declared_events(analytics, monkeypatch):
    configure(
        limits={"max_calls_per_interaction": 1},
        event_rules={"tools": {"lookup": "lookup_done", "overflow": "overflow_done"}},
    )
    run = start_interaction(user_id="u", emit_prompt=False)
    send = run._send

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if event == "ai_response_received":
            run.record_tool_call(tool_names=["lookup", "overflow"], tool_call_ids=["a", "b"])

    monkeypatch.setattr(run, "_send", deliver)
    snapshot = json.loads(json.dumps(run.pause()))
    monkeypatch.setattr(run, "_send", send)
    restored = start_interaction(resume=snapshot)
    for segment in (run, restored):
        segment.resume()
        segment.end()
    assert [props["tool_call_count"] for props in responses(analytics)[1:]] == [2, 2]
    assert len(analytics.named("lookup_done")) == 2
    assert analytics.named("overflow_done") == []
    assert snapshot["pending_tools"][1]["overflow"] is True


@pytest.mark.parametrize("suppressed", [False, True])
@pytest.mark.parametrize("has_result", [False, True])
def test_pending_rules_evaluate_at_pause_once_outside_lock(analytics, monkeypatch, suppressed, has_result):
    calls = []
    run = start_interaction(user_id="u", emit_prompt=False)
    send = run._send

    def when(args, result):
        assert not run._lock._is_owned()
        calls.append(("when", args, result))
        return not suppressed

    def properties(args, result):
        assert not run._lock._is_owned()
        calls.append(("properties", args, result))
        return {"kind": args["kind"]}

    rules = {"tools": {"lookup": {"event": "lookup_done", "when": when, "properties": properties}}}
    configure(event_rules=rules)

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if event == "ai_response_received":
            # Without a result it has no ID either: the pause would wait on it (SDK-6017) and leave
            # its rules for the result.
            tool_id = "a" if has_result else None
            run.record_tool_call(tool_names=["lookup"], tool_call_ids=[tool_id], tool_args=[{"kind": "list"}])
            if has_result:
                configure(event_rules=None)
                run.record_tool_result("a", result=[1, 2])
                configure(event_rules=rules)

    monkeypatch.setattr(run, "_send", deliver)
    snapshot = json.loads(json.dumps(run.pause()))
    monkeypatch.setattr(run, "_send", send)
    assert len(calls) == (1 if suppressed else 2)
    expected = {"suppressed": suppressed, "properties": {} if suppressed else {"kind": "list"}}
    if has_result and not suppressed:
        expected["result_size_bytes"] = 5
    assert snapshot["pending_tools"][0]["rule_outcome"] == expected
    assert run._tool_calls[0].args is None
    assert "args" not in snapshot["pending_tools"][0]
    restored = start_interaction(resume=snapshot)
    for segment in (run, restored):
        segment.resume()
        segment.end()
    assert len(calls) == (1 if suppressed else 2)
    events = analytics.named("lookup_done")
    assert len(events) == (0 if suppressed else 2)
    assert all(event["properties"]["kind"] == "list" for event in events)
    if has_result:
        assert all(event["properties"]["result_size_bytes"] == 5 for event in events)


@pytest.mark.parametrize("field", ["report_count", "successful_call_sequence", "pending_compactions"])
@pytest.mark.parametrize("value", [-1, 1.5, True, "1", None, 9007199254740992])
def test_invalid_snapshot_counters_start_new_run(analytics, field, value):
    run = start_interaction(user_id="u", emit_prompt=False)
    snapshot = run.pause()
    snapshot[field] = value
    restored = start_interaction(resume=snapshot)
    assert restored.id != run.id
    restored.end()


@pytest.mark.parametrize(
    "pending",
    [
        {"overflow": "true"},
        {"overflow": 1},
        {"rule_outcome": []},
        {"rule_outcome": {"suppressed": 1, "properties": {}}},
        {"rule_outcome": {"suppressed": False, "properties": []}},
        {"rule_outcome": {"suppressed": False, "properties": {}, "result_size_bytes": -1}},
        {"rule_outcome": {"suppressed": False, "properties": {}, "result_size_bytes": 1.5}},
    ],
)
def test_invalid_snapshot_tool_outcomes_start_new_run(analytics, pending):
    run = start_interaction(user_id="u", emit_prompt=False)
    snapshot = run.pause()
    snapshot["pending_tools"] = [pending]
    restored = start_interaction(resume=snapshot)
    assert restored.id != run.id
    restored.end()
