"""SDK-6111 / SDK-6017: call merging and pending usage across pause edge cases."""

import json
import threading
import time
from pathlib import Path

import pytest

from rudderstack.ai import configure, start_interaction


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


def call_tokens(analytics):
    return sorted(e["properties"]["input_tokens"] for e in analytics.named("ai_llm_response_received"))


def segments(analytics):
    return [e["properties"] for e in analytics.named("ai_response_received")]


def test_credits_reentry_shares_per_call_retry_budget(analytics):
    armed = False
    attempts = 0
    call = dict(provider="openai", model="gpt-4o", response_id="budget", input_tokens=10, **WINDOW)

    def hook(c):
        nonlocal attempts
        if armed:
            attempts += 1
            if attempts < 6:
                i._record(**call, from_span=True, byok=not c.byok)
        return c.input_tokens * (2 if c.byok else 1)

    configure(emit_llm_calls=True, credits=hook)
    i = start_interaction(user_id="u")
    i._record(**call, from_span=True)
    armed = True
    i._record(**{**call, "input_tokens": 100})
    i.end()
    assert attempts == 3
    assert "total_credits" not in segments(analytics)[-1]


@pytest.mark.parametrize("kind", ["wrapper", "span"])
def test_p2_call_recorded_by_synchronous_track_callback_during_paused_call_delivery_keeps_usage_and_event(
    analytics, monkeypatch, kind
):
    configure(emit_llm_calls=True)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    # A timed span's call event waits until pause delivers it.
    assert report(interaction, span=True, input_tokens=10)
    assert not analytics.named("ai_llm_response_received")
    send = interaction._send
    entered = []

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if event == "ai_llm_response_received" and not entered:
            entered.append(True)
            assert report(
                interaction,
                span=kind == "span",
                input_tokens=20,
                started_ns=300_000_000,
                ended_ns=310_000_000,
            )

    monkeypatch.setattr(interaction, "_send", deliver)
    interaction.pause()
    assert entered == [True]
    interaction.resume()
    interaction.end()
    sent = segments(analytics)
    assert sum(p["llm_call_count"] for p in sent) == 2
    assert sum(p["total_input_tokens"] for p in sent) == 30
    assert call_tokens(analytics) == [10, 20]


def test_p2_tool_recorded_by_synchronous_track_callback_during_paused_call_delivery_fires_its_declared_event(
    analytics, monkeypatch
):
    configure(emit_llm_calls=True, event_rules={"tools": {"lookup": {"event": "Looked Up"}}})
    interaction = start_interaction(user_id="u", emit_prompt=False)
    assert report(interaction, span=True, input_tokens=10)
    send = interaction._send
    entered = []

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if event == "ai_llm_response_received" and not entered:
            entered.append(True)
            interaction.record_tool_call(tool_call_ids=["call_1"], tool_names=["lookup"])

    monkeypatch.setattr(interaction, "_send", deliver)
    interaction.pause()
    assert entered == [True]
    assert segments(analytics)[0]["tool_call_count"] == 1
    assert len(analytics.named("Looked Up")) == 1


@pytest.mark.parametrize("response_id", [None, "same-response"])
def test_p3_credits_hook_that_pauses_while_a_timed_twin_merges_keeps_wrapper_usage(analytics, response_id):
    hook_calls = []
    pauses = []

    def credits(call):
        hook_calls.append(call.input_tokens)
        pauses.append(interaction.pause())  # same thread, while the selected twin is held
        return 7

    configure(emit_llm_calls=True, credits=credits)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    assert report(interaction, span=True, usage_known=False, response_id=response_id)
    accepted = report(interaction, input_tokens=100, response_id=response_id)
    assert len(pauses) == 1 and pauses[0] is not None
    assert accepted
    assert not interaction.paused
    interaction.end()
    sent = segments(analytics)
    assert [p["response_status"] for p in sent] == ["paused", "success"]
    assert [p["total_input_tokens"] for p in sent] == [0, 100]
    assert sum(p.get("total_credits", 0) for p in sent) == 7
    calls = [e["properties"] for e in analytics.named("ai_llm_response_received")]
    assert sum(c["input_tokens"] for c in calls) == 100
    assert sum(c.get("credits", 0) for c in calls) == 7
    assert hook_calls == [100]


@pytest.mark.parametrize("field", ["cost_usd", "credits"])
def test_p4_overflow_reports_behind_a_provisional_call_keep_the_first_report_flags(analytics, field):
    configure(emit_llm_calls=True, limits={"max_calls_per_interaction": 1})
    interaction = start_interaction(user_id="u", emit_prompt=False)
    model = "unpriced-model"
    # Priced and credited, so the interaction totals depend on the overflow group alone.
    report(interaction, span=True, model=model, input_tokens=10, cost_usd=0.001, credits=1)
    # Unpriced and uncredited, then priced or credited, in one breakdown group past the cap.
    report(interaction, model=model, input_tokens=20, started_ns=200_000_000, ended_ns=210_000_000)
    report(
        interaction,
        model=model,
        input_tokens=30,
        started_ns=300_000_000,
        ended_ns=310_000_000,
        **({"cost_usd": 0.004} if field == "cost_usd" else {"credits": 7}),
    )
    assert not analytics.named("ai_llm_response_received")
    interaction.end()
    total = "total_cost_usd" if field == "cost_usd" else "total_credits"
    assert total not in segments(analytics)[-1]
    overflow = [
        e["properties"]
        for e in analytics.named("ai_llm_response_received")
        if e["properties"]["input_tokens"] == 50
    ]
    assert len(overflow) == 1
    assert field not in overflow[0]


WINDOW = {"started_ns": 100_000_000, "ended_ns": 110_000_000}
CALL = {"provider": "openai", "model": "gpt-4o", "input_tokens": 10, "output_tokens": 2}


@pytest.mark.parametrize("mode", ["in-process", "json"])
def test_d3_span_twin_for_more_calls_keeps_explicit_credits_of_a_pending_call(analytics, monkeypatch, mode):
    configure(credits=lambda _call: 1)
    original = start_interaction(user_id="u")
    send = original._send

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if event == "ai_response_received" and props.get("response_status") == "paused":
            # Accepted during paused delivery: pending for the next segment.
            original._record(**CALL, **WINDOW, response_id="resp_1", credits=7)

    monkeypatch.setattr(original, "_send", deliver)
    snapshot = original.pause()
    monkeypatch.setattr(original, "_send", send)
    assert snapshot["pending_calls"][0]["credits_explicit"] is True
    if mode == "in-process":
        original.resume()
        interaction = original
    else:
        interaction = start_interaction(resume=json.loads(json.dumps(snapshot)))
    interaction._record(**CALL, **WINDOW, from_span=True, call_count=2)
    interaction.end()
    assert segments(analytics)[-1]["llm_call_count"] == 2
    assert segments(analytics)[-1]["total_credits"] == 7


def test_d3_shared_explicit_credits_pending_call_keeps_its_credits_through_a_span_twin(analytics):
    fixture = json.loads(
        (Path(__file__).parents[1] / "spec/fixtures/pause-pending-usage-v0.1.json").read_text()
    )["explicit_credits"]
    configure(credits=lambda _call: fixture["hook_credits"])
    interaction = start_interaction(resume=fixture["snapshot"])
    interaction._record(**fixture["span"], from_span=True)
    interaction.end()
    last = segments(analytics)[-1]
    assert {key: last.get(key) for key in fixture["expected"]} == fixture["expected"]


def test_nested_spans_recorded_during_paused_call_delivery_count_once(analytics, monkeypatch):
    configure(emit_llm_calls=True)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    now = time.time_ns()

    def span(span_id, parent=None, tokens=0):
        source = {
            "traceId": "trace",
            "spanId": span_id,
            "requestModel": "m",
            "start": now / 1e6 - 20,
            "end": now / 1e6 - 10,
            "usage": span_id == "child",
            "output": False,
            "error": False,
            "llm": True,
            "ancestors": [],
        }
        if parent:
            source["parentSpanId"] = parent
        assert interaction.record_span_call(
            provider="openai",
            model="m",
            input_tokens=tokens,
            started_ns=now - 20_000_000,
            ended_ns=now - 10_000_000,
            span_source=source,
        )

    # A held span: pause delivers its call event, whose callback reports one nested model call.
    span("first", tokens=5)
    send = interaction._send
    entered = []

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if event == "ai_llm_response_received" and not entered:
            entered.append(True)
            span("prep")
            span("child", parent="prep", tokens=10)

    monkeypatch.setattr(interaction, "_send", deliver)
    interaction.pause()
    assert entered == [True]
    paused = segments(analytics)[0]
    assert (paused["llm_call_count"], paused["total_input_tokens"]) == (2, 15)
    assert len(analytics.named("ai_llm_response_received")) == 2


def _race_after_last_delivery_pass(interaction, monkeypatch, record):
    """Run ``record`` on another thread once pause has drained call events but not yet taken its lock."""
    drain = interaction._emit_pending_calls
    raced = []

    def emit(**kwargs):
        drain(**kwargs)
        if not kwargs.get("ready_only") and not raced:
            raced.append(True)
            thread = threading.Thread(target=record)
            thread.start()
            thread.join()

    monkeypatch.setattr(interaction, "_emit_pending_calls", emit)
    return raced


@pytest.mark.parametrize("restore", [False, True], ids=["resume", "json"])
@pytest.mark.parametrize("kind", ["span", "unknown-usage wrapper", "wrapper"])
def test_f2_call_accepted_by_another_thread_before_pause_captures_totals_keeps_its_event(
    analytics, monkeypatch, kind, restore
):
    configure(emit_llm_calls=True)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    assert report(interaction, span=True, input_tokens=10)
    late = {"input_tokens": 20, "started_ns": 300_000_000, "ended_ns": 310_000_000}
    if kind == "unknown-usage wrapper":
        late["usage_known"] = False
    raced = _race_after_last_delivery_pass(
        interaction, monkeypatch, lambda: report(interaction, span=kind == "span", **late)
    )
    snapshot = interaction.pause()
    assert raced == [True]
    if restore:
        interaction = start_interaction(resume=json.loads(json.dumps(snapshot)))
    else:
        interaction.resume()
    interaction.end()
    sent = segments(analytics)
    assert [p["llm_call_count"] for p in sent] == [2, 0]
    assert [p["total_input_tokens"] for p in sent] == [30, 0]
    assert call_tokens(analytics) == [10, 20]


def test_f2_nested_spans_accepted_by_another_thread_before_pause_captures_totals_count_once(
    analytics, monkeypatch
):
    # Without call events nothing is pending, so only the totals show the unfiltered parent.
    interaction = start_interaction(user_id="u", emit_prompt=False)
    assert report(interaction, span=True, input_tokens=10)

    def span(span_id, parent=None, tokens=0):
        source = {
            "traceId": "trace",
            "spanId": span_id,
            "requestModel": "gpt-4.1",
            "start": 300,
            "end": 310,
            "usage": bool(tokens),
            "output": False,
            "error": False,
            "llm": True,
            "ancestors": [],
            **({"parentSpanId": parent} if parent else {}),
        }
        report(
            interaction,
            span=True,
            input_tokens=tokens,
            started_ns=300_000_000,
            ended_ns=310_000_000,
            span_source=source,
        )

    raced = _race_after_last_delivery_pass(
        interaction, monkeypatch, lambda: (span("parent"), span("child", "parent", 20))
    )
    interaction.pause()
    assert raced == [True]
    interaction.resume()
    interaction.end()
    sent = segments(analytics)
    assert [p["llm_call_count"] for p in sent] == [2, 0]
    assert [p["total_input_tokens"] for p in sent] == [30, 0]


@pytest.mark.parametrize("pauser", ["hook", "another thread"])
@pytest.mark.parametrize("order", ["span first", "wrapper first"])
def test_f3_credits_hook_that_pauses_prices_the_report_it_leaves_as_a_new_call_by_itself(
    analytics, order, pauser
):
    hook_calls = []

    def credits(call):
        hook_calls.append(call.call_count)
        # Only the report that follows its twin pauses.
        if len(hook_calls) == (1 if order == "span first" else 2):
            if pauser == "hook":
                interaction.pause()
            else:
                thread = threading.Thread(target=interaction.pause)
                thread.start()
                thread.join()
        return call.call_count

    configure(emit_llm_calls=True, credits=credits)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    # One aggregate of three calls with unknown usage, and its twin for one call with usage.
    aggregate = {"span": True, "model": "gpt-4o-2024-08-06", "usage_known": False, "call_count": 3}
    wrapper = {"model": "gpt-4o", "input_tokens": 10}
    for call in [aggregate, wrapper] if order == "span first" else [wrapper, aggregate]:
        assert report(interaction, **call)
    interaction.end()
    sent = segments(analytics)
    assert [p["response_status"] for p in sent] == ["paused", "success"]
    # The pause closed the twin's segment, so the later report is a call of its own count.
    assert [p["llm_call_count"] for p in sent] == ([3, 1] if order == "span first" else [1, 3])
    # Only the wrapper's one call has usage to price: never the aggregate's count.
    assert [p.get("total_credits") for p in sent] == ([None, 1] if order == "span first" else [1, None])
    calls = [e["properties"] for e in analytics.named("ai_llm_response_received")]
    assert [(c["input_tokens"], c.get("credits")) for c in calls] == (
        [(0, None), (10, 1)] if order == "span first" else [(10, 1), (0, None)]
    )
    assert hook_calls == ([3, 1] if order == "span first" else [1, 3])


@pytest.mark.parametrize("span", [False, True], ids=["wrapper", "span"])
def test_f7_enriching_same_source_repeat_stays_a_repeat_when_credits_hook_pauses(analytics, span):
    hook_calls = []

    def credits(call):
        hook_calls.append(call.input_tokens)
        if len(hook_calls) == 2:
            interaction.pause()

    configure(emit_llm_calls=True, credits=credits)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    assert report(interaction, span=span, response_id="resp_1", input_tokens=10)
    assert not report(interaction, span=span, response_id="resp_1", input_tokens=10, agent_name="planner")
    # Node reprices an enriching repeat; a pause still leaves it deduplicated.
    assert hook_calls == [10, 10]
    interaction.end()
    sent = segments(analytics)
    assert sum(p["llm_call_count"] for p in sent) == 1
    assert sum(p["total_input_tokens"] for p in sent) == 10
    assert call_tokens(analytics) == [10]


@pytest.mark.parametrize("mode", ["same segment", "pending in-process", "pending json"])
@pytest.mark.parametrize("response_id", [None, "resp_1"], ids=["window", "response id"])
def test_f8_span_twin_of_a_wrapper_with_explicit_credits_does_not_run_the_credits_hook(
    analytics, monkeypatch, mode, response_id
):
    hook_calls = []

    def credits(call):
        hook_calls.append(call.input_tokens)
        return 1

    configure(credits=credits)
    interaction = start_interaction(user_id="u", emit_prompt=False)

    def wrapper():
        assert report(interaction, input_tokens=10, response_id=response_id, credits=7)

    if mode == "same segment":
        wrapper()
    else:
        send = interaction._send

        def deliver(event, props, timestamp=None):
            send(event, props, timestamp)
            if event == "ai_response_received" and props.get("response_status") == "paused":
                wrapper()  # accepted during paused delivery: pending for the next segment

        monkeypatch.setattr(interaction, "_send", deliver)
        snapshot = interaction.pause()
        monkeypatch.setattr(interaction, "_send", send)
        if mode == "pending json":
            interaction = start_interaction(resume=json.loads(json.dumps(snapshot)))
        else:
            interaction.resume()
    # The span stands for the same single call: the wrapper's own credits already cover it.
    report(interaction, span=True, input_tokens=3, response_id=response_id)
    interaction.end()
    last = segments(analytics)[-1]
    assert (last["llm_call_count"], last["total_input_tokens"], last["total_credits"]) == (1, 10, 7)
    assert hook_calls == []


def test_f6_folded_call_event_restored_from_json_equals_the_one_sent_in_process(analytics, monkeypatch):
    def window(start_ms):
        return {"started_ns": start_ms * 1_000_000, "ended_ns": (start_ms + 10) * 1_000_000}

    def run(restore):
        sent = len(analytics.named("ai_llm_response_received"))
        configure(emit_llm_calls=True, limits={"max_calls_per_interaction": 1})
        interaction = start_interaction(
            user_id="u", emit_prompt=False, interaction_id="run", conversation_id="thread"
        )
        model = "unpriced-model"
        send = interaction._send

        def deliver(event, props, timestamp=None):
            send(event, props, timestamp)
            if event == "ai_response_received" and props.get("response_status") == "paused":
                # A held span, then two calls past the cap in one group: only the first is priced.
                report(interaction, span=True, model=model, input_tokens=10)
                report(interaction, model=model, input_tokens=20, cost_usd=0.002, credits=2, **window(200))
                report(interaction, model=model, input_tokens=30, **window(300))

        monkeypatch.setattr(interaction, "_send", deliver)
        snapshot = interaction.pause()
        monkeypatch.setattr(interaction, "_send", send)
        if restore:
            interaction = start_interaction(resume=json.loads(json.dumps(snapshot)))
        # Folded after the restore into the same unsent event.
        report(interaction, model=model, input_tokens=40, cost_usd=0.001, credits=1, **window(400))
        interaction.end()
        calls = [dict(e["properties"]) for e in analytics.named("ai_llm_response_received")[sent:]]
        return calls, segments(analytics)[-1]

    in_process, last = run(False)
    assert [
        (c["input_tokens"], c["call_index"], c.get("cost_usd"), c.get("credits")) for c in in_process
    ] == [
        (10, 1, None, None),
        (90, 2, None, None),
    ]
    assert (last["llm_call_count"], last["total_input_tokens"]) == (4, 100)
    restored, last = run(True)
    assert restored == in_process
    assert (last["llm_call_count"], last["total_input_tokens"]) == (4, 100)


CROSS_SDK = json.loads(
    (Path(__file__).parents[1] / "spec/fixtures/pause-pending-usage-v0.1.json").read_text()
)["cross_sdk"]


@pytest.mark.parametrize("entry", CROSS_SDK["snapshots"], ids=lambda entry: entry["written_by"])
@pytest.mark.parametrize("reverse", [False, True])
def test_f11_restores_the_pending_calls_each_sdk_wrote_and_merges_their_twins(analytics, entry, reverse):
    configure(emit_llm_calls=True)
    interaction = start_interaction(resume=json.loads(json.dumps(entry["snapshot"])))
    for item in reversed(CROSS_SDK["reports"]) if reverse else CROSS_SDK["reports"]:
        interaction._record(
            provider=item["provider"],
            model=item["model"],
            input_tokens=item["input_tokens"],
            output_tokens=item["output_tokens"],
            started_ns=item["started_ms"] * 1_000_000,
            ended_ns=item["ended_ms"] * 1_000_000,
            from_span=item["source"] == "span",
        )
    interaction.end()
    expected = CROSS_SDK["expected"]
    last = segments(analytics)[-1]
    assert {key: last.get(key) for key in expected["response"]} == expected["response"]
    calls = [e["properties"] for e in analytics.named("ai_llm_response_received")]
    assert len(calls) == len(expected["call_events"])
    for call, want in zip(calls, expected["call_events"], strict=True):
        assert {key: call.get(key) for key in want} == want


def test_f11_writes_the_shared_pending_call_keys(analytics, monkeypatch):
    configure(emit_llm_calls=True)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    send = interaction._send

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if event == "ai_response_received":
            # Accepted during paused delivery: a timed span, and a timed wrapper call with unknown usage.
            report(interaction, span=True, model="example-model", input_tokens=3)
            report(
                interaction,
                model="example-model",
                usage_known=False,
                started_ns=200_000_000,
                ended_ns=210_000_000,
            )

        interaction.set_primary_model("selected-model", "aws.bedrock", persistent=True)
        interaction.note_outcome("cancelled", "cancelled")

    monkeypatch.setattr(interaction, "_send", deliver)
    written_snapshot = json.loads(json.dumps(interaction.pause()))
    own = next(entry["snapshot"] for entry in CROSS_SDK["snapshots"] if entry["written_by"] == "python")
    assert written_snapshot["primary"] == own["primary"]
    assert written_snapshot["outcome_hint"] == own["outcome_hint"]
    written = written_snapshot["pending_calls"]
    fixture = {entry["written_by"]: entry["snapshot"]["pending_calls"] for entry in CROSS_SDK["snapshots"]}
    assert written == fixture["python"]
    # Every shared pending-call key, including raw_model, matches Node.js.
    for record, node in zip(written, fixture["node"], strict=True):
        assert {key: record.get(key) for key in node} == node
        assert set(record) == set(node)


@pytest.mark.parametrize("mode", ["in-process", "json"])
@pytest.mark.parametrize("enriched_first", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_ga_enriching_same_source_repeats_reprice_retained_usage(
    analytics, monkeypatch, mode, enriched_first, explicit
):
    priced = []

    def credits(call):
        priced.append((call.input_tokens, call.call_purpose))
        return 7 if call.call_purpose == "answer" else 1

    configure(credits=credits)
    interaction = start_interaction(user_id="u")
    send = interaction._send

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if event == "ai_response_received" and props.get("response_status") == "paused":
            interaction._record(
                **CALL,
                **WINDOW,
                response_id="resp_1",
                **({"call_purpose": "answer"} if enriched_first else {}),
                **({"credits": 9} if explicit else {}),
            )

    monkeypatch.setattr(interaction, "_send", deliver)
    snapshot = interaction.pause()
    monkeypatch.setattr(interaction, "_send", send)
    if mode == "json":
        interaction = start_interaction(resume=json.loads(json.dumps(snapshot)))
    else:
        interaction.resume()
    assert (
        interaction._record(
            **{**CALL, "input_tokens": 999},
            **WINDOW,
            response_id="resp_1",
            **({} if enriched_first else {"call_purpose": "answer"}),
        )
        is False
    )
    interaction.end()
    assert segments(analytics)[-1]["llm_call_count"] == 1
    assert segments(analytics)[-1]["total_input_tokens"] == 10
    assert segments(analytics)[-1]["total_credits"] == (9 if explicit else 7)
    assert priced == (
        [] if explicit else [(10, "answer")] if enriched_first else [(10, None), (10, "answer")]
    )


@pytest.mark.parametrize("mode", ["in-process", "json"])
@pytest.mark.parametrize("raw_first", [False, True])
def test_gb_pending_raw_model_survives_restore(analytics, monkeypatch, mode, raw_first):
    models = []

    def credits(call):
        models.append(call.model)
        return 7 if call.model == "claude-sonnet-4-5-20250929" else 1

    configure(credits=credits)
    interaction = start_interaction(user_id="u")
    first = "claude-sonnet-4-5-20250929" if raw_first else "claude-sonnet-4-5"
    send = interaction._send

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if event == "ai_response_received" and props.get("response_status") == "paused":
            interaction._record(
                **{**CALL, "provider": "anthropic", "model": first}, **WINDOW, response_id="resp_1"
            )

    monkeypatch.setattr(interaction, "_send", deliver)
    snapshot = json.loads(json.dumps(interaction.pause()))
    monkeypatch.setattr(interaction, "_send", send)
    assert snapshot["pending_calls"][0]["model"] == "claude-sonnet-4-5"
    assert snapshot["pending_calls"][0]["raw_model"] == first
    if mode == "json":
        interaction = start_interaction(resume=snapshot)
    else:
        interaction.resume()
    interaction._record(
        **{
            **CALL,
            "provider": "anthropic",
            "model": "claude-sonnet-4-5" if raw_first else "claude-sonnet-4-5-20250929",
        },
        **WINDOW,
        response_id="resp_1",
        call_purpose="answer",
    )
    interaction.end()
    assert models == [first, first]
    assert segments(analytics)[-1]["total_credits"] == (7 if raw_first else 1)
    assert segments(analytics)[-1]["primary_model"] == "claude-sonnet-4-5"


@pytest.mark.parametrize("mode", ["in-process", "json"])
@pytest.mark.parametrize("hint_first", [False, True])
def test_gc_primary_and_outcome_hints_preserve_call_ordering(analytics, monkeypatch, mode, hint_first):
    interaction = start_interaction(user_id="u")
    send = interaction._send

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if event != "ai_response_received" or props.get("response_status") != "paused":
            return
        interaction.set_primary_model("selected-model", "aws.bedrock", persistent=True)
        if hint_first:
            interaction.note_outcome("blocked", "content_filter")
        interaction._record(**CALL, **WINDOW, response_id="resp_1")
        if not hint_first:
            interaction.note_outcome("blocked", "content_filter")

    monkeypatch.setattr(interaction, "_send", deliver)
    snapshot = json.loads(json.dumps(interaction.pause()))
    monkeypatch.setattr(interaction, "_send", send)
    assert snapshot["primary"] == {
        "model": "selected-model",
        "provider": "aws.bedrock",
        "calls": 0,
        "persistent": True,
    }
    if mode == "json":
        interaction = start_interaction(resume=snapshot)
    else:
        interaction.resume()
    interaction.end()
    last = segments(analytics)[-1]
    assert last["primary_model"] == "selected-model"
    assert last["primary_provider"] == "aws.bedrock"
    assert last["response_status"] == ("success" if hint_first else "blocked")


@pytest.mark.parametrize("form", ["object", "snake_case", "list"])
def test_gc_restores_pause_reason_from_selection_metadata(analytics, form):
    snapshot = {
        "interaction_id": "selection-run",
        "conversation_id": "selection-thread",
        "trigger": "user",
        "user_id": "u",
        "pause_count": 1,
        "total_paused_ms": 0,
        "paused_at": 1,
        "primary": {"model": "selected-model", "provider": "aws.bedrock", "calls": 0},
        "outcome_hint": {"status": "paused", "calls": 0, "pauseReason": "approval"},
    }
    if form == "list":
        snapshot["primary"] = ["aws.bedrock", "selected-model", 0]
        snapshot["outcome_hint"] = ["paused", None, 0, "approval"]
    elif form == "snake_case":
        snapshot["outcome_hint"] = {"status": "paused", "calls": 0, "pause_reason": "approval"}
    interaction = start_interaction(resume=json.loads(json.dumps(snapshot)))
    interaction.end()
    last = segments(analytics)[-1]
    assert {
        key: last[key] for key in ("response_status", "pause_reason", "primary_model", "primary_provider")
    } == {
        "response_status": "paused",
        "pause_reason": "approval",
        "primary_model": "selected-model",
        "primary_provider": "aws.bedrock",
    }


def test_ga_enriching_repeat_prices_larger_reported_count_without_replacing_usage(analytics):
    priced = []

    def credits(call):
        priced.append((call.input_tokens, call.call_count))
        return call.call_count

    configure(credits=credits)
    interaction = start_interaction(user_id="u")
    interaction._record(**CALL, response_id="resp_1")
    interaction._record(**{**CALL, "input_tokens": 999}, response_id="resp_1", call_count=3, byok=False)
    interaction.end()
    assert priced == [(10, 1), (10, 3)]
    last = segments(analytics)[-1]
    assert (last["llm_call_count"], last["total_input_tokens"], last["total_credits"]) == (1, 10, 3)


@pytest.mark.parametrize("field", ["agent_name", "call_purpose", "fallback_used", "byok"])
@pytest.mark.parametrize("mode", ["segment", "in-process", "json"])
@pytest.mark.parametrize("span", [False, True])
def test_r1_cancelled_calls_never_gain_credits(analytics, monkeypatch, field, mode, span):
    configure(emit_llm_calls=True, credits=lambda _: pytest.fail("cancelled call priced"))
    original = start_interaction(user_id="u")
    first = {**CALL, **WINDOW, "from_span": span, "response_id": "r1", "error_type": "cancelled"}
    interaction = original
    if mode == "segment":
        original._record(**first)
    else:
        send = original._send

        def deliver(event, props, timestamp=None):
            send(event, props, timestamp)
            if props.get("response_status") == "paused":
                original._record(**first)

        monkeypatch.setattr(original, "_send", deliver)
        snapshot = original.pause()
        monkeypatch.setattr(original, "_send", send)
        if mode == "json":
            interaction = start_interaction(resume=json.loads(json.dumps(snapshot)))
        else:
            original.resume()
    interaction._record(
        **{
            **first,
            "error_type": None,
            "credits": 7,
            field: True if field in ("fallback_used", "byok") else "answer",
        }
    )
    interaction.end()
    sent = segments(analytics)
    assert sum(p["llm_call_count"] for p in sent) == 1
    assert sum(p["total_input_tokens"] for p in sent) == 10
    assert sent[-1]["response_status"] == "cancelled"
    assert all("total_credits" not in p for p in sent)
    assert all("credits" not in e["properties"] for e in analytics.named("ai_llm_response_received"))


@pytest.mark.parametrize("error", ["timeout", "api_error", "rate_limit", "content_filter"])
@pytest.mark.parametrize("field", ["agent_name", "call_purpose", "fallback_used", "byok"])
@pytest.mark.parametrize("explicit", [None, True, False])
def test_r2_legacy_failed_pending_calls_keep_credits(analytics, error, field, explicit):
    fixture = json.loads(
        (Path(__file__).parents[1] / "spec/fixtures/pause-pending-usage-v0.1.json").read_text()
    )["legacy_failed_credits"]
    configure(emit_llm_calls=True, credits=lambda _: pytest.fail("failed call priced"))
    snapshot = fixture["snapshot"]
    snapshot["pending_calls"][0]["error_type"] = error
    if explicit is not None:
        snapshot["pending_calls"][0]["credits_explicit"] = explicit
    interaction = start_interaction(resume=snapshot)
    interaction._record(
        **CALL,
        **WINDOW,
        response_id="legacy",
        **{field: True if field in ("fallback_used", "byok") else "answer"},
    )
    interaction.end()
    response = segments(analytics)[-1]
    assert {key: response.get(key) for key in fixture["expected"]} == fixture["expected"]
    assert analytics.named("ai_llm_response_received")[0]["properties"]["credits"] == 7


def review_pending(monkeypatch, mode, record):
    original = start_interaction(user_id="u")
    if mode == "segment":
        record(original)
        return original
    send = original._send

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if props.get("response_status") == "paused":
            record(original)

    monkeypatch.setattr(original, "_send", deliver)
    snapshot = original.pause()
    monkeypatch.setattr(original, "_send", send)
    if mode == "json":
        return start_interaction(resume=json.loads(json.dumps(snapshot)))
    original.resume()
    return original


@pytest.mark.parametrize("mode", ["segment", "in-process", "json"])
@pytest.mark.parametrize("span", [False, True])
@pytest.mark.parametrize("threaded", [False, True])
@pytest.mark.parametrize("field", ["agent_name", "call_purpose", "fallback_used", "byok"])
def test_r3_repeat_hooks_retain_newer_enrichment_and_pricing(
    analytics, monkeypatch, mode, span, threaded, field
):
    fields = ["agent_name", "call_purpose", "fallback_used", "byok"]
    inner = fields[(fields.index(field) + 1) % 4]

    def value(f):
        return True if f in ("byok", "fallback_used") else "answer"

    inject = False
    call = {**CALL, **WINDOW, "from_span": span, "response_id": "r3"}

    def credits(c):
        nonlocal inject
        if inject:
            inject = False

            def record():
                interaction._record(**call, **{inner: value(inner)})

            if threaded:
                thread = threading.Thread(target=record)
                thread.start()
                thread.join(timeout=2)
                assert not thread.is_alive(), "credits hook deadlocked"
            else:
                record()
        return 7 if getattr(c, field) is not None and getattr(c, inner) is not None else 1

    configure(emit_llm_calls=True, credits=credits)
    interaction = review_pending(monkeypatch, mode, lambda i: i._record(**call))
    inject = True
    interaction._record(**call, **{field: value(field)})
    interaction.end()
    response = segments(analytics)[-1]
    assert response["llm_call_count"] == 1
    assert response["total_input_tokens"] == 10
    assert response["total_credits"] == 7
    assert sum(p["llm_call_count"] for p in segments(analytics)) == 1
    if span:
        event = analytics.named("ai_llm_response_received")[-1]["properties"]
        assert event[field] == value(field)
        assert event[inner] == value(inner)
        assert event["credits"] == 7


@pytest.mark.parametrize("mode", ["segment", "in-process", "json"])
@pytest.mark.parametrize("count", [3, 10])
@pytest.mark.parametrize("late", [False, True])
def test_r4_late_twins_after_aggregate_reports_preserve_primary_order(
    analytics, monkeypatch, mode, count, late
):
    configure(emit_llm_calls=True)
    older = {
        **CALL,
        "model": "older-model",
        "response_id": "older",
        "started_ns": 200_000_000,
        "ended_ns": 210_000_000,
        "cost_usd": 0.01,
    }

    def record(i):
        i._record(
            **{
                **CALL,
                **WINDOW,
                "model": "aggregate-model",
                "response_id": "aggregate",
                "call_count": count,
                "input_tokens": 30,
                "cost_usd": 0.03,
            }
        )
        i._record(**older, from_span=True, error_type="timeout")

    interaction = review_pending(monkeypatch, mode, record)
    if not late:
        interaction._record(**older)
    interaction._record(
        **{
            **CALL,
            "model": "latest-model",
            "response_id": "latest",
            "started_ns": 300_000_000,
            "ended_ns": 310_000_000,
            "input_tokens": 20,
            "cost_usd": 0.02,
        }
    )
    if late:
        interaction._record(**older)
    interaction.end()
    response = segments(analytics)[-1]
    assert response["primary_model"] == "latest-model"
    assert response["llm_call_count"] == count + 2
    assert response["total_input_tokens"] == 60
    assert response["total_cost_usd"] == 0.06
    assert sum(p["llm_call_count"] for p in segments(analytics)) == count + 2


@pytest.mark.parametrize("mode", ["segment", "in-process", "json"])
@pytest.mark.parametrize("span_first", [False, True])
@pytest.mark.parametrize("field", ["agent_name", "call_purpose", "fallback_used", "byok"])
def test_r5_aggregate_twin_pricing_retains_metadata_with_usage(
    analytics, monkeypatch, mode, span_first, field
):
    fixture = json.loads(
        (Path(__file__).parents[1] / "spec/fixtures/pause-pending-usage-v0.1.json").read_text()
    )["aggregate_twin_metadata"]
    value = True if field in ("byok", "fallback_used") else "answer"
    configure(
        emit_llm_calls=True,
        credits=lambda c: c.call_count * (fixture["credits_per_call"] if getattr(c, field) == value else 1),
    )
    wrapper = {**CALL, **WINDOW, "response_id": "r5", "cost_usd": fixture["cost_usd"], field: value}
    span = {
        **CALL,
        **WINDOW,
        "response_id": "r5",
        "from_span": True,
        "usage_known": False,
        "input_tokens": 0,
        "call_count": fixture["call_count"],
    }
    interaction = review_pending(monkeypatch, mode, lambda i: i._record(**(span if span_first else wrapper)))
    interaction._record(**(wrapper if span_first else span))
    interaction.end()
    response = segments(analytics)[-1]
    assert {key: response.get(key) for key in fixture["expected"]} == fixture["expected"]
    assert sum(p.get("total_credits", 0) for p in segments(analytics)) == 21


@pytest.mark.parametrize("mode", ["segment", "in-process", "json"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("capture", [False, {"answer_text": True}, {"llm_calls": True}])
@pytest.mark.parametrize("kind", ["frozen", "slots", "object", "set", "dump-error", "opaque"])
def test_r6_typed_nested_bytes_stay_out_of_telemetry(analytics, monkeypatch, mode, emit_spans, capture, kind):
    from dataclasses import dataclass

    @dataclass(frozen=True, slots=True)
    class Payload:
        body: bytes
        nested: object

    class Slotted:
        __slots__ = ("body", "nested")

        def __init__(self):
            self.body = bytearray(b"customer-binary-S3cr3t")
            self.nested = {"keep": "ok", "body": memoryview(b"secret")}

    class Plain:
        def __init__(self):
            self.body = b"customer-binary-S3cr3t"
            self.nested = {"keep": "ok"}

    class DumpError(Plain):
        def model_dump(self):
            raise ValueError("dump failed")

    class Opaque:
        __slots__ = ()

        def __str__(self):
            return "customer-binary-S3cr3t"

    values = {
        "frozen": Payload(b"customer-binary-S3cr3t", {"body": b"secret", "keep": "ok"}),
        "slots": Slotted(),
        "object": Plain(),
        "set": frozenset({b"customer-binary-S3cr3t", "ok"}),
        "dump-error": DumpError(),
        "opaque": Opaque(),
    }
    value = values[kind]
    configure(emit_llm_calls=True, emit_spans=emit_spans, capture_content=capture)
    interaction = review_pending(
        monkeypatch,
        mode,
        lambda i: i._record(
            **CALL,
            **WINDOW,
            output_tool_calls=[{"name": "lookup", "arguments": value}],
            input_messages=[
                {
                    "role": "user",
                    "parts": [{"type": "tool_call", "id": "t", "name": "lookup", "arguments": value}],
                }
            ],
        ),
    )
    interaction.end()
    telemetry = json.dumps(analytics.events, default=str)
    assert "customer-binary-S3cr3t" not in telemetry
    assert '"body"' not in telemetry
    if isinstance(capture, dict) and capture.get("llm_calls") and kind in ("frozen", "object", "set"):
        assert "ok" in telemetry


def test_r8_restored_fractional_timing_rounds_half_up_for_every_snapshot_writer(analytics):
    fixture = json.loads(
        (Path(__file__).parents[1] / "spec/fixtures/pause-pending-usage-v0.1.json").read_text()
    )["fractional_timing"]
    configure(emit_llm_calls=True)
    for entry in fixture["snapshots"]:
        before = len(analytics.named("ai_llm_response_received"))
        interaction = start_interaction(resume=entry["snapshot"])
        interaction.end()
        response = segments(analytics)[-1]
        assert {key: response.get(key) for key in fixture["expected"]["response"]} == fixture["expected"][
            "response"
        ]
        calls = analytics.named("ai_llm_response_received")[before:]
        assert len(calls) == 3
        for event, expected in zip(calls, fixture["expected"]["call_events"], strict=True):
            assert {key: event["properties"].get(key) for key in expected} == expected


@pytest.mark.parametrize("mode", ["segment", "in-process", "json"])
def test_r8_fractional_call_windows_preserve_timing_across_resume(analytics, monkeypatch, mode):
    configure(emit_llm_calls=True)
    interaction = review_pending(
        monkeypatch,
        mode,
        lambda i: i._record(
            **CALL, from_span=True, started_ns=100_250_000, ended_ns=110_750_000, first_token_ns=110_750_000
        ),
    )
    interaction.end()
    events = analytics.named("ai_llm_response_received")
    assert len(events) == 1
    assert events[0]["properties"]["latency_ms"] == 11
    assert events[0]["properties"]["time_to_first_token_ms"] == 11


@pytest.mark.parametrize("mode", ["segment", "in-process", "json"])
@pytest.mark.parametrize("span", [False, True])
@pytest.mark.parametrize("error", [None, "timeout", "cancelled"])
def test_r1_credits_follow_retained_status(analytics, monkeypatch, mode, span, error):
    configure(credits=lambda _: 1)
    call = {**CALL, **WINDOW, "from_span": span, "response_id": "status"}
    interaction = review_pending(monkeypatch, mode, lambda i: i._record(**call, error_type=error))
    interaction._record(**call, error_type="cancelled", agent_name="agent", credits=7)
    interaction.end()
    response = segments(analytics)[-1]
    if error == "cancelled":
        assert "total_credits" not in response
    else:
        assert response["total_credits"] == 7


@pytest.mark.parametrize("mode", ["segment", "in-process", "json"])
def test_r1_successful_twin_replacement_keeps_explicit_credits(analytics, monkeypatch, mode):
    configure(credits=lambda _: 1)
    call = {**CALL, **WINDOW, "response_id": "status-twin"}
    interaction = review_pending(
        monkeypatch, mode, lambda i: i._record(**call, from_span=True, error_type="cancelled")
    )
    interaction._record(**call, agent_name="agent", credits=7)
    interaction.end()
    assert segments(analytics)[-1]["response_status"] == "success"
    assert segments(analytics)[-1]["total_credits"] == 7


@pytest.mark.parametrize("mode", ["segment", "in-process", "json"])
@pytest.mark.parametrize("removed", [1, 3])
def test_review137_filtered_reports_keep_primary_order(analytics, monkeypatch, mode, removed):
    configure(emit_llm_calls=True)

    def source(id, model, start, usage):
        return {
            "traceId": "trace",
            "spanId": id,
            "requestModel": model,
            "start": start,
            "end": start + 10,
            "usage": usage,
            "output": False,
            "error": False,
            "llm": True,
            "ancestors": [],
        }

    older = {
        "provider": "openai",
        "model": "older-model",
        "response_id": "older",
        "input_tokens": 10,
        "started_ns": 200_000_000,
        "ended_ns": 210_000_000,
    }

    def record(i):
        for n in range(removed):
            i._record(
                provider="openai",
                model="prep",
                from_span=True,
                usage_known=False,
                **WINDOW,
                span_source=source(f"prep-{n}", "prep", 100, False),
            )
        i._record(**older, from_span=True, span_source=source("older", "older-model", 200, True))
        i._record(
            provider="openai",
            model="latest-model",
            response_id="latest",
            input_tokens=10,
            started_ns=300_000_000,
            ended_ns=310_000_000,
        )

    i = review_pending(monkeypatch, mode, record)
    send = i._send
    entered = False

    def deliver(event, props, timestamp=None):
        nonlocal entered
        send(event, props, timestamp)
        if event == "ai_llm_response_received" and props.get("response_id") == "older" and not entered:
            entered = True
            i._record(**older)

    monkeypatch.setattr(i, "_send", deliver)
    i.pause()
    assert entered
    response = segments(analytics)[-1]
    assert response["primary_model"] == "latest-model"
    assert response["llm_call_count"] == 2
    assert response["total_input_tokens"] == 20
    assert sum(p["llm_call_count"] for p in segments(analytics)) == 2


@pytest.mark.parametrize("mode", ["segment", "in-process", "json"])
@pytest.mark.parametrize("span_first", [True, False])
@pytest.mark.parametrize("field", ["agent_name", "call_purpose", "fallback_used", "byok"])
@pytest.mark.parametrize("threaded", [False, True])
def test_review137_twin_pricing_retains_newer_enrichment(
    analytics, monkeypatch, mode, span_first, field, threaded
):
    value = True if field in ("fallback_used", "byok") else "answer"
    inject = False
    first = {
        **CALL,
        **WINDOW,
        "response_id": "review137",
        "from_span": span_first,
        "input_tokens": 10 if span_first else 100,
    }
    later = {
        **first,
        "from_span": not span_first,
        "input_tokens": 100 if span_first else 10,
        "call_count": 1 if span_first else 2,
    }

    def credits(c):
        nonlocal inject
        if inject:
            inject = False
            if threaded:
                thread = threading.Thread(target=lambda: i._record(**first, **{field: value}))
                thread.start()
                thread.join(timeout=5)
                assert not thread.is_alive()
            else:
                i._record(**first, **{field: value})
        return 20 if getattr(c, field) == value else 10

    configure(emit_llm_calls=True, credits=credits)
    i = review_pending(monkeypatch, mode, lambda i: i._record(**first))
    inject = True
    i._record(**later)
    assert not inject
    i.end()
    response = segments(analytics)[-1]
    assert response["total_input_tokens"] == 100
    assert response["llm_call_count"] == (1 if span_first else 2)
    assert response["total_credits"] == 20
    call = analytics.named("ai_llm_response_received")[-1]["properties"]
    if span_first:
        assert call["credits"] == 20
        assert call[field] == value
    assert sum(p.get("total_credits", 0) for p in segments(analytics)) == 20


@pytest.mark.parametrize("mode", ["segment", "in-process", "json"])
def test_blocked_authoritative_pricing(analytics, monkeypatch, mode):
    import threading

    entered, release = threading.Event(), threading.Event()
    call = {
        "provider": "openai",
        "model": "gpt-4o",
        "response_id": "r",
        "input_tokens": 10,
        "started_ns": 100_000_000,
        "ended_ns": 110_000_000,
    }

    def hook(c):
        if c.input_tokens == 100 and c.agent_name is None:
            entered.set()
            assert release.wait(3)
        return c.input_tokens * (2 if c.agent_name == "planner" else 1)

    configure(emit_llm_calls=True, credits=hook)
    i = review_pending(monkeypatch, mode, lambda target: target.record_span_call(**call))
    worker = threading.Thread(target=lambda: i.record_call(**{**call, "input_tokens": 100}))
    worker.start()
    assert entered.wait(3)
    try:
        i.record_span_call(**call, agent_name="planner")
    finally:
        release.set()
        worker.join(3)
    assert not worker.is_alive()
    i.end()
    p = analytics.named("ai_response_received")[-1]["properties"]
    print("BLOCKED", mode, p)
    assert p["total_input_tokens"] == 100
    assert p["total_credits"] == 200


@pytest.mark.parametrize("mode", ["segment", "in-process", "json"])
@pytest.mark.parametrize("span_first", [True, False])
@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("field", ["agent_name", "call_purpose", "fallback_used", "byok"])
def test_final_pricing_basis(analytics, monkeypatch, mode, span_first, shared, field):
    inject = False
    enriched = "planner" if field in ("agent_name", "call_purpose") else True
    first = dict(
        provider="openai", model="gpt-4o", response_id="r", input_tokens=10 if span_first else 100, **WINDOW
    )

    def hook(c):
        nonlocal inject
        if inject:
            inject = False
            i._record(**first, from_span=span_first, **{field: enriched})
        return c.input_tokens * c.call_count * (2 if getattr(c, field) == enriched else 1)

    configure(emit_llm_calls=True, credits=hook)
    i = review_pending(monkeypatch, mode, lambda target: target._record(**first, from_span=span_first))
    inject = True
    i._record(
        **{**first, "response_id": "r" if shared else None, "input_tokens": 100 if span_first else 10},
        from_span=not span_first,
        call_count=2,
    )
    i.end()
    p = segments(analytics)[-1]
    assert p["total_input_tokens"] == 100
    assert p["llm_call_count"] == 2
    assert p["total_credits"] == 400


def test_final_pricing_retries_bounded(analytics):
    armed = False
    attempts = 0

    def hook(c):
        nonlocal attempts
        if armed and c.input_tokens == 100:
            attempts += 1
            i._record(
                provider="openai",
                model="gpt-4o",
                response_id="unstable",
                input_tokens=10,
                from_span=True,
                byok=not c.byok,
                **WINDOW,
            )
        return c.input_tokens * (2 if c.byok else 1)

    configure(emit_llm_calls=True, credits=hook)
    i = start_interaction(user_id="u")
    i._record(
        provider="openai", model="gpt-4o", response_id="unstable", input_tokens=10, from_span=True, **WINDOW
    )
    armed = True
    i._record(provider="openai", model="gpt-4o", response_id="unstable", input_tokens=100, **WINDOW)
    i.end()
    assert attempts == 3
    assert "total_credits" not in segments(analytics)[-1]
    assert "credits" not in analytics.named("ai_llm_response_received")[-1]["properties"]


@pytest.mark.parametrize("mode", ["segment", "in-process", "json"])
@pytest.mark.parametrize("field", ["agent_name", "call_purpose", "fallback_used", "byok"])
def test_repeat_pricing_after_concurrent_authoritative_replacement(analytics, monkeypatch, mode, field):
    import threading

    entered, release = threading.Event(), threading.Event()
    enriched = "planner" if field in ("agent_name", "call_purpose") else True

    def hook(c):
        if c.input_tokens == 10 and getattr(c, field) == enriched:
            entered.set()
            assert release.wait(3)
        return c.input_tokens * c.call_count * (2 if getattr(c, field) == enriched else 1)

    configure(emit_llm_calls=True, credits=hook)
    call = dict(provider="openai", model="gpt-4o", response_id="replacement", input_tokens=10, **WINDOW)
    i = review_pending(monkeypatch, mode, lambda target: target._record(**call, from_span=True))
    worker = threading.Thread(target=lambda: i._record(**call, from_span=True, **{field: enriched}))
    worker.start()
    assert entered.wait(3)
    try:
        i._record(**{**call, "input_tokens": 100, "model": "gpt-4o-2024-08-06"}, call_count=2)
    finally:
        release.set()
        worker.join(3)
    assert not worker.is_alive()
    i.end()
    p = segments(analytics)[-1]
    assert p["total_input_tokens"] == 100
    assert p["llm_call_count"] == 2
    assert p["total_credits"] == 400


@pytest.mark.parametrize("mode", ["segment", "in-process", "json"])
@pytest.mark.parametrize("field", ["byok", "fallback_used"])
@pytest.mark.parametrize("response_id", ["flags", None])
def test_aggregate_twin_retains_wrapper_flags(analytics, monkeypatch, mode, field, response_id):
    configure(
        emit_llm_calls=True, credits=lambda c: c.input_tokens * c.call_count * (2 if getattr(c, field) else 1)
    )
    call = dict(provider="openai", model="gpt-4o", response_id=response_id, **WINDOW)
    i = review_pending(
        monkeypatch, mode, lambda target: target._record(**call, input_tokens=100, **{field: True})
    )
    i._record(**call, from_span=True, input_tokens=10, call_count=2, **{field: False})
    i.end()
    assert segments(analytics)[-1]["total_credits"] == 400
    assert analytics.named("ai_llm_response_received")[-1]["properties"][field] is True


@pytest.mark.parametrize("mode", ["segment", "in-process", "json"])
@pytest.mark.parametrize("response_id", ["detached", None])
@pytest.mark.parametrize("own_flags", [None, False])
def test_detached_call_publishes_own_metadata(analytics, monkeypatch, mode, response_id, own_flags):
    armed = False

    def hook(c):
        nonlocal armed
        if armed:
            armed = False
            i.pause()
        return (
            7
            if c.call_purpose == "new-purpose" and c.byok is own_flags and c.fallback_used is own_flags
            else 2
        )

    configure(emit_llm_calls=True, credits=hook)
    call = dict(provider="openai", model="gpt-4o", response_id=response_id, **WINDOW)
    i = review_pending(
        monkeypatch,
        mode,
        lambda target: target._record(
            **call,
            from_span=True,
            usage_known=False,
            call_purpose="old-purpose",
            byok=True,
            fallback_used=True,
        ),
    )
    armed = True
    i._record(**call, input_tokens=100, call_purpose="new-purpose", byok=own_flags, fallback_used=own_flags)
    i.end()
    event = analytics.named("ai_llm_response_received")[-1]["properties"]
    assert event["input_tokens"] == 100
    assert event["credits"] == 7
    assert event["call_purpose"] == "new-purpose"
    assert event.get("byok") is own_flags
    assert event.get("fallback_used") is own_flags
    assert sum(p["total_input_tokens"] for p in segments(analytics)) == 100


@pytest.mark.parametrize("alias", ["started_ns", "ended_ns", "twin_matched", "usage_unknown"])
def test_restore_does_not_read_superseded_alias(analytics, monkeypatch, alias):
    from collections.abc import Mapping

    configure(emit_llm_calls=True)
    original = start_interaction(user_id="original")
    send = original._send

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if props.get("response_status") == "paused":
            original._record(
                provider="openai",
                model="gpt-4o",
                from_span=True,
                input_tokens=10,
                response_id="alias",
                **WINDOW,
            )

    monkeypatch.setattr(original, "_send", deliver)
    snapshot = original.pause()
    data = snapshot["pending_calls"][0]
    data["started_at"] = "1970-01-01T00:00:00.100Z"
    reads = []

    class Pending(Mapping):
        def __iter__(self):
            return iter(data)

        def __len__(self):
            return len(data)

        def __getitem__(self, key):
            if key == alias:
                reads.append(key)
                raise RuntimeError("superseded alias")
            return data[key]

    snapshot["pending_calls"][0] = Pending()
    restored = start_interaction(resume=snapshot)
    restored.end()
    assert reads == []
    assert restored.id == original.id
    assert segments(analytics)[-1]["total_input_tokens"] == 10


@pytest.mark.parametrize("location", ["top", "pending_call", "pending_tool"])
def test_throwing_snapshot_starts_new_interaction(analytics, monkeypatch, location, caplog):
    from collections.abc import Mapping

    configure(emit_llm_calls=True)
    original = start_interaction(user_id="original")
    snapshot = original.pause()
    if location == "top":
        data, key = snapshot, "interaction_id"
    elif location == "pending_call":
        data, key = {"input_tokens": 10}, "input_tokens"
    else:
        data, key = {"tool_name": "lookup"}, "tool_name"

    class Broken(Mapping):
        def __iter__(self):
            return iter(data)

        def __len__(self):
            return len(data)

        def __getitem__(self, name):
            if name == key:
                raise RuntimeError("snapshot getter failed")
            return data[name]

    if location == "top":
        snapshot = Broken()
    else:
        snapshot["pending_calls" if location == "pending_call" else "pending_tools"] = [Broken()]
    restored = start_interaction(user_id="fresh", resume=snapshot)
    assert restored.id != original.id
    assert restored.user_id == "fresh"
    restored.record_call(provider="openai", model="gpt-4o", input_tokens=3)
    restored.end()
    assert segments(analytics)[-1]["total_input_tokens"] == 3
    assert "starting a new interaction" in caplog.text
