"""Threading, conservative caps and segment cleanup for end-time span counting."""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations, product
from typing import Any

import pytest
from opentelemetry.sdk.trace import TracerProvider
from test_tracing_conformance import _FixtureSpan, _span
from test_tracing_product_events_conformance import BASE_NS, CASES

import rudderstack.ai
from conftest import Recorder
from rudderstack.ai import start_interaction
from rudderstack.ai.tracing import create_span_processor


def fixture_span(interaction_id: str, span_id: int, *, parent: int | None = None, prep: bool = False) -> Any:
    template = next(c for c in CASES if c["name"] == "sdk6898_ordinary_call_stays_immediate")
    spec = copy.deepcopy(template["steps"][0]["span"])
    spec["spanId"] = f"{span_id:016x}"
    spec["parentSpanId"] = f"{parent:016x}" if parent else None
    spec["attributes"] = {
        "rudderstack.interaction_id": interaction_id,
        "gen_ai.request.model": "model",
        **(
            {"openinference.span.kind": "LLM"}
            if prep
            else {
                "gen_ai.operation.name": "chat",
                "gen_ai.usage.input_tokens": 1,
            }
        ),
    }
    return _span(spec)


def test_nested_spans_end_and_flush_on_arbitrary_threads(analytics: Recorder) -> None:
    processor = create_span_processor(processor="simple", product_events=True)
    interaction = start_interaction(user_id="u")
    spans = []
    for i in range(32):
        parent_id = i * 2 + 1
        for span_id, parent in ((parent_id, None), (parent_id + 1, parent_id)):
            readable = fixture_span(interaction.id, span_id, parent=parent)
            started = _FixtureSpan(
                readable.name,
                readable.context,
                parent=readable.parent,
                attributes=dict(readable.attributes or {}),
            )
            started.start(start_time=readable.start_time)
            processor.on_start(started)
            spans.append(readable)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(processor.on_end, s) for s in reversed(spans)]
        # Flush leaves recorded evidence for the interaction's single counting pass.
        for future in futures:
            future.result(timeout=10)
        futures = [pool.submit(processor.force_flush) for _ in range(8)]
        assert all(f.result(timeout=10) for f in futures)
    interaction.end()
    processor.shutdown()
    props = analytics.one("ai_response_received")["properties"]
    assert props["llm_call_count"] == 32
    assert props["total_input_tokens"] == 32


def test_ancestry_cap_keeps_calls_and_releases_evidence(analytics: Recorder) -> None:
    rudderstack.ai.configure(limits={"max_map_entries": 2})
    processor = create_span_processor(processor="simple", product_events=True)
    interaction = start_interaction(user_id="u")
    for i in range(3):
        processor.on_end(fixture_span(interaction.id, i + 1, prep=True))
    assert interaction._call_count == 3
    assert len(interaction._span_parents) == 2
    interaction.end()
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 3
    assert not interaction._span_parents
    processor.shutdown()


def test_interactions_record_independently(analytics: Recorder) -> None:
    rudderstack.ai.configure(limits={"max_map_entries": 1})
    processor = create_span_processor(processor="simple", product_events=True)
    first = start_interaction(user_id="u")
    processor.on_end(fixture_span(first.id, 1, prep=True))
    second = start_interaction(user_id="u")
    processor.on_end(fixture_span(second.id, 2, prep=True))
    assert first._call_count == 1
    assert second._call_count == 1
    first.end()
    second.end()
    assert [
        e["properties"]["llm_call_count"] for e in analytics.events if e["event"] == "ai_response_received"
    ] == [1, 1]
    processor.shutdown()


def test_prep_evidence_is_cleared_at_pause(analytics: Recorder) -> None:
    processor = create_span_processor(processor="simple", product_events=True)
    interaction = start_interaction(user_id="u")
    processor.on_end(fixture_span(interaction.id, 1, prep=True))
    paused = interaction.pause()
    assert paused is not None
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1
    interaction.resume()
    processor.on_end(fixture_span(interaction.id, 2))
    interaction.end()
    counts = [
        e["properties"]["llm_call_count"] for e in analytics.events if e["event"] == "ai_response_received"
    ]
    assert counts == [1, 1]
    processor.shutdown()


def test_sdk_aflush_keeps_immediately_recorded_prep(analytics: Recorder) -> None:
    import asyncio

    processor = create_span_processor(processor="simple", product_events=True)
    interaction = start_interaction(user_id="u")
    processor.on_end(fixture_span(interaction.id, 1, prep=True))
    assert interaction._call_count == 1
    assert asyncio.run(rudderstack.ai.aflush())
    assert interaction._call_count == 1
    interaction.end()
    processor.shutdown()


def test_span_finalizer_runs_before_prep_filtering(analytics: Recorder) -> None:
    provider = TracerProvider()
    processor = create_span_processor(processor="simple", product_events=True)
    provider.add_span_processor(processor)
    interaction = start_interaction(user_id="u")
    prep = fixture_span(interaction.id, 1, prep=True)
    usage = fixture_span(interaction.id, 2)
    usage._start_time = BASE_NS + 120_000_000
    processor.on_end(prep)

    class Finalizer:
        def finish_cancelled(self) -> None:
            processor.on_end(usage)

    interaction.track_stream(Finalizer())
    interaction.end()
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1
    provider.shutdown()


def review_case(name: str) -> dict[str, Any]:
    return copy.deepcopy(next(c for c in CASES if c["name"] == f"sdk6898_review_{name}"))


def run_review(analytics: Recorder, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rudderstack.ai.configure(emit_llm_calls=True)
    processor = create_span_processor(processor="simple", product_events=True)
    interaction = start_interaction(user_id="u")
    try:
        for step in steps:
            if step["op"] == "end":
                interaction.end()
                continue
            if step["op"] == "expect_recorded_calls":
                assert interaction._call_count == step["count"]
                continue
            spec = copy.deepcopy(step["span"])
            spec["attributes"]["rudderstack.interaction_id"] = interaction.id
            readable = _span(spec)
            if step["op"] == "span_start":
                started = _FixtureSpan(
                    readable.name,
                    readable.context,
                    parent=readable.parent,
                    attributes=dict(readable.attributes or {}),
                )
                started.start(start_time=readable.start_time)
                processor.on_start(started)
            else:
                processor.on_end(readable)
    finally:
        interaction.end()
        processor.shutdown()
    return [e["properties"] for e in analytics.events if e["event"] == "ai_llm_response_received"]


@pytest.mark.parametrize(("child_error", "same_model", "overlaps"), list(product([False, True], repeat=3)))
def test_failed_parent_requires_same_overlapping_failure(
    analytics: Recorder, child_error: bool, same_model: bool, overlaps: bool
) -> None:
    steps = review_case("failed_parent_successful_fallback")["steps"]
    child = steps[0]["span"]
    child["status"]["code"] = "error" if child_error else "ok"
    child["attributes"]["gen_ai.request.model"] = "model-A" if same_model else "model-B"
    if not overlaps:
        child["startTimeUnixNano"] = str(BASE_NS + 901_000_000)
        child["endTimeUnixNano"] = str(BASE_NS + 1_000_000_000)
    calls = run_review(analytics, [steps[0], steps[1], {"op": "end"}])
    assert len(calls) == (1 if child_error and same_model and overlaps else 2)


def test_skipped_usage_span_cannot_suppress_unrelated_prep(analytics: Recorder) -> None:
    steps = review_case("failed_parent_successful_fallback")["steps"][:2]
    parent = steps[1]["span"]
    parent["status"]["code"] = "ok"
    parent["attributes"]["gen_ai.usage.input_tokens"] = 100
    steps[0]["span"]["attributes"].pop("gen_ai.usage.input_tokens")
    prep = review_case("usage_parent_prep_child_same_millisecond")["steps"][1]
    prep["span"].pop("parentSpanId")
    prep["span"]["attributes"]["llm.model_name"] = "model-prep"
    calls = run_review(analytics, [*steps, prep, {"op": "end"}])
    assert [c["model"] for c in calls] == ["model-B", "model-prep"]


@pytest.mark.parametrize("order", list(permutations(range(4))))
def test_mutual_suppression_retains_each_group(analytics: Recorder, order: tuple[int, ...]) -> None:
    spans = []
    for model, parent_id, child_id in (("group-A", "6905", "6915"), ("group-B", "6906", "6916")):
        parent, child = review_case("usage_parent_prep_child_same_millisecond")["steps"][:2]
        for step, span_id in ((parent, parent_id), (child, child_id)):
            step["span"]["spanId"] = span_id.zfill(16)
            step["span"]["attributes"]["llm.model_name"] = model
        child["span"]["parentSpanId"] = parent_id.zfill(16)
        spans.extend([parent, child])
    calls = run_review(
        analytics,
        [*[{**s, "op": "span_start"} for s in spans], *[spans[i] for i in order], {"op": "end"}],
    )
    assert {c["model"] for c in calls} == {"group-A", "group-B"}


@pytest.mark.parametrize("operation", ["execute_tool", "invoke_agent", "chain"])
def test_non_model_descendant_preserves_immediate_call_order(analytics: Recorder, operation: str) -> None:
    steps = review_case("open_tool_preserves_A_B_order")["steps"]
    for step in steps:
        if step["op"] in ("span", "span_start") and step["span"]["name"] == "tool under A":
            step["span"]["attributes"]["gen_ai.operation.name"] = operation
    calls = run_review(analytics, steps)
    assert [(c["model"], c["call_index"], c["latency_ms"]) for c in calls] == [
        ("model-A", 1, 200),
        ("model-B", 2, 100),
    ]


@pytest.mark.parametrize("parent_first", [False, True])
def test_richer_parent_survives_empty_descendant(analytics: Recorder, parent_first: bool) -> None:
    processor = create_span_processor(processor="simple", product_events=True)
    interaction = start_interaction(user_id="u")
    parent = fixture_span(interaction.id, 1)
    child = fixture_span(interaction.id, 2, parent=1)
    child._attributes.pop("gen_ai.usage.input_tokens")
    for span in [parent, child] if parent_first else [child, parent]:
        processor.on_end(span)
    assert interaction._call_count == 2
    interaction.end()
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 2
    processor.shutdown()


@pytest.mark.parametrize("restore", [False, True])
def test_pause_delivery_tags_survive_json_resume(
    analytics: Recorder, monkeypatch: pytest.MonkeyPatch, restore: bool
) -> None:
    import json

    rudderstack.ai.configure(emit_llm_calls=True)
    processor = create_span_processor(processor="simple", product_events=True)
    interaction = start_interaction(user_id="u")
    original = analytics.client.track

    def track(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        if kwargs.get("properties", {}).get("response_status") == "paused":
            with interaction.activate():
                for span in (
                    fixture_span(interaction.id, 1),
                    fixture_span(interaction.id, 2, parent=1),
                    fixture_span(interaction.id, 3, parent=2),
                ):
                    if span.context.span_id == 2:
                        span._attributes["gen_ai.operation.name"] = "chain"
                    started = _FixtureSpan(
                        span.name, span.context, parent=span.parent, attributes=dict(span.attributes or {})
                    )
                    started.start(start_time=span.start_time)
                    processor.on_start(started)
                    processor.on_end(span)
        return result

    monkeypatch.setattr(analytics.client, "track", track)
    snapshot = json.loads(json.dumps(interaction.pause()))
    assert len(snapshot["pending_calls"]) == 2
    assert "0000000000000001" in snapshot["pending_calls"][1]["span_source"]["ancestors"]
    resumed = start_interaction(resume=snapshot) if restore else interaction
    resumed.resume()
    resumed.end()
    responses = [
        e["properties"]["llm_call_count"] for e in analytics.events if e["event"] == "ai_response_received"
    ]
    assert responses == [0, 1]
    assert analytics.one("ai_llm_response_received")["properties"]["call_index"] == 1
    assert all("span_source" not in e["properties"] for e in analytics.events)
    processor.shutdown()


def test_published_matched_parent_is_never_skipped(analytics: Recorder) -> None:
    rudderstack.ai.configure(emit_llm_calls=True)
    processor = create_span_processor(processor="simple", product_events=True)
    interaction = start_interaction(user_id="u")
    parent = fixture_span(interaction.id, 1)
    parent._attributes["gen_ai.response.id"] = "parent-response"
    processor.on_end(parent)
    interaction.record_call(
        provider=None,
        model="model",
        response_id="parent-response",
        input_tokens=1,
        started_ns=parent.start_time,
        ended_ns=parent.end_time,
    )
    assert len(analytics.named("ai_llm_response_received")) == 1
    processor.on_end(fixture_span(interaction.id, 2, parent=1))
    interaction.end()
    calls = analytics.named("ai_llm_response_received")
    assert [c["properties"]["call_index"] for c in calls] == [1, 2]
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 2
    processor.shutdown()


@pytest.mark.parametrize("pause", [False, True])
def test_filtered_parent_cannot_supply_answer_or_totals(analytics: Recorder, pause: bool) -> None:
    rudderstack.ai.configure(capture_content=True, emit_llm_calls=True)
    processor = create_span_processor(processor="simple", product_events=True)
    interaction = start_interaction(user_id="u")
    child = fixture_span(interaction.id, 2, parent=1)
    child._attributes["gen_ai.output.messages"] = (
        '[{"role":"assistant","parts":[{"type":"text","content":"child answer"}]}]'
    )
    parent = fixture_span(interaction.id, 1)
    parent._attributes["gen_ai.output.messages"] = (
        '[{"role":"assistant","parts":[{"type":"text","content":"parent answer"}]}]'
    )
    parent._attributes["gen_ai.usage.input_tokens"] = 100
    processor.on_end(child)
    processor.on_end(parent)
    interaction.pause() if pause else interaction.end()
    answer = analytics.one("ai_response_received")["properties"]
    assert answer["llm_call_count"] == 1
    assert answer["total_input_tokens"] == 1
    assert answer["response_text"] == "child answer"
    assert analytics.one("ai_llm_response_received")["properties"]["call_index"] == 1
    assert not interaction._span_parents
    if pause:
        interaction.resume()
        interaction.end()
        assert analytics.named("ai_response_received")[-1]["properties"]["llm_call_count"] == 0
    processor.shutdown()


@pytest.mark.parametrize("callback", ["credits", "redact", "on_error"])
def test_span_callbacks_can_delegate_to_another_thread(analytics: Recorder, callback: str) -> None:
    interaction = start_interaction(user_id="u")
    observed = []

    def hook(*args: Any) -> Any:
        def acquire() -> bool:
            with interaction._lock:
                return True

        with ThreadPoolExecutor(max_workers=1) as pool:
            observed.append(pool.submit(acquire).result(timeout=5))
        if callback == "credits":
            return 1
        return args[0] if callback == "redact" else None

    rudderstack.ai.configure(
        **{callback: hook}, capture_content=True, emit_llm_calls=True, limits={"max_map_entries": 1}
    )
    processor = create_span_processor(processor="simple", product_events=True)
    parent = fixture_span(interaction.id, 1)
    parent._attributes["gen_ai.output.messages"] = (
        '[{"role":"assistant","parts":[{"type":"text","content":"answer"}]}]'
    )
    processor.on_end(parent)
    processor.on_end(fixture_span(interaction.id, 2, parent=1))
    interaction.end()
    processor.shutdown()
    assert observed and all(observed)


def test_deep_nested_rules_do_not_use_python_recursion(analytics: Recorder) -> None:
    rudderstack.ai.configure(limits={"max_calls_per_interaction": 1200})
    processor = create_span_processor(processor="simple", product_events=True)
    interaction = start_interaction(user_id="u")
    for index in range(1100):
        processor.on_end(fixture_span(interaction.id, index + 1, parent=index or None))
    interaction.end()
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1
    processor.shutdown()


@pytest.mark.parametrize("emit_llm_calls", [False, True])
@pytest.mark.parametrize("span_first", [False, True])
@pytest.mark.parametrize("prep_tags", [False, True])
def test_unpublished_wrapper_twin_is_never_skipped(
    analytics: Recorder, emit_llm_calls: bool, span_first: bool, prep_tags: bool
) -> None:
    rudderstack.ai.configure(emit_llm_calls=emit_llm_calls)
    processor = create_span_processor(processor="simple", product_events=True)
    interaction = start_interaction(user_id="u")
    prep = fixture_span(interaction.id, 3, prep=True)
    prep._start_time = BASE_NS
    prep._end_time = BASE_NS + 50_000_000
    processor.on_end(prep)
    parent = fixture_span(interaction.id, 1, prep=prep_tags)
    if not prep_tags:
        parent._attributes["gen_ai.response.id"] = "wrapper-response"
    child = fixture_span(interaction.id, 2, parent=None if prep_tags else 1)

    def wrapper() -> None:
        interaction.record_call(
            provider=None,
            model="model",
            response_id="wrapper-response",
            input_tokens=100,
            started_ns=parent.start_time,
            ended_ns=parent.end_time,
        )

    if span_first:
        processor.on_end(parent)
        wrapper()
    else:
        wrapper()
        processor.on_end(parent)
    processor.on_end(child)
    assert interaction._call_count == 3
    interaction.end()
    props = analytics.one("ai_response_received")["properties"]
    assert (props["llm_call_count"], props["total_tokens"]) == (2, 101)
    calls = analytics.named("ai_llm_response_received")
    assert len(calls) == (2 if emit_llm_calls else 0)
    if emit_llm_calls:
        assert calls[0]["properties"]["input_tokens"] == 100
        assert [c["properties"]["call_index"] for c in calls] == [1, 2]
    processor.shutdown()


@pytest.mark.parametrize("ending", ["end", "pause"])
@pytest.mark.parametrize("source", ["when", "properties", "finalizer"])
@pytest.mark.parametrize("emit_llm_calls", [False, True])
def test_callback_span_is_recorded_before_end_time_rules(
    analytics: Recorder, ending: str, source: str, emit_llm_calls: bool
) -> None:
    def record_child(*_args: Any) -> Any:
        assert interaction.ended == (ending == "end" and source != "finalizer")
        with interaction.activate():
            started = _FixtureSpan(
                child.name, child.context, parent=child.parent, attributes=dict(child.attributes or {})
            )
            started.start(start_time=child.start_time)
            processor.on_start(started)
            processor.on_end(child)
        return True if source == "when" else {"ok": True}

    rudderstack.ai.configure(
        capture_content=True,
        emit_llm_calls=emit_llm_calls,
        event_rules={"tools": {"lookup": {"event": "lookup_done", source: record_child}}}
        if source != "finalizer"
        else None,
    )
    processor = create_span_processor(processor="simple", product_events=True)
    interaction = start_interaction(user_id="u")
    parent = fixture_span(interaction.id, 1)
    parent._attributes["gen_ai.usage.input_tokens"] = 100
    child = fixture_span(interaction.id, 2, parent=1)
    for span, answer in ((parent, "parent answer"), (child, "child answer")):
        span._attributes["gen_ai.output.messages"] = (
            '[{"role":"assistant","parts":[{"type":"text","content":"' + answer + '"}]}]'
        )
    child._attributes["gen_ai.input.messages"] = (
        '[{"role":"user","parts":[{"type":"text","content":"child question"}]}]'
    )
    child._attributes["gen_ai.output.messages"] = (
        '[{"role":"assistant","parts":[{"type":"text","content":"child answer"},'
        '{"type":"tool_call","name":"lookup","arguments":{"order":7}}]}]'
    )
    processor.on_end(parent)
    if source == "finalizer":

        class Finalizer:
            def finish_cancelled(self) -> None:
                record_child()

        interaction.track_stream(Finalizer())
    else:
        interaction.record_tool_call(tool_names=["lookup"])
    interaction.pause() if ending == "pause" else interaction.end()
    props = analytics.named("ai_response_received")[-1]["properties"]
    assert (props["llm_call_count"], props["total_tokens"]) == (1, 1)
    assert props["response_text"] == "child answer"
    calls = analytics.named("ai_llm_response_received")
    assert len(calls) == (1 if emit_llm_calls else 0)
    if emit_llm_calls:
        assert calls[0]["properties"]["input_tokens"] == 1
        assert calls[0]["properties"]["call_index"] == 1
        assert calls[0]["properties"]["output_text"] == "child answer"
        assert calls[0]["properties"]["input_messages"] == [
            {"role": "user", "parts": [{"type": "text", "content": "child question"}]}
        ]
        assert calls[0]["properties"]["output_tool_calls"] == [{"name": "lookup", "arguments": {"order": 7}}]
    processor.shutdown()


@pytest.mark.parametrize("emit_llm_calls", [False, True])
def test_end_drains_tools_queued_by_tool_hooks(analytics: Recorder, emit_llm_calls: bool) -> None:
    observed = []

    def hook_a(*_args: Any) -> bool:
        observed.append("A")
        interaction.record_tool_call(tool_names=["B"])
        return True

    def hook_b(*_args: Any) -> bool:
        observed.append("B")
        with interaction.activate():
            started = _FixtureSpan(
                child.name, child.context, parent=child.parent, attributes=dict(child.attributes or {})
            )
            started.start(start_time=child.start_time)
            processor.on_start(started)
            processor.on_end(child)
        return True

    rudderstack.ai.configure(
        emit_llm_calls=emit_llm_calls,
        event_rules={
            "tools": {"A": {"event": "a_done", "when": hook_a}, "B": {"event": "b_done", "when": hook_b}}
        },
    )
    processor = create_span_processor(processor="simple", product_events=True)
    interaction = start_interaction(user_id="u")
    parent = fixture_span(interaction.id, 1)
    parent._attributes["gen_ai.usage.input_tokens"] = 100
    child = fixture_span(interaction.id, 2, parent=1)
    processor.on_end(parent)
    interaction.record_tool_call(tool_names=["A"])
    interaction.end()
    props = analytics.one("ai_response_received")["properties"]
    assert props["total_tokens"] == 1
    assert props["llm_call_count"] == 1
    assert observed == ["A", "B"]
    assert len(analytics.named("a_done")) == len(analytics.named("b_done")) == 1
    calls = analytics.named("ai_llm_response_received")
    assert len(calls) == int(emit_llm_calls)
    if calls:
        assert calls[0]["properties"]["input_tokens"] == 1
    assert not interaction.record_span_call(
        provider=None, model="model", input_tokens=10, started_ns=child.start_time, ended_ns=child.end_time
    )
    processor.shutdown()
