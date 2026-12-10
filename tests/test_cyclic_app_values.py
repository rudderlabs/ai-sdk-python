"""App containers lose only cyclic edges and containers beyond the capture depth."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, date, datetime
from decimal import Decimal
from enum import Enum
from typing import Any

import pytest
from rudderstack.analytics.utils import clean  # type: ignore[import-untyped]

import rudderstack.ai as ai
from conftest import reset
from rudderstack.ai._core import _client_form
from rudderstack.ai._json_safe import app_map, client_safe


class MemoryClient:
    """Record only payloads that survive the real RudderStack client's cleaner and JSON encoder."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def track(self, **kwargs: Any) -> tuple[bool, dict[str, Any]]:
        message = clean(kwargs)
        json.dumps(message, default=str)
        self.events.append(message)
        return True, message

    def flush(self) -> None:
        pass


@pytest.fixture
def memory_client() -> Iterator[MemoryClient]:
    reset()
    client = MemoryClient()
    ai.configure(analytics=client, emit_llm_calls=True, emit_task_started=True)
    yield client
    reset()


def app_values(shape: str) -> dict[str, Any]:
    """Build at most one offending top-level value, without recursive test helpers."""
    value: dict[str, Any] = {}
    if shape == "self-cycle":
        value["self"] = value
    elif shape == "list-cycle":
        value["items"] = [value]
    elif shape == "nested-cycle":
        value["self"] = value
        value = {"inner": value, "ok": True}
    elif shape == "deep-100000":
        for _ in range(100_000):
            value = {"inner": value}
    elif shape == "shared":
        shared = {"items": [1, {"ok": True}]}
        return {"first": shared, "second": shared, "keep": "x"}
    elif shape == "plain":
        value = {"ok": True}
    else:
        raise AssertionError(f"unknown shape: {shape}")
    return {"app": value, "keep": "x"}


def record_call(run: ai.Interaction) -> None:
    run.record_call(provider="openai", model="test-model", input_tokens=1, output_tokens=1)


def send_helper(entry: str, run: ai.Interaction, values: dict[str, Any] | None) -> None:
    common: dict[str, Any] = {
        "interaction_id": run.id,
        "conversation_id": run.conversation_id,
        "user_id": "u",
    }
    if entry == "track_action.context":
        ai.track_action("copied_response", context=values, **common)
    elif entry == "track_action.action_details":
        ai.track_action("feedback_given", action_details=values, **common)
    elif entry == "track_score.context":
        ai.track_score(evaluation_name="quality", evaluator="code", score_value=1, context=values, **common)
    elif entry == "track_classification.context":
        ai.track_classification(intent="help", outcome="resolved", context=values, **common)
    elif entry == "track_limit_reached.context":
        ai.track_limit_reached("quota", context=values, **common)
    else:
        raise AssertionError(f"unknown helper: {entry}")


HELPER_EVENTS = {
    "track_action.context": "ai_user_action",
    "track_action.action_details": "ai_user_action",
    "track_score.context": "ai_interaction_scored",
    "track_classification.context": "ai_interaction_classified",
    "track_limit_reached.context": "ai_limit_reached",
}
CONTEXT_ENTRIES = (
    "start_interaction.context",
    "Interaction.context",
    "ai_interaction.context",
    "ai_context.context",
    "ai_task.context",
    "start_interaction.resume.context",
    "start_interaction.resume.own_context",
    "ai_interaction.resume.context",
    "ai_task.resume.context",
)
OTHER_ENTRIES = (
    *CONTEXT_ENTRIES[1:],
    "Interaction.end.extra_properties",
    "Interaction.pause.extra_properties",
    *HELPER_EVENTS,
    "ToolRule.properties",
    "span.attributes",
    "SpanHandle.set_attributes",
    "tracing.extra_properties.static",
    "tracing.extra_properties.callback",
    "create_span_processor.extra_properties",
    "register_tracing.extra_properties",
)


def drive(entry: str, values: dict[str, Any], client: MemoryClient) -> list[dict[str, Any]]:
    """Run identical SDK flows for the good and bad values; let any escaping exception fail the test."""
    start = len(client.events)
    if entry == "start_interaction.context":
        run = ai.start_interaction(user_id="u", context=values)
        record_call(run)
        run.end()
    elif entry == "Interaction.context":
        run = ai.Interaction(user_id="u", context=values)
        record_call(run)
        run.end()
    elif entry == "ai_interaction.context":
        with ai.ai_interaction(user_id="u", context=values) as run:
            record_call(run)
    elif entry == "ai_context.context":
        with ai.ai_context(user_id="u", context=values), ai.ai_interaction() as run:
            record_call(run)
            ai.track_action("copied_response", interaction_id=run.id, conversation_id=run.conversation_id)
    elif entry == "ai_task.context":
        with ai.ai_task("job", user_id="u", context=values, flush=False) as run:
            record_call(run)
    elif ".resume." in entry:
        paused = ai.start_interaction(user_id="u")
        record_call(paused)
        snapshot = paused.pause()
        assert snapshot is not None
        snapshot["context"] = {"fill": "stored"} if entry.endswith("own_context") else values
        start = len(client.events)
        if entry.startswith("start_interaction.resume."):
            run = ai.start_interaction(
                resume=snapshot, context=values if entry.endswith("own_context") else None
            )
            record_call(run)
            run.end()
        elif entry == "ai_interaction.resume.context":
            with ai.ai_interaction(resume=snapshot) as run:
                record_call(run)
        else:
            with ai.ai_task("job", resume=snapshot, flush=False) as run:
                record_call(run)
        assert run.id == snapshot["interaction_id"], "resume replaced the original interaction"
    elif entry.startswith("tracing.") or entry in (
        "create_span_processor.extra_properties",
        "register_tracing.extra_properties",
    ):
        pytest.importorskip("opentelemetry.sdk.trace")
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor

        from rudderstack.ai.tracing import (
            RudderStackSpanExporter,
            create_span_processor,
            register_tracing,
        )

        provider = TracerProvider()
        if entry == "create_span_processor.extra_properties":
            processor = create_span_processor(client, processor="simple", extra_properties=values)
            provider.add_span_processor(processor)
        elif entry == "register_tracing.extra_properties":
            register_tracing(
                client,
                tracer_provider=provider,
                set_global=False,
                processor="simple",
                extra_properties=values,
            )
        else:
            exporter = RudderStackSpanExporter(
                client,
                extra_properties=(lambda _span: values) if entry.endswith("callback") else values,
            )
            provider.add_span_processor(SimpleSpanProcessor(exporter))
        try:
            with provider.get_tracer("test").start_as_current_span(
                "call", attributes={"gen_ai.operation.name": "chat"}
            ):
                pass
        finally:
            provider.shutdown()
    else:
        run = ai.start_interaction(user_id="u")
        record_call(run)
        if entry == "Interaction.end.extra_properties":
            run.end(extra_properties=values)
        elif entry == "Interaction.pause.extra_properties":
            snapshot = run.pause(extra_properties=values)
            assert snapshot is not None
            run.resume()
            record_call(run)
            run.end()
        elif entry in HELPER_EVENTS:
            send_helper(entry, run, values)
            run.end()
        elif entry == "ToolRule.properties":
            ai.configure(
                event_rules={
                    "tools": {
                        "lookup": ai.ToolRule(event="lookup_done", properties=lambda _args, _result: values)
                    }
                }
            )
            run.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[{}])
            run.record_tool_result("t", error=False, result={})
            run.end()
        elif entry in ("span.attributes", "SpanHandle.set_attributes"):
            ai.configure(emit_spans=True)
            with (
                ai.ai_context(user_id="u"),
                ai.span(
                    name="step",
                    operation="execute_tool",
                    attributes=values if entry == "span.attributes" else None,
                ) as handle,
            ):
                if entry == "SpanHandle.set_attributes":
                    handle.set_attributes(values)
            run.end()
        else:
            raise AssertionError(f"unknown entry: {entry}")
    return client.events[start:]


def sent_values(entry: str, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select the app mapping's location, never walking an app value recursively."""
    if entry in CONTEXT_ENTRIES:
        return [event["context"] for event in events]
    if entry == "track_action.action_details":
        return [e["properties"]["action_details"] for e in events if e["event"] == "ai_user_action"]
    if entry in HELPER_EVENTS:
        return [e["context"] for e in events if e["event"] == HELPER_EVENTS[entry]]
    if entry == "ToolRule.properties":
        return [e["properties"] for e in events if e["event"] == "lookup_done"]
    if entry in ("span.attributes", "SpanHandle.set_attributes"):
        return [
            decode_attributes(e["properties"]["otlp"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0])
            for e in events
            if e["event"] == "ai_otel_span"
        ]
    if entry == "Interaction.pause.extra_properties":
        return [e["properties"] for e in events if e["properties"].get("response_status") == "paused"]
    event_name = "ai_response_received" if entry == "Interaction.end.extra_properties" else "ai_otel_span"
    return [e["properties"] for e in events if e["event"] == event_name]


def decode_attributes(span: dict[str, Any]) -> dict[str, Any]:
    """Decode OTLP using an explicit stack, without recursing in this helper."""
    result: dict[str, Any] = {}
    pending: list[tuple[Any, Any, dict[str, Any]]] = [
        (result, item["key"], item["value"]) for item in span["attributes"]
    ]
    while pending:
        parent, key, value = pending.pop()
        if "kvlistValue" in value:
            parent[key] = {}
            pending.extend(
                (parent[key], item["key"], item["value"]) for item in value["kvlistValue"]["values"]
            )
        elif "arrayValue" in value:
            items = value["arrayValue"]["values"]
            parent[key] = [None] * len(items)
            pending.extend((parent[key], index, item) for index, item in enumerate(items))
        elif "intValue" in value:
            parent[key] = int(value["intValue"])
        else:
            parent[key] = next(iter(value.values()), None)
    return result


def assert_delivery(entry: str, expected: list[dict[str, Any]], actual: list[dict[str, Any]]) -> None:
    names = [e["event"] for e in expected]
    assert names, "plain-value baseline sent no events"
    if "tracing" not in entry and "span_processor" not in entry:
        assert "ai_llm_response_received" in names
        assert "ai_response_received" in names
    actual_names = [e["event"] for e in actual]
    assert actual_names == names, f"event sequence changed: expected {names}, got {actual_names}"


def assert_cut(values: dict[str, Any], shape: str, entry: str = "") -> None:
    assert "app" in values, "missing app key"
    assert values.get("keep") == "x", "missing or changed sibling key keep"
    value = values["app"]
    if shape == "deep-100000":
        for _ in range(63 if entry in ("span.attributes", "SpanHandle.set_attributes") else 62):
            assert isinstance(value, dict) and list(value) == ["inner"]
            value = value["inner"]
        assert value == {}
    elif shape == "list-cycle":
        assert value == {"items": []}
    elif shape == "nested-cycle":
        assert value == {"inner": {}, "ok": True}
    else:
        assert value == {}


@pytest.mark.parametrize("shape", ["self-cycle", "list-cycle", "nested-cycle", "deep-100000"])
def test_start_interaction_context(memory_client: MemoryClient, shape: str) -> None:
    entry = "start_interaction.context"
    expected = drive(entry, app_values("plain"), memory_client)
    actual = drive(entry, app_values(shape), memory_client)
    assert_delivery(entry, expected, actual)
    for values in sent_values(entry, actual):
        assert_cut(values, shape, entry)


@pytest.mark.parametrize("entry", OTHER_ENTRIES)
@pytest.mark.parametrize("shape", ["self-cycle", "deep-100000"])
def test_other_app_mapping_entry_points(memory_client: MemoryClient, entry: str, shape: str) -> None:
    expected = drive(entry, app_values("plain"), memory_client)
    actual = drive(entry, app_values(shape), memory_client)
    assert_delivery(entry, expected, actual)
    selected = sent_values(entry, actual)
    assert selected, "missing event carrying app mapping"
    for values in selected:
        assert_cut(values, shape, entry)


@pytest.mark.parametrize("shape", ["self-cycle", "deep-100000", "shared"])
def test_paused_snapshot_context(memory_client: MemoryClient, shape: str) -> None:
    baseline = ai.start_interaction(user_id="u", context=app_values("plain"))
    record_call(baseline)
    plain_snapshot = baseline.pause()
    assert plain_snapshot is not None
    baseline = ai.start_interaction(resume=json.loads(json.dumps(plain_snapshot)))
    record_call(baseline)
    baseline.end()
    expected = list(memory_client.events)
    start = len(memory_client.events)
    run = ai.start_interaction(user_id="u", context=app_values(shape))
    record_call(run)
    snapshot = run.pause()
    assert snapshot is not None, "pause lost its snapshot"
    context = snapshot.get("context", {})
    if shape == "shared":
        assert context == app_values("shared")
    else:
        assert_cut(context, shape)
    # The snapshot must be JSON-safe and preserve the surviving context after a portable restore.
    restored = ai.start_interaction(resume=json.loads(json.dumps(snapshot, allow_nan=False)))
    record_call(restored)
    restored.end()
    actual = memory_client.events[start:]
    assert_delivery("start_interaction.context", expected, actual)
    contexts = [e["context"] for e in actual]
    assert contexts, "missing interaction events"
    for context in contexts:
        if shape == "shared":
            assert context["first"] == context["second"] == app_values("shared")["first"]
        else:
            assert_cut(context, shape)


@pytest.mark.parametrize("entry", ["start_interaction.context", *OTHER_ENTRIES])
def test_shared_map_is_not_a_cycle(memory_client: MemoryClient, entry: str) -> None:
    expected = drive(entry, app_values("plain"), memory_client)
    actual = drive(entry, app_values("shared"), memory_client)
    assert_delivery(entry, expected, actual)
    selected = sent_values(entry, actual)
    assert selected, "missing event carrying shared map"
    for values in selected:
        assert values.get("keep") == "x"
        assert values["first"] == values["second"] == app_values("shared")["first"]


@pytest.mark.parametrize("direction", ["fill-to-own", "own-to-fill"])
def test_merge_keeps_a_reference_to_the_other_root(memory_client: MemoryClient, direction: str) -> None:
    run = ai.start_interaction(user_id="u")
    snapshot = run.pause()
    assert snapshot is not None
    fill: dict[str, Any] = {"filled": "f"}
    own: dict[str, Any] = {"own": "o"}
    if direction == "fill-to-own":
        fill["other"] = own
    else:
        own["other"] = fill
    snapshot["context"] = fill
    restored = ai.start_interaction(resume=snapshot, context=own)
    record_call(restored)
    restored.end()
    expected = {
        "filled": "f",
        "own": "o",
        "other": {"own": "o"} if direction == "fill-to-own" else {"filled": "f"},
    }
    for event in memory_client.events[-2:]:
        assert {k: v for k, v in event["context"].items() if k != "wrapperLibrary"} == expected


@pytest.mark.parametrize("source", ["fill", "own"])
def test_merge_uses_the_supplying_root(memory_client: MemoryClient, source: str) -> None:
    run = ai.start_interaction(user_id="u")
    snapshot = run.pause()
    assert snapshot is not None
    fill: dict[str, Any] = {"filled": "f", "self": "fallback"}
    own: dict[str, Any] = {"own": "o"}
    root = fill if source == "fill" else own
    root["self"] = root
    snapshot["context"] = fill
    restored = ai.start_interaction(resume=snapshot, context=own)
    restored.end()
    context = memory_client.events[-1]["context"]
    assert context["filled"] == "f" and context["own"] == "o"
    assert "self" not in context


def test_cycle_and_depth_drops_are_silent(
    memory_client: MemoryClient, caplog: pytest.LogCaptureFixture
) -> None:
    values = app_values("deep-100000")
    values["self"] = values
    run = ai.start_interaction(user_id="u", context=values)
    snapshot = run.pause(extra_properties=values)
    assert snapshot is not None
    restored = ai.start_interaction(resume=snapshot)
    restored.end(extra_properties=values)
    assert len(memory_client.events) == 3
    assert not caplog.records


class ClientDecoder:
    def __init__(self) -> None:
        self.calls = 0

    def decode(self, *_: Any) -> str:
        self.calls += 1
        return "decoded"


class CaptureSerializer:
    def __init__(self) -> None:
        self.calls = 0

    def model_dump(self, **_: Any) -> dict[str, Any]:
        self.calls += 1
        return {"should_not": "run"}


class Color(Enum):
    RED = "red"


def test_happy_path_preserves_client_bytes_and_serializer_calls(memory_client: MemoryClient) -> None:
    def values() -> tuple[dict[str, Any], ClientDecoder, CaptureSerializer]:
        decoder = ClientDecoder()
        serializer = CaptureSerializer()
        shared = {"nested": [1, True, None, "data:image/png;base64,AAAA"]}
        return (
            {
                "first": shared,
                "second": shared,
                "bytes": b"unchanged",
                "bytearray": bytearray(b"unchanged"),
                "date": date(2020, 1, 2),
                "datetime": datetime(2020, 1, 2, tzinfo=UTC),
                "decimal": Decimal("1.5"),
                "enum": Color.RED,
                "tuple": (1, 2),
                "set": {3},
                "decoder": decoder,
                "unsupported": {"keep": 1, "serializer": serializer},
                "unencodable_list": [1, serializer],
            },
            decoder,
            serializer,
        )

    baseline, baseline_decoder, baseline_serializer = values()
    expected = json.dumps(clean(baseline), default=_client_form).encode()
    app, decoder, serializer = values()
    run = ai.start_interaction(user_id="u", emit_prompt=False, context=app)
    run.end(extra_properties=app)
    assert len(memory_client.events) == 1
    event = memory_client.events[0]
    for fields in (event["context"], event["properties"]):
        sent = {key: fields[key] for key in app if key in fields}
        assert json.dumps(sent, default=_client_form).encode() == expected
    assert decoder.calls == 2 and baseline_decoder.calls == 1
    assert serializer.calls == baseline_serializer.calls == 0


@pytest.mark.parametrize("shape", ["self-cycle", "deep-100000"])
def test_cookie_session_merge_uses_the_app_root(memory_client: MemoryClient, shape: str) -> None:
    values = app_values(shape)
    values["self"] = values
    run = ai.start_interaction(user_id="u", context=values, cookies={"rl_session": '{"id":1760342400123}'})
    run.end()
    for event in memory_client.events:
        assert_cut(event["context"], shape)
        assert "self" not in event["context"]
        assert event["context"]["sessionId"] == 1760342400123


def test_cyclic_session_override_does_not_fall_back_to_cookies(memory_client: MemoryClient) -> None:
    values: dict[str, Any] = {"keep": "x"}
    values["sessionId"] = values
    run = ai.start_interaction(user_id="u", context=values, cookies={"rl_session": '{"id":1760342400123}'})
    snapshot = run.pause()
    assert snapshot is not None
    assert "session_id" not in snapshot
    assert snapshot["context"] == {"keep": "x"}
    restored = ai.start_interaction(resume=json.loads(json.dumps(snapshot)))
    restored.end()
    for event in memory_client.events:
        assert "sessionId" not in event["context"]
        assert event["context"]["keep"] == "x"


def test_restoring_cyclic_session_override_does_not_use_the_stored_session(
    memory_client: MemoryClient,
) -> None:
    run = ai.start_interaction(user_id="u", cookies={"rl_session": '{"id":1760342400123}'})
    snapshot = run.pause()
    assert snapshot is not None
    values: dict[str, Any] = {"keep": "x"}
    values["sessionId"] = values
    start = len(memory_client.events)
    with ai.ai_interaction(resume=snapshot, context=values) as restored:
        record_call(restored)
        for entry in HELPER_EVENTS:
            if entry != "track_action.action_details":
                send_helper(entry, restored, None)
        snapshot = restored.pause()
        assert snapshot is not None
        assert "session_id" not in snapshot
        restored.resume()
    for event in memory_client.events[start:]:
        assert "sessionId" not in event["context"]


def test_invalid_utf8_keeps_the_existing_encoding_failure(
    memory_client: MemoryClient, caplog: pytest.LogCaptureFixture
) -> None:
    run = ai.start_interaction(user_id="u", emit_prompt=False, context={"bytes": b"\xff"})
    run.end()
    assert not memory_client.events
    assert "track failed (UnicodeDecodeError)" in caplog.text


def test_unencodable_array_item_still_drops_the_whole_array(
    caplog: pytest.LogCaptureFixture,
) -> None:
    values: dict[str, Any] = {"keep": "x"}
    values["items"] = [1, values, object(), 2]
    assert client_safe("mixed", values) == {"keep": "x"}
    assert "value with no JSON form" in caplog.text


def test_app_maps_reach_at_most_the_capture_node_budget() -> None:
    values = {"items": [None] * 100_001}
    # The list is one of the 100,000 values reached.
    assert len(app_map(values)["items"]) == 99_999


def test_deep_decoder_output_keeps_the_existing_encoding_failure(
    memory_client: MemoryClient, caplog: pytest.LogCaptureFixture
) -> None:
    class DeepDecoder:
        calls = 0

        def decode(self, *_: Any) -> Any:
            self.calls += 1
            return app_values("deep-100000")["app"]

    decoder = DeepDecoder()
    run = ai.start_interaction(user_id="u", emit_prompt=False)
    run.end(extra_properties={"decoded": decoder})
    assert not memory_client.events
    assert decoder.calls == 1
    assert "track failed (RecursionError)" in caplog.text


def test_scalar_subclass_with_an_unhashable_class_is_kept() -> None:
    class Unhashable(type):
        __hash__ = None  # type: ignore[assignment]

    class Text(str, metaclass=Unhashable):
        pass

    value = Text("x")
    assert app_map({"a": value, "b": [value]}) == {"a": value, "b": [value]}
