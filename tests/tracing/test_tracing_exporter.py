from __future__ import annotations

import logging
from typing import Any

import pytest
from opentelemetry.sdk.trace.export import SpanExportResult
from opentelemetry.trace import Link, SpanKind, Status, StatusCode

import rudderstack.ai
from rudderstack.ai.tracing import RudderStackSpanExporter, __version__
from tracing_support import GEN_AI_ATTRS, validate_event


def _span(events: list[dict[str, Any]], name: str) -> dict[str, Any]:
    matches = [e for e in events if e["properties"]["span_name"] == name]
    assert len(matches) == 1, [e["properties"]["span_name"] for e in events]
    return matches[0]


def test_gen_ai_span_becomes_one_track_event(make_harness: Any) -> None:
    h = make_harness()
    with h.tracer.start_as_current_span("chat gpt-5", kind=SpanKind.CLIENT, attributes=GEN_AI_ATTRS) as span:
        ctx = span.get_span_context()

    [event] = h.events()
    validate_event(event)
    trace_id, span_id = format(ctx.trace_id, "032x"), format(ctx.span_id, "016x")
    assert event["type"] == "track"
    assert event["event"] == "ai_otel_span"
    assert event["messageId"] == f"{trace_id}-{span_id}"
    assert event["anonymousId"] == trace_id
    assert event.get("userId") is None
    assert event["context"]["wrapperLibrary"] == {
        "name": "rudderstack-ai",
        "version": __version__,
        "integration": "tracing",
    }
    assert event["context"]["library"]["name"] == "analytics-python"
    props = event["properties"]
    assert props["schema_version"] == "0.1"
    assert props["trace_id"] == trace_id
    assert props["span_id"] == span_id
    assert props["parent_span_id"] is None
    assert props["span_kind"] == "client"
    assert props["status_code"] == "unset"
    assert props["duration_ms"] >= 0
    assert props["start_time"].endswith("Z")
    assert props["gen_ai"] == {
        "provider_name": "openai",
        "operation_name": "chat",
        "request_model": "gpt-5",
        "response_model": "gpt-5-2026-08-01",
        "input_tokens": 12,
        "output_tokens": 7,
        "finish_reasons": ["stop"],
        "conversation_id": "conv-1",
    }
    assert props["truncated"] is False
    otlp_span = props["otlp"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    assert otlp_span["traceId"] == trace_id
    assert otlp_span["spanId"] == span_id
    assert otlp_span["kind"] == 3
    scope = props["otlp"]["resourceSpans"][0]["scopeSpans"][0]["scope"]
    assert scope == {"name": "tests.scope", "version": "1.2.3"}


def test_only_ai_spans_are_exported_by_default(make_harness: Any) -> None:
    h = make_harness()
    with h.tracer.start_as_current_span("http request") as root:
        with h.tracer.start_as_current_span("chat", attributes={"gen_ai.operation.name": "chat"}):
            pass
        with h.tracer.start_as_current_span("db query"):
            pass
        with h.tracer.start_as_current_span("agent", attributes={"openinference.span.kind": "AGENT"}):
            pass
        with h.tracer.start_as_current_span(
            "ai.generateText", attributes={"ai.operationId": "ai.generateText"}
        ):
            pass

    events = h.events()
    assert sorted(e["properties"]["span_name"] for e in events) == ["agent", "ai.generateText", "chat"]
    root_id = format(root.get_span_context().span_id, "016x")
    for event in events:
        validate_event(event)
        assert event["properties"]["parent_span_id"] == root_id
        assert event["anonymousId"] == event["properties"]["trace_id"]


def test_filter_takes_precedence_over_export_all_spans(make_harness: Any) -> None:
    h = make_harness(export_all_spans=True, filter=lambda span: span.name != "skip")
    with h.tracer.start_as_current_span("skip"):
        pass
    with h.tracer.start_as_current_span("plain"):
        pass
    assert [e["properties"]["span_name"] for e in h.events()] == ["plain"]


def test_export_all_spans(make_harness: Any) -> None:
    h = make_harness(export_all_spans=True)
    with h.tracer.start_as_current_span("plain"):
        pass
    [event] = h.events()
    validate_event(event)
    assert "gen_ai" not in event["properties"]


def test_custom_filter(make_harness: Any) -> None:
    h = make_harness(filter=lambda span: span.name.startswith("keep"))
    with h.tracer.start_as_current_span("keep me"):
        pass
    with h.tracer.start_as_current_span("drop me", attributes=GEN_AI_ATTRS):
        pass
    assert [e["properties"]["span_name"] for e in h.events()] == ["keep me"]


def test_identity_from_span_then_resource(make_harness: Any) -> None:
    h = make_harness()
    with h.tracer.start_as_current_span(
        "chat", attributes={**GEN_AI_ATTRS, "user.id": "u-1", "session.id": "s-1"}
    ):
        pass
    [event] = h.events()
    validate_event(event)
    assert event["userId"] == "u-1"
    assert event["anonymousId"] == "s-1"
    assert event["properties"]["session_id"] == "s-1"


TRACELOOP = "traceloop.association.properties."


@pytest.mark.parametrize(
    ("attributes", "user_id", "anonymous_id"),
    [
        # What Traceloop.set_association_properties({"user_id": ..., "session_id": ...}) stamps.
        ({TRACELOOP + "user_id": "tl-u", TRACELOOP + "session_id": "tl-s"}, "tl-u", "tl-s"),
        (
            {
                TRACELOOP + "user_id": "tl-u",
                TRACELOOP + "session_id": "tl-s",
                "user.id": "u",
                "session.id": "s",
            },
            "u",
            "s",
        ),
        ({TRACELOOP + "session_id": "tl-s", "rudderstack.anonymous_id": "anon"}, None, "anon"),
    ],
)
def test_identity_from_traceloop_association_properties(
    make_harness: Any, attributes: dict[str, str], user_id: str | None, anonymous_id: str
) -> None:
    h = make_harness()
    with h.tracer.start_as_current_span("chat", attributes={**GEN_AI_ATTRS, **attributes}):
        pass
    [event] = h.events()
    validate_event(event)
    assert event.get("userId") == user_id
    assert event["anonymousId"] == anonymous_id


def test_custom_identity_resolver_and_failure_fallback(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    h = make_harness(resolve_identity=lambda span: {"user_id": f"user-of-{span.name}"})
    with h.tracer.start_as_current_span("chat", attributes=GEN_AI_ATTRS):
        pass
    [event] = h.events()
    assert event["userId"] == "user-of-chat"
    assert event["anonymousId"] == event["properties"]["trace_id"]

    def broken(span: Any) -> Any:
        raise RuntimeError("boom")

    h2 = make_harness(resolve_identity=broken)
    h2.server.reset()
    with caplog.at_level(logging.WARNING, "rudderstack.ai.tracing"):
        with h2.tracer.start_as_current_span("chat", attributes=GEN_AI_ATTRS):
            pass
        [event] = h2.events()
    assert event.get("userId") is None
    assert event["anonymousId"] == event["properties"]["trace_id"]
    assert "tracing.resolve_identity failed (RuntimeError) [user_callback]" in caplog.text


def test_extra_properties_static_and_per_span(make_harness: Any, caplog: pytest.LogCaptureFixture) -> None:
    h = make_harness(extra_properties={"env": "test", "span_name": "cannot override"})
    with h.tracer.start_as_current_span("chat", attributes=GEN_AI_ATTRS):
        pass
    [event] = h.events()
    validate_event(event)
    assert event["properties"]["env"] == "test"
    assert event["properties"]["span_name"] == "chat"

    h.server.reset()
    h2 = make_harness(extra_properties=lambda span: {"name_len": len(span.name)})
    with h2.tracer.start_as_current_span("chat", attributes=GEN_AI_ATTRS):
        pass
    [event] = h2.events()
    assert event["properties"]["name_len"] == 4

    def broken(span: Any) -> Any:
        raise RuntimeError("boom")

    h.server.reset()
    h3 = make_harness(extra_properties=broken)
    with caplog.at_level(logging.WARNING, "rudderstack.ai.tracing"):
        with h3.tracer.start_as_current_span("chat", attributes=GEN_AI_ATTRS):
            pass
        [event] = h3.events()
    validate_event(event)
    assert "tracing.extra_properties failed (RuntimeError) [user_callback]" in caplog.text


def test_custom_event_name(make_harness: Any) -> None:
    h = make_harness(event_name="llm_span")
    with h.tracer.start_as_current_span("chat", attributes=GEN_AI_ATTRS):
        pass
    [event] = h.events()
    assert event["event"] == "llm_span"


def test_status_kind_links_and_events(make_harness: Any) -> None:
    h = make_harness(capture_content=True)
    with h.tracer.start_as_current_span("other") as other:
        pass
    link = Link(other.get_span_context(), {"link.kind": "follows"})
    with h.tracer.start_as_current_span(
        "chat", kind=SpanKind.SERVER, links=[link], attributes=GEN_AI_ATTRS
    ) as span:
        span.add_event("retry", {"attempt": 2})
        span.set_status(Status(StatusCode.ERROR, "rate limited"))
    [event] = h.events()
    validate_event(event)
    props = event["properties"]
    assert props["status_code"] == "error"
    assert props["status_message"] == "rate limited"
    assert props["span_kind"] == "server"
    otlp_span = props["otlp"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    assert otlp_span["status"] == {"code": 2, "message": "rate limited"}
    assert otlp_span["links"][0]["spanId"] == format(other.get_span_context().span_id, "016x")
    assert otlp_span["events"][0]["name"] == "retry"


def test_ok_status(make_harness: Any) -> None:
    h = make_harness()
    with h.tracer.start_as_current_span("chat", attributes=GEN_AI_ATTRS) as span:
        span.set_status(Status(StatusCode.OK))
    [event] = h.events()
    assert event["properties"]["status_code"] == "ok"
    assert "status_message" not in event["properties"]


def test_exceptions_in_track_are_reported_not_raised(caplog: pytest.LogCaptureFixture) -> None:
    secret = "rk_live_SECRET_SHOULD_NOT_APPEAR"

    class Exploding:
        def track(self, **kwargs: Any) -> None:
            raise RuntimeError(f"Authorization: Basic {secret}")

        def flush(self) -> None:
            raise RuntimeError(f"Authorization: Basic {secret}")

    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    with provider.get_tracer("t").start_as_current_span("chat", attributes=GEN_AI_ATTRS):
        pass
    exporter = RudderStackSpanExporter(Exploding())
    seen: list[Any] = []
    rudderstack.ai.configure(on_error=lambda error, info: seen.append(info))
    try:
        with caplog.at_level(logging.DEBUG, "rudderstack.ai"):
            assert exporter.export(memory.get_finished_spans()) is SpanExportResult.FAILURE
            assert exporter.force_flush() is False
    finally:
        rudderstack.ai.configure(on_error=None)
    # one call per kind per minute; the client's own flush() error is passed on as flush_failed
    assert seen == [
        {"kind": "internal", "where": "track"},
        {"kind": "flush_failed", "where": "tracing.flush"},
    ]
    assert "flush_failed in tracing.flush (RuntimeError)" in caplog.text
    assert secret not in caplog.text and "Authorization" not in caplog.text


def test_shutdown_flushes_and_stops(make_harness: Any, caplog: pytest.LogCaptureFixture) -> None:
    h = make_harness()
    with h.tracer.start_as_current_span("chat", attributes=GEN_AI_ATTRS):
        pass
    h.exporter.shutdown()
    h.exporter.shutdown()  # idempotent
    assert len(h.server.events) == 1
    with caplog.at_level(logging.WARNING, "rudderstack.ai.tracing"):
        assert h.exporter.export([]) is SpanExportResult.FAILURE
    assert "after shutdown" in caplog.text


def test_rejects_non_client() -> None:
    with pytest.raises(TypeError, match="RudderStack client"):
        RudderStackSpanExporter(object())  # type: ignore[arg-type]


def test_module_level_client_satisfies_protocol(make_harness: Any) -> None:
    import rudderstack.analytics as rudder_analytics

    exporter = RudderStackSpanExporter(rudder_analytics)
    assert exporter.export([]) is SpanExportResult.SUCCESS


def test_empty_custom_identity_falls_back_to_default(make_harness: Any) -> None:
    h = make_harness(resolve_identity=lambda span: {})
    with h.tracer.start_as_current_span("chat", attributes={**GEN_AI_ATTRS, "user.id": "u-2"}):
        pass
    [event] = h.events()
    assert event["userId"] == "u-2"


def test_mapping_errors_skip_the_span(make_harness: Any, caplog: pytest.LogCaptureFixture) -> None:
    def broken(span: Any) -> bool:
        raise RuntimeError("bad filter")

    h = make_harness(filter=broken)
    with caplog.at_level(logging.WARNING, "rudderstack.ai"):
        with h.tracer.start_as_current_span("chat", attributes=GEN_AI_ATTRS):
            pass
        assert h.events() == []
    assert "tracing.filter failed (RuntimeError) [user_callback]" in caplog.text


def test_a_failing_span_mapping_skips_the_span(
    make_harness: Any, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = make_harness()
    monkeypatch.setattr(RudderStackSpanExporter, "_message", lambda self, span, delivery: 1 / 0)
    with caplog.at_level(logging.WARNING, "rudderstack.ai"):
        with h.tracer.start_as_current_span("chat", attributes=GEN_AI_ATTRS):
            pass
        assert h.events() == []
    assert "tracing.export failed (ZeroDivisionError) [internal]" in caplog.text
