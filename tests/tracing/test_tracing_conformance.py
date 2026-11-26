"""Cross-language conformance with the Node.js SDK."""

from __future__ import annotations

import contextlib
import copy
import json
from pathlib import Path
from typing import Any

import pytest
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan, Span
from opentelemetry.sdk.trace.export import SpanExportResult
from opentelemetry.sdk.util.instrumentation import InstrumentationScope
from opentelemetry.trace import Link, SpanContext, SpanKind, Status, StatusCode, TraceFlags

from rudderstack.ai import ai_context, start_interaction
from rudderstack.ai.tracing import RudderStackSpanExporter, RudderStackSpanProcessor, is_ai_span
from rudderstack.ai.tracing._event import message_size
from tracing_support import supports_scope_attributes, supports_structured_attributes, validate_event

FIXTURE = Path(__file__).resolve().parents[2] / "spec" / "fixtures" / "tracing-conformance-v0.1.json"
CASES: list[dict[str, Any]] = json.loads(FIXTURE.read_text())["cases"]
OPTION_NAMES = {
    "captureContent": "capture_content",
    "exportAllSpans": "export_all_spans",
    "maxEventBytes": "max_event_bytes",
    "eventName": "event_name",
    "extraProperties": "extra_properties",
}


def _attrs(values: dict[str, Any] | None) -> dict[str, Any]:
    def convert(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: convert(v) for k, v in value.items()}
        if isinstance(value, list):
            return tuple(convert(v) for v in value)
        return value

    return {k: convert(v) for k, v in (values or {}).items()}


def _has_structured_attributes(fixture: dict[str, Any]) -> bool:
    holders = [fixture, fixture.get("scope", {}), *fixture.get("events", []), *fixture.get("links", [])]
    attributes = [fixture.get("resource", {}), *(holder.get("attributes", {}) for holder in holders)]
    return any(
        isinstance(value, dict)
        or (isinstance(value, list) and any(isinstance(item, (dict, list)) for item in value))
        for attrs in attributes
        for value in attrs.values()
    )


def _normalize_attributes(value: Any) -> Any:
    """OTLP attributes are key-value maps; their encoded array order differs across SDKs."""
    if isinstance(value, dict):
        return {
            key: sorted(item, key=lambda kv: kv["key"])
            if key == "attributes" and isinstance(item, list)
            else _normalize_attributes(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_normalize_attributes(item) for item in value]
    return value


def _span(fixture: dict[str, Any], attributes: dict[str, Any] | None = None) -> ReadableSpan:
    trace_id = int(fixture["traceId"], 16)
    parent = fixture.get("parentSpanId")
    status = fixture.get("status") or {}
    return ReadableSpan(
        name=fixture["name"],
        context=SpanContext(trace_id, int(fixture["spanId"], 16), False, TraceFlags(1)),
        parent=SpanContext(trace_id, int(parent, 16), False, TraceFlags(1)) if parent else None,
        resource=Resource(_attrs(fixture.get("resource"))),
        attributes=attributes if attributes is not None else _attrs(fixture.get("attributes")),
        events=[
            Event(e["name"], _attrs(e.get("attributes")), timestamp=int(e["timeUnixNano"]))
            for e in fixture.get("events", [])
        ],
        links=[
            Link(
                SpanContext(int(link["traceId"], 16), int(link["spanId"], 16), False, TraceFlags(1)),
                _attrs(link.get("attributes")),
            )
            for link in fixture.get("links", [])
        ],
        kind=SpanKind[fixture["kind"].upper()],
        status=Status(StatusCode[status.get("code", "unset").upper()], status.get("message")),
        start_time=int(fixture["startTimeUnixNano"]),
        end_time=int(fixture["endTimeUnixNano"]),
        instrumentation_scope=InstrumentationScope(
            fixture["scope"]["name"],
            fixture["scope"].get("version"),
            attributes=_attrs(fixture["scope"].get("attributes")),
        ),
    )


class _Null:
    def track(self, **kwargs: Any) -> None:
        pass

    def flush(self) -> None:
        pass


class _FixtureSpan(Span):
    """An SDK span with the fixture's ids (a tracer would generate its own)."""


def _started_attributes(case: dict[str, Any], exporter: RudderStackSpanExporter) -> dict[str, Any] | None:
    """The span's attributes after the processor's ``on_start`` inside the case's AI context."""
    if "aiContext" not in case and "interaction" not in case:
        return None
    fixture = case["span"]
    span = _FixtureSpan(
        fixture["name"],
        SpanContext(int(fixture["traceId"], 16), int(fixture["spanId"], 16), False, TraceFlags(1)),
        attributes=_attrs(fixture.get("attributes")),
    )
    ai = case.get("aiContext") or {}
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            ai_context(
                user_id=ai.get("userId"),
                anonymous_id=ai.get("anonymousId"),
                conversation_id=ai.get("conversationId"),
            )
        )
        if "interaction" in case:
            spec = case["interaction"]
            interaction = start_interaction(
                emit_prompt=False,
                interaction_id=spec["interactionId"],
                conversation_id=spec.get("conversationId"),
                trace_id=spec.get("traceId"),
            )
            stack.enter_context(interaction.activate())
        link = case.get("linkTraceId", False)
        RudderStackSpanProcessor(exporter, processor="simple", link_trace_id=link).on_start(span)
    if "expectedInteractionTraceId" in case:
        assert interaction.trace_id == case["expectedInteractionTraceId"]
    return dict(span.attributes or {})


class _Client:
    """Records each message as the client received it; ``track()`` raises for one span id."""

    def __init__(self, throw_on_span_id: str | None) -> None:
        self.throw_on_span_id = throw_on_span_id
        self.received: list[dict[str, Any]] = []

    def track(self, **kwargs: Any) -> None:
        if kwargs["properties"]["span_id"] == self.throw_on_span_id:
            raise RuntimeError("track failed")
        message = {"event": kwargs["event"], "anonymousId": kwargs["anonymous_id"]}
        if kwargs.get("user_id"):
            message["userId"] = kwargs["user_id"]
        stamp = kwargs["timestamp"]
        message["messageId"] = kwargs["message_id"]
        message["timestamp"] = stamp.strftime("%Y-%m-%dT%H:%M:%S.") + f"{stamp.microsecond // 1000:03d}Z"
        message["properties"] = kwargs["properties"]
        self.received.append(message)


def _export_batch(case: dict[str, Any], options: dict[str, Any]) -> None:
    """A case with ``spans``: one export of all of them; one failing track() loses only its own span."""
    client = _Client(case.get("client", {}).get("throw_on_span_id"))
    result = RudderStackSpanExporter(client, **options).export([_span(s) for s in case["spans"]])
    assert result is SpanExportResult.FAILURE
    assert client.received == case["expected"]


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_matches_node_sdk(case: dict[str, Any]) -> None:
    fixtures = case.get("spans", [case.get("span", {})])
    if (
        any(_has_structured_attributes(fixture) for fixture in fixtures)
        and not supports_structured_attributes()
    ):
        pytest.skip("This OTel version cannot record and encode structured attributes including null leaves")
    options = {OPTION_NAMES[k]: v for k, v in case["options"].items()}
    if "spans" in case:
        _export_batch(case, options)
        return
    exporter = RudderStackSpanExporter(_Null(), **options)
    span = _span(case["span"], _started_attributes(case, exporter))
    if "expectedExportedByDefault" in case:
        assert is_ai_span(span) is case["expectedExportedByDefault"]
    assert exporter.should_export(span)
    message = exporter.to_message(span)
    assert message is not None
    if message["event"] == "ai_otel_span":  # the schema pins the default event name
        validate_event({"type": "track", **message})
    expected = copy.deepcopy(case["expected"])
    if not supports_scope_attributes():
        # Only adapt for SDKs that cannot store scope attributes.
        for resource in expected["properties"]["otlp"]["resourceSpans"]:
            for scope in resource["scopeSpans"]:
                scope["scope"].pop("attributes", None)
    actual = {k: v for k, v in message.items() if k != "context"}
    if case["compare"] == "exact":
        assert _normalize_attributes(actual) == _normalize_attributes(expected)
    else:
        # The cut point depends on each SDK's context size; compare everything else.
        assert actual["properties"]["truncated"] is expected["properties"]["truncated"] is True
        assert message_size(message) <= options["max_event_bytes"]
        for key in ("event", "anonymousId", "messageId", "timestamp"):
            assert actual.get(key) == expected.get(key)


def test_tracing_otlp_only_reexports_shared_encoder() -> None:
    from rudderstack.ai import _span_otlp
    from rudderstack.ai.tracing import _otlp

    assert _otlp.encode_span is _span_otlp.encode_span
    assert not any(hasattr(_otlp, name) for name in ("_hex", "_masked", "_attributes"))


@pytest.mark.parametrize("wrapper", [False, True])
@pytest.mark.parametrize("unrelated_task", [False, True])
def test_cross_interaction_parent_falls_back_to_active_otel(
    analytics: Any, wrapper: bool, unrelated_task: bool
) -> None:
    from opentelemetry.trace import NonRecordingSpan, use_span

    import rudderstack.ai as ai
    from test_emit_spans import intercepted

    ai.configure(emit_spans=True)
    with ai.ai_interaction(), ai.span(name="alice", operation="retrieval") as alice:
        context = SpanContext(0x123, 0x456, True)
        scope = (
            ai.ai_task("unrelated", parent_interaction_id=None, flush=False)
            if unrelated_task
            else ai.ai_interaction(user_id="bob")
        )
        with use_span(NonRecordingSpan(context)), scope:
            if wrapper:
                intercepted(lambda **kwargs: {})(model="bob")
            else:
                with ai.span(name="bob", operation="retrieval"):
                    pass
    event = next(e for e in analytics.named("ai_otel_span") if e["properties"]["span_name"] != "alice")
    assert event["properties"]["trace_id"] == f"{0x123:032x}" != alice.trace_id
    assert event["properties"]["parent_span_id"] == f"{0x456:016x}"
