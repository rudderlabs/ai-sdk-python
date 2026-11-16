"""capture-policy-v0.1.json span kinds: messages, tool_calls and http per kind (SDK-6888)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("opentelemetry.sdk")

from opentelemetry.sdk.trace import Event, ReadableSpan
from opentelemetry.sdk.util.instrumentation import InstrumentationScope
from opentelemetry.trace import SpanContext, Status, StatusCode

from rudderstack.ai._capture import SpanKinds
from rudderstack.ai._core import redact_text
from rudderstack.ai._span_content import TOOL_CALL_CONTENT_ATTRIBUTE_KEYS
from rudderstack.ai._span_otlp import encode_span

SPANS = json.loads((Path(__file__).parents[2] / "spec/fixtures/capture-policy-v0.1.json").read_text())[
    "spans"
]


def _decode(value: dict[str, Any]) -> Any:
    if "stringValue" in value:
        return value["stringValue"]
    if "boolValue" in value:
        return value["boolValue"]
    if "intValue" in value:
        return int(value["intValue"])
    if "doubleValue" in value:
        return value["doubleValue"]
    if "arrayValue" in value:
        return [_decode(v) for v in value["arrayValue"]["values"]]
    if "kvlistValue" in value:
        return {kv["key"]: _decode(kv["value"]) for kv in value["kvlistValue"]["values"]}
    return None


def _attributes(encoded: list[dict[str, Any]]) -> dict[str, Any]:
    return {kv["key"]: _decode(kv["value"]) for kv in encoded}


def _span(source: dict[str, Any]) -> ReadableSpan:
    status = source.get("status")
    return ReadableSpan(
        name="capture-kinds",
        context=SpanContext(1, 2, False),
        attributes=source.get("attributes") or {},
        events=[Event(e["name"], e.get("attributes") or {}) for e in source.get("events") or []],
        status=Status(StatusCode(status["code"]), status.get("message"))
        if status
        else Status(StatusCode.UNSET),
        instrumentation_scope=InstrumentationScope(source["scopeName"]) if source.get("scopeName") else None,
    )


@pytest.mark.parametrize(
    "case",
    [c for c in SPANS["cases"] if "python" not in (c.get("not_applicable") or {})],
    ids=lambda c: c["name"],
)
def test_span_kinds(case: dict[str, Any]) -> None:
    kinds = SpanKinds(
        messages=case["spans"]["messages"], tool_calls=case["spans"]["tool_calls"], http=case["spans"]["http"]
    )
    encoded = encode_span(_span(case.get("input") or SPANS["input"]), capture_content=kinds, mask=redact_text)
    span = encoded["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    expected = case["expected"]
    assert _attributes(span["attributes"]) == expected["attributes"]
    assert [
        {"name": e["name"], **({"attributes": _attributes(e["attributes"])} if e["attributes"] else {})}
        for e in span["events"]
    ] == [
        {"name": e["name"], **({"attributes": e["attributes"]} if e.get("attributes") else {})}
        for e in expected["events"]
    ]
    assert span["status"] == expected["status"]


def test_tool_call_keys() -> None:
    assert list(TOOL_CALL_CONTENT_ATTRIBUTE_KEYS) == SPANS["tool_call_keys"]


def test_exporter_capture_content_counts_http(analytics) -> None:
    from rudderstack.ai.tracing import RudderStackSpanExporter

    exporter = RudderStackSpanExporter(capture_content={"default": False, "spans": {"http": True}})
    assert exporter.capture_content is True
    assert RudderStackSpanExporter(capture_content={"default": False}).capture_content is False
