"""Helpers for the tracing tests: the checks every ``ai_otel_span`` event must pass (the JSON schema
and a strict OTLP/JSON parse) and a real tracer provider wired to the exporter.

Imports OpenTelemetry: only the tracing tests import it, and they skip without the ``tracing`` extra.
"""

from __future__ import annotations

import base64
import copy
import json
import re
from functools import cache
from pathlib import Path
from typing import Any

import jsonschema
from google.protobuf.json_format import ParseDict
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.util.instrumentation import InstrumentationScope
from opentelemetry.trace import SpanContext, TraceFlags, Tracer

from mock_server import MockServer
from rudderstack.ai.tracing import AnalyticsClient, RudderStackSpanExporter, RudderStackSpanProcessor

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "spec" / "ai-otel-span-v0.1.schema.json"
_HEX = {16: re.compile(r"^[0-9a-f]{32}$"), 8: re.compile(r"^[0-9a-f]{16}$")}


@cache
def supports_structured_attributes() -> bool:
    """Older OTel versions reject mappings and mixed sequences or cannot encode null leaves."""
    value = {"items": ("text", 7, False, None, {"text": "nested"})}
    resource = Resource({"probe": value})
    if resource.attributes.get("probe") != value:
        return False
    span = ReadableSpan(
        name="probe",
        context=SpanContext(1, 2, False, TraceFlags(1)),
        resource=resource,
        start_time=0,
        end_time=1,
        instrumentation_scope=InstrumentationScope("probe"),
    )
    request = encode_spans([span])
    attributes = request.resource_spans[0].resource.attributes
    return bool(attributes and len(attributes[0].value.kvlist_value.values[0].value.array_value.values) == 5)


@cache
def supports_scope_attributes() -> bool:
    """Scope attributes are stored in OTel 1.30.0 but encoded only since 1.31.0."""
    span = ReadableSpan(
        name="probe",
        context=SpanContext(1, 2, False, TraceFlags(1)),
        resource=Resource({}),
        start_time=0,
        end_time=1,
        instrumentation_scope=InstrumentationScope("probe", attributes={"probe": True}),
    )
    request = encode_spans([span])
    return bool(request.resource_spans[0].scope_spans[0].scope.attributes)


@cache
def _validator() -> jsonschema.Draft202012Validator:
    schema = json.loads(SCHEMA_PATH.read_text())
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


def validate_event(event: dict[str, Any]) -> None:
    """Raise if ``event`` does not match the v0.1 schema or its ``otlp`` is not valid OTLP/JSON."""
    _validator().validate(event)
    parse_otlp(event["properties"]["otlp"])


def _hex_to_b64(holder: dict[str, Any], key: str, size: int) -> None:
    if key in holder:
        value = holder[key]
        assert _HEX[size].match(value), f"{key}={value!r} is not {size}-byte lowercase hex"
        holder[key] = base64.b64encode(bytes.fromhex(value)).decode()


def parse_otlp(otlp: dict[str, Any]) -> ExportTraceServiceRequest:
    """Parse OTLP/JSON with the official protobuf definitions, rejecting unknown fields.

    OTLP/JSON differs from the plain protobuf JSON mapping only in hex trace/span ids, so convert
    those (asserting they are hex) and let ``ParseDict`` check everything else.
    """
    data = copy.deepcopy(otlp)
    for resource_spans in data["resourceSpans"]:
        for scope_spans in resource_spans["scopeSpans"]:
            for span in scope_spans["spans"]:
                _hex_to_b64(span, "traceId", 16)
                _hex_to_b64(span, "spanId", 8)
                _hex_to_b64(span, "parentSpanId", 8)
                for link in span.get("links", []):
                    _hex_to_b64(link, "traceId", 16)
                    _hex_to_b64(link, "spanId", 8)
    message = ExportTraceServiceRequest()
    ParseDict(data, message, ignore_unknown_fields=False)
    return message


GEN_AI_ATTRS: dict[str, Any] = {
    "gen_ai.operation.name": "chat",
    "gen_ai.provider.name": "openai",
    "gen_ai.request.model": "gpt-5",
    "gen_ai.response.model": "gpt-5-2026-08-01",
    "gen_ai.usage.input_tokens": 12,
    "gen_ai.usage.output_tokens": 7,
    "gen_ai.response.finish_reasons": ("stop",),
    "gen_ai.conversation.id": "conv-1",
}


class Harness:
    """Real tracer provider -> processor -> exporter -> RudderStack client -> mock data plane."""

    def __init__(
        self,
        server: MockServer,
        analytics: AnalyticsClient | None,
        link_trace_id: bool = False,
        **options: Any,
    ) -> None:
        self.server = server
        self.exporter = RudderStackSpanExporter(analytics, **options)
        self.provider = TracerProvider(resource=Resource.create({"service.name": "tests"}))
        processor = RudderStackSpanProcessor(self.exporter, processor="simple", link_trace_id=link_trace_id)
        self.provider.add_span_processor(processor)
        self.tracer: Tracer = self.provider.get_tracer("tests.scope", "1.2.3")

    def events(self) -> list[dict[str, Any]]:
        assert self.provider.force_flush()
        return self.server.events
