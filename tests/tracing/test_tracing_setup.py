from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import pytest
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider

from rudderstack.ai.tracing import create_span_processor, register_tracing
from tracing_support import GEN_AI_ATTRS, validate_event

if TYPE_CHECKING:
    from rudderstack.analytics import Client

    from mock_server import MockServer


@pytest.mark.parametrize("kind", ["batch", "simple"])
def test_processor_force_flush_delivers_events(server: MockServer, rudder_client: Client, kind: Any) -> None:
    provider = TracerProvider()
    processor = create_span_processor(rudder_client, processor=kind, extra_properties={"kind": kind})
    provider.add_span_processor(processor)
    with provider.get_tracer("t").start_as_current_span("chat", attributes=GEN_AI_ATTRS):
        pass
    assert provider.force_flush()
    [event] = server.events
    validate_event(event)
    assert event["properties"]["kind"] == kind
    provider.shutdown()


def test_register_tracing_on_provided_provider(server: MockServer, rudder_client: Client) -> None:
    provider = TracerProvider(resource=Resource.create({"service.name": "chat-api"}))
    handle = register_tracing(rudder_client, tracer_provider=provider, processor="simple")
    assert handle.tracer_provider is provider
    assert not handle.owns_provider
    with provider.get_tracer("t").start_as_current_span("chat", attributes=GEN_AI_ATTRS):
        pass
    assert handle.force_flush()
    [event] = server.events
    resource_attrs = {
        kv["key"]: kv["value"]
        for kv in event["properties"]["otlp"]["resourceSpans"][0]["resource"]["attributes"]
    }
    assert resource_attrs["service.name"] == {"stringValue": "chat-api"}
    handle.shutdown()
    assert handle.exporter.export([]).name == "FAILURE"  # exporter is shut down
    provider.shutdown()


def test_register_tracing_creates_provider(server: MockServer, rudder_client: Client) -> None:
    handle = register_tracing(
        rudder_client, set_global=False, resource=Resource.create({"service.name": "svc"})
    )
    assert handle.owns_provider
    assert trace.get_tracer_provider() is not handle.tracer_provider
    with handle.tracer_provider.get_tracer("t").start_as_current_span("chat", attributes=GEN_AI_ATTRS):
        pass
    handle.shutdown()  # flushes the batch processor and the RudderStack client
    [event] = server.events
    validate_event(event)


def test_register_tracing_sets_global_once(
    server: MockServer, rudder_client: Client, caplog: pytest.LogCaptureFixture
) -> None:
    first = register_tracing(rudder_client, processor="simple")
    assert trace.get_tracer_provider() is first.tracer_provider
    with trace.get_tracer("t").start_as_current_span("chat", attributes=GEN_AI_ATTRS):
        pass
    assert first.force_flush()
    assert len(server.events) == 1

    with caplog.at_level(logging.WARNING):
        second = register_tracing(rudder_client, processor="simple")
    assert trace.get_tracer_provider() is first.tracer_provider
    assert "already set" in caplog.text
    first.shutdown()
    second.shutdown()


@pytest.mark.parametrize("propagate", [True, False])
def test_identity_propagates_from_parent_spans(
    server: MockServer, rudder_client: Client, propagate: bool
) -> None:
    provider = TracerProvider()
    provider.add_span_processor(
        create_span_processor(
            rudder_client, processor="simple", propagate_identity=propagate, export_all_spans=True
        )
    )
    tracer = provider.get_tracer("t")
    with tracer.start_as_current_span("request", attributes={"user.id": "u-7", "session.id": "s-7"}):
        with tracer.start_as_current_span("chat", attributes=GEN_AI_ATTRS):
            pass
        with tracer.start_as_current_span("other", attributes={"user.id": "own-user"}):
            pass
    assert provider.force_flush()
    by_name = {e["properties"]["span_name"]: e for e in server.events}
    validate_event(by_name["chat"])
    if propagate:
        assert by_name["chat"]["userId"] == "u-7"
        assert by_name["chat"]["anonymousId"] == "s-7"
        assert by_name["other"]["userId"] == "own-user"
        assert by_name["other"]["anonymousId"] == "s-7"
    else:
        assert by_name["chat"]["userId"] is None
        assert by_name["chat"]["anonymousId"] == by_name["chat"]["properties"]["trace_id"]
    provider.shutdown()
