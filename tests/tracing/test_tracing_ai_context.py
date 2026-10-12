"""Tracing shares configuration and identity with product events and joins them by trace and interaction."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from opentelemetry.sdk.trace import TracerProvider
from rudderstack.analytics import Client

import rudderstack.ai
from conftest import assert_conforms
from mock_server import MockServer
from rudderstack.ai import ai_context, ai_interaction
from rudderstack.ai.tracing import RudderStackSpanExporter, create_span_processor, register_tracing
from tracing_support import GEN_AI_ATTRS, validate_event

CHAT = {k: v for k, v in GEN_AI_ATTRS.items() if k != "gen_ai.conversation.id"}


def _otlp_attributes(event: dict[str, Any]) -> dict[str, Any]:
    span = event["properties"]["otlp"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    return {kv["key"]: kv["value"] for kv in span["attributes"]}


def _spans(server: MockServer) -> dict[str, dict[str, Any]]:
    return {e["properties"]["span_name"]: e for e in server.events if e["event"] == "ai_otel_span"}


def test_register_tracing_uses_the_configured_client(server: MockServer, rudder_client: Client) -> None:
    rudderstack.ai.configure(analytics=rudder_client)
    handle = register_tracing(set_global=False, processor="simple")
    with handle.tracer_provider.get_tracer("t").start_as_current_span("chat", attributes=GEN_AI_ATTRS):
        pass
    handle.shutdown()
    [event] = server.events
    validate_event(event)


def test_an_explicit_client_wins_over_the_configured_one(server: MockServer, rudder_client: Client) -> None:
    class Unused:
        def track(self, **kwargs: Any) -> None:
            raise AssertionError("the configured client must not be used")

    rudderstack.ai.configure(analytics=Unused())
    handle = register_tracing(rudder_client, set_global=False, processor="simple")
    with handle.tracer_provider.get_tracer("t").start_as_current_span("chat", attributes=GEN_AI_ATTRS):
        pass
    handle.shutdown()
    assert len(server.events) == 1


def test_register_tracing_without_any_client_raises() -> None:
    rudderstack.ai.configure(analytics=None)
    with pytest.raises(ValueError, match=r"rudderstack\.ai\.configure\(analytics=\.\.\.\)"):
        register_tracing(set_global=False)
    with pytest.raises(ValueError, match="needs a RudderStack client"):
        create_span_processor()


@pytest.mark.parametrize(
    ("configured", "option", "kept"),
    [(False, None, False), (True, None, True), (True, False, False), (False, True, True)],
)
def test_capture_content_falls_back_to_configure(
    make_harness: Any, configured: bool, option: bool | None, kept: bool
) -> None:
    rudderstack.ai.configure(capture_content=configured)
    h = make_harness(capture_content=option)
    with h.tracer.start_as_current_span("chat", attributes={**CHAT, "gen_ai.input.messages": "secret"}):
        pass
    [event] = h.events()
    assert ("gen_ai.input.messages" in _otlp_attributes(event)) is kept


def test_spans_join_the_interaction(server: MockServer, rudder_client: Client) -> None:
    rudderstack.ai.configure(analytics=rudder_client)
    handle = register_tracing(set_global=False, processor="simple")
    tracer = handle.tracer_provider.get_tracer("t")
    with (
        ai_context(user_id="user-1", anonymous_id="anon-1", conversation_id="conv-9"),
        ai_interaction(prompt_text="hi") as interaction,
    ):
        with tracer.start_as_current_span("agent", attributes={"openinference.span.kind": "AGENT"}):
            with tracer.start_as_current_span("chat", attributes=CHAT) as span:
                trace_id = format(span.get_span_context().trace_id, "032x")
        interaction.record_call(provider="openai", model="gpt-5", input_tokens=12, output_tokens=7)
    handle.shutdown()

    [answer] = [e for e in server.events if e["event"] == "ai_response_received"]
    assert_conforms(answer)
    assert answer["properties"]["trace_id"] == trace_id
    spans = _spans(server)
    assert set(spans) == {"agent", "chat"}
    for event in spans.values():
        validate_event(event)
        assert event["properties"]["trace_id"] == trace_id
        assert event["properties"]["interaction_id"] == interaction.id
        assert event["userId"] == "user-1"
        assert event["anonymousId"] == "anon-1"
        # Identity, not content: kept with content capture off.
        attributes = _otlp_attributes(event)
        assert attributes["rudderstack.interaction_id"] == {"stringValue": interaction.id}
        assert attributes["rudderstack.anonymous_id"] == {"stringValue": "anon-1"}
        assert event["properties"]["conversation_id"] == "conv-9"
    assert spans["chat"]["properties"]["gen_ai"]["conversation_id"] == "conv-9"


def test_an_explicit_trace_id_is_never_overwritten(make_harness: Any) -> None:
    h = make_harness()
    with ai_interaction(trace_id="langfuse-trace-1") as interaction:
        with h.tracer.start_as_current_span("chat", attributes=CHAT):
            pass
    assert interaction.trace_id == "langfuse-trace-1"
    [event] = h.events()
    assert event["properties"]["interaction_id"] == interaction.id


def test_the_first_span_sets_the_trace_id(make_harness: Any) -> None:
    h = make_harness()
    with ai_interaction() as interaction:
        with h.tracer.start_as_current_span("first", attributes=CHAT) as first:
            pass
        with h.tracer.start_as_current_span("second", attributes=CHAT):
            pass
    assert interaction.trace_id == format(first.get_span_context().trace_id, "032x")


def test_span_attributes_win_over_the_ai_context(make_harness: Any) -> None:
    h = make_harness()
    own = {
        **CHAT,
        "user.id": "span-user",
        "rudderstack.anonymous_id": "span-anon",
        "gen_ai.conversation.id": "span-conv",
        "rudderstack.interaction_id": "11111111-2222-4333-8444-555555555555",
    }
    with (
        ai_context(user_id="ctx-user", anonymous_id="ctx-anon", conversation_id="ctx-conv"),
        ai_interaction(),
        h.tracer.start_as_current_span("chat", attributes=own),
    ):
        pass
    [event] = h.events()
    validate_event(event)
    assert event["userId"] == "span-user"
    assert event["anonymousId"] == "span-anon"
    assert event["properties"]["conversation_id"] == "span-conv"
    assert event["properties"]["interaction_id"] == "11111111-2222-4333-8444-555555555555"


def test_ai_context_without_an_interaction(make_harness: Any) -> None:
    h = make_harness()
    with (
        ai_context(user_id="user-2", anonymous_id="anon-2", conversation_id="conv-2"),
        h.tracer.start_as_current_span("chat", attributes=CHAT),
    ):
        pass
    [event] = h.events()
    validate_event(event)
    assert (event["userId"], event["anonymousId"]) == ("user-2", "anon-2")
    assert event["properties"]["conversation_id"] == "conv-2"
    assert "interaction_id" not in event["properties"]


def test_non_ai_spans_stay_out_of_the_default_export(make_harness: Any) -> None:
    h = make_harness()
    with ai_context(conversation_id="conv-3"), ai_interaction():
        with h.tracer.start_as_current_span("http request"):
            pass
        with h.tracer.start_as_current_span("chat", attributes=CHAT):
            pass
    assert [e["properties"]["span_name"] for e in h.events()] == ["chat"]


def test_non_ai_spans_get_identity_but_no_gen_ai_attribute(make_harness: Any) -> None:
    h = make_harness(export_all_spans=True)
    with (
        ai_context(user_id="user-4", conversation_id="conv-4"),
        ai_interaction() as interaction,
        h.tracer.start_as_current_span("db query"),
    ):
        pass
    [event] = h.events()
    validate_event(event)
    assert event["userId"] == "user-4"
    assert event["properties"]["interaction_id"] == interaction.id
    assert "conversation_id" not in event["properties"]


def test_outside_any_context_spans_are_untouched(make_harness: Any) -> None:
    h = make_harness(export_all_spans=True)
    with h.tracer.start_as_current_span("plain"):
        pass
    [event] = h.events()
    assert event["anonymousId"] == event["properties"]["trace_id"]
    assert not any(k.startswith("rudderstack.") for k in _otlp_attributes(event))


def test_anonymous_id_resolution_order() -> None:
    provider = TracerProvider()
    tracer = provider.get_tracer("t")
    exporter = RudderStackSpanExporter(Client("k", host="http://127.0.0.1:9", send=False))
    cases = [
        ({"rudderstack.anonymous_id": "anon", "session.id": "sess"}, "anon"),
        ({"session.id": "sess"}, "sess"),
        ({}, None),
    ]
    for attributes, expected in cases:
        with tracer.start_as_current_span("chat", attributes={**CHAT, **attributes}) as span:
            pass
        message = exporter.to_message(span)  # type: ignore[arg-type]
        assert message is not None
        assert message["anonymousId"] == (expected or message["properties"]["trace_id"])
    provider.shutdown()


def test_a_failing_ai_context_lookup_never_breaks_the_span(
    make_harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rudderstack.ai.tracing import _setup

    def boom() -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(_setup, "current_interaction", boom)
    h = make_harness()
    with h.tracer.start_as_current_span("chat", attributes=CHAT):
        pass
    [event] = h.events()
    validate_event(event)


def test_interaction_ids_are_uuids(make_harness: Any) -> None:
    h = make_harness()
    with ai_interaction() as interaction, h.tracer.start_as_current_span("chat", attributes=CHAT):
        pass
    [event] = h.events()
    assert uuid.UUID(event["properties"]["interaction_id"]) == uuid.UUID(interaction.id)


def test_capture_content_is_read_at_export_time(make_harness: Any) -> None:
    h = make_harness()
    rudderstack.ai.configure(capture_content=True)  # after the exporter was built
    with h.tracer.start_as_current_span("chat", attributes={**CHAT, "gen_ai.input.messages": "secret"}):
        pass
    [event] = h.events()
    assert "gen_ai.input.messages" in _otlp_attributes(event)
