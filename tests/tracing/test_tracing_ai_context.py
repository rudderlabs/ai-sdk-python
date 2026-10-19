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
    handle = register_tracing(set_global=False, processor="simple", link_trace_id=True)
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
    h = make_harness(link_trace_id=True)
    with ai_interaction(trace_id="langfuse-trace-1") as interaction:
        with h.tracer.start_as_current_span("chat", attributes=CHAT):
            pass
    assert interaction.trace_id == "langfuse-trace-1"
    [event] = h.events()
    assert event["properties"]["interaction_id"] == interaction.id


def test_with_link_trace_id_the_first_span_sets_the_trace_id(make_harness: Any) -> None:
    h = make_harness(link_trace_id=True)
    with ai_interaction() as interaction:
        with h.tracer.start_as_current_span("first", attributes=CHAT) as first:
            pass
        with h.tracer.start_as_current_span("second", attributes=CHAT):
            pass
    assert interaction.trace_id == format(first.get_span_context().trace_id, "032x")


def test_spans_never_set_the_trace_id_by_default(make_harness: Any) -> None:
    h = make_harness()
    with ai_interaction() as interaction:
        with h.tracer.start_as_current_span("chat", attributes=CHAT):
            pass
    assert interaction.trace_id is None
    [event] = h.events()
    assert event["properties"]["interaction_id"] == interaction.id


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


def test_non_ai_spans_get_no_identity(make_harness: Any) -> None:
    h = make_harness(export_all_spans=True)
    with (
        ai_context(user_id="user-4", conversation_id="conv-4"),
        ai_interaction(),
        h.tracer.start_as_current_span("db query"),
    ):
        pass
    [event] = h.events()
    validate_event(event)
    assert event.get("userId") is None
    assert not any(k.startswith(("rudderstack.", "user.", "gen_ai.")) for k in _otlp_attributes(event))
    assert "interaction_id" not in event["properties"]


def test_an_ai_span_under_a_non_ai_span_inherits_its_identity(make_harness: Any) -> None:
    h = make_harness(export_all_spans=True)
    with h.tracer.start_as_current_span("POST /chat", attributes={"user.id": "u-http", "session.id": "s-1"}):
        with h.tracer.start_as_current_span("db query"):
            with h.tracer.start_as_current_span("chat", attributes=CHAT):
                pass
    chat = {e["properties"]["span_name"]: e for e in h.events()}["chat"]
    assert chat["userId"] == "u-http"
    assert chat["properties"]["session_id"] == "s-1"


def test_spans_in_a_task_never_carry_the_requesting_person(make_harness: Any) -> None:
    from rudderstack.ai import ai_task

    h = make_harness()
    with ai_context(user_id="u1", anonymous_id="a1"), ai_interaction():
        with h.tracer.start_as_current_span("agent", attributes={**CHAT, "session.id": "s-1"}):
            with ai_task("subagent"), h.tracer.start_as_current_span("llm", attributes=CHAT):
                pass
    spans = {e["properties"]["span_name"]: e for e in h.events()}
    assert spans["agent"]["userId"] == "u1"
    task_span = spans["llm"]
    assert task_span.get("userId") is None
    assert task_span["anonymousId"] == task_span["properties"]["trace_id"]
    assert "session_id" not in task_span["properties"]


def test_spans_outside_an_interaction_take_cookie_identity(make_harness: Any) -> None:
    h = make_harness()
    with ai_context(cookies={"rl_anonymous_id": '"anon-c"', "rl_session": '{"id":1760000000000}'}):
        with h.tracer.start_as_current_span("chat", attributes=CHAT):
            pass
        with h.tracer.start_as_current_span("chat 2", attributes=CHAT):
            pass
    events = h.events()
    assert [e["anonymousId"] for e in events] == ["anon-c", "anon-c"]
    assert [e["properties"]["session_id"] for e in events] == ["1760000000000", "1760000000000"]
    assert all(e.get("userId") is None for e in events)


def test_a_cookie_user_id_never_joins_an_explicit_anonymous_visitor(make_harness: Any) -> None:
    h = make_harness()
    with (
        ai_context(anonymous_id="anon-x", cookies={"rl_user_id": '"stale-user"'}),
        h.tracer.start_as_current_span("chat", attributes=CHAT),
    ):
        pass
    [event] = h.events()
    assert event.get("userId") is None
    assert event["anonymousId"] == "anon-x"


def test_cookies_are_decoded_once_per_context(make_harness: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from rudderstack.ai import _core

    reads: list[Any] = []
    real = _core.read_identity
    monkeypatch.setattr(_core, "read_identity", lambda source: reads.append(source) or real(source))
    h = make_harness()
    with ai_context(cookies={"rl_anonymous_id": '"anon-c"'}):
        for name in ("a", "b", "c"):
            with h.tracer.start_as_current_span(name, attributes=CHAT):
                pass
    assert len(reads) == 1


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


def test_mcp_meta_sends_no_trace_by_default_even_with_a_span_active(make_harness: Any) -> None:
    from rudderstack.ai._mcp_meta import mcp_meta

    h = make_harness()
    with ai_interaction() as interaction, h.tracer.start_as_current_span("chat", attributes=CHAT):
        assert mcp_meta(interaction) == {"com.rudderstack/interaction_id": interaction.id}
    with ai_interaction(trace_id="app-trace") as interaction, h.tracer.start_as_current_span("chat"):
        assert mcp_meta(interaction) == {
            "com.rudderstack/interaction_id": interaction.id,
            "com.rudderstack/trace_id": "app-trace",
        }


def test_mcp_meta_with_link_trace_id_carries_the_linked_trace_id_and_traceparent(make_harness: Any) -> None:
    from rudderstack.ai._mcp_meta import mcp_meta

    h = make_harness(link_trace_id=True)
    with ai_interaction() as interaction, h.tracer.start_as_current_span("chat", attributes=CHAT) as span:
        ctx = span.get_span_context()
        meta = mcp_meta(interaction)
    assert meta == {
        "com.rudderstack/interaction_id": interaction.id,
        "com.rudderstack/trace_id": f"{ctx.trace_id:032x}",
        "traceparent": f"00-{ctx.trace_id:032x}-{ctx.span_id:016x}-{int(ctx.trace_flags):02x}",
    }
    with ai_interaction(trace_id="app-trace") as interaction, h.tracer.start_as_current_span("chat"):
        meta = mcp_meta(interaction)
    assert meta == {  # not linked: the app's trace_id only, never another trace's traceparent
        "com.rudderstack/interaction_id": interaction.id,
        "com.rudderstack/trace_id": "app-trace",
    }
