from __future__ import annotations

import json
import logging
from typing import Any

import pytest
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExportResult
from opentelemetry.trace import SpanContext, TraceFlags
from rudderstack.analytics.request import DatetimeSerializer

import rudderstack.ai
from rudderstack.ai.tracing import (
    CONTENT_ATTRIBUTE_KEYS,
    CONTENT_ATTRIBUTE_PREFIXES,
    RudderStackSpanExporter,
    is_content_attribute,
    is_content_event,
)
from rudderstack.ai.tracing._event import TRUNCATION_SUFFIX, as_count, as_string, message_size
from tracing_support import GEN_AI_ATTRS, validate_event

CONTENT = {
    "gen_ai.input.messages": '[{"role":"user","parts":[{"type":"text","content":"secret question"}]}]',
    "gen_ai.output.messages": '[{"role":"assistant","parts":[{"type":"text","content":"secret answer"}]}]',
    "gen_ai.system_instructions": "be terse",
    "gen_ai.tool.call.arguments": '{"city":"Paris"}',
    "gen_ai.tool.call.result": "sunny",
    "gen_ai.retrieval.query.text": "query",
    "gen_ai.prompt.0.content": "legacy prompt",
    "gen_ai.completion.0.content": "legacy completion",
    "input.value": "oi input",
    "output.value": "oi output",
    "llm.input_messages.0.message.content": "oi message",
    "llm.output_messages.0.message.content": "oi reply",
    "llm.prompts": "oi completion prompt",
    "llm.prompt_template.template": "You answer {question}",
    "llm.prompt_template.variables": '{"question":"oi"}',
    "retrieval.documents.0.document.content": "oi doc",
    "embedding.embeddings.0.embedding.text": "oi embedded text",
    "ai.prompt.messages": "vercel prompt",
    "ai.response.text": "vercel text",
    "ai.toolCall.args": "{}",
}


@pytest.mark.parametrize("key", sorted(CONTENT))
def test_content_keys_match(key: str) -> None:
    assert is_content_attribute(key)


@pytest.mark.parametrize(
    "key",
    ["gen_ai.request.model", "gen_ai.usage.input_tokens", "input.mime_type", "ai.model.id", "llm.model_name"],
)
def test_metadata_keys_do_not_match(key: str) -> None:
    assert not is_content_attribute(key)


def test_content_event_names() -> None:
    assert is_content_event("gen_ai.user.message")
    assert is_content_event("gen_ai.choice")
    assert is_content_event("gen_ai.client.inference.operation.details")
    assert not is_content_event("gen_ai.message")
    assert not is_content_event("exception")


def test_lists_are_documented_constants() -> None:
    assert "gen_ai.input.messages" in CONTENT_ATTRIBUTE_KEYS
    assert "gen_ai.prompt" in CONTENT_ATTRIBUTE_PREFIXES


def _content_span(h: Any) -> None:
    with h.tracer.start_as_current_span("chat", attributes={**GEN_AI_ATTRS, **CONTENT}) as span:
        span.add_event("gen_ai.user.message", {"content": "secret"})
        span.add_event("gen_ai.choice", {"message": "secret"})
        span.add_event("gen_ai.client.inference.operation.details", {"gen_ai.input.messages": "secret"})
        span.add_event("gen_ai.content.prompt", {"gen_ai.prompt": "secret", "index": 0})


def test_content_stripped_by_default(make_harness: Any) -> None:
    h = make_harness()
    _content_span(h)
    [event] = h.events()
    validate_event(event)
    assert "secret" not in json.dumps(event)
    otlp_span = event["properties"]["otlp"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    assert {kv["key"] for kv in otlp_span["attributes"]} == set(GEN_AI_ATTRS)
    assert [e["name"] for e in otlp_span["events"]] == ["gen_ai.content.prompt"]
    assert [kv["key"] for kv in otlp_span["events"][0]["attributes"]] == ["index"]


def test_shape_when_everything_is_stripped(make_harness: Any) -> None:
    h = make_harness()
    with h.tracer.start_as_current_span("chat", attributes={"gen_ai.input.messages": "x"}) as span:
        span.add_event("gen_ai.choice", {"message": "secret"})
    [event] = h.events()
    otlp_span = event["properties"]["otlp"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    assert otlp_span["attributes"] == []
    assert otlp_span["events"] == []
    assert otlp_span["links"] == []
    assert otlp_span["status"] == {"code": 0}
    assert "flags" not in otlp_span


def test_content_kept_when_capture_enabled(make_harness: Any) -> None:
    h = make_harness(capture_content=True)
    _content_span(h)
    [event] = h.events()
    validate_event(event)
    otlp_span = event["properties"]["otlp"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    assert {kv["key"] for kv in otlp_span["attributes"]} == set(GEN_AI_ATTRS) | set(CONTENT)
    assert len(otlp_span["events"]) == 4


def _attr_strings(event: dict[str, Any]) -> dict[str, str]:
    attrs = event["properties"]["otlp"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["attributes"]
    return {kv["key"]: kv["value"]["stringValue"] for kv in attrs if "stringValue" in kv["value"]}


def test_oversized_event_is_truncated_to_fit(make_harness: Any) -> None:
    h = make_harness(capture_content=True)
    big = {"gen_ai.input.messages": "q" * 30_000, "gen_ai.output.messages": "a" * 9_000}
    with h.tracer.start_as_current_span("chat", attributes={**GEN_AI_ATTRS, **big}):
        pass
    [event] = h.events()
    validate_event(event)
    assert event["properties"]["truncated"] is True
    strings = _attr_strings(event)
    assert strings["gen_ai.output.messages"] == "a" * 9_000
    assert strings["gen_ai.input.messages"].endswith(TRUNCATION_SUFFIX)
    assert strings["gen_ai.input.messages"].startswith("q" * 1000)
    # What reached the data plane, with the client's own fields and whitespace, stays under 32 KiB.
    assert len(json.dumps(event).encode()) <= 32 * 1024


def test_truncation_cuts_on_character_boundaries(make_harness: Any) -> None:
    h = make_harness(capture_content=True, max_event_bytes=8_000)
    with h.tracer.start_as_current_span(
        "chat", attributes={**GEN_AI_ATTRS, "gen_ai.input.messages": "é" * 6_000, "short": "kept"}
    ):
        pass
    [event] = h.events()
    validate_event(event)
    strings = _attr_strings(event)
    assert set(strings["gen_ai.input.messages"].removesuffix(TRUNCATION_SUFFIX)) == {"é"}
    assert strings["short"] == "kept"


def _readable(**overrides: Any) -> ReadableSpan:
    ctx = SpanContext(0x0AF7651916CD43DD8448EB211C80319C, 0xB7AD6B7169203331, False, TraceFlags(1))
    fields: dict[str, Any] = {
        "name": "chat",
        "context": ctx,
        "resource": Resource({}),
        "attributes": GEN_AI_ATTRS,
        "start_time": 1_760_000_000_123_456_789,
        "end_time": 1_760_000_001_623_457_789,
    }
    fields.update(overrides)
    return ReadableSpan(**fields)


class _Recorder:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def track(self, **kwargs: Any) -> None:
        self.calls.append(kwargs)

    def flush(self) -> None:
        pass


def test_message_size_is_what_the_rudderstack_client_sends() -> None:
    message = {"a": "é", "b": [1, 2]}
    assert message_size(message) == len(json.dumps(message, cls=DatetimeSerializer).encode())


def test_non_ascii_span_fits_as_the_client_serialises_it() -> None:
    exporter = RudderStackSpanExporter(_Recorder(), capture_content=True)
    span = _readable(attributes={**GEN_AI_ATTRS, "gen_ai.output.messages": "\u6f22" * 16_000})
    message = exporter.to_message(span)
    assert message is not None
    assert message["properties"]["truncated"] is True
    assert len(json.dumps(message, cls=DatetimeSerializer).encode()) <= 32_000


def test_unfittable_span_is_dropped_with_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    recorder = _Recorder()
    exporter = RudderStackSpanExporter(recorder, max_event_bytes=100)
    with caplog.at_level(logging.WARNING, "rudderstack.ai.tracing"):
        assert exporter.export([_readable()]) is SpanExportResult.SUCCESS
    assert recorder.calls == []
    assert "exceeds max_event_bytes=100" in caplog.text


def test_strings_at_the_floor_are_not_truncated() -> None:
    exporter = RudderStackSpanExporter(_Recorder(), capture_content=True, max_event_bytes=1_500)
    assert exporter.to_message(_readable(attributes={"a": "x" * 300, "b": "y" * 300})) is None


def test_timestamps_and_duration() -> None:
    message = RudderStackSpanExporter(_Recorder()).to_message(_readable())
    assert message is not None
    props = message["properties"]
    assert props["start_time"] == "2025-10-09T08:53:20.123Z"
    assert props["end_time"] == "2025-10-09T08:53:21.623Z"
    assert message["timestamp"] == props["end_time"]
    assert props["duration_ms"] == 1500.001
    assert props["parent_span_id"] is None
    assert props["truncated"] is False
    assert message["messageId"] == "0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331"


def test_track_call_carries_the_message() -> None:
    recorder = _Recorder()
    span = _readable(attributes={**GEN_AI_ATTRS, "user.id": "u-9"})
    assert RudderStackSpanExporter(recorder).export([span]) is SpanExportResult.SUCCESS
    [call] = recorder.calls
    assert call["user_id"] == "u-9"
    assert call["anonymous_id"] == "0af7651916cd43dd8448eb211c80319c"
    assert call["message_id"] == "0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331"
    assert call["timestamp"].isoformat() == "2025-10-09T08:53:21.623000+00:00"  # ms, like Node
    assert call["event"] == "ai_otel_span"


@pytest.mark.parametrize(
    ("value", "expected"),
    [("x", "x"), ("", None), (7, "7"), (2.0, "2"), (1.5, "1.5"), (True, None), (float("nan"), None)],
)
def test_as_string(value: object, expected: str | None) -> None:
    assert as_string(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"), [(3, 3), (3.0, 3), (-1, None), (1.5, None), (True, None), ("3", None)]
)
def test_as_count(value: object, expected: int | None) -> None:
    assert as_count(value) == expected


def test_invalid_gen_ai_values_are_ignored() -> None:
    span = _readable(
        attributes={
            "gen_ai.usage.input_tokens": True,
            "gen_ai.usage.output_tokens": -1,
            "gen_ai.request.model": "",
            "gen_ai.response.finish_reasons": (),
            "user.id": False,
        }
    )
    message = RudderStackSpanExporter(_Recorder()).to_message(span)
    assert message is not None
    assert "gen_ai" not in message["properties"]
    assert "userId" not in message


def test_truncation_reaches_nested_array_and_kvlist_strings() -> None:
    from rudderstack.ai.tracing._event import truncate_to_fit

    nested = {"kvlistValue": {"values": [{"key": "k", "value": {"stringValue": "n" * 3000}}]}}
    otlp = {
        "resourceSpans": [
            {
                "resource": {"attributes": []},
                "scopeSpans": [
                    {
                        "scope": {"name": "s"},
                        "spans": [
                            {
                                "attributes": [
                                    {
                                        "key": "a",
                                        "value": {"arrayValue": {"values": [{"stringValue": "a" * 2000}]}},
                                    },
                                    {"key": "m", "value": nested},
                                ],
                                "events": [],
                                "links": [],
                            }
                        ],
                    }
                ],
            }
        ]
    }
    message = {"properties": {"truncated": False, "otlp": otlp}}
    assert truncate_to_fit(message, 3000)
    assert message["properties"]["truncated"] is True
    assert nested["kvlistValue"]["values"][0]["value"]["stringValue"].endswith(TRUNCATION_SUFFIX)


def test_custom_identity_values_are_sent_as_strings() -> None:
    def resolve(span: Any) -> Any:
        return {"user_id": 7, "anonymous_id": 42}

    message = RudderStackSpanExporter(_Recorder(), resolve_identity=resolve).to_message(_readable())
    assert message is not None
    assert (message["userId"], message["anonymousId"]) == ("7", "42")


def test_custom_identity_without_a_usable_value_falls_back() -> None:
    message = RudderStackSpanExporter(
        _Recorder(), resolve_identity=lambda span: {"user_id": True}
    ).to_message(_readable(attributes={"user.id": "u-1"}))
    assert message is not None
    assert message["userId"] == "u-1"


def test_sdk_flush_flushes_the_tracing_client() -> None:
    import rudderstack.ai

    flushed: list[bool] = []

    class Client(_Recorder):
        def flush(self) -> None:
            flushed.append(True)

    client = Client()
    RudderStackSpanExporter(client)
    rudderstack.ai.flush()
    assert flushed


def _span_otlp(event: dict[str, Any]) -> dict[str, Any]:
    span: dict[str, Any] = event["properties"]["otlp"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    return span


def test_captured_span_content_is_masked(make_harness: Any) -> None:
    h = make_harness(capture_content=True)
    content = {
        "gen_ai.input.messages": "mail jane@example.com, key sk-abcdefghijklmnopqrstuv",
        "gen_ai.prompt.0.content": ("call +44 20 7946 0958", "plain"),
        "gen_ai.request.model": "jane@example.com",  # not content: never masked
    }
    with h.tracer.start_as_current_span("chat", attributes={**GEN_AI_ATTRS, **content}) as span:
        span.add_event("gen_ai.user.message", {"content": "from bob@corp.io", "n": 1})
        span.add_event("note", {"input.value": "ip 10.0.0.12", "other": "carol@corp.io"})
    [event] = h.events()
    validate_event(event)
    otlp = _span_otlp(event)
    attrs = {kv["key"]: kv["value"] for kv in otlp["attributes"]}
    assert attrs["gen_ai.input.messages"] == {"stringValue": "mail [email], key [secret]"}
    assert attrs["gen_ai.prompt.0.content"] == {
        "arrayValue": {"values": [{"stringValue": "call [phone]"}, {"stringValue": "plain"}]}
    }
    assert attrs["gen_ai.request.model"] == {"stringValue": "jane@example.com"}
    user, note = ({kv["key"]: kv["value"] for kv in e["attributes"]} for e in otlp["events"])
    assert user["content"] == {"stringValue": "from [email]"}
    assert note["input.value"] == {"stringValue": "ip [ip]"}
    assert note["other"] == {"stringValue": "carol@corp.io"}


def test_span_content_withheld_by_the_redact_hook_is_removed(make_harness: Any) -> None:
    def hook(text: str) -> str:
        raise RuntimeError("ner down")

    rudderstack.ai.configure(redact=hook)
    h = make_harness(capture_content=True)
    with h.tracer.start_as_current_span("chat", attributes={**GEN_AI_ATTRS, "gen_ai.input.messages": "hi"}):
        pass
    [event] = h.events()
    assert "gen_ai.input.messages" not in _attr_strings(event)
    assert _attr_strings(event)["gen_ai.request.model"] == "gpt-5"


def test_span_content_is_unmasked_with_redact_off(make_harness: Any) -> None:
    rudderstack.ai.configure(redact=False)
    h = make_harness(capture_content=True)
    text = "mail jane@example.com"
    with h.tracer.start_as_current_span("chat", attributes={**GEN_AI_ATTRS, "gen_ai.input.messages": text}):
        pass
    [event] = h.events()
    assert _attr_strings(event)["gen_ai.input.messages"] == text


@pytest.mark.parametrize("capture", [False, True])
def test_request_headers_are_never_exported(make_harness: Any, capture: bool) -> None:
    h = make_harness(capture_content=capture)
    attributes = {
        **GEN_AI_ATTRS,
        "ai.request.headers.authorization": "Bearer abc",
        "ai.response.providerMetadata": '{"openai":{}}',
    }
    with h.tracer.start_as_current_span("chat", attributes=attributes):
        pass
    [event] = h.events()
    strings = _attr_strings(event)
    assert "ai.request.headers.authorization" not in strings
    assert ("ai.response.providerMetadata" in strings) is capture
