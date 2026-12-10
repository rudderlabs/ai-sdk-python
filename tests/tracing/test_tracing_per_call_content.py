"""Product_events: per-call content built from model-call span attributes."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from typing import Any

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import Status, StatusCode, Tracer

import rudderstack.ai
from conftest import Recorder
from rudderstack.ai import ai_interaction
from rudderstack.ai.tracing import create_span_processor

MS = 1_000_000
CONTENT_FIELDS = ("input_messages", "input_truncated", "output_text", "output_tool_calls")
BASE: dict[str, Any] = {
    "gen_ai.operation.name": "chat",
    "gen_ai.provider.name": "openai",
    "gen_ai.request.model": "gpt-5",
    "gen_ai.usage.input_tokens": 10,
    "gen_ai.usage.output_tokens": 5,
}


def text(role: str, content: str) -> dict[str, Any]:
    return {"role": role, "parts": [{"type": "text", "content": content}]}


GEN_AI = {
    "gen_ai.system_instructions": json.dumps([{"type": "text", "content": "Be brief."}]),
    "gen_ai.input.messages": json.dumps(
        [
            text("user", "Where is order 1?"),
            {
                "role": "assistant",
                "parts": [{"type": "tool_call", "id": "t1", "name": "lookup", "arguments": {"id": "1"}}],
            },
            {
                "role": "tool",
                "parts": [{"type": "tool_call_response", "id": "t1", "response": {"status": "shipped"}}],
            },
        ]
    ),
    "gen_ai.output.messages": json.dumps(
        [
            {
                "role": "assistant",
                "parts": [
                    {"type": "text", "content": "It shipped."},
                    {"type": "tool_call", "id": "t2", "name": "track", "arguments": '{"id":"1"}'},
                ],
                "finish_reason": "stop",
            }
        ]
    ),
}


@pytest.fixture
def tracer(analytics: Recorder) -> Iterator[Tracer]:
    provider = TracerProvider()
    provider.add_span_processor(create_span_processor(processor="simple", product_events=True))
    yield provider.get_tracer("t")
    provider.shutdown()


def run(
    tracer: Tracer,
    analytics: Recorder,
    spans: list[dict[str, Any]],
    *,
    capture: bool = True,
    error: bool = False,
) -> list[dict[str, Any]]:
    rudderstack.ai.configure(analytics=analytics.client, capture_content=capture, emit_llm_calls=True)
    with ai_interaction(user_id="u") as interaction:
        for attributes in spans:
            now = time.time_ns()
            s = tracer.start_span(
                "chat gpt-5",
                attributes={"rudderstack.interaction_id": interaction.id, **BASE, **attributes},
                start_time=now,
            )
            if error:
                s.set_status(Status(StatusCode.ERROR, "boom"))
            s.end(end_time=now + 500 * MS)
    return [e["properties"] for e in analytics.named("ai_llm_response_received")]


def test_gen_ai_semconv_attributes(tracer: Tracer, analytics: Recorder) -> None:
    [p] = run(tracer, analytics, [GEN_AI])
    assert p["call_index"] == 1
    assert p["input_messages"] == [
        text("system", "Be brief."),
        text("user", "Where is order 1?"),
        {
            "role": "assistant",
            "parts": [{"type": "tool_call", "id": "t1", "name": "lookup", "arguments": {"id": "1"}}],
        },
        {
            "role": "tool",
            "parts": [{"type": "tool_call_response", "id": "t1", "response": {"status": "shipped"}}],
        },
    ]
    assert p["output_text"] == "It shipped."
    assert p["output_tool_calls"] == [{"id": "t2", "name": "track", "arguments": {"id": "1"}}]


def test_a_leading_system_message_is_not_repeated(tracer: Tracer, analytics: Recorder) -> None:
    messages = [text("system", "Be brief."), text("user", "hi")]
    [p] = run(tracer, analytics, [{**GEN_AI, "gen_ai.input.messages": json.dumps(messages)}])
    assert p["input_messages"] == messages


def test_older_role_content_shape(tracer: Tracer, analytics: Recorder) -> None:
    attributes = {
        "gen_ai.input.messages": json.dumps(
            [
                {"role": "developer", "content": "Rules."},
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": '{"a":1}'}}],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "done"},
            ]
        ),
        "gen_ai.output.messages": json.dumps([{"role": "assistant", "content": "ok"}]),
    }
    [p] = run(tracer, analytics, [attributes])
    assert p["input_messages"] == [
        text("system", "Rules."),
        text("user", "hi"),
        {
            "role": "assistant",
            "parts": [{"type": "tool_call", "id": "c1", "name": "f", "arguments": {"a": 1}}],
        },
        {"role": "tool", "parts": [{"type": "tool_call_response", "id": "c1", "response": "done"}]},
    ]
    assert "output_tool_calls" not in p


def test_sequence_attribute_values_and_plain_system_instructions(tracer: Tracer, analytics: Recorder) -> None:
    attributes = {
        "gen_ai.system_instructions": "Plain rules.",
        "gen_ai.input.messages": (json.dumps(text("user", "hi")),),  # OTel stores sequences as tuples
    }
    [p] = run(tracer, analytics, [attributes])
    assert p["input_messages"] == [text("system", "Plain rules."), text("user", "hi")]


def test_media_parts_carry_no_bytes_and_unknown_parts_their_type_only(
    tracer: Tracer, analytics: Recorder
) -> None:
    parts = [
        {"type": "uri", "modality": "image", "uri": "https://x.test/a.png", "mime_type": "image/png"},
        {"type": "blob", "modality": "image", "mime_type": "image/png", "content": "BASE64BYTES"},
        {"type": "server_tool_call", "payload": "secret"},
    ]
    [p] = run(tracer, analytics, [{"gen_ai.input.messages": json.dumps([{"role": "user", "parts": parts}])}])
    assert p["input_messages"] == [
        {
            "role": "user",
            "parts": [
                {"type": "uri", "modality": "image", "uri": "https://x.test/a.png", "mime_type": "image/png"},
                {"type": "blob", "modality": "image", "mime_type": "image/png"},
                {"type": "server_tool_call"},
            ],
        }
    ]


def test_malformed_json_keeps_the_call(tracer: Tracer, analytics: Recorder) -> None:
    [p] = run(tracer, analytics, [{"gen_ai.input.messages": "{not json", "gen_ai.output.messages": "["}])
    assert p["call_index"] == 1
    assert "input_messages" not in p


def test_legacy_prompt_and_completion_attributes(tracer: Tracer, analytics: Recorder) -> None:
    attributes = {
        "gen_ai.prompt.0.role": "system",
        "gen_ai.prompt.0.content": "Be brief.",
        "gen_ai.prompt.1.role": "user",
        "gen_ai.prompt.1.content": "Where is order 1?",
        "gen_ai.prompt.2.role": "assistant",
        "gen_ai.prompt.2.tool_calls.0.id": "t1",
        "gen_ai.prompt.2.tool_calls.0.name": "lookup",
        "gen_ai.prompt.2.tool_calls.0.arguments": '{"id":"1"}',
        "gen_ai.prompt.3.role": "tool",
        "gen_ai.prompt.3.tool_call_id": "t1",
        "gen_ai.prompt.3.content": "shipped",
        "gen_ai.completion.0.role": "assistant",
        "gen_ai.completion.0.content": "It shipped.",
        "gen_ai.completion.0.tool_calls.0.name": "track",
        "gen_ai.completion.0.tool_calls.0.arguments": '{"id":"1"}',
    }
    [p] = run(tracer, analytics, [attributes])
    assert p["input_messages"] == [
        text("system", "Be brief."),
        text("user", "Where is order 1?"),
        {
            "role": "assistant",
            "parts": [{"type": "tool_call", "id": "t1", "name": "lookup", "arguments": {"id": "1"}}],
        },
        {"role": "tool", "parts": [{"type": "tool_call_response", "id": "t1", "response": "shipped"}]},
    ]
    assert p["output_text"] == "It shipped."
    assert p["output_tool_calls"] == [{"name": "track", "arguments": {"id": "1"}}]


def test_open_inference_attributes(tracer: Tracer, analytics: Recorder) -> None:
    attributes = {
        "gen_ai.operation.name": None,
        "openinference.span.kind": "LLM",
        "llm.input_messages.0.message.role": "system",
        "llm.input_messages.0.message.content": "Be brief.",
        "llm.input_messages.1.message.role": "user",
        "llm.input_messages.1.message.contents.0.message_content.type": "text",
        "llm.input_messages.1.message.contents.0.message_content.text": "Look at this",
        "llm.input_messages.1.message.contents.1.message_content.type": "image",
        "llm.input_messages.1.message.contents.1.message_content.image.image.url": "https://x.test/a.png",
        "llm.input_messages.2.message.role": "assistant",
        "llm.input_messages.2.message.tool_calls.0.tool_call.id": "t1",
        "llm.input_messages.2.message.tool_calls.0.tool_call.function.name": "lookup",
        "llm.input_messages.2.message.tool_calls.0.tool_call.function.arguments": '{"id":"1"}',
        "llm.input_messages.3.message.role": "tool",
        "llm.input_messages.3.message.tool_call_id": "t1",
        "llm.input_messages.3.message.content": '{"status":"shipped"}',
        "llm.output_messages.0.message.role": "assistant",
        "llm.output_messages.0.message.content": "It shipped.",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "track",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": '{"id":"1"}',
    }
    attributes = {k: v for k, v in attributes.items() if v is not None}
    rudderstack.ai.configure(analytics=analytics.client, capture_content=True, emit_llm_calls=True)
    with ai_interaction(user_id="u") as interaction:
        now = time.time_ns()
        s = tracer.start_span(
            "llm",
            attributes={
                "rudderstack.interaction_id": interaction.id,
                "gen_ai.request.model": "gpt-5",
                **attributes,
            },
            start_time=now,
        )
        s.end(end_time=now + MS)
    [p] = [e["properties"] for e in analytics.named("ai_llm_response_received")]
    assert p["input_messages"] == [
        text("system", "Be brief."),
        {
            "role": "user",
            "parts": [
                {"type": "text", "content": "Look at this"},
                {"type": "uri", "modality": "image", "uri": "https://x.test/a.png"},
            ],
        },
        {
            "role": "assistant",
            "parts": [{"type": "tool_call", "id": "t1", "name": "lookup", "arguments": {"id": "1"}}],
        },
        {
            "role": "tool",
            "parts": [{"type": "tool_call_response", "id": "t1", "response": '{"status":"shipped"}'}],
        },
    ]
    assert p["output_text"] == "It shipped."
    assert p["output_tool_calls"] == [{"name": "track", "arguments": {"id": "1"}}]


def test_capture_off_sends_call_index_only(tracer: Tracer, analytics: Recorder) -> None:
    [p] = run(tracer, analytics, [GEN_AI], capture=False)
    assert p["call_index"] == 1
    assert not [k for k in CONTENT_FIELDS if k in p]


def test_calls_are_numbered(tracer: Tracer, analytics: Recorder) -> None:
    ps = run(tracer, analytics, [GEN_AI, GEN_AI, GEN_AI])
    assert [p["call_index"] for p in ps] == [1, 2, 3]


def test_an_errored_span_keeps_its_input(tracer: Tracer, analytics: Recorder) -> None:
    attributes = {"gen_ai.input.messages": json.dumps([text("user", "hi")]), "error.type": "500"}
    [p] = run(tracer, analytics, [attributes], error=True)
    assert p["input_messages"] == [text("user", "hi")]
    assert "error_type" in p
    assert "output_text" not in p


def test_content_is_masked_once(tracer: Tracer, analytics: Recorder) -> None:
    attributes = {
        "gen_ai.input.messages": json.dumps([text("user", "mail me at jane@example.com")]),
        "gen_ai.output.messages": json.dumps([text("assistant", "sent to jane@example.com")]),
    }
    [p] = run(tracer, analytics, [attributes])
    body = json.dumps(p)
    assert "jane@example.com" not in body
    assert body.count("[email]") == 2


def test_nan_and_infinity_in_a_json_attribute_are_not_json() -> None:
    from rudderstack.ai.tracing._call_content import _parsed

    assert _parsed('{"a": NaN}') is None
    assert _parsed("[Infinity]") is None
    assert _parsed('{"a": 1}') == {"a": 1}
