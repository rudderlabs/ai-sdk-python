"""SDK span eligibility measures the whole message delivery would send (SDK-6799 part 3)."""

from __future__ import annotations

import copy
from typing import Any

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import SpanContext, Status, StatusCode, TraceFlags

from rudderstack.ai._capture import SpanKinds
from rudderstack.ai._span_event import MIN_TRUNCATED_VALUE_BYTES, TRUNCATION_SUFFIX, message_size
from rudderstack.ai._span_normalized import span_message, span_message_fits

ATTRIBUTES = {
    "gen_ai.operation.name": "chat",
    "gen_ai.provider.name": "openai",
    "gen_ai.request.model": "model",
    "gen_ai.response.model": "model-v2",
    "gen_ai.usage.input_tokens": 100,
    "gen_ai.usage.output_tokens": 200,
    "rudderstack.interaction_id": "interaction",
    "gen_ai.conversation.id": "conversation",
}
OPTIONS: dict[str, Any] = {
    "capture_content": SpanKinds(messages=True, tool_calls=True),
    "content_masked": True,
    "identity": {"user_id": "u", "anonymous_id": "a"},
    "sdk_identity": True,
}


def span(attributes: dict[str, Any] | None = None) -> ReadableSpan:
    trace_id, span_id = 0x0AF7651916CD43DD8448EB211C80319C, 0xB7AD6B7169203331
    return ReadableSpan(
        name="chat model",
        context=SpanContext(trace_id, span_id, False, TraceFlags(1)),
        parent=SpanContext(trace_id, 0xB7AD6B7169203332, False, TraceFlags(1)),
        resource=Resource({}),
        attributes=attributes if attributes is not None else ATTRIBUTES,
        status=Status(StatusCode.ERROR, "provider error"),
        start_time=1_760_000_000_123_456_789,
        end_time=1_760_000_001_623_999_999,
    )


def test_includes_the_full_sdk_envelope_and_accepts_context_exactly_at_the_byte_limit() -> None:
    empty = span_message(span(), track_context={"blob": ""}, **OPTIONS)
    assert empty is not None
    remaining = 32_000 - message_size(empty)
    at_limit = {**OPTIONS, "track_context": {"blob": "a" * remaining}}
    message = span_message(span(), **at_limit)
    assert message is not None
    assert message_size(message) == 32_000
    assert span_message_fits(span(), **at_limit)
    too_large = {**OPTIONS, "track_context": {"blob": "a" * (remaining + 1)}}
    assert not span_message_fits(span(), **too_large)
    assert span_message(span(), **too_large) is None


def test_retains_the_truncation_floor_in_nested_attribute_values() -> None:
    minimum = "a" * MIN_TRUNCATED_VALUE_BYTES + TRUNCATION_SUFFIX
    attributes = {**ATTRIBUTES, "custom": ["a" * 4_000]}
    original = copy.deepcopy(attributes)
    floor = span_message(span({**ATTRIBUTES, "custom": [minimum]}), **OPTIONS)
    assert floor is not None
    # Delivery sets ``truncated`` once it shortens a value: one byte under the untruncated floor.
    budget = message_size(floor) - 1
    for limit in (budget - 1, budget, budget + 1):
        delivered = span_message(span(attributes), max_event_bytes=limit, **OPTIONS)
        assert span_message_fits(span(attributes), max_event_bytes=limit, **OPTIONS) is (
            delivered is not None
        )
    assert not span_message_fits(span(attributes), max_event_bytes=budget - 1, **OPTIONS)
    delivered = span_message(span(attributes), max_event_bytes=budget, **OPTIONS)
    assert delivered is not None
    assert delivered["properties"]["truncated"] is True
    assert minimum in str(delivered["properties"]["otlp"])
    assert dict(span(attributes).attributes or {}) == original


def test_cannot_shorten_the_genai_summary_even_when_its_source_attribute_can_be_truncated() -> None:
    oversized = span({**ATTRIBUTES, "gen_ai.request.model": "m" * 33_000})
    assert not span_message_fits(oversized, **OPTIONS)
    assert span_message(oversized, **OPTIONS) is None
