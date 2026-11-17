"""SDK span delivery budget: admission core and shedding (SDK-6799 part 3, FIXTURE-FORMAT.md)."""

from __future__ import annotations

import copy
from typing import Any

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import SpanContext, SpanKind, Status, StatusCode, TraceFlags

from rudderstack.ai._capture import SpanKinds
from rudderstack.ai._span_budget import SPAN_COMPLETION_RESERVE_BYTES
from rudderstack.ai._span_event import MIN_TRUNCATED_VALUE_BYTES, TRUNCATION_SUFFIX, message_size
from rudderstack.ai._span_normalized import span_delivery_core, span_message

TRACE_ID, SPAN_ID, PARENT_ID = 0x0AF7651916CD43DD8448EB211C80319C, 0xB7AD6B7169203331, 0xB7AD6B7169203332
ATTRIBUTES: dict[str, Any] = {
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


def span(
    attributes: dict[str, Any] | None = None,
    *,
    name: str = "chat model",
    trace_id: int = TRACE_ID,
    span_id: int = SPAN_ID,
    end_time: int = 1_760_000_001_623_999_999,
) -> ReadableSpan:
    return ReadableSpan(
        name=name,
        context=SpanContext(trace_id, span_id, False, TraceFlags(1)),
        parent=SpanContext(trace_id, PARENT_ID, False, TraceFlags(1)),
        resource=Resource({}),
        attributes=attributes if attributes is not None else ATTRIBUTES,
        kind=SpanKind.CLIENT,
        status=Status(StatusCode.ERROR, "provider error"),
        start_time=1_760_000_000_123_456_789,
        end_time=end_time,
    )


def otlp_span(message: dict[str, Any]) -> dict[str, Any]:
    return message["properties"]["otlp"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]


def test_measures_the_admitted_core_including_identity_context_and_completion_reserve() -> None:
    core = span_delivery_core(span(), track_context={"blob": ""}, **OPTIONS)
    assert core is not None
    remaining = 32_000 - message_size(core) - SPAN_COMPLETION_RESERVE_BYTES
    at_limit = {**OPTIONS, "track_context": {"blob": "a" * remaining}}
    assert span_delivery_core(span(), **at_limit) is not None
    too_large = {**OPTIONS, "track_context": {"blob": "a" * (remaining + 1)}}
    assert span_delivery_core(span(), **too_large) is None
    assert span_message(span(), **too_large) is None


def test_retains_the_truncation_floor_in_nested_attribute_values() -> None:
    minimum = "a" * MIN_TRUNCATED_VALUE_BYTES + TRUNCATION_SUFFIX
    attributes = {**ATTRIBUTES, "custom": ["a" * 4_000]}
    original = copy.deepcopy(attributes)
    floor = span_message(span({**ATTRIBUTES, "custom": [minimum]}), **OPTIONS)
    assert floor is not None
    # Non-suppressing delivery still retains the value floor and every optional key.
    delivered = span_message(span(attributes), max_event_bytes=message_size(floor), **OPTIONS)
    assert delivered is not None
    assert delivered["properties"]["truncated"] is True
    assert minimum in str(delivered["properties"]["otlp"])
    assert dict(span(attributes).attributes or {}) == original


def test_cannot_shorten_the_genai_summary_even_when_its_source_attribute_can_be_truncated() -> None:
    oversized = span({**ATTRIBUTES, "gen_ai.request.model": "m" * 33_000})
    assert span_delivery_core(oversized, **OPTIONS) is None
    assert span_message(oversized, **OPTIONS) is None


def test_sheds_content_before_other_optional_attributes_largest_first_retaining_the_core() -> None:
    delivery_core = span_delivery_core(span(), **OPTIONS)
    assert delivery_core is not None
    enriched = {
        **ATTRIBUTES,
        "gen_ai.input.messages": ["input"] * 100,
        "gen_ai.output.messages": ["output"] * 100,
        "gen_ai.tool.call.arguments": ["argument"] * 100,
        "largest": [123] * 100,
        "smaller": [123] * 10,
        "tiny": 1,
    }
    without_large = span_message(span({**ATTRIBUTES, "smaller": [123] * 10, "tiny": 1}), **OPTIONS)
    assert without_large is not None
    max_event_bytes = message_size(without_large)
    message = span_message(
        span(enriched), delivery_core=delivery_core, max_event_bytes=max_event_bytes, **OPTIONS
    )
    assert message is not None
    assert message_size(message) <= max_event_bytes
    assert message["properties"]["truncated"] is True
    assert {"operation_name": "chat", "provider_name": "openai", "request_model": "model"}.items() <= message[
        "properties"
    ]["gen_ai"].items()
    keys = [a["key"] for a in otlp_span(message)["attributes"]]
    for shed in ("gen_ai.input.messages", "gen_ai.output.messages", "gen_ai.tool.call.arguments", "largest"):
        assert shed not in keys
    assert "smaller" in keys
    assert "tiny" in keys
    assert len(enriched["largest"]) == 100


def test_falls_back_to_admitted_request_values_when_enrichment_grows_the_mandatory_fields() -> None:
    delivery_core = span_delivery_core(span(), **OPTIONS)
    enriched = span({**ATTRIBUTES, "gen_ai.request.model": "m" * 40_000}, name="enriched" * 10_000)
    message = span_message(enriched, delivery_core=delivery_core, **OPTIONS)
    assert message is not None
    assert message_size(message) <= 32_000
    assert message["properties"]["truncated"] is True
    assert message["properties"]["span_name"] == "chat model"
    assert message["properties"]["gen_ai"]["request_model"] == "model"


def test_still_drops_an_oversized_non_suppressing_span_after_ordinary_truncation() -> None:
    assert span_message(span({**ATTRIBUTES, "gen_ai.response.model": "m" * 40_000}), **OPTIONS) is None


def test_keeps_the_message_id_and_timestamp_of_the_final_span_during_core_fallback() -> None:
    delivery_core = span_delivery_core(span(), **OPTIONS)
    trace_id, span_id = 0x1234567890ABCDEF1234567890ABCDEF, 0x1234567890ABCDEF
    enriched = span(
        {**ATTRIBUTES, "gen_ai.request.model": "m" * 40_000},
        trace_id=trace_id,
        span_id=span_id,
        end_time=1_760_000_005_000_000_000,
    )
    message = span_message(enriched, delivery_core=delivery_core, **OPTIONS)
    assert message is not None
    assert message_size(message) <= 32_000
    properties = message["properties"]
    assert (properties["truncated"], properties["trace_id"], properties["span_id"]) == (
        True,
        f"{trace_id:032x}",
        f"{span_id:016x}",
    )
    assert message["messageId"] == f"{trace_id:032x}-{span_id:016x}"
    assert message["timestamp"] == properties["end_time"] == "2025-10-09T08:53:25.000Z"


def test_sheds_equal_size_optional_attributes_in_utf8_key_order_regardless_of_insertion_order() -> None:
    delivery_core = span_delivery_core(span(), **OPTIONS)
    remaining = span_message(span({**ATTRIBUTES, "optional.b": [7] * 100}), **OPTIONS)
    assert remaining is not None
    remaining["properties"]["truncated"] = True
    remaining["properties"].pop("status_message", None)
    otlp_span(remaining)["status"].pop("message", None)
    max_event_bytes = message_size(remaining)
    for keys in (["optional.b", "optional.a"], ["optional.a", "optional.b"]):
        attributes = {**ATTRIBUTES, **{key: [7] * 100 for key in keys}}
        message = span_message(
            span(attributes), delivery_core=delivery_core, max_event_bytes=max_event_bytes, **OPTIONS
        )
        assert message == remaining
