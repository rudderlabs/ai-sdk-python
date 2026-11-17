"""An SDK span that replaced or covered an OTel span sheds rather than drops for size (SDK-6799 part 3)."""

from __future__ import annotations

import json
import time
from datetime import datetime
from types import SimpleNamespace
from typing import Any

import pytest
from opentelemetry.sdk.trace import TracerProvider

import rudderstack.ai as ai
from mock_server import _sse
from rudderstack.ai._span import (
    activate,
    begin_integration,
    begin_wrapper,
    finish_integration,
    finish_wrapper,
)
from rudderstack.ai.tracing import create_span_processor

MODEL = {"gen_ai.operation.name": "chat", "gen_ai.provider.name": "openai"}


def processor(analytics: Any) -> tuple[TracerProvider, Any]:
    provider = TracerProvider()
    provider.add_span_processor(create_span_processor(analytics.client, processor="simple"))
    return provider, provider.get_tracer("budget")


def one_span(analytics: Any, provider: TracerProvider) -> dict[str, Any]:
    assert provider.force_flush()
    [event] = analytics.named("ai_otel_span")
    assert len(json.dumps(event["properties"]).encode()) <= 32_000
    return dict(event)


def at(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def around(tracer: Any, inner: bool, work: Any) -> None:
    """``work`` inside an outer OTel model span (replaced), or with an inner one inside it (covered)."""
    if inner:
        work(lambda: tracer.start_span("inner", attributes=MODEL).end())
    else:
        with tracer.start_as_current_span("outer", attributes=MODEL):
            work(lambda: None)


@pytest.mark.parametrize("inner", [False, True])
def test_sheds_an_oversized_streamed_completion(analytics: Any, server: Any, inner: bool) -> None:
    import openai

    from rudderstack.ai.openai import wrap_openai

    ai.configure(emit_spans=True, capture_content=True)
    provider, tracer = processor(analytics)
    model = "response" * 10_000
    chunks = [
        {
            "id": "r",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": None}],
        },
        {
            "id": "r",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        },
    ]
    server.script("chat", {"sse": _sse([(None, c) for c in chunks] + [(None, "[DONE]")])})
    real = openai.OpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0)

    def create(**kwargs: Any) -> Any:
        if inner:
            tracer.start_span("inner", attributes=MODEL).end()
        return real.chat.completions.create(**kwargs)

    client = wrap_openai(SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    with ai.ai_interaction(user_id="u"):
        if inner:
            stream = client.chat.completions.create(model="m", messages=[], stream=True)
        else:
            with tracer.start_as_current_span("outer", attributes=MODEL):
                stream = client.chat.completions.create(model="m", messages=[], stream=True)
        # Outer: completion arrives after the replaced OTel span has ended.
        assert len(list(stream)) == 2
    event = one_span(analytics, provider)
    assert (event["properties"]["truncated"], event["properties"]["status_code"]) == (True, "ok")
    assert {"operation_name": "chat", "request_model": "m"}.items() <= event["properties"]["gen_ai"].items()
    provider.shutdown()


@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize("inner", [False, True])
@pytest.mark.parametrize("provider_name", ["openai", "anthropic", "google.genai", "aws.bedrock"])
def test_sheds_completion_enrichment(analytics: Any, provider_name: str, inner: bool, failed: bool) -> None:
    ai.configure(emit_spans=True, capture_content=True)
    provider, tracer = processor(analytics)

    def work(nested: Any) -> None:
        interaction = ai.current_interaction()
        handle = begin_wrapper(interaction, time.time_ns(), provider=provider_name, model="m")
        with activate(handle):
            nested()
        handle.finished_ns = handle.started_ns + 5_000_000_000
        finish_wrapper(
            handle,
            interaction,
            {
                "provider": provider_name,
                "requested_model": "request" * 10_000,
                "model": "response" * 10_000,
                "response_id": "id" * 20_000,
                "input_tokens": 2,
                "output_tokens": 1,
                "finish_reason": "reason" * 10_000,
                **({"error_type": "cancelled"} if failed else {}),
            },
            {"output_text": "ok", "output_tool_calls": [{"name": "tool", "arguments": ["argument"] * 1_000}]},
        )

    with ai.ai_interaction(user_id="u"):
        around(tracer, inner, work)
    event = one_span(analytics, provider)
    properties = event["properties"]
    assert (properties["truncated"], properties["status_code"]) == (True, "error" if failed else "ok")
    assert at(event["timestamp"]) == at(properties["end_time"])
    expected = {"operation_name": "chat", "provider_name": provider_name, "request_model": "m"}
    assert expected.items() <= properties["gen_ai"].items()
    provider.shutdown()


@pytest.mark.parametrize("suppress", [False, True])
def test_keeps_ordinary_oversized_integration_delivery(analytics: Any, suppress: bool) -> None:
    ai.configure(emit_spans=True, capture_content=True)
    provider, tracer = processor(analytics)
    with ai.ai_interaction(user_id="u") as interaction:
        handle = begin_integration(interaction, "integration", "chat", None, MODEL)
        with activate(handle):
            if suppress:
                tracer.start_span("inner", attributes=MODEL).end()
        assert handle is not None
        handle.set_attributes(
            {
                "gen_ai.response.model": "response" * 10_000,
                "gen_ai.input.messages": ["input"] * 1_000,
                "custom.enrichment": [123] * 10_000,
            }
        )
        finish_integration(handle, RuntimeError("provider failed"))
    assert provider.force_flush()
    events = analytics.named("ai_otel_span")
    assert len(events) == (1 if suppress else 0)
    if suppress:
        properties = one_span(analytics, provider)["properties"]
        assert (properties["truncated"], properties["status_code"]) == (True, "error")
        assert {"operation_name": "chat", "provider_name": "openai"}.items() <= properties["gen_ai"].items()
    provider.shutdown()


@pytest.mark.parametrize("inner", [False, True])
def test_completion_timestamp_after_mandatory_enrichment(analytics: Any, inner: bool) -> None:
    ai.configure(emit_spans=True)
    provider, tracer = processor(analytics)

    def work(nested: Any) -> None:
        start = time.time_ns()
        handle = begin_integration(
            ai.current_interaction(),
            "integration",
            "chat",
            None,
            {**MODEL, "gen_ai.request.model": "m"},
            start,
        )
        assert handle is not None
        with activate(handle):
            nested()
        handle.set_attributes({"gen_ai.request.model": "m" * 40_000})
        finish_integration(handle, ended_ns=start + 5_000_000_000)

    with ai.ai_interaction(user_id="u"):
        around(tracer, inner, work)
    event = one_span(analytics, provider)
    assert at(event["timestamp"]) == at(event["properties"]["end_time"])
    assert event["properties"]["gen_ai"]["request_model"] == "m"
    provider.shutdown()


# Python measures its client's own serialisation: it admits a smaller context than Node at the boundary.
@pytest.mark.parametrize("size", [29_950, 30_000, 30_300])
@pytest.mark.parametrize("inner", [False, True])
@pytest.mark.parametrize("kind", ["wrapper", "integration"])
def test_destination_boundary(analytics: Any, kind: str, inner: bool, size: int) -> None:
    from rudderstack.ai.openai import wrap_openai

    ai.configure(emit_spans=True)
    provider, tracer = processor(analytics)
    called: list[int] = []

    def nested() -> None:
        called.append(1)
        if inner:
            tracer.start_span("inner", attributes=MODEL).end()

    def create(**kwargs: Any) -> Any:
        nested()
        return {
            "id": "r",
            "model": "m",
            "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}
            ],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1},
        }

    def call(interaction: Any) -> None:
        if kind == "wrapper":
            client = wrap_openai(
                SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
            )
            client.chat.completions.create(model="m", messages=[])
            return
        handle = begin_integration(interaction, "integration model", "chat")
        assert handle is not None
        with activate(handle):
            nested()
        handle.set_attributes(
            {
                "gen_ai.provider.name": "openai",
                "gen_ai.request.model": "m",
                "gen_ai.response.model": "m",
                "gen_ai.response.id": "r",
                "gen_ai.usage.input_tokens": 2,
                "gen_ai.usage.output_tokens": 1,
            }
        )
        finish_integration(handle)

    with ai.ai_interaction(user_id="u", context={"traits": {"blob": "a" * size}}) as interaction:
        if inner:
            call(interaction)
        else:
            with tracer.start_as_current_span("outer", attributes=MODEL):
                call(interaction)
    assert called == [1]
    properties = one_span(analytics, provider)["properties"]
    if size == 30_300:
        assert properties["span_name"] == ("inner" if inner else "outer")
        provider.shutdown()
        return
    assert properties["span_name"] == ("chat m" if kind == "wrapper" else "integration model")
    assert properties["truncated"] is True
    assert properties["gen_ai"]["operation_name"] == "chat"
    otlp = properties["otlp"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    assert (otlp["traceId"], otlp["spanId"]) == (properties["trace_id"], properties["span_id"])
    assert (otlp["status"]["code"], properties["status_code"]) == (1, "ok")
    assert int(otlp["endTimeUnixNano"]) >= int(otlp["startTimeUnixNano"])
    assert {"interaction_id", "start_time", "end_time", "duration_ms"} <= properties.keys()
    if kind == "wrapper":
        assert {"provider_name": "openai", "request_model": "m"}.items() <= properties["gen_ai"].items()
    provider.shutdown()
