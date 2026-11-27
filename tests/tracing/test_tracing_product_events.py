"""product_events=True: an open interaction's product events are built from its LLM-call and tool spans."""

from __future__ import annotations

import gc
import json
import time
import weakref
from collections.abc import Iterator
from contextvars import Context
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anthropic
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import Status, StatusCode, Tracer

import rudderstack.ai
from conftest import Recorder
from mock_server import MockServer
from rudderstack.ai import ai_interaction, register_price
from rudderstack.ai.anthropic import wrap_anthropic
from rudderstack.ai.tracing import create_span_processor, register_tracing

T0 = 1_760_000_000_000_000_000  # span times are wall-clock nanoseconds
MS = 1_000_000

CHAT = {
    "gen_ai.operation.name": "chat",
    "gen_ai.provider.name": "anthropic",
    "gen_ai.request.model": "claude-haiku-4-5",
    "gen_ai.response.model": "claude-haiku-4-5-20251001",
    "gen_ai.response.id": "msg_1",
    "gen_ai.usage.input_tokens": 120,
    "gen_ai.usage.output_tokens": 30,
    "gen_ai.usage.cache_read.input_tokens": 100,  # the semconv name current instrumentations use
    "gen_ai.response.finish_reasons": ("stop",),
}


@pytest.fixture
def tracer(analytics: Recorder) -> Iterator[Tracer]:
    provider = TracerProvider()
    provider.add_span_processor(create_span_processor(processor="simple", product_events=True))
    register_price("claude-haiku-4-5", input_per_mtok=1, output_per_mtok=5, cached_input_per_mtok=0.1)
    yield provider.get_tracer("t")
    provider.shutdown()


def span(
    tracer: Tracer,
    name: str,
    attributes: dict[str, Any],
    *,
    start: int = T0,
    end: int = T0 + 500 * MS,
    error: bool = False,
    exception: str | None = None,
) -> None:
    s = tracer.start_span(name, attributes=attributes, start_time=start)
    if exception:
        s.add_event("exception", {"exception.type": exception, "exception.message": "boom"})
    if error:
        s.set_status(Status(StatusCode.ERROR, "boom"))
    s.end(end_time=end)


def product(analytics: Recorder) -> list[tuple[str, str]]:
    """``(event, integration)`` of each product event, in order (spans are exported too)."""
    return [
        (e["event"], e["context"]["wrapperLibrary"]["integration"])
        for e in analytics.events
        if e["event"] != "ai_otel_span"
    ]


def answer(analytics: Recorder) -> dict[str, Any]:
    props: dict[str, Any] = analytics.one("ai_response_received")["properties"]
    return props


def test_a_chat_span_becomes_the_answer(analytics: Recorder, tracer: Tracer) -> None:
    with ai_interaction(user_id="u1", prompt_text="hi") as interaction:
        span(tracer, "chat claude-haiku-4-5", CHAT)
    props = answer(analytics)
    assert props["interaction_id"] == interaction.id
    assert props["primary_model"] == "claude-haiku-4-5"
    assert props["primary_provider"] == "anthropic"
    assert props["llm_call_count"] == 1
    assert (props["total_input_tokens"], props["total_output_tokens"]) == (120, 30)
    assert props["total_cached_input_tokens"] == 100
    assert props["total_cost_usd"] == pytest.approx((20 * 1 + 100 * 0.1 + 30 * 5) / 1e6)
    assert props["finish_reason"] == "stop"
    assert props["response_status"] == "success"
    assert "trace_id" not in props  # never set from a span unless link_trace_id is on
    assert "time_to_first_token_ms" not in props
    assert product(analytics) == [("ai_user_prompt_created", "tracing"), ("ai_response_received", "tracing")]


def test_an_agent_counts_its_model_calls_and_tools_but_not_its_own_span(
    analytics: Recorder, tracer: Tracer
) -> None:
    with ai_interaction():
        agent = tracer.start_span("invoke_agent", attributes={"gen_ai.operation.name": "invoke_agent"})
        span(
            tracer,
            "chat",
            {**CHAT, "gen_ai.response.id": "msg_1", "gen_ai.response.finish_reasons": ["tool_use"]},
        )
        tool = {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "weather"}
        span(tracer, "execute_tool weather", {**tool, "gen_ai.tool.call.id": "toolu_1"})
        span(tracer, "execute_tool weather", {**tool, "gen_ai.tool.call.id": "toolu_1"})  # same call: once
        span(tracer, "execute_tool clock", {**tool, "gen_ai.tool.call.id": "toolu_2"})
        span(tracer, "chat", {**CHAT, "gen_ai.response.id": "msg_2"})
        span(tracer, "embeddings", {"gen_ai.operation.name": "embeddings", "gen_ai.usage.input_tokens": 9})
        span(tracer, "GET /weather", {"http.request.method": "GET"})
        agent.end()
    props = answer(analytics)
    assert (props["llm_call_count"], props["tool_call_count"]) == (2, 2)
    assert props["total_input_tokens"] == 240
    assert props["finish_reason"] == "stop"


def test_a_rate_limited_call_fails_the_answer(analytics: Recorder, tracer: Tracer) -> None:
    failed = {k: v for k, v in CHAT.items() if not k.startswith(("gen_ai.usage", "gen_ai.response"))}
    with ai_interaction():
        span(tracer, "chat", {**failed, "error.type": "RateLimitError"}, error=True)
    props = answer(analytics)
    assert (props["response_status"], props["error_type"]) == ("error", "rate_limit")
    assert props["primary_model"] == "claude-haiku-4-5"
    assert "total_cost_usd" not in props  # a failed call carries no cost, not $0


@pytest.mark.parametrize(
    ("attributes", "exception", "error_type"),
    [
        ({"http.response.status_code": 429}, None, "rate_limit"),
        ({"error.type": "429"}, None, "rate_limit"),
        ({"error.type": "openai.APITimeoutError"}, None, "timeout"),
        ({"http.response.status_code": 504}, None, "timeout"),
        ({}, "anthropic.AuthenticationError", "auth_error"),
        ({}, "asyncio.CancelledError", "cancelled"),
        ({"error.type": "_OTHER"}, None, "api_error"),
        ({}, None, "api_error"),
    ],
)
def test_errors_use_the_existing_mapping(
    analytics: Recorder, tracer: Tracer, attributes: dict[str, Any], exception: str | None, error_type: str
) -> None:
    rudderstack.ai.configure(emit_llm_calls=True)
    with ai_interaction():
        span(tracer, "chat", {**CHAT, **attributes}, error=True, exception=exception)
    assert analytics.one("ai_llm_response_received")["properties"]["error_type"] == error_type


def test_a_cancelled_stream_is_a_cancelled_unpriced_answer(analytics: Recorder, tracer: Tracer) -> None:
    with ai_interaction():
        span(tracer, "chat", {**CHAT, "error.type": "CancelledError"}, error=True)
    props = answer(analytics)
    assert (props["response_status"], props["error_type"]) == ("cancelled", "cancelled")
    assert "total_cost_usd" not in props
    assert props["total_output_tokens"] == 30


def test_time_to_first_token_comes_from_the_streaming_span(analytics: Recorder, tracer: Tracer) -> None:
    with ai_interaction():
        now = time.time_ns()
        span(
            tracer,
            "chat",
            {**CHAT, "gen_ai.response.time_to_first_chunk": 0.25},
            start=now,
            end=now + 900 * MS,
        )
    props = answer(analytics)
    assert props["time_to_first_token_ms"] >= 250


def test_a_first_token_before_the_interaction_started_is_not_its_first_token(
    analytics: Recorder, tracer: Tracer
) -> None:
    with ai_interaction():
        early = time.time_ns() - 10_000 * MS
        span(
            tracer,
            "chat",
            {**CHAT, "gen_ai.response.time_to_first_chunk": 0.5},
            start=early,
            end=time.time_ns(),
        )
    assert "time_to_first_token_ms" not in answer(analytics)


def test_a_span_that_ends_after_its_interaction_is_ignored(analytics: Recorder, tracer: Tracer) -> None:
    with ai_interaction() as interaction:
        late = tracer.start_span("chat", attributes=CHAT)
    late.end()
    assert answer(analytics)["llm_call_count"] == 0
    assert interaction.ended


def test_a_tool_span_that_ends_after_its_interaction_is_ignored(
    analytics: Recorder, tracer: Tracer, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Any] = []
    monkeypatch.setattr(
        rudderstack.ai.Interaction, "record_tool_call", lambda *a, **k: calls.append(k), raising=True
    )
    with ai_interaction() as interaction:
        late = tracer.start_span("tool", attributes={"gen_ai.operation.name": "execute_tool"})
    assert interaction.ended
    late.end()
    assert calls == []


def test_spans_outside_an_interaction_or_naming_an_unknown_one_produce_nothing(
    analytics: Recorder, tracer: Tracer
) -> None:
    span(tracer, "chat", CHAT)
    span(tracer, "chat", {**CHAT, "rudderstack.interaction_id": "not-open"})
    assert product(analytics) == []


def test_product_events_are_off_by_default(analytics: Recorder) -> None:
    provider = TracerProvider()
    provider.add_span_processor(create_span_processor(processor="simple"))
    with ai_interaction():
        span(provider.get_tracer("t"), "chat", CHAT)
    provider.shutdown()
    assert answer(analytics)["llm_call_count"] == 0


def test_register_tracing_passes_product_events(analytics: Recorder) -> None:
    handle = register_tracing(set_global=False, processor="simple", product_events=True)
    with ai_interaction():
        span(handle.tracer_provider.get_tracer("t"), "chat", CHAT)
    handle.shutdown()
    assert answer(analytics)["llm_call_count"] == 1


@pytest.mark.parametrize("capture", [True, False])
def test_response_text_is_the_last_successful_spans_output(
    analytics: Recorder, tracer: Tracer, capture: bool
) -> None:
    def out(text: str) -> str:
        return json.dumps([{"role": "assistant", "parts": [{"type": "text", "content": text}]}])

    rudderstack.ai.configure(capture_content=capture)
    with ai_interaction():
        span(tracer, "chat", {**CHAT, "gen_ai.response.id": "a", "gen_ai.output.messages": out("first")})
        span(tracer, "chat", {**CHAT, "gen_ai.response.id": "b", "gen_ai.output.messages": out("final")})
        span(
            tracer,
            "chat",
            {**CHAT, "gen_ai.response.id": "c", "gen_ai.output.messages": out("x")},
            error=True,
        )
    props = answer(analytics)
    assert props.get("response_text") == ("final" if capture else None)


def test_an_explicit_response_text_wins(analytics: Recorder, tracer: Tracer) -> None:
    rudderstack.ai.configure(capture_content=True)
    out = json.dumps([{"role": "assistant", "parts": [{"type": "text", "content": "from span"}]}])
    with ai_interaction() as interaction:
        span(tracer, "chat", {**CHAT, "gen_ai.output.messages": out})
        interaction.end(response_text="from app")
    assert answer(analytics)["response_text"] == "from app"


def test_emit_llm_calls_sends_one_event_per_span(analytics: Recorder, tracer: Tracer) -> None:
    rudderstack.ai.configure(emit_llm_calls=True)
    with ai_interaction():
        span(tracer, "chat", {**CHAT, "gen_ai.response.id": "msg_1"})
        span(tracer, "chat", {**CHAT, "gen_ai.response.id": "msg_2"})
    calls = [e["properties"] for e in analytics.named("ai_llm_response_received")]
    assert [c["response_id"] for c in calls] == ["msg_1", "msg_2"]
    assert calls[0]["model"] == "claude-haiku-4-5"
    assert calls[0]["cached_input_tokens"] == 100
    assert {integration for _, integration in product(analytics)} == {"tracing"}


def test_openinference_llm_spans(analytics: Recorder, tracer: Tracer) -> None:
    rudderstack.ai.configure(capture_content=True)
    with ai_interaction():
        span(tracer, "ChatAnthropic", {"openinference.span.kind": "CHAIN"})
        span(
            tracer,
            "ChatAnthropic",
            {
                "openinference.span.kind": "LLM",
                "llm.provider": "anthropic",
                "llm.system": "anthropic",
                "llm.model_name": "claude-haiku-4-5",
                "llm.token_count.prompt": 50,
                "llm.token_count.completion": 10,
                "llm.token_count.prompt_details.cache_read": 40,
                "llm.output_messages.0.message.role": "assistant",
                "llm.output_messages.0.message.content": "Hello!",
            },
        )
        span(tracer, "get_weather", {"openinference.span.kind": "TOOL", "tool_call.id": "call_1"})
    props = answer(analytics)
    assert (props["primary_provider"], props["primary_model"]) == ("anthropic", "claude-haiku-4-5")
    assert (props["llm_call_count"], props["tool_call_count"]) == (1, 1)
    assert (props["total_input_tokens"], props["total_cached_input_tokens"]) == (50, 40)
    assert props["response_text"] == "Hello!"


def test_pre_semconv_openllmetry_spans(analytics: Recorder, tracer: Tracer) -> None:
    rudderstack.ai.configure(capture_content=True)
    with ai_interaction():
        span(
            tracer,
            "anthropic.chat",
            {
                "llm.request.type": "chat",
                "gen_ai.system": "Anthropic",
                "gen_ai.request.model": "claude-haiku-4-5",
                "gen_ai.usage.prompt_tokens": 20,
                "gen_ai.usage.completion_tokens": 5,
                "gen_ai.completion.0.content": "Hi",
            },
        )
        span(tracer, "anthropic.embed", {"llm.request.type": "embedding", "gen_ai.system": "Anthropic"})
    props = answer(analytics)
    assert (props["primary_provider"], props["llm_call_count"]) == ("anthropic", 1)
    assert (props["total_input_tokens"], props["total_output_tokens"]) == (20, 5)
    assert props["response_text"] == "Hi"


# --------------------------------------------------------------------------- double reporting


def test_a_wrapper_and_a_span_with_the_same_response_id_count_once(
    analytics: Recorder, tracer: Tracer
) -> None:
    rudderstack.ai.configure(emit_llm_calls=True)
    with ai_interaction() as interaction:
        interaction.record_call(
            provider="anthropic", model="claude-haiku-4-5", response_id="msg_1", input_tokens=1
        )
        span(tracer, "chat", {**CHAT, "gen_ai.response.id": "msg_1"})  # wrapper first
        span(tracer, "chat", {**CHAT, "gen_ai.response.id": "msg_2"})  # span first
        interaction.record_call(
            provider="anthropic", model="claude-haiku-4-5", response_id="msg_2", input_tokens=1
        )
    assert answer(analytics)["llm_call_count"] == 2
    assert len(analytics.named("ai_llm_response_received")) == 2


NO_ID = {k: v for k, v in CHAT.items() if k != "gen_ai.response.id"}


def test_a_wrapper_call_that_ended_inside_a_span_without_response_id_counts_once(
    analytics: Recorder, tracer: Tracer
) -> None:
    with ai_interaction() as interaction:
        start = time.time_ns() - 1
        interaction.record_call(provider="anthropic", model="claude-haiku-4-5", response_id="msg_1")
        span(tracer, "chat", NO_ID, start=start, end=time.time_ns() + 1)  # the same call: skipped
        span(tracer, "chat", {**NO_ID, "gen_ai.provider.name": "openai"}, start=start, end=time.time_ns() + 1)
        later = time.time_ns() + 1
        span(tracer, "chat", NO_ID, start=later, end=later + MS)  # a later call of its own
    assert answer(analytics)["llm_call_count"] == 3


def test_a_span_without_response_id_inside_a_later_reported_wrapper_call_counts_once(
    analytics: Recorder, tracer: Tracer
) -> None:
    # The usual order with an instrumented SDK under the wrapper's proxy: the span ends first.
    with ai_interaction() as interaction:
        started = time.time_ns() - 1
        span(tracer, "chat", NO_ID, start=started + 1, end=time.time_ns())
        interaction.record_call(
            provider="anthropic", model="claude-haiku-4-5", response_id="msg_1", started_ns=started
        )
    assert answer(analytics)["llm_call_count"] == 1


def test_each_call_is_matched_once_and_only_without_a_shared_response_id(
    analytics: Recorder, tracer: Tracer
) -> None:
    with ai_interaction() as interaction:
        started = time.time_ns() - 1
        span(tracer, "chat", NO_ID, start=started + 1, end=time.time_ns())
        span(tracer, "chat", NO_ID, start=started + 1, end=time.time_ns())  # a parallel call
        span(
            tracer, "chat", {**CHAT, "gen_ai.response.id": "msg_span"}, start=started + 1, end=time.time_ns()
        )
        interaction.record_call(
            provider="anthropic", model="claude-haiku-4-5", response_id="msg_wrapper", started_ns=started
        )
        interaction.record_call(
            provider="anthropic", model="claude-haiku-4-5", response_id="msg_other", started_ns=started
        )
    # The first wrapper call matches the first span; the second matches the other id-less span;
    # the span with its own response id never matches a wrapper call that has one too.
    assert answer(analytics)["llm_call_count"] == 3


def test_real_openllmetry_spans_with_and_without_the_wrapper(server: MockServer, analytics: Recorder) -> None:
    instrumentation = pytest.importorskip(
        "opentelemetry.instrumentation.anthropic", reason="example dependency: `uv sync --all-packages`"
    )
    AnthropicInstrumentor = instrumentation.AnthropicInstrumentor

    provider = TracerProvider()
    provider.add_span_processor(create_span_processor(processor="simple", product_events=True))
    instrumentor = AnthropicInstrumentor()
    instrumentor.instrument(tracer_provider=provider)
    rudderstack.ai.configure(emit_llm_calls=True)
    reply = {
        "id": "msg_real",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-4-5-20251001",
        "content": [{"type": "text", "text": "Hello"}],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 10,
            "output_tokens": 3,
            "cache_read_input_tokens": 40,
            "cache_creation_input_tokens": 0,
        },
    }
    server.script("messages", {"json": reply}, {"json": {**reply, "id": "msg_real_2"}})
    plain = anthropic.Anthropic(api_key="sk-test", base_url=server.url, max_retries=0)
    try:
        with ai_interaction():
            plain.messages.create(
                model="claude-haiku-4-5", max_tokens=8, messages=[{"role": "user", "content": "hi"}]
            )
        with ai_interaction():
            wrap_anthropic(plain).messages.create(
                model="claude-haiku-4-5", max_tokens=8, messages=[{"role": "user", "content": "hi"}]
            )
    finally:
        instrumentor.uninstrument()
        provider.shutdown()
    spans_only, wrapped = [e["properties"] for e in analytics.named("ai_response_received")]
    assert (spans_only["llm_call_count"], spans_only["total_tokens"]) == (1, 53)
    assert spans_only["total_cached_input_tokens"] == wrapped["total_cached_input_tokens"] == 40
    assert (spans_only["primary_provider"], spans_only["primary_model"]) == (
        "anthropic",
        "claude-haiku-4-5",
    )
    assert (wrapped["llm_call_count"], wrapped["total_tokens"]) == (1, 53)
    assert [e["properties"]["response_id"] for e in analytics.named("ai_llm_response_received")] == [
        "msg_real",
        "msg_real_2",
    ]
    # The wrapper starts first, so it keeps the integration tag on the wrapped interaction.
    assert [integration for _, integration in product(analytics)] == ["tracing"] * 3 + ["anthropic"] * 3


def test_real_openinference_spans_and_the_langchain_handler_count_once(
    server: MockServer, analytics: Recorder
) -> None:
    instrumentation = pytest.importorskip(
        "openinference.instrumentation.langchain", reason="example dependency: `uv sync --all-packages`"
    )
    chat_openai = pytest.importorskip("langchain_openai").ChatOpenAI
    from rudderstack.ai.langchain import RudderStackCallbackHandler

    provider = TracerProvider()
    provider.add_span_processor(create_span_processor(processor="simple", product_events=True))
    instrumentor = instrumentation.LangChainInstrumentor()
    instrumentor.instrument(tracer_provider=provider)
    rudderstack.ai.configure(emit_llm_calls=True)
    model = chat_openai(model="gpt-4o-mini", api_key="sk-test", base_url=f"{server.url}/v1", max_retries=0)
    try:
        with ai_interaction():
            model.invoke("hi")
        with ai_interaction():
            model.invoke("hi", config={"callbacks": [RudderStackCallbackHandler()]})
    finally:
        instrumentor.uninstrument()
        provider.shutdown()
    spans_only, handled = [e["properties"] for e in analytics.named("ai_response_received")]
    assert (spans_only["llm_call_count"], spans_only["primary_provider"]) == (1, "openai")
    assert spans_only["total_tokens"] > 0
    # OpenInference spans carry no response id: the handler reports first, inside the span's window.
    assert handled["llm_call_count"] == 1
    assert [
        e["properties"].get("response_id") is None for e in analytics.named("ai_llm_response_received")
    ] == [
        True,
        False,
    ]


# ------------------------------------------------------------------ tool_breakdown

GENAI_TOOL = {"gen_ai.operation.name": "execute_tool"}


def test_tool_spans_give_outcome_and_duration(analytics: Recorder, tracer: Tracer) -> None:
    rudderstack.ai.configure(tool_breakdown=True)
    with ai_interaction():
        span(tracer, "chat", CHAT)
        weather = {**GENAI_TOOL, "gen_ai.tool.name": "weather"}
        span(tracer, "t", {**weather, "gen_ai.tool.call.id": "c1"}, end=T0 + 200 * MS)
        span(tracer, "t", {**weather, "gen_ai.tool.call.id": "c1"}, end=T0 + 200 * MS)  # same call: once
        span(tracer, "t", {**weather, "gen_ai.tool.call.id": "c2"}, end=T0 + 50 * MS, error=True)
        span(tracer, "t", {**GENAI_TOOL, "gen_ai.tool.name": "clock"}, end=T0 + 7 * MS)  # no call ID
        span(tracer, "t", {"openinference.span.kind": "TOOL", "tool.name": "search"}, end=T0 + 3 * MS)
    props = answer(analytics)
    assert props["tool_call_count"] == 4
    assert props["tool_breakdown"] == [
        {
            "tool_name": "clock",
            "call_count": 1,
            "error_count": 0,
            "duration_ms": 7,
            "max_duration_ms": 7,
            "measured_count": 1,
        },
        {
            "tool_name": "search",
            "call_count": 1,
            "error_count": 0,
            "duration_ms": 3,
            "max_duration_ms": 3,
            "measured_count": 1,
        },
        {
            "tool_name": "weather",
            "call_count": 2,
            "error_count": 1,
            "error_types": {"api_error": 1},
            "duration_ms": 250,
            "max_duration_ms": 200,
            "measured_count": 2,
        },
    ]


def test_wrapper_and_span_of_one_tool_call_count_once(analytics: Recorder, tracer: Tracer) -> None:
    rudderstack.ai.configure(tool_breakdown=True)
    with ai_interaction() as interaction:
        interaction.record_tool_call(tool_call_ids=["toolu_1"], tool_names=["weather"])  # as a wrapper does
        span(tracer, "t", {**GENAI_TOOL, "gen_ai.tool.call.id": "toolu_1"}, end=T0 + 20 * MS)
    props = answer(analytics)
    assert props["tool_call_count"] == 1
    assert props["tool_breakdown"] == [
        {
            "tool_name": "weather",
            "call_count": 1,
            "error_count": 0,
            "duration_ms": 20,
            "max_duration_ms": 20,
            "measured_count": 1,
        }
    ]


@pytest.mark.parametrize("traceloop", [False, True])
def test_tool_spans_fire_declared_tool_events(analytics: Recorder, tracer: Tracer, traceloop: bool) -> None:
    rudderstack.ai.configure(
        event_rules={
            "tools": {
                "weather": {
                    "event": "weather_checked",
                    "properties": lambda a, r: {"city": a["city"], "r": r},
                }
            }
        }
    )
    with ai_interaction():
        attributes = {
            **GENAI_TOOL,
            "gen_ai.tool.name": "weather",
            "gen_ai.tool.call.arguments": json.dumps({"city": "Paris"}),
            "gen_ai.tool.call.result": "sunny",
        }
        if traceloop:
            attributes = {
                "traceloop.span.kind": "tool",
                "traceloop.entity.name": "weather",
                "traceloop.entity.input": json.dumps({"city": "Paris"}),
                "traceloop.entity.output": "sunny",
            }
        span(tracer, "t", {**attributes, "gen_ai.tool.call.id": "c1"}, end=T0 + 20 * MS)
        span(tracer, "t", attributes, end=T0 + 5 * MS, error=True)  # no call ID: keyed by the span
    first, second = (e["properties"] for e in analytics.named("weather_checked"))
    assert (first["tool_call_id"], first["tool_status"], first["tool_duration_ms"]) == ("c1", "success", 20)
    assert (first["city"], first["r"]) == ("Paris", "sunny")
    assert "tool_call_id" not in second and second["tool_status"] == "error"


def test_tool_only_interaction_reports_through_the_processor_client(analytics: Recorder) -> None:
    rudderstack.ai.configure(analytics=None, tool_breakdown=True)
    processor_client = type(analytics)(analytics.server)
    provider = TracerProvider()
    provider.add_span_processor(
        create_span_processor(processor="simple", product_events=True, analytics=processor_client)
    )
    try:
        with ai_interaction():
            span(
                provider.get_tracer("t"),
                "weather",
                {"traceloop.span.kind": "tool", "traceloop.entity.name": "weather"},
            )
    finally:
        provider.shutdown()
    assert processor_client.one("ai_response_received")["properties"]["tool_call_count"] == 1


@pytest.mark.parametrize(
    "usage",
    [
        '{"input_tokens":true,"output_tokens":false}',
        '{"input_tokens":NaN,"output_tokens":Infinity}',
        '{"input_tokens":42,"padding":NaN}',
        "[" * 2000 + "]" * 2000,
        '\ud800{"input_tokens":42}',
        {"input_tokens": 42},
    ],
)
def test_mirascope_invalid_usage_never_throws(usage: Any) -> None:
    from rudderstack.ai.tracing._product_events import call_fields

    fields = call_fields(
        SimpleNamespace(
            attributes={"mirascope.response.usage": usage},
            status=Status(StatusCode.UNSET),
            events=[],
        )
    )
    assert fields["input_tokens"] == fields["output_tokens"] == 0
    assert fields["usage_known"] is False


def test_spans_of_the_classifier_call_are_dropped(analytics: Recorder, tracer: Tracer) -> None:
    from rudderstack.ai._core import suppress_tracking

    with ai_interaction():
        with suppress_tracking():  # how the classifier runs its own model call
            span(tracer, "chat", CHAT)
    assert answer(analytics)["llm_call_count"] == 0
    assert [e["event"] for e in analytics.events] == ["ai_user_prompt_created", "ai_response_received"]


def test_suppression_is_decided_when_the_span_starts(analytics: Recorder, tracer: Tracer) -> None:
    from rudderstack.ai._core import suppress_tracking

    with ai_interaction(user_id="u1"):
        with suppress_tracking():
            classifier_span = tracer.start_span("chat", attributes=CHAT, start_time=T0)
        classifier_span.end(end_time=T0 + 500 * MS)  # ended outside the suppressed block
        user_span = tracer.start_span(
            "chat", attributes={**CHAT, "gen_ai.response.id": "msg_2"}, start_time=T0
        )
        with suppress_tracking():
            user_span.end(end_time=T0 + 500 * MS)  # ended inside one
    assert answer(analytics)["llm_call_count"] == 1
    assert [e["properties"]["gen_ai"]["response_model"] for e in analytics.named("ai_otel_span")] == [
        "claude-haiku-4-5-20251001"
    ]


def test_the_classifier_call_runs_with_instrumentation_suppressed(analytics: Recorder) -> None:
    utils = pytest.importorskip(
        "opentelemetry.instrumentation.utils", reason="example dependency: `uv sync --all-packages`"
    )
    is_instrumentation_enabled = utils.is_instrumentation_enabled

    seen: list[bool] = []

    def classify(turn: Any) -> dict[str, str]:
        seen.append(is_instrumentation_enabled())  # what OTel instrumentations check before tracing
        return {"intent": "x", "outcome": "resolved"}

    rudderstack.ai.configure(classifier={"classify": classify})
    with ai_interaction(prompt_text="hi") as interaction:
        interaction.end(response_text="hello")
    rudderstack.ai.flush()
    assert seen == [False]
    assert is_instrumentation_enabled()


def test_a_real_openllmetry_streamed_call_counts_once(server: MockServer, analytics: Recorder) -> None:
    instrumentation = pytest.importorskip(
        "opentelemetry.instrumentation.anthropic", reason="example dependency: `uv sync --all-packages`"
    )
    provider = TracerProvider()
    provider.add_span_processor(create_span_processor(processor="simple", product_events=True))
    instrumentor = instrumentation.AnthropicInstrumentor()
    instrumentor.instrument(tracer_provider=provider)
    plain = anthropic.Anthropic(api_key="sk-test", base_url=server.url, max_retries=0)
    try:
        with ai_interaction():
            stream = plain.messages.create(
                model="claude-haiku-4-5",
                max_tokens=8,
                stream=True,
                messages=[{"role": "user", "content": "hi"}],
            )
            for _ in stream:
                pass
        with ai_interaction():
            stream = wrap_anthropic(plain).messages.create(
                model="claude-haiku-4-5",
                max_tokens=8,
                stream=True,
                messages=[{"role": "user", "content": "hi"}],
            )
            for _ in stream:
                pass
    finally:
        instrumentor.uninstrument()
        provider.shutdown()
    spans_only, wrapped = [e["properties"] for e in analytics.named("ai_response_received")]
    assert spans_only["llm_call_count"] == wrapped["llm_call_count"] == 1
    # The wrapper's usage is authoritative when both report the call (the span counts one more token).
    assert (spans_only["total_tokens"], wrapped["total_tokens"]) == (62, 61)


@pytest.mark.parametrize("captured", [False, True])
def test_review_tool_span_result_presence(analytics, tracer, captured):
    rudderstack.ai.configure(event_rules={"tools": {"save": "saved"}})
    attributes = {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "save"}
    if captured:
        attributes["output.value"] = "null"
    with ai_interaction(user_id="u"):
        span(tracer, "save", attributes)
    props = analytics.one("saved")["properties"]
    assert props.get("result_size_bytes") == (4 if captured else None)


def test_review_product_span_resumes_paused_interaction(analytics, tracer):
    with ai_interaction(user_id="u") as interaction:
        interaction.pause()
        span(tracer, "chat", CHAT)
        assert not interaction.paused
    assert analytics.named("ai_response_received")[-1]["properties"]["llm_call_count"] == 1


def test_duplicate_span_of_a_reported_response_leaves_the_run_paused(analytics, tracer):
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="anthropic", model="m", response_id="r1", input_tokens=5)
        interaction.pause()
        late = tracer.start_span("chat")  # classified only at its end, when its response ID is known
        late.set_attributes({**CHAT, "gen_ai.response.id": "r1"})
        late.end()
        assert interaction.paused
    assert [e["properties"]["response_status"] for e in analytics.named("ai_response_received")] == ["paused"]


def test_review_late_classified_span_resumes_paused_interaction(analytics, tracer):
    with ai_interaction(user_id="u") as interaction:
        interaction.pause()
        http = tracer.start_span("http")  # never classified: must not resume the run
        http.end()
        assert interaction.paused
        late = tracer.start_span("chat")  # starts bare, gets its role afterwards
        late.set_attributes(CHAT)
        late.end()
        assert not interaction.paused
    assert analytics.named("ai_response_received")[-1]["properties"]["llm_call_count"] == 1


def test_span_naming_another_interaction_leaves_the_paused_run_paused(analytics, tracer):
    with ai_interaction(user_id="u") as interaction:
        interaction.pause()
        span(tracer, "chat", {**CHAT, "rudderstack.interaction_id": "someone-else"})  # named at start
        assert interaction.paused
        late = tracer.start_span("chat")  # names it only after the start
        late.set_attributes({**CHAT, "gen_ai.response.id": "msg_2", "rudderstack.interaction_id": "other"})
        late.end()
        assert interaction.paused
    assert [e["properties"]["response_status"] for e in analytics.named("ai_response_received")] == ["paused"]


def test_late_classified_router_span_of_a_reported_response_leaves_the_run_paused(analytics, tracer):
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="gpt-4o", response_id="r1", input_tokens=5)
        interaction.pause()
        late = tracer.start_span("chat")
        late.set_attributes(
            {
                **CHAT,
                "gen_ai.provider.name": "openrouter",
                "gen_ai.request.model": "openai/gpt-4o",
                "gen_ai.response.model": "openai/gpt-4o",
                "gen_ai.response.id": "r1",
            }
        )
        late.end()
        assert interaction.paused
    assert [e["properties"]["response_status"] for e in analytics.named("ai_response_received")] == ["paused"]


def test_review_pause_preserves_span_captured_output(analytics, tracer):
    rudderstack.ai.configure(capture_content=True)
    with ai_interaction(user_id="u") as interaction:
        span(tracer, "chat", {**CHAT, "output.value": "captured answer", "output.mime_type": "text/plain"})
        interaction.pause()
    assert analytics.one("ai_response_received")["properties"]["response_text"] == "captured answer"


def test_late_span_merged_into_a_pending_call_leaves_the_run_paused(analytics, tracer):
    # A call recorded while the pause is delivered waits in the paused run; its span is the same call.
    with ai_interaction(user_id="u") as interaction:
        send = interaction._send

        def deliver(event, props, timestamp=None):
            send(event, props, timestamp)
            if event == "ai_response_received" and props["response_status"] == "paused":
                interaction.record_call(
                    provider="anthropic",
                    model="claude-haiku-4-5",
                    input_tokens=5,
                    started_ns=T0,
                    ended_ns=T0 + 500 * MS,
                )

        interaction._send = deliver  # type: ignore[method-assign]
        interaction.pause()
        interaction._send = send  # type: ignore[method-assign]
        late = tracer.start_span("chat", start_time=T0)
        late.set_attributes({**CHAT, "gen_ai.response.id": "", "rudderstack.interaction_id": interaction.id})
        late.end(end_time=T0 + 500 * MS)
        assert interaction.paused
    segments = [e["properties"] for e in analytics.named("ai_response_received")]
    assert [p["response_status"] for p in segments] == ["paused"]
    assert interaction._call_count == 1  # merged, not counted twice


TOOL_OUTPUT_FIXTURE = json.loads(
    (Path(__file__).resolve().parents[2] / "spec/fixtures/tool-output-failure-v0.1.json").read_text()
)

TOOL_OUTPUT_FIXTURE["cases"] += [
    {
        # Tool spans decode their result for event rules, as before the convention; the check reads it.
        "name": "oversized object string",
        "output": '{"successful":false,"data":"' + "x" * 65_536 + '"}',
        "expected": {"error": True, "error_type": "api_error"},
    },
]


@pytest.mark.parametrize("case", TOOL_OUTPUT_FIXTURE["cases"], ids=lambda case: case["name"])
def test_tool_output_failure_fixture_from_spans(analytics, tracer, case):
    rudderstack.ai.configure(tool_breakdown=True, event_rules={"tools": {"lookup": "lookup_done"}})
    output = case["output"]
    with ai_interaction():
        span(
            tracer,
            "execute_tool lookup",
            {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "lookup",
                "gen_ai.tool.call.id": "call-1",
                "gen_ai.tool.call.result": output if isinstance(output, str) else json.dumps(output),
            },
            error=case.get("framework_failure", False),
        )
    expected = case["expected"]
    event = analytics.one("lookup_done")["properties"]
    assert event["tool_status"] == ("error" if expected["error"] else "success")
    assert event.get("error_type") == expected.get("error_type")
    props = answer(analytics)
    assert props["tool_call_count"] == 1
    entry = props["tool_breakdown"][0]
    assert entry["error_count"] == int(expected["error"])
    assert entry.get("error_types") == ({"api_error": 1} if expected["error"] else None)


def test_framework_tool_failure_precedes_output_and_counts_once(analytics, tracer):
    rudderstack.ai.configure(tool_breakdown=True, event_rules={"tools": {"lookup": "lookup_done"}})
    with ai_interaction() as interaction:
        # A wrapper and a tool span report the same call ID.
        interaction.record_tool_call(tool_call_ids=["call-1"], tool_names=["lookup"])
        span(
            tracer,
            "execute_tool lookup",
            {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "lookup",
                "gen_ai.tool.call.id": "call-1",
                "gen_ai.tool.call.result": '{"successful":false}',
            },
            error=True,
            exception="TimeoutError",
        )
    props = answer(analytics)
    assert props["tool_call_count"] == 1
    entry = props["tool_breakdown"][0]
    assert entry["error_count"] == 1
    assert entry["error_types"] == {"timeout": 1}
    assert analytics.one("lookup_done")["properties"]["tool_status"] == "error"


@pytest.mark.parametrize("ambient", ["none", "foreign"])
@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("owner_state", ["paused", "paused_before_start", "ended", "open"])
def test_named_span_keeps_its_tenant_when_interaction_id_is_reused(
    analytics: Recorder, make_client: Any, ambient: str, processor: str, emit_spans: bool, owner_state: str
) -> None:
    rudderstack.ai.configure(emit_spans=emit_spans, emit_llm_calls=True, capture_content=True)
    tenant_a, tenant_b = make_client(), make_client()
    provider = TracerProvider()
    span_processor = create_span_processor(analytics.client, processor=processor, product_events=True)
    provider.add_span_processor(span_processor)
    tracer = provider.get_tracer("tenant-isolation")
    owner = rudderstack.ai.start_interaction(
        interaction_id="shared",
        user_id="tenant-a",
        conversation_id="conversation-a",
        analytics=tenant_a.client,
    )
    if owner_state == "paused_before_start":
        owner.pause()

    def start() -> Any:
        assert (rudderstack.ai.current_interaction() is None) == (ambient == "none")
        return tracer.start_span(
            "private model",
            attributes={
                **CHAT,
                "rudderstack.interaction_id": "shared",
                "user.id": "tenant-a",
                "gen_ai.conversation.id": "conversation-a",
                "gen_ai.completion.0.content": "tenant-a private output",
            },
        )

    if ambient == "foreign":
        with rudderstack.ai.ai_interaction(user_id="foreign-user", analytics=analytics.client):
            pending = start()
    else:
        pending = Context().run(start)
    if owner_state == "paused":
        owner.pause()
    elif owner_state == "ended":
        owner.end()
    with rudderstack.ai.ai_interaction(
        interaction_id="shared",
        user_id="tenant-b",
        conversation_id="conversation-b",
        analytics=tenant_b.client,
    ):
        pending.end()
    owner.end()
    assert provider.force_flush()
    provider.shutdown()

    assert tenant_b.named("ai_llm_response_received") == [], tenant_b.events
    assert all(e["properties"]["llm_call_count"] == 0 for e in tenant_b.named("ai_response_received"))
    assert "tenant-a private output" not in json.dumps(tenant_b.events)
    calls = tenant_a.named("ai_llm_response_received")
    assert len(calls) == (0 if owner_state == "ended" else 1)
    if calls:
        assert calls[0]["userId"] == "tenant-a"
        assert calls[0]["properties"]["conversation_id"] == "conversation-a"
        assert any(
            e["properties"].get("response_text") == "tenant-a private output"
            for e in tenant_a.named("ai_response_received")
        )
    assert not span_processor._owners


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("first_ambient", ["none", "foreign"])
@pytest.mark.parametrize("followup_ambient", ["ambient", "detached"])
@pytest.mark.parametrize("replacement_paused", [False, True])
def test_resuming_pinned_owner_preserves_replacement_tenants_next_span(
    analytics: Recorder,
    make_client: Any,
    processor: str,
    emit_spans: bool,
    first_ambient: str,
    followup_ambient: str,
    replacement_paused: bool,
) -> None:
    rudderstack.ai.configure(emit_spans=emit_spans, emit_llm_calls=True, capture_content=True)
    tenant_a, tenant_b = make_client(), make_client()
    provider = TracerProvider()
    span_processor = create_span_processor(analytics.client, processor=processor, product_events=True)
    provider.add_span_processor(span_processor)
    tracer = provider.get_tracer("replacement-owner")
    owner = rudderstack.ai.start_interaction(
        interaction_id="shared", user_id="tenant-a", analytics=tenant_a.client
    )

    def start(output: str) -> Any:
        return tracer.start_span(
            "private model",
            attributes={
                **CHAT,
                "rudderstack.interaction_id": "shared",
                "gen_ai.completion.0.content": output,
            },
        )

    if first_ambient == "foreign":
        with ai_interaction(user_id="foreign", analytics=analytics.client):
            pending = start("A_PRIVATE")
    else:
        pending = Context().run(start, "A_PRIVATE")
    owner.pause()
    with ai_interaction(
        interaction_id="shared", user_id="tenant-b", analytics=tenant_b.client
    ) as replacement:
        if replacement_paused:
            replacement.pause()
        pending.end()
        registered_before_followup = rudderstack.ai._core.open_interaction("shared", include_paused=True)

        def finish_b() -> None:
            start("B_PRIVATE").end()

        if followup_ambient == "ambient":
            finish_b()
        else:
            Context().run(finish_b)
        registered_owner = rudderstack.ai._core.open_interaction("shared")
    owner.end()
    assert provider.force_flush()
    provider.shutdown()
    assert registered_before_followup is replacement
    assert registered_owner is (
        None if replacement_paused and followup_ambient == "detached" else replacement
    )
    assert not span_processor._owners
    for tenant, own_output, foreign_output in (
        (tenant_a, "A_PRIVATE", "B_PRIVATE"),
        (tenant_b, "B_PRIVATE", "A_PRIVATE"),
    ):
        assert foreign_output not in json.dumps(tenant.events)
        expected = tenant is tenant_a or followup_ambient == "ambient"
        assert len(tenant.named("ai_llm_response_received")) == int(expected)
        assert (
            any(
                e["properties"].get("response_text") == own_output
                for e in tenant.named("ai_response_received")
            )
            is expected
        )


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("owner_paused", [False, True])
@pytest.mark.parametrize("emit_spans", [False, True])
def test_matching_ambient_owner_wins_over_reused_id_lookup(
    analytics: Recorder, make_client: Any, processor: str, owner_paused: bool, emit_spans: bool
) -> None:
    rudderstack.ai.configure(emit_llm_calls=True, capture_content=True)
    tenant_a, tenant_b = make_client(), make_client()
    provider = TracerProvider()
    span_processor = create_span_processor(analytics.client, processor=processor, product_events=True)
    provider.add_span_processor(span_processor)
    rudderstack.ai.configure(emit_spans=emit_spans)
    tracer = provider.get_tracer("ambient-owner")
    with ai_interaction(interaction_id="shared", user_id="tenant-a", analytics=tenant_a.client) as owner:
        if owner_paused:
            owner.pause()
        replacement = rudderstack.ai.start_interaction(
            interaction_id="shared", user_id="tenant-b", analytics=tenant_b.client
        )
        span(tracer, "private model", {**CHAT, "gen_ai.completion.0.content": "A_PRIVATE"})
        span(
            tracer,
            "explicit private model",
            {
                **CHAT,
                "gen_ai.response.id": "msg_2",
                "rudderstack.interaction_id": "shared",
                "gen_ai.completion.0.content": "A_PRIVATE",
            },
            start=T0 + 1000 * MS,
            end=T0 + 1500 * MS,
        )
        registered_owner = rudderstack.ai._core.open_interaction("shared")
        replacement.end()
    assert provider.force_flush()
    provider.shutdown()
    assert registered_owner is replacement
    assert "A_PRIVATE" not in json.dumps(tenant_b.events)
    assert tenant_b.named("ai_llm_response_received") == []
    assert len(tenant_a.named("ai_llm_response_received")) == 2
    assert not span_processor._owners


@pytest.mark.parametrize("replacement_paused", [False, True])
def test_explicit_resume_preserves_replacement_owner(
    analytics: Recorder, make_client: Any, replacement_paused: bool
) -> None:
    owner = rudderstack.ai.start_interaction(interaction_id="shared", user_id="tenant-a")
    owner.pause()
    replacement = rudderstack.ai.start_interaction(
        interaction_id="shared", user_id="tenant-b", analytics=make_client().client
    )
    if replacement_paused:
        replacement.pause()
    owner.resume()
    registered_owner = rudderstack.ai._core.open_interaction("shared", include_paused=True)
    owner.end()
    registered_after_end = rudderstack.ai._core.open_interaction("shared", include_paused=True)
    replacement.end()
    assert registered_owner is replacement
    assert registered_after_end is replacement


@pytest.mark.parametrize("processor", ["simple", "batch"])
def test_named_span_owner_is_retained_until_end_even_past_map_limit(
    analytics: Recorder, make_client: Any, processor: str
) -> None:
    rudderstack.ai.configure(emit_llm_calls=True, capture_content=True, limits={"max_map_entries": 1})
    tenant_a, tenant_b = make_client(), make_client()
    provider = TracerProvider()
    span_processor = create_span_processor(analytics.client, processor=processor, product_events=True)
    provider.add_span_processor(span_processor)
    tracer = provider.get_tracer("owner-lifetime")
    owner = rudderstack.ai.start_interaction(
        interaction_id="shared", user_id="tenant-a", analytics=tenant_a.client
    )
    attributes = {**CHAT, "rudderstack.interaction_id": "shared", "user.id": "tenant-a"}
    first = tracer.start_span("first", attributes=attributes)
    second = tracer.start_span("second", attributes=attributes)
    reference = weakref.ref(owner)
    owner.end()
    del owner
    gc.collect()
    assert reference() is not None
    with rudderstack.ai.ai_interaction(
        interaction_id="shared", user_id="tenant-b", analytics=tenant_b.client
    ):
        first.end()
        gc.collect()
        assert reference() is not None
        second.end()
    gc.collect()
    assert reference() is None
    assert not span_processor._owners
    assert provider.force_flush()
    provider.shutdown()
    assert tenant_b.named("ai_llm_response_received") == []
    assert tenant_b.one("ai_response_received")["properties"]["llm_call_count"] == 0


@pytest.mark.parametrize("named_at_start", [False, True])
def test_only_span_without_start_id_resolves_late_ai_attributes(
    analytics: Recorder, named_at_start: bool
) -> None:
    rudderstack.ai.configure(emit_llm_calls=True, capture_content=True)
    provider = TracerProvider()
    span_processor = create_span_processor(analytics.client, processor="simple", product_events=True)
    provider.add_span_processor(span_processor)
    attributes = {"rudderstack.interaction_id": "late-owner"} if named_at_start else {}
    pending = provider.get_tracer("late-owner").start_span("late model", attributes=attributes)
    assert bool(span_processor._owners) is named_at_start
    with ai_interaction(interaction_id="late-owner", user_id="late-user"):
        pending.set_attributes(
            {**CHAT, "rudderstack.interaction_id": "late-owner", "gen_ai.completion.0.content": "late answer"}
        )
        pending.end()
    assert provider.force_flush()
    provider.shutdown()
    assert answer(analytics)["llm_call_count"] == int(not named_at_start)
    if named_at_start:
        assert not analytics.named("ai_llm_response_received")
        assert "late answer" not in json.dumps(analytics.named("ai_response_received"))
    else:
        assert analytics.one("ai_llm_response_received")["userId"] == "late-user"
        assert answer(analytics)["response_text"] == "late answer"
    assert not span_processor._owners


def test_pinned_span_cannot_redirect_to_a_late_interaction_id(analytics: Recorder, tracer: Tracer) -> None:
    owner = rudderstack.ai.start_interaction(interaction_id="original", user_id="original-user")
    pending = tracer.start_span("chat", attributes={**CHAT, "rudderstack.interaction_id": owner.id})
    with ai_interaction(interaction_id="redirected", user_id="other-user"):
        pending.set_attribute("rudderstack.interaction_id", "redirected")
        pending.end()
    owner.end()
    assert analytics.named("ai_llm_response_received") == []
    assert all(e["properties"]["llm_call_count"] == 0 for e in analytics.named("ai_response_received"))


@pytest.mark.parametrize("scopes", ["join", "child"])
@pytest.mark.parametrize("emit_spans", [False, True])
async def test_an_agents_runs_model_span_in_a_join_counts_once_where_the_run_owns_it(
    analytics: Recorder, make_client: Any, tracer: Tracer, emit_spans: bool, scopes: str
) -> None:
    """An instrumented model call of a tracked OpenAI Agents run: the OTel span joins the run's own
    report (a join entered in the model never takes it; an interaction activated there does)."""
    pytest.importorskip("agents")
    from agents import Agent, Model, ModelResponse, set_trace_processors, set_tracing_disabled
    from agents.usage import Usage
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    from rudderstack.ai.openai_agents import register_openai_agents_tracing, tracked_run

    rudderstack.ai.configure(emit_spans=emit_spans, emit_llm_calls=True)
    set_tracing_disabled(False)
    set_trace_processors([register_openai_agents_tracing()])
    outer = rudderstack.ai.start_interaction(user_id="outer", capture_content=False)
    other = make_client()
    target = rudderstack.ai.start_interaction(user_id="other", capture_content=True, analytics=other.client)

    class InstrumentedModel(Model):
        async def get_response(self, *args: Any, **kwargs: Any) -> Any:
            scope = rudderstack.ai.join_interaction(target.id) if scopes == "join" else target.activate()
            with scope:
                span(
                    tracer,
                    "chat gpt-test",
                    {
                        **CHAT,
                        "gen_ai.provider.name": "openai",
                        "gen_ai.response.id": "resp-1",
                        "gen_ai.request.model": "gpt-test",
                        "gen_ai.response.model": "gpt-test",
                    },
                    start=time.time_ns(),
                    end=time.time_ns() + MS,
                )
            text = ResponseOutputText(annotations=[], text="done", type="output_text", logprobs=[])
            return ModelResponse(
                output=[
                    ResponseOutputMessage(
                        id="msg", content=[text], role="assistant", status="completed", type="message"
                    )
                ],
                usage=Usage(requests=1, input_tokens=120, output_tokens=30, total_tokens=150),
                response_id="resp-1",
            )

        async def stream_response(self, *args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError
            yield

    try:
        await tracked_run(
            Agent(name="outer-agent", model=InstrumentedModel()), "private", tracking={"interaction": outer}
        )
    finally:
        set_trace_processors([])
    outer.end()
    target.end()
    owner, owner_client = (outer, analytics) if scopes == "join" else (target, other)
    counts = {
        interaction.id: sum(
            e["properties"]["llm_call_count"]
            for e in recorder.named("ai_response_received")
            if e["properties"]["interaction_id"] == interaction.id
        )
        for interaction, recorder in ((outer, analytics), (target, other))
    }
    assert counts == {outer.id: int(owner is outer), target.id: int(owner is target)}
    assert len(owner_client.named("ai_llm_response_received")) == 1
