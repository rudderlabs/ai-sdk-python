"""Plain span-processor setup must never bill a failed wrapper's statusless usage twin."""

import time

import httpx
import openai
import pytest
from opentelemetry.sdk.trace import TracerProvider

from rudderstack.ai import configure, register_price, start_interaction
from rudderstack.ai.openai import wrap_openai
from rudderstack.ai.tracing import create_span_processor


@pytest.mark.parametrize("error", ["api_error", "timeout", "rate_limit", "cancelled"])
@pytest.mark.parametrize("span_first", [False, True])
@pytest.mark.parametrize("explicit", [None, "wrapper", "span"])
@pytest.mark.parametrize("spans", [False, True])
@pytest.mark.parametrize("wrapper_usage", [False, True])
def test_failed_twin_keeps_only_provider_amounts(
    analytics, error, span_first, explicit, spans, wrapper_usage
):
    configure(emit_llm_calls=True, emit_spans=spans, credits=lambda _: 7)
    register_price("gpt-4o", input_per_mtok=1_000_000, output_per_mtok=0)
    provider = TracerProvider()
    provider.add_span_processor(create_span_processor(processor="simple", product_events=True))
    tracer = provider.get_tracer("test")
    interaction = start_interaction(user_id="u", emit_prompt=False)
    start = time.time_ns()
    end = start + 10_000_000

    def wrapper():
        interaction.record_call(
            provider="openai",
            model="gpt-4o",
            started_ns=start,
            ended_ns=end,
            error_type=error,
            usage_known=wrapper_usage,
            input_tokens=10 if wrapper_usage else 0,
            cost_usd=3 if explicit == "wrapper" else None,
            credits=5 if explicit == "wrapper" else None,
        )

    def span():
        attributes = {
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": "openai",
            "gen_ai.request.model": "gpt-4o",
            "gen_ai.usage.input_tokens": 10,
            "gen_ai.usage.output_tokens": 2,
        }
        if explicit == "span":
            # Explicit provider amounts are exercised through the public span-report API.
            interaction.record_span_call(
                provider="openai",
                model="gpt-4o",
                started_ns=start,
                ended_ns=end,
                input_tokens=10,
                output_tokens=2,
                cost_usd=3,
                credits=5,
            )
        else:
            tracer.start_span("chat gpt-4o", start_time=start, attributes=attributes).end(end_time=end)

    try:
        with interaction.activate():
            for report in (span, wrapper) if span_first else (wrapper, span):
                report()
        interaction.end()
    finally:
        provider.shutdown()
    response = analytics.one("ai_response_received")["properties"]
    call = analytics.one("ai_llm_response_received")["properties"]
    assert response["error_type"] == call["error_type"] == error
    assert response["llm_call_count"] == 1
    assert response["total_input_tokens"] == 10
    assert response["usage_breakdown"][0]["error_count"] == 1
    if explicit:
        assert response["total_cost_usd"] == 3
        assert response["total_credits"] == 5
        if explicit == "span" and wrapper_usage and not span_first:
            # The known wrapper already emitted an unpriced failure; late provider amounts
            # enrich the aggregate, while the per-call event is still sent exactly once.
            assert "cost_usd" not in call and "credits" not in call
        else:
            assert call["cost_usd"] == 3 and call["credits"] == 5
    else:
        assert "total_cost_usd" not in response and "cost_usd" not in call
        assert "total_credits" not in response and "credits" not in call
        assert "cost_usd" not in response["usage_breakdown"][0]


@pytest.mark.parametrize("spans", [False, True])
@pytest.mark.parametrize("status", ["failed", "completed"])
def test_wrapped_responses_http_200_with_statusless_usage_span(analytics, spans, status):
    configure(emit_llm_calls=True, emit_spans=spans, credits=lambda _: 7)
    register_price("gpt-4o", input_per_mtok=1_000_000, output_per_mtok=0)
    provider = TracerProvider()
    provider.add_span_processor(create_span_processor(processor="simple", product_events=True))
    tracer = provider.get_tracer("provider-instrumentation")

    def respond(request):
        # Reproduce the instrumentation's statusless span before the real wrapper sees status failed.
        with tracer.start_as_current_span(
            "chat gpt-4o",
            attributes={
                "gen_ai.operation.name": "chat",
                "gen_ai.provider.name": "openai",
                "gen_ai.request.model": "gpt-4o",
                "gen_ai.usage.input_tokens": 10,
                "gen_ai.usage.output_tokens": 2,
            },
        ):
            return httpx.Response(
                200,
                json={
                    "id": "resp-failed",
                    "object": "response",
                    "created_at": 1,
                    "model": "gpt-4o",
                    "status": status,
                    "output": [],
                    "error": {"code": "server_error", "message": "failed"} if status == "failed" else None,
                    "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
                },
            )

    client = wrap_openai(
        openai.OpenAI(
            api_key="test", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(respond))
        )
    )
    try:
        interaction = start_interaction(user_id="u", emit_prompt=False)
        with interaction.activate():
            result = client.responses.create(model="gpt-4o", input="hello")
        assert result.status == status
        interaction.end()
    finally:
        client.close()
        provider.shutdown()
    response = analytics.one("ai_response_received")["properties"]
    call = analytics.one("ai_llm_response_received")["properties"]
    assert response["llm_call_count"] == 1
    if status == "failed":
        assert response["error_type"] == call["error_type"] == "api_error"
        assert "total_cost_usd" not in response and "cost_usd" not in call
        assert "total_credits" not in response and "credits" not in call
    else:
        assert response["total_cost_usd"] == call["cost_usd"] == 10
        assert response["total_credits"] == call["credits"] == 7
