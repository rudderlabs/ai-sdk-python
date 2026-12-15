"""Exercise Anthropic's native OTel spans through the RudderStack processor."""

import json
from contextlib import nullcontext
from typing import Any

import anthropic
import pytest

import rudderstack.ai
from conftest import Recorder
from mock_server import MockServer
from rudderstack.ai import ai_interaction
from rudderstack.ai.anthropic import wrap_anthropic
from rudderstack.ai.tracing import register_tracing
from test_anthropic import MESSAGE

pytestmark = pytest.mark.skipif(
    int(anthropic.__version__.split(".")[0]) < 2, reason="native spans require Anthropic 2.x"
)


@pytest.mark.parametrize("status", [200, 401])
def test_native_span_matches_wrapper(analytics: Recorder, server: MockServer, status: int) -> None:
    rudderstack.ai.configure(emit_llm_calls=True)
    tracing = register_tracing(set_global=False, processor="simple", product_events=True)
    try:
        for native in (False, True):
            response = (
                {**MESSAGE, "content": [{"type": "text", "text": "Hello"}], "stop_reason": "max_tokens"}
                if status == 200
                else {"type": "error", "error": {"type": "authentication_error", "message": "denied"}}
            )
            server.script("messages", {"json": response, "status": status})
            options: dict[str, Any] = {
                "open_telemetry": {"tracer_provider": tracing.tracer_provider} if native else False
            }
            with anthropic.Anthropic(api_key="test", base_url=server.url, max_retries=0, **options) as client:
                client = client if native else wrap_anthropic(client)
                expected = nullcontext() if status == 200 else pytest.raises(anthropic.AuthenticationError)
                with ai_interaction(user_id="test"), expected:
                    client.messages.create(model="claude-sonnet-4-5", max_tokens=430, messages=[])
    finally:
        tracing.shutdown()

    response_status = "incomplete" if status == 200 else "error"
    assert [
        (event["properties"]["llm_call_count"], event["properties"]["response_status"])
        for event in analytics.named("ai_response_received")
    ] == [(1, response_status)] * 2
    fields = (
        "finish_reason",
        "error_type",
        "input_tokens",
        "output_tokens",
        "cached_input_tokens",
        "cost_usd",
    )
    wrapper, native_call = [event["properties"] for event in analytics.named("ai_llm_response_received")]
    assert {key: native_call.get(key) for key in fields} == {key: wrapper.get(key) for key in fields}


@pytest.mark.parametrize("capture_messages", [False, True])
@pytest.mark.parametrize("capture_tools", [False, True])
def test_native_tool_runner_result_capture(
    analytics: Recorder, server: MockServer, capture_messages: bool, capture_tools: bool
) -> None:
    email = "customer@example.com"

    @anthropic.beta_tool
    def lookup_order() -> str:
        """Look up the order contact."""
        return f"Contact: {email}"

    server.script(
        "messages",
        {"json": MESSAGE},
        {
            "json": {
                **MESSAGE,
                "id": "msg_done",
                "content": [{"type": "text", "text": "Order found."}],
                "stop_reason": "end_turn",
            }
        },
    )
    tracing = register_tracing(
        set_global=False,
        processor="simple",
        capture_content={"spans": {"messages": capture_messages, "tool_calls": capture_tools}},
    )
    try:
        options: dict[str, Any] = {
            "open_telemetry": {
                "tracer_provider": tracing.tracer_provider,
                "traces": {"enabled": True, "content_mode": "content"},
            },
        }
        with anthropic.Anthropic(api_key="test", base_url=server.url, max_retries=0, **options) as client:
            final = client.beta.messages.tool_runner(
                model="claude-sonnet-4-5",
                max_tokens=100,
                tools=[lookup_order],
                messages=[{"role": "user", "content": "Find my order."}],
            ).until_done()
    finally:
        tracing.shutdown()

    assert final.id == "msg_done"
    tool_spans = []
    model_spans = []
    for event in analytics.named("ai_otel_span"):
        span = event["properties"]
        operation = span.get("gen_ai", {}).get("operation_name")
        otlp_span = span["otlp"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
        attributes = {entry["key"]: entry["value"] for entry in otlp_span["attributes"]}
        if operation == "execute_tool":
            tool_spans.append(attributes)
        elif operation == "chat":
            model_spans.append(attributes)

    assert len(model_spans) == 2
    assert [("gen_ai.input.messages" in attrs) for attrs in model_spans] == [capture_messages] * 2
    [tool_attributes] = tool_spans
    result_key = "anthropic.tool_result.content"
    if capture_tools:
        assert json.loads(tool_attributes[result_key]["stringValue"]) == [
            {"type": "text", "text": "Contact: [email]"}
        ]
    else:
        assert result_key not in tool_attributes
