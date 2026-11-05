from collections.abc import Iterator
from typing import Any

import pytest
from botocore.exceptions import ClientError, EventStreamError

import rudderstack.ai
from conftest import assert_conforms
from rudderstack.ai import ai_interaction, register_price
from rudderstack.ai._core import error_type_for_exception
from rudderstack.ai.bedrock import wrap_bedrock

MODEL = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
USAGE = {"inputTokens": 30, "outputTokens": 8, "cacheReadInputTokens": 10, "cacheWriteInputTokens": 5}
USER = [{"role": "user", "content": [{"text": "Weather in Paris?"}]}]


def converse_response(stop_reason: str = "end_turn", content: list[Any] | None = None) -> dict[str, Any]:
    return {
        "output": {"message": {"role": "assistant", "content": content or [{"text": "Sunny."}]}},
        "stopReason": stop_reason,
        "usage": USAGE,
        "ResponseMetadata": {"RequestId": "req-1"},
    }


TOOL_TURN = converse_response(
    "tool_use",
    [
        {"text": "Checking."},
        {"toolUse": {"toolUseId": "tool-1", "name": "get_weather", "input": {"city": "Paris"}}},
    ],
)
STREAM = [
    {"messageStart": {"role": "assistant"}},
    {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "Checking."}}},
    {"contentBlockStop": {"contentBlockIndex": 0}},
    {
        "contentBlockStart": {
            "contentBlockIndex": 1,
            "start": {"toolUse": {"toolUseId": "tool-1", "name": "get_weather"}},
        }
    },
    {
        "contentBlockStart": {
            "contentBlockIndex": 2,
            "start": {"toolUse": {"toolUseId": "tool-2", "name": "get_time"}},
        }
    },
    {"contentBlockDelta": {"contentBlockIndex": 2, "delta": {"toolUse": {"input": '{"tz":'}}}},
    {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"toolUse": {"input": '{"city":'}}}},
    {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"toolUse": {"input": '"Paris"}'}}}},
    {"contentBlockDelta": {"contentBlockIndex": 2, "delta": {"toolUse": {"input": '"CET"}'}}}},
    {"contentBlockStop": {"contentBlockIndex": 1}},
    {"contentBlockStop": {"contentBlockIndex": 2}},
    {"messageStop": {"stopReason": "tool_use"}},
    {"metadata": {"usage": USAGE, "metrics": {"latencyMs": 100}}},
]


class EventStream:
    """botocore's EventStream surface: iterable and closable; may raise after its events."""

    def __init__(self, events: list[dict[str, Any]], error: BaseException | None = None) -> None:
        self.events = events
        self.error = error
        self.closed = False

    def __iter__(self) -> Iterator[dict[str, Any]]:
        yield from self.events
        if self.error is not None:
            raise self.error

    def close(self) -> None:
        self.closed = True


class FakeBedrock:
    def __init__(self, response: Any = None, stream: EventStream | None = None) -> None:
        self.requests: list[dict[str, Any]] = []
        self.error: BaseException | None = None
        self.response = response or converse_response()
        self.stream = stream or EventStream(STREAM)

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        self.requests.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response

    def converse_stream(self, **kwargs: Any) -> dict[str, Any]:
        self.requests.append(kwargs)
        if self.error is not None:
            raise self.error
        return {"stream": self.stream, "ResponseMetadata": {"RequestId": "req-stream"}}


def client_error(code: str, status: int | None, cls: type[ClientError] = ClientError) -> ClientError:
    response: dict[str, Any] = {"Error": {"Code": code, "Message": "nope"}}
    if status is not None:
        response["ResponseMetadata"] = {"HTTPStatusCode": status}
    return cls(response, "ConverseStream" if cls is EventStreamError else "Converse")


def sonnet_price() -> None:
    register_price(
        "claude-sonnet-4-5",
        input_per_mtok=3,
        output_per_mtok=15,
        cached_input_per_mtok=0.3,
        cache_write_per_mtok=3.75,
    )


def llm_call(analytics: Any) -> dict[str, Any]:
    return analytics.one("ai_llm_response_received")["properties"]


def test_converse_normalises_usage_and_prices_cache_tokens(analytics):
    sonnet_price()
    rudderstack.ai.configure(emit_llm_calls=True)
    client = wrap_bedrock(FakeBedrock(TOOL_TURN))
    with ai_interaction(user_id="u"):
        response = client.converse(modelId=MODEL, messages=USER)
    assert response is client.unwrapped.response
    call = llm_call(analytics)
    assert (call["input_tokens"], call["cached_input_tokens"], call["output_tokens"]) == (45, 10, 8)
    assert call["cost_usd"] == 0.00023175  # (30*3 + 10*0.3 + 5*3.75 + 8*15) / 1e6
    assert call["finish_reason"] == "tool_calls" and call["response_id"] == "req-1"
    assert call["provider"] == "aws.bedrock" and call["model"] == "claude-sonnet-4-5"
    props = analytics.one("ai_response_received")["properties"]
    assert props["total_input_tokens"] == 45 and props["total_cost_usd"] == 0.00023175
    assert props["tool_call_count"] == 1
    assert set(analytics.integrations()) == {"bedrock"}
    assert_conforms(analytics.events[-1])


def test_model_is_the_canonical_requested_model_id(analytics):
    rudderstack.ai.configure(emit_llm_calls=True)
    client = wrap_bedrock(FakeBedrock({**converse_response(), "modelId": "other-model"}))
    with ai_interaction(user_id="u"):
        client.converse(modelId=MODEL, messages=USER)
    assert llm_call(analytics)["model"] == "claude-sonnet-4-5"


@pytest.mark.parametrize(
    ("stop_reason", "finish_reason"),
    [
        ("end_turn", "stop"),
        ("stop_sequence", "stop"),
        ("tool_use", "tool_calls"),
        ("max_tokens", "length"),
        ("guardrail_intervened", "content_filter"),
        ("content_filtered", "content_filter"),
        ("model_context_window_exceeded", "model_context_window_exceeded"),
    ],
)
def test_stop_reason_maps_to_finish_reason(analytics, stop_reason, finish_reason):
    client = wrap_bedrock(FakeBedrock(converse_response(stop_reason)))
    with ai_interaction(user_id="u"):
        client.converse(modelId=MODEL, messages=USER)
    assert analytics.one("ai_response_received")["properties"]["finish_reason"] == finish_reason


def test_an_answer_cut_off_at_max_tokens_is_incomplete(analytics):
    client = wrap_bedrock(FakeBedrock(converse_response("max_tokens")))
    with ai_interaction(user_id="u"):
        client.converse(modelId=MODEL, messages=USER)
    p = analytics.one("ai_response_received")["properties"]
    assert (p["response_status"], p["error_type"], p["finish_reason"]) == ("incomplete", "length", "length")


def test_stream_assembles_tools_by_content_block_index(analytics):
    sonnet_price()
    seen: list[Any] = []
    rudderstack.ai.configure(
        emit_llm_calls=True,
        event_rules={
            "tools": {
                "get_weather": {"event": "weather_checked", "properties": lambda a, r: seen.append(a) or {}},
                "get_time": {"event": "time_checked", "properties": lambda a, r: seen.append(a) or {}},
            }
        },
    )
    client = wrap_bedrock(FakeBedrock())
    with ai_interaction(user_id="u"):
        chunks = list(client.converse_stream(modelId=MODEL, messages=USER)["stream"])
    assert chunks == STREAM
    assert seen == [{"city": "Paris"}, {"tz": "CET"}]
    call = llm_call(analytics)
    assert call["finish_reason"] == "tool_calls" and call["response_id"] == "req-stream"
    assert (call["input_tokens"], call["cached_input_tokens"], call["output_tokens"]) == (45, 10, 8)
    assert call["cost_usd"] == 0.00023175
    props = analytics.one("ai_response_received")["properties"]
    assert props["tool_call_count"] == 2 and "time_to_first_token_ms" in props


def test_unparseable_streamed_tool_input_stays_a_string(analytics):
    seen: list[Any] = []
    rudderstack.ai.configure(
        event_rules={
            "tools": {"get_weather": {"event": "w", "properties": lambda a, r: seen.append(a) or {}}}
        }
    )
    stream = EventStream(
        [
            {
                "contentBlockStart": {
                    "contentBlockIndex": 0,
                    "start": {"toolUse": {"toolUseId": "t", "name": "get_weather"}},
                }
            },
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"toolUse": {"input": "{bad"}}}},
            {"messageStop": {"stopReason": "tool_use"}},
        ]
    )
    with ai_interaction(user_id="u"):
        list(wrap_bedrock(FakeBedrock(stream=stream)).converse_stream(modelId=MODEL, messages=USER)["stream"])
    assert seen == ["{bad"]


@pytest.mark.parametrize(
    ("content", "status", "expected"),
    [
        ([{"json": {"temperature_c": 18}}], "success", {"temperature_c": 18}),
        ([{"text": '{"temperature_c": 18}'}], "success", {"temperature_c": 18}),
        ([{"text": "cloudy"}], "success", "cloudy"),
        ([{"text": "a"}, {"text": "b"}], "success", [{"text": "a"}, {"text": "b"}]),
        ([{"text": "boom"}], "error", "boom"),
    ],
)
def test_tool_results_reach_tool_rules_and_breakdown(analytics, content, status, expected):
    results: list[Any] = []
    rudderstack.ai.configure(
        tool_breakdown=True,
        event_rules={
            "tools": {"get_weather": {"event": "w", "properties": lambda a, r: results.append(r) or {}}}
        },
    )
    client = wrap_bedrock(FakeBedrock(TOOL_TURN))
    with ai_interaction(user_id="u"):
        client.converse(modelId=MODEL, messages=USER)
        client.unwrapped.response = converse_response()
        result = {"toolResult": {"toolUseId": "tool-1", "status": status, "content": content}}
        client.converse(
            modelId=MODEL,
            messages=[*USER, TOOL_TURN["output"]["message"], {"role": "user", "content": [result]}],
        )
    assert results == [expected]
    breakdown = analytics.one("ai_response_received")["properties"]["tool_breakdown"]
    assert breakdown[0]["tool_name"] == "get_weather" and breakdown[0]["call_count"] == 1
    assert breakdown[0]["error_count"] == (1 if status == "error" else 0)


@pytest.mark.parametrize(
    ("code", "status", "error_type"),
    [
        ("ThrottlingException", 429, "rate_limit"),
        ("ValidationException", 400, "invalid_request"),
        ("AccessDeniedException", 403, "auth_error"),
        ("ModelTimeoutException", 408, "timeout"),
        ("InternalServerException", 500, "api_error"),
        ("ThrottlingException", None, "rate_limit"),
        ("ValidationException", None, "invalid_request"),
        ("AccessDeniedException", None, "auth_error"),
    ],
)
def test_client_errors_map_by_code_and_status(code, status, error_type):
    assert error_type_for_exception(client_error(code, status)) == error_type


def test_mid_stream_event_stream_error_maps_by_code():
    assert (
        error_type_for_exception(client_error("throttlingException", None, EventStreamError)) == "rate_limit"
    )
    assert error_type_for_exception(client_error("modelStreamErrorException", None, EventStreamError)) == (
        "api_error"
    )


def test_converse_client_error_is_recorded_and_reraised(analytics):
    fake = FakeBedrock()
    fake.error = client_error("ThrottlingException", 429)
    with pytest.raises(ClientError), ai_interaction(user_id="u"):
        wrap_bedrock(fake).converse(modelId=MODEL, messages=USER)
    props = analytics.one("ai_response_received")["properties"]
    assert (props["response_status"], props["error_type"]) == ("error", "rate_limit")


def test_mid_stream_error_ends_an_ephemeral_interaction(local_analytics):
    stream = EventStream(STREAM[:6], client_error("throttlingException", None, EventStreamError))
    client = wrap_bedrock(FakeBedrock(stream=stream), analytics=local_analytics.client)
    with pytest.raises(EventStreamError):
        list(client.converse_stream(modelId=MODEL, messages=USER)["stream"])
    props = local_analytics.one("ai_response_received")["properties"]
    assert (props["response_status"], props["error_type"]) == ("error", "rate_limit")
    assert props["tool_call_count"] == 2  # tools seen before the error count


def test_mid_stream_error_does_not_end_an_explicit_interaction(analytics):
    rudderstack.ai.configure(emit_llm_calls=True)
    fake = FakeBedrock(
        stream=EventStream(STREAM[:6], client_error("throttlingException", None, EventStreamError))
    )
    client = wrap_bedrock(fake)
    with ai_interaction(user_id="u"):
        with pytest.raises(EventStreamError):
            list(client.converse_stream(modelId=MODEL, messages=USER)["stream"])
        assert analytics.named("ai_response_received") == []  # the app may retry in the same answer
        client.converse(modelId=MODEL, messages=USER)
    props = analytics.one("ai_response_received")["properties"]
    assert props["response_status"] == "success" and props["llm_call_count"] == 2
    calls = [e["properties"] for e in analytics.named("ai_llm_response_received")]
    assert [c.get("error_type") for c in calls] == ["rate_limit", None]


def test_stream_without_message_stop_is_an_api_error(local_analytics):
    sonnet_price()
    events = [e for e in STREAM if "messageStop" not in e]
    client = wrap_bedrock(FakeBedrock(stream=EventStream(events)), analytics=local_analytics.client)
    list(client.converse_stream(modelId=MODEL, messages=USER)["stream"])
    props = local_analytics.one("ai_response_received")["properties"]
    assert (props["response_status"], props["error_type"]) == ("error", "api_error")
    assert props["tool_call_count"] == 2 and "total_cost_usd" not in props


@pytest.mark.parametrize("how", ["break", "close"])
def test_stopping_a_stream_early_is_cancelled_and_unpriced(analytics, how):
    sonnet_price()
    fake = FakeBedrock()
    client = wrap_bedrock(fake)
    with ai_interaction(user_id="u"):
        stream = client.converse_stream(modelId=MODEL, messages=USER)["stream"]
        if how == "break":
            for _ in stream:
                break
        else:
            next(stream)
            stream.close()
    props = analytics.one("ai_response_received")["properties"]
    assert props["response_status"] == "cancelled" and props["error_type"] == "cancelled"
    assert "total_cost_usd" not in props
    assert fake.stream.closed


def test_calls_outside_an_interaction_use_the_adapter_client(local_analytics):
    client = wrap_bedrock(FakeBedrock(), analytics=local_analytics.client)
    client.converse(modelId=MODEL, messages=USER)
    props = local_analytics.one("ai_response_received")["properties"]
    assert props["primary_provider"] == "aws.bedrock" and props["primary_model"] == "claude-sonnet-4-5"
    assert local_analytics.integrations() == ["bedrock"]


def test_unwrapped_and_other_methods_pass_through():
    fake = FakeBedrock()
    fake.list_foundation_models = lambda: "untracked"  # type: ignore[attr-defined]
    client = wrap_bedrock(fake)
    assert client.unwrapped is fake
    assert client.list_foundation_models() == "untracked"


def test_a_stream_failing_after_its_metadata_keeps_its_usage(analytics):
    rudderstack.ai.configure(emit_llm_calls=True)
    fake = FakeBedrock(
        stream=EventStream(STREAM, client_error("throttlingException", None, EventStreamError))
    )
    with pytest.raises(EventStreamError), ai_interaction(user_id="u"):
        list(wrap_bedrock(fake).converse_stream(modelId=MODEL, messages=USER)["stream"])
    call = analytics.one("ai_llm_response_received")["properties"]
    assert (call["input_tokens"], call["output_tokens"], call["error_type"]) == (45, 8, "rate_limit")
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["total_input_tokens"], p["error_type"]) == (1, 45, "rate_limit")
