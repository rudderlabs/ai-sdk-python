"""The real OpenAI SDK against the local mock API."""

import json

import openai
import pytest
from pydantic import BaseModel, ValidationError

import rudderstack.ai
from conftest import assert_conforms
from mock_server import responses_sse
from rudderstack.ai import ai_context, ai_interaction, unwrap
from rudderstack.ai.openai import wrap_openai

CHAT_RESPONSE = {
    "id": "chatcmpl-abc",
    "object": "chat.completion",
    "created": 1,
    "model": "gpt-4o-mini-2024-07-18",
    "choices": [
        {
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup_order", "arguments": "{}"},
                    }
                ],
            },
        }
    ],
    "usage": {
        "prompt_tokens": 1200,
        "completion_tokens": 40,
        "total_tokens": 1240,
        "prompt_tokens_details": {"cached_tokens": 1024},
        "completion_tokens_details": {"reasoning_tokens": 8},
    },
}

RESPONSES_RESPONSE = {
    "id": "resp_123",
    "object": "response",
    "created_at": 1,
    "model": "gpt-4.1-2025-04-14",
    "status": "completed",
    "output": [
        {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Hi", "annotations": []}],
        }
    ],
    "usage": {
        "input_tokens": 300,
        "output_tokens": 20,
        "total_tokens": 320,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    },
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
}


def sse(chunks):
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


def stream_chunks(usage=True):
    base = {"id": "chatcmpl-s1", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4o-mini"}
    chunks = [
        {
            **base,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
        },
        {**base, "choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}]},
        {**base, "choices": [{"index": 0, "delta": {"content": " there"}, "finish_reason": None}]},
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]
    if usage:
        chunks.append(
            {
                **base,
                "choices": [],
                "usage": {
                    "prompt_tokens": 25,
                    "completion_tokens": 2,
                    "total_tokens": 27,
                    "completion_tokens_details": {"reasoning_tokens": 1},
                },
            }
        )
    return chunks


@pytest.fixture
def chat(server):
    """Queue exact chat completion replies."""

    def script(*items):
        server.script("chat", *items)

    return script


@pytest.fixture
def client(server):
    # The mock accepts stream_options, as the OpenAI API does.
    return wrap_openai(
        openai.OpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0), stream_usage=True
    )


@pytest.fixture
async def async_client(server):
    client = wrap_openai(
        openai.AsyncOpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0), stream_usage=True
    )
    yield client
    await client.close()


def test_chat_completion_inside_interaction(analytics, client, chat, prices):
    chat({"json": CHAT_RESPONSE})
    with ai_context(user_id="user_42", conversation_id="conv_1"), ai_interaction(feature="support_bot"):
        result = client.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}]
        )
    assert result.id == "chatcmpl-abc"  # response returned untouched
    event = analytics.one("ai_response_received")
    assert_conforms(event)
    p = event["properties"]
    assert p["primary_model"] == "gpt-4o-mini-2024-07-18" and p["primary_provider"] == "openai"
    assert p["total_input_tokens"] == 1200 and p["total_cached_input_tokens"] == 1024
    assert p["total_reasoning_tokens"] == 8 and p["usage_breakdown"][0]["reasoning_tokens"] == 8
    assert p["tool_call_count"] == 1 and p["finish_reason"] == "tool_calls"
    assert p["total_cost_usd"] == pytest.approx((176 * 0.15 + 1024 * 0.075 + 40 * 0.60) / 1e6)


def test_orphan_call_emits_its_own_conformant_event(analytics, client):
    client.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}])
    event = analytics.one("ai_response_received")
    assert event["properties"]["trigger"] == "system"
    assert analytics.named("ai_user_prompt_created") == []


def test_streaming_injects_usage_and_hides_usage_chunk(analytics, client, chat, server):
    chat({"sse": sse(stream_chunks())})
    with ai_interaction(user_id="u"):
        chunks = list(client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True))
    assert server.requests[-1]["stream_options"] == {"include_usage": True}
    assert all(c.choices for c in chunks), "usage-only chunk must be hidden when we injected it"
    assert "".join(c.choices[0].delta.content or "" for c in chunks) == "Hello there"
    p = analytics.one("ai_response_received")["properties"]
    assert p["total_input_tokens"] == 25 and p["total_output_tokens"] == 2
    assert p["total_reasoning_tokens"] == 1
    assert p["finish_reason"] == "stop" and "time_to_first_token_ms" in p


def test_azure_content_filter_chunks_do_not_blank_the_model(analytics, server, chat):
    # Azure OpenAI's prompt_filter_results chunks carry an empty model and id.
    blank = {"id": "", "object": "", "created": 0, "model": "", "choices": [], "prompt_filter_results": []}
    chunks = stream_chunks()
    chat({"sse": sse([blank, *chunks[:-1], blank, chunks[-1]])})
    client = wrap_openai(
        openai.OpenAI(api_key="t", base_url=f"{server.url}/v1", max_retries=0), provider="azure.ai.openai"
    )
    with ai_interaction(user_id="u"):
        list(client.chat.completions.create(model="support-chat", messages=[], stream=True))
    p = analytics.one("ai_response_received")["properties"]
    assert (p["primary_provider"], p["primary_model"]) == ("azure.ai.openai", "gpt-4o-mini")
    assert p["total_input_tokens"] == 25


def test_streaming_keeps_usage_chunk_when_caller_asked_for_it(analytics, client, chat):
    chat({"sse": sse(stream_chunks())})
    with ai_interaction(user_id="u"):
        chunks = list(
            client.chat.completions.create(
                model="gpt-4o-mini", messages=[], stream=True, stream_options={"include_usage": True}
            )
        )
    assert chunks[-1].usage is not None and chunks[-1].choices == []


def test_stream_as_context_manager_and_next(analytics, client, chat):
    chat({"sse": sse(stream_chunks())})
    with (
        ai_interaction(user_id="u"),
        client.chat.completions.create(model="m", messages=[], stream=True) as s,
    ):
        first = next(s)
        rest = list(s)
    assert first.choices and len(rest) == 3
    assert analytics.one("ai_response_received")["properties"]["total_output_tokens"] == 2


def test_streamed_tool_calls_are_counted(analytics, client):
    tools = [{"type": "function", "function": {"name": "lookup_order", "parameters": {"type": "object"}}}]
    with ai_interaction(user_id="u"):
        list(
            client.chat.completions.create(
                model="m", messages=[{"role": "user", "content": "x"}], tools=tools, stream=True
            )
        )
    p = analytics.one("ai_response_received")["properties"]
    assert p["tool_call_count"] == 1 and p["finish_reason"] == "tool_calls"


def test_stream_abandoned_early_is_recorded_as_cancelled(analytics, client, chat):
    chat({"sse": sse(stream_chunks())})
    for _ in client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True):
        break
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "cancelled"
    assert "total_cost_usd" not in p  # usage never arrived: unpriced, not $0


def test_rate_limit_error_recorded_and_reraised(analytics, client):
    with pytest.raises(openai.RateLimitError), ai_interaction(user_id="u"):
        client.chat.completions.create(model="mock-rate-limited", messages=[])
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "error" and p["error_type"] == "rate_limit"
    assert p["llm_call_count"] == 1


def test_orphan_error_ends_its_interaction(analytics, client):
    with pytest.raises(openai.InternalServerError):
        client.chat.completions.create(model="mock-overloaded", messages=[])
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "error" and p["error_type"] == "api_error"


def test_connection_error(analytics):
    client = wrap_openai(openai.OpenAI(api_key="test", base_url="http://127.0.0.1:9/v1", max_retries=0))
    with pytest.raises(openai.APIConnectionError), ai_interaction(user_id="u"):
        client.chat.completions.create(model="m", messages=[])
    assert analytics.one("ai_response_received")["properties"]["error_type"] == "connection_error"


def test_chat_completions_parse(analytics, client):
    class Answer(BaseModel):
        text: str

    reply = {**CHAT_RESPONSE, "id": "chatcmpl-parse"}
    reply["choices"] = [
        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": '{"text": "ok"}'}}
    ]
    client_server = unwrap(client).base_url
    assert client_server
    analytics.server.script("chat", {"json": reply})
    with ai_interaction(user_id="u"):
        parsed = client.chat.completions.parse(model="gpt-4o-mini", messages=[], response_format=Answer)
    assert parsed.choices[0].message.parsed == Answer(text="ok")
    p = analytics.one("ai_response_received")["properties"]
    assert p["llm_call_count"] == 1 and p["total_input_tokens"] == 1200


def test_a_parse_cut_off_at_the_limit_is_incomplete_and_keeps_the_billed_call(analytics, client):
    class Answer(BaseModel):
        text: str

    reply = {**CHAT_RESPONSE, "id": "chatcmpl-len"}
    reply["choices"] = [
        {"index": 0, "finish_reason": "length", "message": {"role": "assistant", "content": '{"text": "o'}}
    ]
    rudderstack.ai.configure(prices={"gpt-4o-mini": {"input_per_mtok": 0.15, "output_per_mtok": 0.6}})
    analytics.server.script("chat", {"json": reply})
    # Outside an interaction too: the helper raises after the provider answered.
    with pytest.raises(openai.LengthFinishReasonError):
        client.chat.completions.parse(model="gpt-4o-mini", messages=[], response_format=Answer)
    p = analytics.one("ai_response_received")["properties"]
    assert (p["response_status"], p["error_type"], p["finish_reason"]) == ("incomplete", "length", "length")
    assert p["total_input_tokens"] == 1200 and p["total_cost_usd"] > 0


def test_a_filtered_answer_fails_from_parse_and_from_create(analytics, client):
    """A filtered last answer did not finish: an error with error_type content_filter, the call priced."""

    class Answer(BaseModel):
        text: str

    reply = {**CHAT_RESPONSE, "id": "chatcmpl-cf"}
    reply["choices"] = [
        {"index": 0, "finish_reason": "content_filter", "message": {"role": "assistant", "content": ""}}
    ]
    analytics.server.script("chat", {"json": reply}, {"json": {**reply, "id": "chatcmpl-cf2"}})
    with pytest.raises(openai.ContentFilterFinishReasonError):
        client.chat.completions.parse(model="gpt-4o-mini", messages=[], response_format=Answer)
    client.chat.completions.create(model="gpt-4o-mini", messages=[], response_format={"type": "json_object"})
    parsed, created = (e["properties"] for e in analytics.named("ai_response_received"))
    assert (parsed["response_status"], parsed["error_type"]) == ("error", "content_filter")
    assert (created["response_status"], created["finish_reason"]) == ("error", "content_filter")
    assert created["error_type"] == "content_filter"


def test_a_responses_parse_cut_off_at_the_limit_raises_and_fails(analytics, client):
    """responses.parse() parses truncated structured output and raises: the app gets an exception."""

    class Answer(BaseModel):
        text: str

    reply = {
        **RESPONSES_RESPONSE,
        "id": "resp_len",
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "output": [
            {
                "type": "message",
                "id": "msg_len",
                "role": "assistant",
                "status": "incomplete",
                "content": [{"type": "output_text", "text": '{"text": "o', "annotations": []}],
            }
        ],
    }
    analytics.server.script("responses", {"json": reply})
    with pytest.raises(ValidationError):
        client.responses.parse(model="gpt-4.1", input="hi", text_format=Answer)
    p = analytics.one("ai_response_received")["properties"]
    assert (p["response_status"], p["error_type"]) == ("error", "api_error")


def test_chat_completions_stream_helper(analytics, client, chat, server):
    chat({"sse": sse(stream_chunks())})
    with ai_interaction(user_id="u"):
        with client.chat.completions.stream(model="gpt-4o-mini", messages=[]) as stream:
            kinds = [event.type for event in stream]
            final = stream.get_final_completion()
    assert "content.done" in kinds and final.choices[0].message.content == "Hello there"
    assert server.requests[-1]["stream_options"] == {"include_usage": True}
    p = analytics.one("ai_response_received")["properties"]
    assert p["total_input_tokens"] == 25 and p["total_output_tokens"] == 2 and "time_to_first_token_ms" in p


async def test_async_chat_completions_stream_helper(analytics, async_client, chat):
    chat({"sse": sse(stream_chunks())})
    with ai_interaction(user_id="u"):
        async with async_client.chat.completions.stream(model="gpt-4o-mini", messages=[]) as stream:
            final = await stream.get_final_completion()
    assert final.choices[0].message.content == "Hello there"
    assert analytics.one("ai_response_received")["properties"]["total_tokens"] == 27


def test_responses_api(analytics, client, prices):
    analytics.server.script("responses", {"json": RESPONSES_RESPONSE})
    with ai_interaction(user_id="u"):
        client.responses.create(model="gpt-4.1", input="hi")
    p = analytics.one("ai_response_received")["properties"]
    assert p["primary_model"] == "gpt-4.1-2025-04-14" and p["total_input_tokens"] == 300
    assert p["total_reasoning_tokens"] == 0  # explicit zero is known, not omitted
    assert p["total_cost_usd"] == pytest.approx((300 * 2.00 + 20 * 8.00) / 1e6)
    assert p["finish_reason"] == "stop"


def test_responses_incomplete_and_tool_calls(analytics, client):
    incomplete = {
        **RESPONSES_RESPONSE,
        "id": "resp_inc",
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "output": [{"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "f", "arguments": "{}"}],
    }
    analytics.server.script("responses", {"json": incomplete})
    with ai_interaction(user_id="u"):
        client.responses.create(model="gpt-4.1", input="hi")
    p = analytics.one("ai_response_received")["properties"]
    assert p["finish_reason"] == "length" and p["tool_call_count"] == 1  # Chat Completions' term
    assert (p["response_status"], p["error_type"]) == ("incomplete", "length")


def test_responses_stream(analytics, client):
    analytics.server.script("responses", {"sse": responses_sse(RESPONSES_RESPONSE)})
    with ai_interaction(user_id="u"):
        events = [e.type for e in client.responses.create(model="gpt-4.1", input="hi", stream=True)]
    assert events[-1] == "response.completed"
    p = analytics.one("ai_response_received")["properties"]
    assert p["total_input_tokens"] == 300 and p["llm_call_count"] == 1 and "time_to_first_token_ms" in p


def test_responses_stream_helper(analytics, client):
    analytics.server.script("responses", {"sse": responses_sse(RESPONSES_RESPONSE)})
    with ai_interaction(user_id="u"), client.responses.stream(model="gpt-4.1", input="hi") as stream:
        final = stream.get_final_response()
    assert final.id == "resp_123"
    assert analytics.one("ai_response_received")["properties"]["total_input_tokens"] == 300


def test_responses_parse(analytics, client):
    class Answer(BaseModel):
        text: str

    reply = {**RESPONSES_RESPONSE, "id": "resp_parse"}
    reply["output"] = [
        {
            "type": "message",
            "id": "msg_p",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": '{"text": "ok"}', "annotations": []}],
        }
    ]
    analytics.server.script("responses", {"json": reply})
    with ai_interaction(user_id="u"):
        result = client.responses.parse(model="gpt-4.1", input="hi", text_format=Answer)
    assert result.output_parsed == Answer(text="ok")
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1


def test_failed_response_stream_is_an_error_not_a_success(analytics, client):
    with ai_interaction(user_id="u"):
        list(client.responses.create(model="mock-failed", input="hi", stream=True))
    p = analytics.one("ai_response_received")["properties"]
    assert (
        p["response_status"] == "error" and p["error_type"] == "api_error"
    )  # spec value, not the provider code
    assert p["total_input_tokens"] == 25  # the reported usage is kept


def test_failed_response_keeps_usage_and_failed_finish_reason(analytics, client):
    rudderstack.ai.configure(emit_llm_calls=True)
    with ai_interaction(user_id="u"):
        client.responses.create(model="mock-failed", input="hi")
    call = analytics.one("ai_llm_response_received")["properties"]
    assert call["error_type"] == "api_error" and call["finish_reason"] == "failed"
    assert call["input_tokens"] == 25 and call["output_tokens"] == 12


def test_a_failed_response_takes_its_error_type_from_its_error_code(analytics, client, server):
    failed = {
        "id": "resp_quota",
        "object": "response",
        "created_at": 1,
        "status": "failed",
        "model": "gpt-4.1",
        "output": [],
        "error": {"code": "insufficient_quota", "message": "quota"},
        "usage": {"input_tokens": 5, "output_tokens": 0, "total_tokens": 5},
    }
    server.script("responses", {"json": failed})
    with ai_interaction(user_id="u"):
        client.responses.create(model="gpt-4.1", input="hi")
    p = analytics.one("ai_response_received")["properties"]
    assert (p["response_status"], p["error_type"]) == ("error", "rate_limit")


def test_orphan_responses_stream(analytics, client):
    list(client.responses.create(model="gpt-4.1", input="hi", stream=True))
    assert analytics.one("ai_response_received")["properties"]["response_status"] == "success"


async def test_async_responses_stream(analytics, async_client):
    analytics.server.script("responses", {"sse": responses_sse(RESPONSES_RESPONSE)})
    with ai_interaction(user_id="u"):
        stream = await async_client.responses.create(model="gpt-4.1", input="hi", stream=True)
        async for _ in stream:
            pass
    assert analytics.one("ai_response_received")["properties"]["total_output_tokens"] == 20


def test_passthrough_attributes_untouched(client):
    assert client.api_key == "test"
    assert type(unwrap(client)).__name__ == "OpenAI"
    assert "chat" in dir(client)
    assert "wrapped" in repr(client)
    client.max_retries = 1  # writes go to the real client
    assert unwrap(client).max_retries == 1


def test_wrapped_client_as_context_manager(analytics, server):
    with wrap_openai(openai.OpenAI(api_key="t", base_url=f"{server.url}/v1", max_retries=0)) as c:
        c.chat.completions.create(model="m", messages=[])
    assert analytics.one("ai_response_received")


async def test_wrapped_async_client_as_context_manager(analytics, server):
    async with wrap_openai(openai.AsyncOpenAI(api_key="t", base_url=f"{server.url}/v1", max_retries=0)) as c:
        await c.chat.completions.create(model="m", messages=[])
    assert analytics.one("ai_response_received")


def test_with_options_stays_instrumented(analytics, client):
    with ai_interaction(user_id="u"):
        client.with_options(timeout=5).chat.completions.create(model="gpt-4o-mini", messages=[])
        client.copy().chat.completions.create(model="gpt-4o-mini", messages=[])
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 2


def test_other_endpoints_pass_through(analytics, client, server):
    with pytest.raises(openai.NotFoundError):
        client.embeddings.create(model="e", input="x")
    assert analytics.events == []


def test_adapter_level_client_without_global_setup(local_analytics, server):
    client = wrap_openai(
        openai.OpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0),
        analytics=local_analytics.client,
    )
    with ai_context(user_id="user_42", conversation_id="conv_1"):
        with ai_interaction(feature="support_bot", intent="refund_request") as interaction:
            client.chat.completions.create(model="gpt-4o-mini", messages=[])
    assert local_analytics.names() == ["ai_user_prompt_created", "ai_response_received"]
    assert all(e["properties"]["interaction_id"] == interaction.id for e in local_analytics.events)


def test_openrouter_reported_cost_and_requested_model_win_over_registered_price(analytics, server):
    reply = {**CHAT_RESPONSE, "model": "anthropic/claude-3.5-sonnet"}
    reply["usage"] = {**CHAT_RESPONSE["usage"], "cost": 0.0123}
    server.script("chat", {"json": reply})
    rudderstack.ai.register_price("claude-3.5-sonnet", input_per_mtok=999, output_per_mtok=999)
    client = wrap_openai(
        openai.OpenAI(api_key="t", base_url=f"{server.url}/v1", max_retries=0), provider="openrouter"
    )
    with ai_interaction(user_id="u"):
        client.chat.completions.create(model="openai/gpt-4o", messages=[])
    p = analytics.one("ai_response_received")["properties"]
    assert p["primary_provider"] == "anthropic"  # the vendor that served it, not the router
    assert p["primary_model"] == "claude-3.5-sonnet"
    assert p["total_cost_usd"] == 0.0123
    assert p["usage_breakdown"] == [
        {
            "provider": "anthropic",
            "model": "claude-3.5-sonnet",
            "requested_model": "openai/gpt-4o",
            "call_count": 1,
            "input_tokens": 1200,
            "output_tokens": 40,
            "total_tokens": 1240,
            "cached_input_tokens": 1024,
            "cache_write_tokens": 0,
            "error_count": 0,
            "reasoning_tokens": 8,
            "cost_usd": 0.0123,
            "cost_source": "reported",
        }
    ]


def test_invalid_openrouter_cost_falls_back_to_registered_price(analytics, server):
    reply = {**CHAT_RESPONSE, "usage": {**CHAT_RESPONSE["usage"], "cost": "unknown"}}
    server.script("chat", {"json": reply})
    rudderstack.ai.register_price("gpt-4o-mini", input_per_mtok=1, output_per_mtok=1)
    client = wrap_openai(
        openai.OpenAI(api_key="t", base_url=f"{server.url}/v1", max_retries=0), provider="openrouter"
    )
    client.chat.completions.create(model="gpt-4o-mini", messages=[])
    assert analytics.one("ai_response_received")["properties"]["total_cost_usd"] == 0.00124


def test_litellm_proxy_raw_response_header_cost(analytics, server):
    server.script("chat", {"json": CHAT_RESPONSE, "headers": {"x-litellm-response-cost": "0.42"}})
    client = wrap_openai(
        openai.OpenAI(api_key="t", base_url=f"{server.url}/v1", max_retries=0), provider="litellm"
    )
    raw = client.chat.completions.with_raw_response.create(model="gpt-4o-mini", messages=[])
    parsed = raw.parse()
    assert parsed.id == "chatcmpl-abc"
    assert "additional_headers" not in (getattr(parsed, "_hidden_params", None) or {})
    assert analytics.one("ai_response_received")["properties"]["total_cost_usd"] == 0.42


def test_streamed_reported_cost_wins_over_registered_price(analytics, server):
    chunks = stream_chunks()
    chunks[-1]["usage"]["cost"] = 0.0
    server.script("chat", {"sse": sse(chunks)})
    rudderstack.ai.register_price("gpt-4o-mini", input_per_mtok=999, output_per_mtok=999)
    client = wrap_openai(
        openai.OpenAI(api_key="t", base_url=f"{server.url}/v1", max_retries=0),
        provider="openrouter",
        stream_usage=True,
    )
    list(client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True))
    assert analytics.one("ai_response_received")["properties"]["total_cost_usd"] == 0.0


LITELLM_HEADERS = {"x-litellm-response-cost": "1.5e-05", "x-litellm-model-name": "openai/qwen3:1.7b"}


def test_litellm_proxy_headers_give_the_served_model_and_cost(analytics, server):
    server.script("chat", {"json": {**CHAT_RESPONSE, "model": "fast"}, "headers": LITELLM_HEADERS})
    rudderstack.ai.register_price("qwen3:1.7b", input_per_mtok=999, output_per_mtok=999)
    client = wrap_openai(
        openai.OpenAI(api_key="t", base_url=f"{server.url}/v1", max_retries=0), provider="litellm"
    )
    response = client.chat.completions.create(model="fast", messages=[])
    assert response.model == "fast" and response.id == "chatcmpl-abc"  # the app's object is unchanged
    p = analytics.one("ai_response_received")["properties"]
    entry = p["usage_breakdown"][0]
    assert (p["primary_provider"], p["primary_model"]) == ("openai", "openai/qwen3:1.7b")
    assert entry["requested_model"] == "fast"
    assert p["total_cost_usd"] == 1.5e-05


async def test_async_litellm_proxy_headers(analytics, server):
    server.script("chat", {"json": {**CHAT_RESPONSE, "model": "fast"}, "headers": LITELLM_HEADERS})
    client = wrap_openai(
        openai.AsyncOpenAI(api_key="t", base_url=f"{server.url}/v1", max_retries=0), provider="litellm"
    )
    await client.chat.completions.create(model="fast", messages=[])
    await client.close()
    p = analytics.one("ai_response_received")["properties"]
    assert p["primary_model"] == "openai/qwen3:1.7b" and p["total_cost_usd"] == 1.5e-05


@pytest.mark.parametrize("header", ["", "  ", "n/a", "-1", "nan", "inf"])
def test_a_blank_or_invalid_cost_header_falls_back_to_the_registered_price(analytics, server, header):
    server.script("chat", {"json": CHAT_RESPONSE, "headers": {"x-litellm-response-cost": header}})
    rudderstack.ai.register_price("gpt-4o-mini", input_per_mtok=1, output_per_mtok=1)
    client = wrap_openai(
        openai.OpenAI(api_key="t", base_url=f"{server.url}/v1", max_retries=0), provider="litellm"
    )
    client.chat.completions.create(model="gpt-4o-mini", messages=[])
    assert analytics.one("ai_response_received")["properties"]["total_cost_usd"] == 0.00124


def test_a_streamed_litellm_proxy_call_takes_the_model_header_and_the_usage_cost(analytics, server):
    chunks = stream_chunks()
    chunks[-1]["usage"]["cost"] = 2e-06  # include_cost_in_streaming_usage: the header is usually absent
    server.script("chat", {"sse": sse(chunks), "headers": {"x-litellm-model-name": "openai/qwen3:1.7b"}})
    client = wrap_openai(
        openai.OpenAI(api_key="t", base_url=f"{server.url}/v1", max_retries=0),
        provider="litellm",
        stream_usage=True,
    )
    list(client.chat.completions.create(model="fast", messages=[], stream=True))
    p = analytics.one("ai_response_received")["properties"]
    assert (p["primary_model"], p["total_cost_usd"]) == ("openai/qwen3:1.7b", 2e-06)
    assert p["usage_breakdown"][0]["requested_model"] == "fast"


def test_openrouter_final_usage_chunk_repeats_finish_reason_once(analytics, server):
    base = {"id": "gen-1", "object": "chat.completion.chunk", "created": 1, "model": "openai/gpt-4o-mini"}
    chunks = [
        {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hi"}}]},
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        # OpenRouter's final chunk: usage plus one choice with an empty delta repeating finish_reason.
        {
            **base,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12, "cost": 0.0001},
        },
    ]
    server.script("chat", {"sse": sse(chunks)})
    client = wrap_openai(
        openai.OpenAI(api_key="t", base_url=f"{server.url}/v1", max_retries=0), provider="openrouter"
    )
    seen = list(client.chat.completions.create(model="openai/gpt-4o-mini", messages=[], stream=True))
    assert len(seen) == 3  # the usage chunk carries a choice, so the caller still gets it
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["finish_reason"], p["total_tokens"]) == (1, "stop", 12)
    assert (p["primary_provider"], p["total_cost_usd"]) == ("openai", 0.0001)
    assert "requested_model" not in p["usage_breakdown"][0]


def test_custom_provider_label(analytics, server):
    client = wrap_openai(
        openai.OpenAI(api_key="t", base_url=f"{server.url}/v1", max_retries=0), provider="openrouter"
    )
    client.chat.completions.create(model="m", messages=[])
    assert analytics.one("ai_response_received")["properties"]["primary_provider"] == "openrouter"


def test_emit_llm_calls_per_call_events(analytics, client, chat):
    rudderstack.ai.configure(emit_llm_calls=True)
    chat({"json": CHAT_RESPONSE}, {"sse": sse(stream_chunks())})
    with ai_interaction(user_id="u"):
        client.chat.completions.create(model="gpt-4o-mini", messages=[])
        list(client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True))
    calls = [e["properties"] for e in analytics.named("ai_llm_response_received")]
    assert [c["response_id"] for c in calls] == ["chatcmpl-abc", "chatcmpl-s1"]
    assert calls[0]["cached_input_tokens"] == 1024 and calls[1]["total_tokens"] == 27


async def test_async_client_non_stream_and_stream(analytics, async_client, chat):
    chat({"json": CHAT_RESPONSE}, {"sse": sse(stream_chunks())})
    with ai_interaction(user_id="u"):
        await async_client.chat.completions.create(model="gpt-4o-mini", messages=[])
        stream = await async_client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True)
        text = "".join([c.choices[0].delta.content or "" async for c in stream])
    assert text == "Hello there"
    p = analytics.one("ai_response_received")["properties"]
    assert p["llm_call_count"] == 2 and p["total_input_tokens"] == 1225


async def test_async_error_recorded(analytics, async_client):
    with pytest.raises(openai.RateLimitError), ai_interaction(user_id="u"):
        await async_client.chat.completions.create(model="mock-rate-limited", messages=[])
    assert analytics.one("ai_response_received")["properties"]["error_type"] == "rate_limit"


async def test_async_stream_abandoned_inside_interaction_still_counts(analytics, async_client, chat):
    chat({"sse": sse(stream_chunks())})
    with ai_interaction(user_id="u"):
        stream = await async_client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True)
        async for _ in stream:
            break  # async generators are not closed on break; the interaction closes it out
    p = analytics.one("ai_response_received")["properties"]
    await stream.close()  # releases the connection; the call was already recorded
    assert p["llm_call_count"] == 1 and "total_cost_usd" not in p
    assert p["response_status"] == "cancelled" and p["error_type"] == "cancelled"


def test_stream_broken_out_of_inside_interaction_is_cancelled(analytics, client, chat):
    chat({"sse": sse(stream_chunks())})
    with ai_interaction(user_id="u"):
        for _ in client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True):
            break
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "cancelled" and p["llm_call_count"] == 1


def test_cancelled_stream_followed_by_a_successful_call_is_success(analytics, client, chat):
    chat({"sse": sse(stream_chunks())})
    with ai_interaction(user_id="u"):
        for _ in client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True):
            break
        client.chat.completions.create(model="gpt-4o-mini", messages=[])
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "success" and p["llm_call_count"] == 2


def test_responses_built_in_tool_calls_are_counted(analytics, client):
    reply = {**RESPONSES_RESPONSE, "id": "resp_tools"}
    reply["output"] = [
        {"type": "web_search_call", "id": "ws_1", "status": "completed"},
        {"type": "file_search_call", "id": "fs_1", "status": "completed", "queries": []},
        {
            "type": "code_interpreter_call",
            "id": "ci_1",
            "status": "completed",
            "container_id": "c",
            "code": "",
        },
        {"type": "mcp_call", "id": "mcp_1", "name": "t", "server_label": "s", "arguments": "{}"},
        {"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "f", "arguments": "{}"},
        {"type": "mcp_list_tools", "id": "ml_1", "server_label": "s", "tools": []},
        *RESPONSES_RESPONSE["output"],
    ]
    analytics.server.script("responses", {"json": reply})
    with ai_interaction(user_id="u"):
        client.responses.create(model="gpt-4.1", input="hi")
    assert analytics.one("ai_response_received")["properties"]["tool_call_count"] == 5


async def test_async_stream_closed_explicitly(analytics, async_client, chat):
    chat({"sse": sse(stream_chunks())})
    async with await async_client.chat.completions.create(model="m", messages=[], stream=True) as stream:
        await anext(stream)
    assert analytics.one("ai_response_received")["properties"]["response_status"] == "cancelled"


def test_events_tagged_with_openai_integration(analytics, client):
    with ai_interaction(user_id="u"):
        client.chat.completions.create(model="gpt-4o-mini", messages=[])
    client.chat.completions.create(model="gpt-4o-mini", messages=[])  # orphan call
    assert analytics.integrations() == ["openai"] * 3


def test_tool_calls_in_every_choice_are_counted(analytics, client, chat):
    def choice(index, call_id):
        return {
            "index": index,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": call_id, "type": "function", "function": {"name": "f", "arguments": "{}"}}
                ],
            },
        }

    chat(
        {"json": {**CHAT_RESPONSE, "id": "chatcmpl-n", "choices": [choice(0, "call_a"), choice(1, "call_b")]}}
    )
    with ai_interaction(user_id="u"):
        client.chat.completions.create(model="gpt-4o-mini", messages=[], n=2)
    assert analytics.one("ai_response_received")["properties"]["tool_call_count"] == 2


def test_streamed_tool_calls_in_every_choice_are_counted(analytics, client, chat):
    base = {"id": "chatcmpl-sn", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4o-mini"}

    def delta(choice, call_id):
        return {
            **base,
            "choices": [
                {
                    "index": choice,
                    "finish_reason": None,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": call_id,
                                "type": "function",
                                "function": {"name": "f", "arguments": "{}"},
                            }
                        ]
                    },
                }
            ],
        }

    chunks = [
        delta(0, "call_a"),
        delta(1, "call_b"),
        {**base, "choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}},
    ]
    chat({"sse": sse(chunks)})
    with ai_interaction(user_id="u"):
        list(client.chat.completions.create(model="gpt-4o-mini", messages=[], n=2, stream=True))
    assert analytics.one("ai_response_received")["properties"]["tool_call_count"] == 2


def test_background_responses_are_not_tracked(analytics, client):
    queued = {**RESPONSES_RESPONSE, "id": "resp_bg", "status": "queued", "output": [], "usage": None}
    analytics.server.script("responses", {"json": queued})
    result = client.responses.create(model="gpt-4.1", input="hi", background=True)
    assert result.status == "queued"
    assert analytics.events == []  # no false success: the outcome isn't known yet


def test_truncated_responses_stream_is_an_error(analytics, client):
    events = responses_sse(RESPONSES_RESPONSE).split("event: response.completed")[0]  # no terminal event
    analytics.server.script("responses", {"sse": events})
    with ai_interaction(user_id="u"):
        list(client.responses.create(model="gpt-4.1", input="hi", stream=True))
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "error" and p["error_type"] == "api_error"


def test_truncated_responses_stream_is_not_priced(analytics, client, prices):
    events = responses_sse(RESPONSES_RESPONSE).split("event: response.completed")[0]
    analytics.server.script("responses", {"sse": events})
    with ai_interaction(user_id="u"):
        list(client.responses.create(model="gpt-4.1", input="hi", stream=True))
    assert "total_cost_usd" not in analytics.one("ai_response_received")["properties"]


def test_breaking_out_closes_the_provider_stream(analytics, client, chat):
    chat({"sse": sse(stream_chunks())})
    with ai_interaction(user_id="u"):
        stream = client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True)
        for _ in stream:
            break
    assert stream.response.is_closed


async def test_async_close_after_break_closes_the_provider_stream(analytics, async_client, chat):
    chat({"sse": sse(stream_chunks())})
    stream = await async_client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True)
    iterator = aiter(stream)
    await anext(iterator)
    await iterator.aclose()
    assert stream.response.is_closed


def test_cancelled_response_is_cancelled(analytics, client):
    analytics.server.script(
        "responses", {"json": {**RESPONSES_RESPONSE, "id": "resp_c", "status": "cancelled"}}
    )
    with ai_interaction(user_id="u"):
        client.responses.create(model="gpt-4.1", input="hi")
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "cancelled" and p["error_type"] == "cancelled"


def test_cancelled_response_stream_is_cancelled(analytics, client):
    final = {**RESPONSES_RESPONSE, "id": "resp_cs", "status": "cancelled"}
    analytics.server.script("responses", {"sse": responses_sse(final)})
    with ai_interaction(user_id="u"):
        list(client.responses.create(model="gpt-4.1", input="hi", stream=True))
    assert analytics.one("ai_response_received")["properties"]["response_status"] == "cancelled"


def test_cancelled_response_is_not_priced(analytics, client, prices):
    analytics.server.script(
        "responses", {"json": {**RESPONSES_RESPONSE, "id": "resp_cp", "status": "cancelled"}}
    )
    with ai_interaction(user_id="u"):
        client.responses.create(model="gpt-4.1", input="hi")
    p = analytics.one("ai_response_received")["properties"]
    assert p["total_input_tokens"] == 300 and "total_cost_usd" not in p


def test_tool_items_seen_before_a_truncated_responses_stream_are_counted(analytics, client):
    rudderstack.ai.configure(tool_breakdown=True)
    final = {
        **RESPONSES_RESPONSE,
        "id": "resp_t",
        "output": [
            {
                "type": "mcp_call",
                "id": "mcp_1",
                "name": "lookup",
                "server_label": "orders",
                "arguments": "{}",
            }
        ],
    }
    events = responses_sse(final).split("event: response.output_item.done")[0]
    analytics.server.script("responses", {"sse": events})
    with ai_interaction(user_id="u"):
        list(client.responses.create(model="gpt-4.1", input="hi", stream=True))
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "error" and p["tool_call_count"] == 1
    assert p["tool_breakdown"] == [{"tool_name": "lookup", "mcp_server": "orders", "call_count": 1}]


def test_streamed_finish_reason_comes_from_the_first_choice(analytics, client, chat):
    base = {"id": "chatcmpl-fr", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4o-mini"}
    chunks = [
        {**base, "choices": [{"index": 0, "delta": {"content": "a"}, "finish_reason": "stop"}]},
        {**base, "choices": [{"index": 1, "delta": {"content": "b"}, "finish_reason": "length"}]},
        {**base, "choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}},
    ]
    chat({"sse": sse(chunks)})
    with ai_interaction(user_id="u"):
        list(client.chat.completions.create(model="gpt-4o-mini", messages=[], n=2, stream=True))
    assert analytics.one("ai_response_received")["properties"]["finish_reason"] == "stop"


# ------------------------------------------------------------------ stream usage


def test_stream_usage_is_requested_from_every_host_by_default(analytics, server, chat):
    client = wrap_openai(openai.OpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0))
    chat({"sse": sse(stream_chunks())})
    with ai_interaction(user_id="u"):
        chunks = list(client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True))
    assert server.requests[0]["stream_options"] == {"include_usage": True}
    assert all(c.choices for c in chunks)  # the usage chunk we asked for is hidden
    assert analytics.one("ai_response_received")["properties"]["total_input_tokens"] == 25


REJECTED = {"status": 400, "json": {"error": {"message": "Unrecognized request argument: stream_options"}}}


def test_a_host_rejecting_stream_options_gets_the_callers_request(analytics, server, chat):
    """Never break a working call: resend without the parameter once, then stop adding it."""
    client = wrap_openai(openai.OpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0))
    chat(REJECTED, {"sse": sse(stream_chunks(usage=False))}, {"sse": sse(stream_chunks(usage=False))})
    with ai_interaction(user_id="u"):
        list(client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True))
    assert [r.get("stream_options") for r in server.requests] == [{"include_usage": True}, None]
    p = analytics.one("ai_response_received")["properties"]
    assert p["llm_call_count"] == 1 and p["response_status"] == "success"
    list(client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True))
    assert "stream_options" not in server.requests[2]  # this client no longer asks


async def test_async_and_stream_helper_fall_back_too(analytics, server, chat):
    client = wrap_openai(openai.AsyncOpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0))
    chat(REJECTED, {"sse": sse(stream_chunks(usage=False))})
    with ai_interaction(user_id="u"):
        stream = await client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True)
        async for _ in stream:
            pass
    helper = wrap_openai(openai.AsyncOpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0))
    chat(REJECTED, {"sse": sse(stream_chunks(usage=False))})
    with ai_interaction(user_id="u"):
        async with helper.chat.completions.stream(model="gpt-4o-mini", messages=[]) as events:
            await events.get_final_completion()
    assert [r.get("stream_options") for r in server.requests] == [{"include_usage": True}, None] * 2
    assert len(analytics.named("ai_response_received")) == 2
    for event in analytics.named("ai_response_received"):
        assert event["properties"]["llm_call_count"] == 1
        assert event["properties"]["response_status"] == "success"
    await client.close()
    await helper.close()


def test_a_request_rejected_for_another_reason_fails_once(analytics, server, chat):
    client = wrap_openai(openai.OpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0))
    chat(REJECTED, REJECTED)
    with pytest.raises(openai.BadRequestError), ai_interaction(user_id="u"):
        client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True)
    p = analytics.one("ai_response_received")["properties"]
    assert p["llm_call_count"] == 1 and p["error_type"] == "invalid_request"


def test_a_coded_rejection_is_not_resent(analytics, server, chat):
    """A content filter or an over-long prompt is not about stream_options: never send it twice."""
    client = wrap_openai(openai.OpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0))
    chat({"status": 400, "json": {"error": {"message": "Filtered", "code": "content_filter"}}})
    with pytest.raises(openai.BadRequestError), ai_interaction(user_id="u"):
        client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True)
    assert len(server.requests) == 1
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1


def test_an_unclear_rejection_is_resent_but_usage_is_still_asked_for(analytics, server, chat):
    """A 400 that names no parameter (an upstream glitch behind a router) must not disable usage."""
    client = wrap_openai(openai.OpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0))
    unclear = {"status": 400, "json": {"error": {"message": "Provider returned error"}}}
    chat(unclear, {"sse": sse(stream_chunks(usage=False))}, {"sse": sse(stream_chunks())})
    with ai_interaction(user_id="u"):
        list(client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True))
    list(client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True))
    sent = [r.get("stream_options") for r in server.requests]
    assert sent == [{"include_usage": True}, None, {"include_usage": True}]


def test_copies_share_what_a_host_rejected(analytics, server, chat):
    """Apps often call with_options() per request: each copy must not pay the rejected request again."""
    client = wrap_openai(openai.OpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0))
    chat(REJECTED, {"sse": sse(stream_chunks(usage=False))}, {"sse": sse(stream_chunks(usage=False))})
    for _ in range(2):
        list(
            client.with_options(timeout=5).chat.completions.create(
                model="gpt-4o-mini", messages=[], stream=True
            )
        )
    assert [r.get("stream_options") for r in server.requests] == [{"include_usage": True}, None, None]


def test_stream_usage_true_never_resends(analytics, server, chat):
    client = wrap_openai(
        openai.OpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0), stream_usage=True
    )
    chat(REJECTED)
    with pytest.raises(openai.BadRequestError):
        client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True)
    assert len(server.requests) == 1


@pytest.mark.parametrize(("stream_usage", "sent"), [(True, {"include_usage": True}), (False, None)])
def test_stream_usage_option_wins(analytics, server, chat, stream_usage, sent):
    client = wrap_openai(
        openai.OpenAI(api_key="test", base_url="https://api.openai.com/v1", max_retries=0).with_options(
            base_url=f"{server.url}/v1"
        ),
        stream_usage=stream_usage,
    )
    chat({"sse": sse(stream_chunks(usage=stream_usage))})
    with ai_interaction(user_id="u"):
        chunks = list(client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True))
    assert server.requests[0].get("stream_options") == sent
    assert all(c.choices for c in chunks)  # an injected usage chunk is hidden


def test_a_copy_keeps_the_stream_usage_option(analytics, server, chat):
    never = wrap_openai(
        openai.OpenAI(api_key="test", base_url="https://api.openai.com/v1", max_retries=0), stream_usage=False
    ).with_options(base_url=f"{server.url}/v1")
    chat({"sse": sse(stream_chunks(usage=False))})
    with ai_interaction(user_id="u"):
        list(never.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True))
    assert "stream_options" not in server.requests[0]  # an explicit option is inherited


def test_a_callers_own_usage_chunk_is_kept(analytics, client, chat):
    chat({"sse": sse(stream_chunks())})
    chunks = list(
        client.chat.completions.create(
            model="gpt-4o-mini", messages=[], stream=True, stream_options={"include_usage": True}
        )
    )
    assert chunks[-1].usage is not None and not chunks[-1].choices


@pytest.mark.parametrize("where", ["code", "body"])
def test_quota_and_rate_limit_codes_are_rate_limits(where):
    import httpx

    from rudderstack.ai._core import error_type_for_exception

    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    body = (
        {"code": "insufficient_quota", "message": "quota"}
        if where == "code"
        else {"error": {"code": "rate_limit_exceeded"}}
    )
    assert error_type_for_exception(openai.APIError("stream failed", request, body=body)) == "rate_limit"


# ------------------------------------------------------------------ stream details


def test_long_streamed_tool_arguments_stay_linear(analytics, client, chat):
    base = {"id": "chatcmpl-long", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4o-mini"}
    start = {
        "index": 0,
        "id": "call_long",
        "type": "function",
        "function": {"name": "write", "arguments": '{"x":"'},
    }
    pieces = [{"index": 0, "function": {"arguments": "a"}} for _ in range(20_000)]
    chunks = [
        {**base, "choices": [{"index": 0, "delta": {"tool_calls": [start]}, "finish_reason": None}]},
        *(
            {**base, "choices": [{"index": 0, "delta": {"tool_calls": [p]}, "finish_reason": None}]}
            for p in pieces
        ),
        {
            **base,
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"}'}}]},
                    "finish_reason": None,
                }
            ],
        },
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
    ]
    chat({"sse": sse(chunks)}, {"sse": sse(chunks)})
    seen = []
    rudderstack.ai.configure(
        event_rules={"tools": {"write": {"event": "wrote", "when": lambda a, r: seen.append(a) or True}}}
    )
    import time

    started = time.monotonic()  # the SDK's own parsing, as the baseline (slow machines, coverage)
    list(unwrap(client).chat.completions.create(model="gpt-4o-mini", messages=[], stream=True))
    plain = time.monotonic() - started
    started = time.monotonic()
    with ai_interaction(user_id="u"):
        list(client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True))
    assert time.monotonic() - started < plain * 3 + 1  # quadratic work would take many times longer
    assert seen == [{"x": "a" * 20_000}]


def test_a_refusal_marks_the_first_token(analytics, client, chat):
    base = {"id": "chatcmpl-r", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4o-mini"}
    chat(
        {
            "sse": sse(
                [
                    {
                        **base,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "refusal": "I can't"},
                                "finish_reason": None,
                            }
                        ],
                    },
                    {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                ]
            )
        }
    )
    with ai_interaction(user_id="u"):
        list(client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True))
    assert "time_to_first_token_ms" in analytics.one("ai_response_received")["properties"]


def custom_tool_rule(seen):
    return {"tools": {"grep": {"event": "grepped", "when": lambda a, r: seen.append(a) or True}}}


def test_streamed_custom_tool_input_reaches_tool_rules_parsed(analytics, client, chat):
    base = {"id": "chatcmpl-c", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4o-mini"}
    first = {"index": 0, "id": "call_c", "type": "custom", "custom": {"name": "grep", "input": '{"q":'}}
    rest = {"index": 0, "custom": {"input": '"x"}'}}
    chat(
        {
            "sse": sse(
                [
                    {
                        **base,
                        "choices": [{"index": 0, "delta": {"tool_calls": [first]}, "finish_reason": None}],
                    },
                    {
                        **base,
                        "choices": [{"index": 0, "delta": {"tool_calls": [rest]}, "finish_reason": None}],
                    },
                    {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
                ]
            )
        }
    )
    seen = []
    rudderstack.ai.configure(event_rules=custom_tool_rule(seen))
    with ai_interaction(user_id="u"):
        list(client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True))
    assert seen == [{"q": "x"}]


def test_json_custom_tool_input_reaches_tool_rules_parsed(analytics, client, chat):
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "call_c", "type": "custom", "custom": {"name": "grep", "input": '{"q": "x"}'}}],
    }
    chat(
        {
            "json": {
                **CHAT_RESPONSE,
                "choices": [{"index": 0, "finish_reason": "tool_calls", "message": message}],
            }
        }
    )
    seen = []
    rudderstack.ai.configure(event_rules=custom_tool_rule(seen))
    with ai_interaction(user_id="u"):
        client.chat.completions.create(model="gpt-4o-mini", messages=[])
    assert seen == [{"q": "x"}]


def test_a_failed_stream_keeps_its_response_id(analytics, client, chat):
    rudderstack.ai.configure(emit_llm_calls=True)
    chunks = stream_chunks(usage=False)[:2]
    text = (
        sse(chunks).removesuffix("data: [DONE]\n\n")
        + 'data: {"error": {"message": "boom", "type": "server_error"}}\n\n'
    )
    chat({"sse": text})
    with pytest.raises(openai.APIError), ai_interaction(user_id="u"):
        list(client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True))
    call = analytics.one("ai_llm_response_received")["properties"]
    assert call["response_id"] == "chatcmpl-s1" and call["error_type"] == "api_error"


def test_a_streamed_background_response_is_tracked(analytics, client, server):
    server.script("responses", {"sse": responses_sse(RESPONSES_RESPONSE)})
    with ai_interaction(user_id="u"):
        list(client.responses.create(model="gpt-4.1", input="hi", background=True, stream=True))
    p = analytics.one("ai_response_received")["properties"]
    assert p["llm_call_count"] == 1 and p["total_input_tokens"] == 300


def test_streamed_response_preserves_requested_model_after_routing(analytics, client, server):
    routed = {**RESPONSES_RESPONSE, "model": "gpt-4.1-mini"}
    server.script("responses", {"sse": responses_sse(routed)})
    with ai_interaction(user_id="u"):
        list(client.responses.create(model="gpt-4.1", input="hi", stream=True))
    p = analytics.one("ai_response_received")["properties"]
    assert p["primary_model"] == "gpt-4.1-mini"
    assert p["usage_breakdown"][0]["requested_model"] == "gpt-4.1"


# ------------------------------------------------------------------ other entry points


def test_with_raw_response_is_tracked(analytics, client, chat):
    chat({"json": CHAT_RESPONSE})
    with ai_interaction(user_id="u"):
        raw = client.chat.completions.with_raw_response.create(model="gpt-4o-mini", messages=[])
    assert raw.parse().id == "chatcmpl-abc" and raw.http_response.status_code == 200
    p = analytics.one("ai_response_received")["properties"]
    assert p["llm_call_count"] == 1 and p["total_input_tokens"] == 1200


async def test_async_with_raw_response_is_tracked(analytics, async_client, chat):
    chat({"json": CHAT_RESPONSE})
    with ai_interaction(user_id="u"):
        raw = await async_client.chat.completions.with_raw_response.create(model="gpt-4o-mini", messages=[])
    assert raw.parse().id == "chatcmpl-abc"
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1


def test_beta_chat_completions_are_tracked(analytics, client, chat):
    chat({"json": CHAT_RESPONSE}, {"sse": sse(stream_chunks())})
    with ai_interaction(user_id="u"):
        client.beta.chat.completions.create(model="gpt-4o-mini", messages=[])
        with client.beta.chat.completions.stream(model="gpt-4o-mini", messages=[]) as stream:
            for _ in stream:
                pass
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 2


def test_beta_responses_create_is_tracked(analytics, client, server):
    if not hasattr(unwrap(client).beta, "responses"):
        pytest.skip("this openai version has no beta.responses")
    server.script(
        "responses",
        {"json": RESPONSES_RESPONSE},
        {"sse": responses_sse({**RESPONSES_RESPONSE, "id": "resp_2"})},
    )
    with ai_interaction(user_id="u"):
        client.beta.responses.create(model="gpt-4.1", input="hi")
        list(client.beta.responses.create(model="gpt-4.1", input="hi", stream=True))
    p = analytics.one("ai_response_received")["properties"]
    assert p["llm_call_count"] == 2 and p["total_input_tokens"] == 600


def test_a_streamed_raw_response_passes_through_untracked(analytics, client, chat):
    chat({"sse": sse(stream_chunks())})
    raw = client.chat.completions.with_raw_response.create(model="gpt-4o-mini", messages=[], stream=True)
    list(raw.parse())
    assert analytics.events == []


def test_streamed_usage_counts_cached_tokens(analytics, client, chat, prices):
    chunks = stream_chunks()
    chunks[-1]["usage"]["prompt_tokens_details"] = {"cached_tokens": 16}
    chat({"sse": sse(chunks)})
    with ai_interaction(user_id="u"):
        list(client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True))
    p = analytics.one("ai_response_received")["properties"]
    assert (p["total_input_tokens"], p["total_cached_input_tokens"]) == (25, 16)
    assert p["total_cost_usd"] == pytest.approx((9 * 0.15 + 16 * 0.075 + 2 * 0.60) / 1e6)


def test_chat_service_tier_is_normalised_and_priced(analytics, client):
    rudderstack.ai.configure(
        emit_llm_calls=True,
        prices={"gpt-4o-mini": {"input_per_mtok": 1, "output_per_mtok": 1, "tier_multipliers": {"fast": 2}}},
    )
    analytics.server.script("chat", {"json": {**CHAT_RESPONSE, "service_tier": "priority"}})
    with ai_interaction(user_id="u"):
        client.chat.completions.create(model="gpt-4o-mini", messages=[])
    call = analytics.one("ai_llm_response_received")["properties"]
    assert call["service_tier"] == "fast"
    assert call["cost_usd"] == pytest.approx(1240 / 1e6 * 2)


def test_responses_hosted_tools_billed_per_call(analytics, client):
    rudderstack.ai.configure(
        emit_llm_calls=True,
        prices={
            "gpt-4.1": {
                "input_per_mtok": 1,
                "output_per_mtok": 1,
                "server_tool_per_call": {"web_search": 0.01},
            }
        },
    )
    reply = {
        **RESPONSES_RESPONSE,
        "service_tier": "default",
        "output": [
            {"type": "web_search_call", "id": "ws_1", "status": "completed", "action": {"type": "search"}},
            {"type": "web_search_call", "id": "ws_2", "status": "completed", "action": {"type": "search"}},
            *RESPONSES_RESPONSE["output"],
        ],
    }
    analytics.server.script("responses", {"json": reply})
    with ai_interaction(user_id="u"):
        client.responses.create(model="gpt-4.1", input="hi")
    call = analytics.one("ai_llm_response_received")["properties"]
    assert (call["service_tier"], call["server_tool_call_count"], call["server_tool_cost_usd"]) == (
        "standard",
        2,
        0.02,
    )
    assert call["cost_usd"] == pytest.approx(320 / 1e6 + 0.02)


@pytest.mark.parametrize(("requested", "sent"), [("gpt-4o-mini", None), ("gpt-4o", "gpt-4o")])
@pytest.mark.parametrize("api", ["chat", "chat_stream", "responses", "responses_stream"])
def test_requested_model_only_when_another_model_served_the_call(
    analytics, client, server, api, requested, sent
):
    served = "gpt-4o-mini-2024-07-18"  # a dated snapshot of gpt-4o-mini: the same model
    with ai_interaction(user_id="u"):
        if api == "chat":
            server.script("chat", {"json": {**CHAT_RESPONSE, "model": served}})
            client.chat.completions.create(model=requested, messages=[])
        elif api == "chat_stream":
            chunks = [{**chunk, "model": served} for chunk in stream_chunks()]
            server.script("chat", {"sse": sse(chunks)})
            list(client.chat.completions.create(model=requested, messages=[], stream=True))
        elif api == "responses":
            server.script("responses", {"json": {**RESPONSES_RESPONSE, "model": served}})
            client.responses.create(model=requested, input="hi")
        else:
            server.script("responses", {"sse": responses_sse({**RESPONSES_RESPONSE, "model": served})})
            list(client.responses.create(model=requested, input="hi", stream=True))
    (entry,) = analytics.one("ai_response_received")["properties"]["usage_breakdown"]
    assert (entry["model"], entry.get("requested_model")) == (served, sent)


def _then_error(text):
    return (
        text.removesuffix("data: [DONE]\n\n")
        + 'data: {"error": {"message": "boom", "type": "server_error"}}\n\n'
    )


def test_a_chat_stream_failing_after_its_usage_keeps_that_usage(analytics, client, chat):
    rudderstack.ai.configure(emit_llm_calls=True)
    chat({"sse": _then_error(sse(stream_chunks()))})
    with pytest.raises(openai.APIError), ai_interaction(user_id="u"):
        list(client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True))
    call = analytics.one("ai_llm_response_received")["properties"]
    assert (call["input_tokens"], call["output_tokens"], call["error_type"]) == (25, 2, "api_error")
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["total_input_tokens"], p["total_output_tokens"]) == (1, 25, 2)


def test_a_responses_stream_failing_after_its_terminal_event_keeps_its_usage(analytics, client, server):
    rudderstack.ai.configure(emit_llm_calls=True)
    server.script("responses", {"sse": _then_error(responses_sse(RESPONSES_RESPONSE))})
    with pytest.raises(openai.APIError), ai_interaction(user_id="u"):
        list(client.responses.create(model="gpt-4.1", input="hi", stream=True))
    call = analytics.one("ai_llm_response_received")["properties"]
    assert (call["input_tokens"], call["output_tokens"], call["error_type"]) == (300, 20, "api_error")
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["total_input_tokens"], p["total_output_tokens"]) == (1, 300, 20)


@pytest.mark.parametrize("explicit_status", [None, "success"])
def test_end_before_consuming_provider_stream_records_empty_answer(analytics, client, chat, explicit_status):
    chat({"sse": sse(stream_chunks())})
    with ai_interaction(user_id="u") as interaction:
        stream = client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True)
        interaction.end(status=explicit_status)
        list(stream)
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == (explicit_status or "cancelled")
    assert p["total_tokens"] == 0
    assert "response_text" not in p


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_raw_streaming_without_the_agents_integration_reports_no_error(analytics, client, monkeypatch, api):
    from rudderstack.ai import _core

    monkeypatch.setattr(_core, "framework_stream", None)  # rudderstack.ai.openai_agents never imported
    errors = []
    rudderstack.ai.configure(on_error=lambda error, info: errors.append(error))
    resource = client.chat.completions if api == "chat" else client.responses
    request = {"messages": [{"role": "user", "content": "hi"}]} if api == "chat" else {"input": "hi"}
    with ai_interaction(user_id="u"):
        with resource.with_streaming_response.create(model="gpt-test", stream=True, **request) as response:
            list(response.iter_lines())
    assert errors == []
