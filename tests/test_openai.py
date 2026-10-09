"""The real OpenAI SDK against the local mock API."""

import json

import openai
import pytest
from pydantic import BaseModel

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
                "usage": {"prompt_tokens": 25, "completion_tokens": 2, "total_tokens": 27},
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
    return wrap_openai(openai.OpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0))


@pytest.fixture
async def async_client(server):
    client = wrap_openai(openai.AsyncOpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0))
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
    assert p["finish_reason"] == "stop" and "time_to_first_token_ms" in p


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
    assert p["finish_reason"] == "max_output_tokens" and p["tool_call_count"] == 1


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
    final = {
        **RESPONSES_RESPONSE,
        "id": "resp_t",
        "output": [
            {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "f", "arguments": "{}"}
        ],
    }
    events = responses_sse(final).split("event: response.function_call_arguments.done")[0]
    analytics.server.script("responses", {"sse": events})
    with ai_interaction(user_id="u"):
        list(client.responses.create(model="gpt-4.1", input="hi", stream=True))
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "error" and p["tool_call_count"] == 1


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
