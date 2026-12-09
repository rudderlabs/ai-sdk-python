"""The real Anthropic SDK against the local mock API."""

import json

import anthropic
import pytest
from pydantic import BaseModel

import rudderstack.ai
from conftest import assert_conforms
from rudderstack.ai import ai_interaction, unwrap
from rudderstack.ai.anthropic import wrap_anthropic

MESSAGE = {
    "id": "msg_01",
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-4-5-20250929",
    "content": [
        {"type": "text", "text": "Let me check."},
        {"type": "tool_use", "id": "toolu_1", "name": "lookup_order", "input": {}},
    ],
    "stop_reason": "tool_use",
    "stop_sequence": None,
    "usage": {
        "input_tokens": 380,
        "output_tokens": 430,
        "cache_read_input_tokens": 3200,
        "cache_creation_input_tokens": 0,
    },
}


def sse_events(delta_usage=None, tool=False):
    block = (
        {"type": "tool_use", "id": "toolu_s", "name": "lookup_order", "input": {}}
        if tool
        else {"type": "text", "text": ""}
    )
    delta = (
        {"type": "input_json_delta", "partial_json": "{}"} if tool else {"type": "text_delta", "text": "Hi"}
    )
    events = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_s1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-haiku-4-5-20251001",
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": 120,
                        "output_tokens": 1,
                        "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 500,
                    },
                },
            },
        ),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": block}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": delta}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use" if tool else "end_turn", "stop_sequence": None},
                "usage": delta_usage or {"output_tokens": 15},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events)


@pytest.fixture
def messages(server):
    def script(*items):
        server.script("messages", *items)

    return script


@pytest.fixture
def client(server):
    return wrap_anthropic(anthropic.Anthropic(api_key="test", base_url=server.url, max_retries=0))


@pytest.fixture
async def async_client(server):
    client = wrap_anthropic(anthropic.AsyncAnthropic(api_key="test", base_url=server.url, max_retries=0))
    yield client
    await client.close()


def test_message_normalises_cache_tokens(analytics, client, messages, prices):
    messages({"json": MESSAGE})
    with ai_interaction(user_id="u"):
        message = client.messages.create(model="claude-test", max_tokens=100, messages=[])
    assert message.id == "msg_01"
    event = analytics.one("ai_response_received")
    assert_conforms(event)
    p = event["properties"]
    assert p["total_input_tokens"] == 380 + 3200  # uncached + cache read + cache write
    assert p["total_cached_input_tokens"] == 3200
    assert p["tool_call_count"] == 1 and p["finish_reason"] == "tool_use"
    assert p["total_cost_usd"] == pytest.approx((380 * 3.00 + 3200 * 0.30 + 430 * 15.00) / 1e6)


def test_requested_model_only_when_another_model_served_the_request(analytics, client, messages):
    reply = {**MESSAGE, "content": [{"type": "text", "text": "Hi"}], "stop_reason": "end_turn"}
    messages(
        *(
            {"json": {**reply, "id": f"msg_{m}", "model": m}}
            for m in ("claude-haiku-4-5-20251001", "claude-x")
        )
    )
    with ai_interaction(user_id="u"):
        for _ in range(2):
            client.messages.create(model="claude-haiku-4-5", max_tokens=2, messages=[])
    entries = analytics.one("ai_response_received")["properties"]["usage_breakdown"]
    assert [u.get("requested_model") for u in entries] == [None, "claude-haiku-4-5"]


def test_an_answer_cut_off_at_max_tokens_is_incomplete(analytics, client, messages):
    capped = {**MESSAGE, "content": [{"type": "text", "text": "Once upon"}], "stop_reason": "max_tokens"}
    messages({"json": capped})
    with ai_interaction(user_id="u"):
        client.messages.create(model="claude-test", max_tokens=2, messages=[])
    p = analytics.one("ai_response_received")["properties"]
    assert (p["response_status"], p["error_type"]) == ("incomplete", "length")
    assert p["finish_reason"] == "max_tokens"


def test_extended_thinking_tokens_are_reasoning_tokens(analytics, client, messages):
    usage = {**MESSAGE["usage"], "output_tokens_details": {"thinking_tokens": 300}}
    messages({"json": {**MESSAGE, "usage": usage}}, {"json": MESSAGE})
    with ai_interaction(user_id="u"):
        client.messages.create(model="claude-test", max_tokens=1000, messages=[])
    with ai_interaction(user_id="u"):
        client.messages.create(model="claude-test", max_tokens=1000, messages=[])
    thinking, plain = (e["properties"] for e in analytics.named("ai_response_received"))
    assert (thinking["total_output_tokens"], thinking["total_reasoning_tokens"]) == (430, 300)
    assert thinking["usage_breakdown"][0]["reasoning_tokens"] == 300
    assert "total_reasoning_tokens" not in plain  # none reported: no field, never 0


def test_streamed_thinking_tokens_take_the_last_value(analytics, client, messages):
    messages({"sse": sse_events({"output_tokens": 40, "output_tokens_details": {"thinking_tokens": 25}})})
    with ai_interaction(user_id="u"):
        list(client.messages.create(model="m", max_tokens=100, messages=[], stream=True))
    p = analytics.one("ai_response_received")["properties"]
    assert (p["total_output_tokens"], p["total_reasoning_tokens"]) == (40, 25)


def test_stream_with_cache_write(analytics, client, messages, prices):
    messages({"sse": sse_events()})
    with ai_interaction(user_id="u"):
        stream = client.messages.create(model="claude-test", max_tokens=100, messages=[], stream=True)
        kinds = [event.type for event in stream]
    assert kinds[0] == "message_start" and kinds[-1] == "message_stop"
    p = analytics.one("ai_response_received")["properties"]
    assert p["total_input_tokens"] == 620 and p["total_output_tokens"] == 15
    assert p["finish_reason"] == "end_turn" and "time_to_first_token_ms" in p
    assert p["total_cost_usd"] == pytest.approx((120 * 1.00 + 500 * 1.25 + 15 * 5.00) / 1e6)


@pytest.mark.parametrize(
    ("requested", "sent"),
    [
        ("claude-haiku-4-5", None),
        ("us.anthropic.claude-haiku-4-5-20251001-v1:0", None),  # Bedrock
        ("claude-haiku-4-5@20251001", None),  # Vertex
        ("claude-test", "claude-test"),
    ],
)
def test_a_stream_sends_requested_model_only_when_another_model_served_it(
    analytics, client, messages, requested, sent
):
    messages({"sse": sse_events()})  # served by claude-haiku-4-5-20251001: a dated snapshot is the same model
    with ai_interaction(user_id="u"):
        for _ in client.messages.create(model=requested, max_tokens=100, messages=[], stream=True):
            pass
    (entry,) = analytics.one("ai_response_received")["properties"]["usage_breakdown"]
    assert (entry["model"], entry.get("requested_model")) == ("claude-haiku-4-5", sent)


def test_streamed_tool_use_is_counted(analytics, client, messages):
    messages({"sse": sse_events(tool=True)})
    with ai_interaction(user_id="u"):
        list(client.messages.create(model="m", max_tokens=10, messages=[], stream=True))
    assert analytics.one("ai_response_received")["properties"]["tool_call_count"] == 1


async def test_async_client(analytics, async_client, messages):
    messages({"json": MESSAGE}, {"sse": sse_events()})
    with ai_interaction(user_id="u"):
        await async_client.messages.create(model="claude-test", max_tokens=100, messages=[])
        stream = await async_client.messages.create(
            model="claude-test", max_tokens=100, messages=[], stream=True
        )
        async for _ in stream:
            pass
    p = analytics.one("ai_response_received")["properties"]
    assert p["llm_call_count"] == 2
    assert {e["model"] for e in p["usage_breakdown"]} == {
        "claude-sonnet-4-5",
        "claude-haiku-4-5",
    }


def test_partial_usage_in_message_delta_keeps_cache_tokens(analytics, client, messages):
    # newer API versions repeat input usage in message_delta, with cache fields null
    delta = {
        "output_tokens": 15,
        "input_tokens": 120,
        "cache_read_input_tokens": None,
        "cache_creation_input_tokens": None,
    }
    messages({"sse": sse_events(delta)})
    with ai_interaction(user_id="u"):
        list(client.messages.create(model="m", max_tokens=100, messages=[], stream=True))
    p = analytics.one("ai_response_received")["properties"]
    assert p["total_input_tokens"] == 620  # 120 uncached + 500 cache write, not reset to 120


def test_messages_stream_helper_sync(analytics, client, messages, prices):
    messages({"sse": sse_events()})
    with (
        ai_interaction(user_id="u", intent="greeting"),
        client.messages.stream(model="claude-test", max_tokens=100, messages=[]) as stream,
    ):
        text = "".join(stream.text_stream)
        final = stream.get_final_message()
    assert text == "Hi" and final.id == "msg_s1"
    p = analytics.one("ai_response_received")["properties"]
    assert p["llm_call_count"] == 1 and p["total_input_tokens"] == 620 and p["total_output_tokens"] == 15
    assert p["finish_reason"] == "end_turn" and "time_to_first_token_ms" in p
    assert p["total_cost_usd"] == pytest.approx((120 * 1.00 + 500 * 1.25 + 15 * 5.00) / 1e6)


def test_messages_stream_helper_get_final_message_only(analytics, client, messages):
    messages({"sse": sse_events()})
    with client.messages.stream(model="claude-test", max_tokens=100, messages=[]) as stream:
        stream.get_final_message()  # consumes the stream internally
    p = analytics.one("ai_response_received")["properties"]  # orphan call: its own event
    assert p["trigger"] == "system" and p["total_output_tokens"] == 15


def test_messages_stream_helper_exited_early_is_counted_unpriced(analytics, client, messages, prices):
    messages({"sse": sse_events()})
    with (
        ai_interaction(user_id="u"),
        client.messages.stream(model="claude-test", max_tokens=100, messages=[]) as stream,
    ):
        next(iter(stream))
    p = analytics.one("ai_response_received")["properties"]
    assert p["llm_call_count"] == 1
    assert p["response_status"] == "cancelled" and "total_cost_usd" not in p


def test_server_and_mcp_tool_use_are_counted(analytics, client, messages):
    rudderstack.ai.configure(tool_breakdown=True)
    reply = {
        **MESSAGE,
        "id": "msg_tools",
        "content": [
            {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "x"}},
            {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []},
            {"type": "mcp_tool_use", "id": "mcptoolu_1", "name": "lookup", "server_name": "s", "input": {}},
            {"type": "tool_use", "id": "toolu_1", "name": "lookup_order", "input": {}},
            {"type": "text", "text": "done"},
        ],
    }
    messages({"json": reply})
    with ai_interaction(user_id="u"):
        client.beta.messages.create(model="claude-test", max_tokens=10, messages=[])
    props = analytics.one("ai_response_received")["properties"]
    assert props["tool_call_count"] == 3
    assert {e["tool_name"]: e.get("mcp_server") for e in props["tool_breakdown"]} == {
        "lookup": "s",
        "lookup_order": None,
        "web_search": None,
    }


def test_streamed_server_tool_use_is_counted(analytics, client, messages):
    sse = sse_events().replace(
        '"content_block": {"type": "text", "text": ""}',
        '"content_block": {"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {}}',
    )
    sse = sse.replace(
        '{"type": "text_delta", "text": "Hi"}', '{"type": "input_json_delta", "partial_json": "{}"}'
    )
    messages({"sse": sse})
    with ai_interaction(user_id="u"):
        list(client.messages.create(model="claude-test", max_tokens=10, messages=[], stream=True))
    assert analytics.one("ai_response_received")["properties"]["tool_call_count"] == 1


async def test_messages_stream_helper_async(analytics, async_client, messages):
    messages({"sse": sse_events()})
    with ai_interaction(user_id="u"):
        async with async_client.messages.stream(model="claude-test", max_tokens=100, messages=[]) as stream:
            chunks = [t async for t in stream.text_stream]
            final = await stream.get_final_message()
    assert chunks == ["Hi"] and final.usage.output_tokens == 15
    p = analytics.one("ai_response_received")["properties"]
    assert p["llm_call_count"] == 1 and p["total_input_tokens"] == 620


def test_messages_stream_helper_error_on_enter(analytics, client):
    rudderstack.ai.configure(emit_llm_calls=True)
    client = wrap_anthropic(unwrap(client), call_purpose="answer", fallback_used=True, byok=True)
    with (
        pytest.raises(anthropic.RateLimitError),
        ai_interaction(user_id="u"),
        client.messages.stream(model="mock-rate-limited", max_tokens=10, messages=[]),
    ):
        pass
    assert analytics.one("ai_response_received")["properties"]["error_type"] == "rate_limit"
    for event in analytics.named("ai_llm_response_received"):
        assert event["properties"]["call_purpose"] == "answer"
        assert event["properties"]["fallback_used"] is True
        assert event["properties"]["byok"] is True


async def test_async_messages_stream_helper_error_on_enter(analytics, async_client):
    rudderstack.ai.configure(emit_llm_calls=True)
    async_client = wrap_anthropic(unwrap(async_client), call_purpose="answer", fallback_used=True, byok=True)
    with pytest.raises(anthropic.RateLimitError), ai_interaction(user_id="u"):
        async with async_client.messages.stream(model="mock-rate-limited", max_tokens=10, messages=[]):
            pass
    assert analytics.one("ai_response_received")["properties"]["error_type"] == "rate_limit"
    for event in analytics.named("ai_llm_response_received"):
        assert event["properties"]["call_purpose"] == "answer"
        assert event["properties"]["fallback_used"] is True
        assert event["properties"]["byok"] is True


def test_messages_parse(analytics, client, messages):
    if not hasattr(anthropic.resources.Messages, "parse"):
        pytest.skip("messages.parse needs anthropic 0.77.0 or later")

    class Answer(BaseModel):
        text: str

    reply = {
        **MESSAGE,
        "id": "msg_parse",
        "stop_reason": "end_turn",
        "content": [{"type": "text", "text": '{"text": "ok"}'}],
    }
    messages({"json": reply})
    with ai_interaction(user_id="u"):
        parsed = client.messages.parse(model="claude-test", max_tokens=100, messages=[], output_format=Answer)
    assert parsed.parsed_output == Answer(text="ok")
    assert analytics.one("ai_response_received")["properties"]["total_input_tokens"] == 3580


def test_beta_messages(analytics, client, messages):
    messages({"json": MESSAGE}, {"sse": sse_events()})
    with ai_interaction(user_id="u"):
        client.beta.messages.create(model="claude-test", max_tokens=100, messages=[])
        with client.beta.messages.stream(model="claude-test", max_tokens=100, messages=[]) as stream:
            stream.until_done()
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 2


def test_error_recorded_and_reraised(analytics, client):
    with pytest.raises(anthropic.APIStatusError), ai_interaction(user_id="u"):
        client.messages.create(model="mock-overloaded", max_tokens=10, messages=[])
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "error" and p["llm_call_count"] == 1


def test_stream_broken_midway_is_an_error(analytics, client, messages):
    broken = (
        sse_events().split("event: content_block_stop")[0] + 'event: error\ndata: {"type": "error", '
        '"error": {"type": "overloaded_error", "message": "busy"}}\n\n'
    )
    messages({"sse": broken})
    with pytest.raises(anthropic.APIStatusError), ai_interaction(user_id="u"):
        list(client.messages.create(model="m", max_tokens=10, messages=[], stream=True))
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "error"


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("aws.bedrock", "us.anthropic.claude-sonnet-4-5-20250929-v2:0"),
        ("gcp.vertex_ai", "claude-sonnet-4-5@20250929"),
    ],
)
def test_adapter_level_cloud_provider_label_and_pricing(local_analytics, server, messages, provider, model):
    rudderstack.ai.register_price("claude-sonnet-4-5", input_per_mtok=3, output_per_mtok=15)
    messages({"json": {**MESSAGE, "model": model}})
    client = wrap_anthropic(
        anthropic.Anthropic(api_key="test", base_url=server.url, max_retries=0),
        analytics=local_analytics.client,
        provider=provider,
    )
    with ai_interaction(user_id="u", conversation_id="c"):
        client.messages.create(model=model, max_tokens=100, messages=[])
    assert local_analytics.names() == ["ai_user_prompt_created", "ai_response_received"]
    props = local_analytics.events[1]["properties"]
    assert props["primary_provider"] == provider and props["total_cost_usd"] > 0


def test_with_options_and_passthrough(analytics, client):
    with ai_interaction(user_id="u"):
        client.with_options(timeout=5).messages.create(model="m", max_tokens=10, messages=[])
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1
    assert type(unwrap(client)).__name__ == "Anthropic"
    assert client.messages.count_tokens(model="m", messages=[]).input_tokens == 20


def test_emit_llm_calls(analytics, client, messages):
    rudderstack.ai.configure(emit_llm_calls=True)
    messages({"json": MESSAGE})
    with ai_interaction(user_id="u"):
        client.messages.create(model="claude-test", max_tokens=10, messages=[])
    call = analytics.one("ai_llm_response_received")["properties"]
    assert call["response_id"] == "msg_01" and call["cached_input_tokens"] == 3200


def test_events_tagged_with_anthropic_integration(analytics, client):
    with ai_interaction(user_id="u"):
        client.messages.create(model="claude-test", max_tokens=10, messages=[])
    client.messages.create(model="claude-test", max_tokens=10, messages=[])  # orphan call
    assert analytics.integrations() == ["anthropic"] * 3


def test_tool_use_before_a_stream_failure_is_counted(analytics, client, messages):
    broken = sse_events(tool=True).split("event: content_block_stop")[0]
    broken += (
        'event: error\ndata: {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}\n\n'
    )
    messages({"sse": broken})
    with pytest.raises(anthropic.APIStatusError), ai_interaction(user_id="u"):
        list(client.messages.create(model="claude-test", max_tokens=10, messages=[], stream=True))
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "error" and p["tool_call_count"] == 1


def test_stream_ending_without_message_stop_is_an_error(analytics, client, messages):
    truncated = sse_events().split("event: message_stop")[0]
    messages({"sse": truncated})
    with ai_interaction(user_id="u"):
        list(client.messages.create(model="claude-test", max_tokens=10, messages=[], stream=True))
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "error" and p["error_type"] == "api_error"


def test_one_hour_cache_writes_are_priced_at_their_rate(analytics, client, messages):
    from rudderstack.ai import register_price

    register_price(
        "claude-sonnet-4-5",
        input_per_mtok=1,
        output_per_mtok=0,
        cache_write_per_mtok=2,
        cache_write_1h_per_mtok=4,
    )
    usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation_input_tokens": 1000,
        "cache_creation": {"ephemeral_5m_input_tokens": 600, "ephemeral_1h_input_tokens": 400},
    }
    messages({"json": {**MESSAGE, "usage": usage}})
    with ai_interaction(user_id="u"):
        client.messages.create(model="claude-test", max_tokens=100, messages=[])
    cost = analytics.one("ai_response_received")["properties"]["total_cost_usd"]
    assert cost == pytest.approx((600 * 2 + 400 * 4) / 1e6)


async def test_a_stream_cancelled_mid_way_keeps_the_tokens_seen(analytics, async_client, messages, prices):
    """Task cancellation is a cancelled call: tokens seen so far, response id, never priced."""
    import asyncio

    rudderstack.ai.configure(emit_llm_calls=True)
    first_event = sse_events().split("\n\n")[0] + "\n\n"
    messages({"sse": first_event, "hang_after": True})
    started = asyncio.Event()

    async def consume() -> None:
        stream = await async_client.messages.create(
            model="claude-haiku-4-5", max_tokens=10, messages=[], stream=True
        )
        async for _ in stream:
            started.set()

    with ai_interaction(user_id="u"):
        task = asyncio.ensure_future(consume())
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    call = analytics.one("ai_llm_response_received")["properties"]
    assert call["error_type"] == "cancelled" and call["response_id"] == "msg_s1"
    assert call["input_tokens"] == 620 and "cost_usd" not in call
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "cancelled" and p["total_input_tokens"] == 620


def test_the_beta_tool_runner_is_tracked(analytics, client, server):
    rudderstack.ai.configure(emit_llm_calls=True)
    client = wrap_anthropic(unwrap(client), call_purpose="answer", fallback_used=True, byok=True)
    from anthropic import beta_tool

    @beta_tool
    def lookup_order(order_id: str) -> str:
        """Look up an order."""
        return "shipped"

    server.script(
        "messages",
        {
            "json": {
                **MESSAGE,
                "id": "msg_r1",
                "content": [
                    {"type": "tool_use", "id": "toolu_r", "name": "lookup_order", "input": {"order_id": "7"}}
                ],
            }
        },
        {
            "json": {
                **MESSAGE,
                "id": "msg_r2",
                "content": [{"type": "text", "text": "It shipped."}],
                "stop_reason": "end_turn",
            }
        },
    )
    with ai_interaction(user_id="u"):
        runner = client.beta.messages.tool_runner(
            model="claude-haiku-4-5",
            max_tokens=100,
            tools=[lookup_order],
            messages=[{"role": "user", "content": "7?"}],
        )
        final = runner.until_done()
    assert final.content[0].text == "It shipped."
    p = analytics.one("ai_response_received")["properties"]
    assert p["llm_call_count"] == 2 and p["tool_call_count"] == 1
    for event in analytics.named("ai_llm_response_received"):
        assert event["properties"]["call_purpose"] == "answer"
        assert event["properties"]["fallback_used"] is True
        assert event["properties"]["byok"] is True


async def test_the_async_beta_tool_runner_is_tracked(analytics, async_client, server):
    rudderstack.ai.configure(emit_llm_calls=True)
    async_client = wrap_anthropic(unwrap(async_client), call_purpose="answer", fallback_used=True, byok=True)
    from anthropic import beta_async_tool

    @beta_async_tool
    async def lookup_order(order_id: str) -> str:
        """Look up an order."""
        return "shipped"

    tool_use = {"type": "tool_use", "id": "toolu_a", "name": "lookup_order", "input": {"order_id": "7"}}
    server.script(
        "messages",
        {"json": {**MESSAGE, "id": "msg_a1", "content": [tool_use]}},
        {
            "json": {
                **MESSAGE,
                "id": "msg_a2",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
            }
        },
    )
    with ai_interaction(user_id="u"):
        runner = async_client.beta.messages.tool_runner(
            model="claude-haiku-4-5",
            max_tokens=100,
            tools=[lookup_order],
            messages=[{"role": "user", "content": "7?"}],
        )
        await runner.until_done()
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 2
    for event in analytics.named("ai_llm_response_received"):
        assert event["properties"]["call_purpose"] == "answer"
        assert event["properties"]["fallback_used"] is True
        assert event["properties"]["byok"] is True


def test_service_tier_web_searches_and_one_hour_writes_are_reported(analytics, client, messages):
    rudderstack.ai.configure(
        emit_llm_calls=True,
        prices={
            "claude-sonnet-4-5": {
                "input_per_mtok": 3,
                "output_per_mtok": 15,
                "tier_multipliers": {"batch": 0.5},
                "server_tool_per_call": {"web_search": 0.01},
            }
        },
    )
    usage = {
        **MESSAGE["usage"],
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 300,
        "cache_creation": {"ephemeral_1h_input_tokens": 100, "ephemeral_5m_input_tokens": 200},
        "service_tier": "batch",
        "server_tool_use": {"web_search_requests": 2, "web_fetch_requests": 0},
    }
    messages({"json": {**MESSAGE, "usage": usage}})
    with ai_interaction(user_id="u"):
        client.messages.create(model="claude-test", max_tokens=100, messages=[])
    call = analytics.one("ai_llm_response_received")["properties"]
    assert (call["service_tier"], call["cache_write_1h_tokens"]) == ("batch", 100)
    assert (call["server_tool_call_count"], call["server_tool_cost_usd"]) == (2, 0.02)
    assert call["cost_usd"] == pytest.approx(((380 + 300) * 3 + 430 * 15) / 1e6 * 0.5 + 0.02)
    [entry] = analytics.one("ai_response_received")["properties"]["usage_breakdown"]
    assert entry["service_tier"] == "batch"


def test_priority_tier_is_other_and_fast_mode_is_fast(analytics, client, messages):
    rudderstack.ai.configure(emit_llm_calls=True)
    priority = {**MESSAGE["usage"], "service_tier": "priority"}
    fast = {**MESSAGE["usage"], "service_tier": "standard", "speed": "fast"}
    messages({"json": {**MESSAGE, "usage": priority}}, {"json": {**MESSAGE, "id": "msg_02", "usage": fast}})
    with ai_interaction(user_id="u"):
        client.messages.create(model="m", max_tokens=10, messages=[])
        client.messages.create(model="m", max_tokens=10, messages=[])
    tiers = [e["properties"]["service_tier"] for e in analytics.named("ai_llm_response_received")]
    assert tiers == ["other", "fast"]


def test_streamed_service_tier_and_web_searches(analytics, client, messages):
    rudderstack.ai.configure(emit_llm_calls=True)
    messages(
        {"sse": sse_events(delta_usage={"output_tokens": 15, "server_tool_use": {"web_search_requests": 1}})}
    )
    with ai_interaction(user_id="u"):
        list(client.messages.create(model="m", max_tokens=10, messages=[], stream=True))
    call = analytics.one("ai_llm_response_received")["properties"]
    assert call["server_tool_call_count"] == 1


def test_a_stream_failing_after_message_start_keeps_its_usage(analytics, client, messages):
    rudderstack.ai.configure(emit_llm_calls=True)
    broken = sse_events().split("event: content_block_stop")[0] + (
        'event: error\ndata: {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}\n\n'
    )
    messages({"sse": broken})
    with pytest.raises(anthropic.APIStatusError), ai_interaction(user_id="u"):
        list(client.messages.create(model="claude-test", max_tokens=10, messages=[], stream=True))
    call = analytics.one("ai_llm_response_received")["properties"]
    assert (call["input_tokens"], call["output_tokens"], call["cache_write_tokens"]) == (620, 1, 500)
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["total_input_tokens"], p["error_type"]) == (1, 620, "api_error")


def test_raw_streaming_without_the_agents_integration_reports_no_error(
    analytics, client, messages, monkeypatch
):
    from rudderstack.ai import _core

    monkeypatch.setattr(_core, "framework_stream", None)  # rudderstack.ai.openai_agents never imported
    messages({"sse": sse_events()})
    errors = []
    rudderstack.ai.configure(on_error=lambda error, info: errors.append(error))
    with ai_interaction(user_id="u"):
        with client.messages.with_streaming_response.create(
            model="claude-test", max_tokens=10, messages=[], stream=True
        ) as response:
            list(response.iter_lines())
    assert errors == []
