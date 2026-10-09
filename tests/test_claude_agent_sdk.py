"""The real Claude Agent SDK ``query()`` against a scripted CLI transport (no subprocess, no network).

The examples' end-to-end tests run the bundled Claude Code CLI against the mock API instead.
"""

import asyncio
import dataclasses
import json

import pytest
from claude_agent_sdk import ResultMessage, Transport

from rudderstack.ai import ai_context, ai_interaction
from rudderstack.ai.claude_agent_sdk import record_claude_result, tracked_messages, tracked_query

MAIN = "claude-opus-4-1-20250805"
SUB = "claude-haiku-4-5-20251001"

MODEL_USAGE = {
    MAIN: {
        "inputTokens": 2000,
        "outputTokens": 800,
        "cacheReadInputTokens": 10000,
        "cacheCreationInputTokens": 1000,
        "webSearchRequests": 0,
        "costUSD": 0.2385,
        "contextWindow": 200000,
        "maxOutputTokens": 32000,
        "provider": "firstParty",
    },
    SUB: {
        "inputTokens": 1500,
        "outputTokens": 100,
        "cacheReadInputTokens": 0,
        "cacheCreationInputTokens": 0,
        "webSearchRequests": 0,
        "costUSD": 0.003,
        "contextWindow": 200000,
        "maxOutputTokens": 32000,
        "provider": "bedrock",
    },
}


def assistant(message_id, model, content, parent=None):
    return {
        "type": "assistant",
        "parent_tool_use_id": parent,
        "session_id": "sess_1",
        "message": {"id": message_id, "model": model, "role": "assistant", "content": content},
    }


def result_frame(is_error=False, subtype="success", **extra):
    return {
        "type": "result",
        "subtype": subtype,
        "duration_ms": 9000,
        "duration_api_ms": 8000,
        "is_error": is_error,
        "num_turns": 4,
        "session_id": "sess_1",
        "total_cost_usd": 0.2415,
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 50, "output_tokens": 900},
        "result": "Refund issued for order 7.",
        "modelUsage": MODEL_USAGE,
        **extra,
    }


SCRIPT = [
    assistant("m1", MAIN, [{"type": "text", "text": "Checking the order."}]),
    assistant("m1", MAIN, [{"type": "tool_use", "id": "t1", "name": "Task", "input": {}}]),
    assistant(
        "m2", SUB, [{"type": "tool_use", "id": "t2", "name": "lookup_order", "input": {}}], parent="t1"
    ),
    assistant("m3", MAIN, [{"type": "text", "text": "Refund issued."}]),
    result_frame(),
]


class ScriptedCLITransport(Transport):
    """Speaks the CLI's stream-JSON protocol: answers control requests, then plays a script."""

    def __init__(self, script, fail_with=None):
        self.script = script
        self.fail_with = fail_with
        self.queue: asyncio.Queue = asyncio.Queue()
        self.ready = False
        self.prompts = []

    async def connect(self):
        self.ready = True

    async def write(self, data):
        message = json.loads(data)
        if message.get("type") == "control_request":
            await self.queue.put(
                {
                    "type": "control_response",
                    "response": {"subtype": "success", "request_id": message["request_id"], "response": {}},
                }
            )
        elif message.get("type") == "user":
            self.prompts.append(message["message"]["content"])
            for frame in self.script:
                await self.queue.put(frame)
            await self.queue.put(None)

    async def read_messages(self):
        while True:
            frame = await self.queue.get()
            if frame is None:
                if self.fail_with:
                    raise self.fail_with
                return
            yield frame

    async def close(self):
        self.ready = False

    def is_ready(self):
        return self.ready

    async def end_input(self):
        pass


async def test_tracked_query_is_a_drop_in_for_query(analytics):
    transport = ScriptedCLITransport(SCRIPT)
    with ai_context(user_id="user_42", conversation_id="conv_5"):
        messages = [
            m
            async for m in tracked_query(
                prompt="refund order 7", transport=transport, feature="support_agent", intent="refund_request"
            )
        ]
    assert transport.prompts == ["refund order 7"]
    assert len(messages) == 5 and isinstance(messages[-1], ResultMessage)  # passed through unchanged
    prompt = analytics.one("ai_user_prompt_created")
    p = analytics.one("ai_response_received")["properties"]
    assert prompt["properties"]["intent"] == "refund_request" and p["feature"] == "support_agent"
    assert p["primary_model"] == MAIN  # main agent, not the subagent
    assert p["total_cost_usd"] == pytest.approx(0.2415)  # SDK-reported cost, no prices registered
    assert p["llm_call_count"] == 3  # m1, m3 (main) + m2 (sub): distinct message IDs
    assert p["tool_call_count"] == 2
    assert p["total_input_tokens"] == (2000 + 10000 + 1000) + 1500  # uncached + cache read + cache write
    assert p["total_cached_input_tokens"] == 10000
    assert p["finish_reason"] == "end_turn" and "time_to_first_token_ms" in p
    assert {e["model"]: e["call_count"] for e in p["usage_breakdown"]} == {MAIN: 2, SUB: 1}
    assert {e["model"]: e["provider"] for e in p["usage_breakdown"]} == {
        MAIN: "anthropic",
        SUB: "aws.bedrock",
    }
    assert analytics.integrations() == ["claude-agent-sdk"] * 2


async def test_model_usage_aliases_map_to_the_dated_api_model(analytics):
    dated, alias, internal = "claude-haiku-4-5-20251001", "claude-haiku-4-5", "claude-haiku-5-5"
    usage = {
        "inputTokens": 10,
        "outputTokens": 5,
        "cacheReadInputTokens": 0,
        "cacheCreationInputTokens": 0,
        "webSearchRequests": 0,
        "contextWindow": 200000,
        "maxOutputTokens": 32000,
        "provider": "firstParty",
    }
    script = [
        assistant("a1", dated, [{"type": "text", "text": "Checking."}]),
        assistant("a2", dated, [{"type": "text", "text": "Done."}]),
        {
            **result_frame(),
            "modelUsage": {alias: {**usage, "costUSD": 0.02}, internal: {**usage, "costUSD": 0.001}},
        },
    ]
    async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script), user_id="u"):
        pass
    p = analytics.one("ai_response_received")["properties"]
    assert p["primary_model"] == dated
    calls = {e["model"]: e["call_count"] for e in p["usage_breakdown"]}
    assert calls == {dated: 2, internal: 1}  # never seen in an assistant message: alias kept


async def test_primary_provider_follows_the_main_models_usage_entry(analytics):
    usage = {**MODEL_USAGE[MAIN], "provider": "bedrock"}
    script = [*SCRIPT[:-1], {**result_frame(), "modelUsage": {MAIN: usage, SUB: MODEL_USAGE[SUB]}}]
    async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script), user_id="u"):
        pass
    p = analytics.one("ai_response_received")["properties"]
    assert p["primary_model"] == MAIN and p["primary_provider"] == "aws.bedrock"


async def test_server_tool_use_blocks_are_counted(analytics):
    content = [{"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "x"}}]
    script = [assistant("s1", MAIN, content), result_frame()]
    async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script), user_id="u"):
        pass
    assert analytics.one("ai_response_received")["properties"]["tool_call_count"] == 1


async def test_foundry_maps_to_the_otel_azure_ai_inference_name(analytics):
    script = [
        *SCRIPT[:-1],
        {**result_frame(), "modelUsage": {MAIN: {**MODEL_USAGE[MAIN], "provider": "foundry"}}},
    ]
    async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script), user_id="u"):
        pass
    assert analytics.one("ai_response_received")["properties"]["primary_provider"] == "azure.ai.inference"


async def test_content_capture_sends_prompt_and_result(analytics):
    import rudderstack.ai

    rudderstack.ai.configure(capture_content=True)
    async for _ in tracked_query(
        prompt="refund order 7", transport=ScriptedCLITransport(SCRIPT), user_id="u"
    ):
        pass
    assert analytics.one("ai_user_prompt_created")["properties"]["prompt_text"] == "refund order 7"
    assert (
        analytics.one("ai_response_received")["properties"]["response_text"] == "Refund issued for order 7."
    )


async def test_tracked_query_inside_caller_interaction_with_adapter_client(local_analytics):
    with ai_interaction(user_id="u", conversation_id="c", feature="ops_agent") as interaction:
        async for _ in tracked_query(
            prompt="q", transport=ScriptedCLITransport(SCRIPT), analytics=local_analytics.client
        ):
            pass
        interaction.set_outcome("resolved")
    assert local_analytics.names() == ["ai_user_prompt_created", "ai_response_received"]
    p = local_analytics.events[1]["properties"]
    assert p["interaction_id"] == interaction.id and p["outcome"] == "resolved"
    assert p["total_cost_usd"] == pytest.approx(0.2415)


async def test_error_result_text_is_not_sent_as_response_text(analytics):
    import rudderstack.ai

    rudderstack.ai.configure(capture_content=True)
    script = [result_frame(is_error=True, subtype="error_during_execution")]
    async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script), user_id="u"):
        pass
    assert "response_text" not in analytics.one("ai_response_received")["properties"]


async def test_error_result_inside_caller_interaction_sets_its_status(analytics):
    script = [*SCRIPT[:1], result_frame(is_error=True, subtype="error_max_turns")]
    with ai_interaction(user_id="u"):
        async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script)):
            pass
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "error" and p["error_type"] == "max_turns"


async def test_early_close_inside_caller_interaction_is_cancelled(analytics):
    with ai_interaction(user_id="u"):
        messages = tracked_query(prompt="q", transport=ScriptedCLITransport(SCRIPT))
        async for _ in messages:
            break
        await messages.aclose()
    assert analytics.one("ai_response_received")["properties"]["response_status"] == "cancelled"


async def test_later_successful_call_overrides_a_failed_query(analytics):
    script = [result_frame(is_error=True, subtype="error_max_turns")]
    with ai_interaction(user_id="u") as interaction:
        async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script)):
            pass
        interaction.record_call(provider="anthropic", model="m", input_tokens=1, output_tokens=1)
    assert analytics.one("ai_response_received")["properties"]["response_status"] == "success"


async def test_tracked_query_error_result(analytics):
    script = [*SCRIPT[:1], result_frame(is_error=True, subtype="error_max_turns")]
    async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script), user_id="u"):
        pass
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "error" and p["error_type"] == "max_turns"


async def test_api_error_status_on_success_subtype(analytics):
    script = [result_frame(is_error=True, subtype="success", api_error_status=429)]
    async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script), user_id="u"):
        pass
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "error" and p["error_type"] == "rate_limit"


@pytest.mark.skipif(
    "terminal_reason" not in {f.name for f in dataclasses.fields(ResultMessage)},
    reason="this claude-agent-sdk version does not report terminal_reason",
)
async def test_aborted_turn_is_cancelled(analytics):
    script = [result_frame(terminal_reason="aborted_streaming")]
    async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script), user_id="u"):
        pass
    assert analytics.one("ai_response_received")["properties"]["response_status"] == "cancelled"


async def test_stream_without_result_is_an_error(analytics):
    async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(SCRIPT[:2]), user_id="u"):
        pass
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "error" and p["error_type"] == "no_result"


async def test_transport_failure_is_reraised_and_recorded(analytics):
    transport = ScriptedCLITransport(SCRIPT[:1], fail_with=ConnectionError("CLI died"))
    with pytest.raises(Exception, match="CLI died"):
        async for _ in tracked_query(prompt="q", transport=transport, user_id="u"):
            pass
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "error"


async def test_early_close_is_cancelled(analytics):
    messages = tracked_query(prompt="q", transport=ScriptedCLITransport(SCRIPT), user_id="u")
    async for _ in messages:
        break
    await messages.aclose()  # async generators are closed explicitly (or by contextlib.aclosing)
    assert analytics.one("ai_response_received")["properties"]["response_status"] == "cancelled"


async def test_tracked_messages_wraps_any_stream(analytics):
    async def stream():
        yield ResultMessage(
            subtype="success",
            duration_ms=1,
            duration_api_ms=1,
            is_error=False,
            num_turns=1,
            session_id="s",
            total_cost_usd=0.01,
            usage={"input_tokens": 5, "output_tokens": 2},
        )

    out = [m async for m in tracked_messages(stream(), user_id="u", conversation_id="c")]
    assert len(out) == 1
    p = analytics.one("ai_response_received")["properties"]
    assert p["total_cost_usd"] == 0.01 and p["llm_call_count"] == 1 and p["total_tokens"] == 7


def test_record_result_standalone_error(analytics):
    message = ResultMessage(
        subtype="error_max_turns",
        duration_ms=1,
        duration_api_ms=1,
        is_error=True,
        num_turns=1,
        session_id="s",
        total_cost_usd=0.24,
        model_usage=MODEL_USAGE,
    )
    record_claude_result(message, user_id="u", feature="agent")
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "error" and p["error_type"] == "max_turns"
    assert p["primary_model"] == MAIN  # highest-cost model fallback
    assert analytics.integrations() == ["claude-agent-sdk"]


def test_record_result_into_active_interaction_without_ending(analytics):
    message = ResultMessage(
        subtype="success",
        duration_ms=1,
        duration_api_ms=1,
        is_error=False,
        num_turns=1,
        session_id="s",
        model_usage=MODEL_USAGE,
    )
    with ai_interaction(user_id="u") as interaction:
        assert record_claude_result(message, end=False) is None
        assert not interaction.ended
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 2


async def test_owned_query_with_adapter_client_tags_prompt_too(local_analytics):
    async for _ in tracked_query(
        prompt="q", transport=ScriptedCLITransport(SCRIPT), analytics=local_analytics.client, user_id="u"
    ):
        pass
    assert local_analytics.integrations() == ["claude-agent-sdk"] * 2


def test_standalone_result_counts_calls_from_num_turns(analytics):
    message = ResultMessage(
        subtype="success",
        duration_ms=1,
        duration_api_ms=1,
        is_error=False,
        num_turns=4,
        session_id="s",
        model_usage=MODEL_USAGE,
    )
    record_claude_result(message, user_id="u")
    calls = {
        e["model"]: e["call_count"]
        for e in analytics.one("ai_response_received")["properties"]["usage_breakdown"]
    }
    assert calls == {MAIN: 4, SUB: 1}  # the most expensive model gets num_turns
