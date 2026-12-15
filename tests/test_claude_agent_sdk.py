"""The real Claude Agent SDK ``query()`` against a scripted CLI transport (no subprocess, no network)."""

import asyncio
import contextlib
import dataclasses
import gc
import json
from pathlib import Path
from uuid import uuid4

import pytest
from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock, Transport

import rudderstack.ai
from claude_agent_support import result as _result
from claude_agent_support import result as _shared_result
from rudderstack.ai import ai_context, ai_interaction
from rudderstack.ai.claude_agent_sdk import record_claude_result, tracked_messages, tracked_query

MAIN = "claude-opus-4-1-20250805"
SUB = "claude-haiku-4-5-20251001"
MAIN_MODEL = "claude-opus-4-1"
SUB_MODEL = "claude-haiku-4-5"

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
    assert p["primary_model"] == MAIN_MODEL  # main agent, not the subagent
    assert p["total_cost_usd"] == pytest.approx(0.2415)  # SDK-reported cost, no prices registered
    assert p["llm_call_count"] == 3  # m1, m3 (main) + m2 (sub): distinct message IDs
    assert p["tool_call_count"] == 2
    assert p["total_input_tokens"] == (2000 + 10000 + 1000) + 1500  # uncached + cache read + cache write
    assert p["total_cached_input_tokens"] == 10000
    assert p["finish_reason"] == "end_turn" and "time_to_first_token_ms" in p
    assert {e["model"]: e["call_count"] for e in p["usage_breakdown"]} == {MAIN_MODEL: 2, SUB_MODEL: 1}
    assert {e["model"]: e["provider"] for e in p["usage_breakdown"]} == {
        MAIN_MODEL: "anthropic",
        SUB_MODEL: "aws.bedrock",
    }
    assert analytics.integrations() == ["claude-agent-sdk"] * 2


async def test_empty_model_usage_counts_main_loop_calls_across_models(analytics):
    script = [
        assistant("sonnet", "claude-sonnet-4-5-20250929", [{"type": "text", "text": "Checking."}]),
        assistant("opus", MAIN, [{"type": "text", "text": "Done."}]),
        result_frame(modelUsage={}, num_turns=2),
    ]
    await run_turn(script)
    p = analytics.one("ai_response_received")["properties"]
    assert p["llm_call_count"] == 2
    assert p["primary_model"] == MAIN_MODEL


async def test_empty_model_usage_deduplicates_main_loop_message_ids(analytics):
    script = [*SCRIPT[:2], result_frame(modelUsage={}, num_turns=2)]
    await run_turn(script)
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1


@pytest.mark.parametrize("subagent_model", [MAIN, SUB])
async def test_empty_model_usage_excludes_subagent_calls(analytics, subagent_model):
    child = assistant("child", subagent_model, [{"type": "text", "text": "Found it."}], parent="t1")
    script = [*SCRIPT[:2], child, SCRIPT[3], result_frame(modelUsage={}, num_turns=3)]
    await run_turn(script)
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 2


@pytest.mark.parametrize(("num_turns", "expected"), [(0, 1), (4, 4)])
async def test_empty_model_usage_without_groups_falls_back_to_num_turns(analytics, num_turns, expected):
    await run_turn([result_frame(modelUsage={}, num_turns=num_turns)])
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == expected


async def test_model_usage_thinking_tokens_are_reasoning_tokens_only_when_recorded(analytics):
    usage = {MAIN: {**MODEL_USAGE[MAIN], "thinkingTokens": 300}, SUB: MODEL_USAGE[SUB]}
    script = [*SCRIPT[:-1], result_frame(modelUsage=usage)]
    async for _ in tracked_query(prompt="refund order 7", transport=ScriptedCLITransport(script)):
        pass
    p = analytics.one("ai_response_received")["properties"]
    assert p["total_reasoning_tokens"] == 300  # the subagent's model records none: no field, never 0
    entries = {e["model"]: e for e in p["usage_breakdown"]}
    assert entries[MAIN_MODEL]["reasoning_tokens"] == 300 and "reasoning_tokens" not in entries[SUB_MODEL]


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
    assert p["primary_model"] == "claude-haiku-4-5"
    calls = {e["model"]: e["call_count"] for e in p["usage_breakdown"]}
    assert calls == {
        "claude-haiku-4-5": 2
    }  # model_usage-only CLI bookkeeping calls are not customer LLM calls
    assert p["total_input_tokens"] == 10 and p["total_output_tokens"] == 5
    assert p["total_cost_usd"] == pytest.approx(0.02)


async def test_provider_form_model_usage_matches_observed_assistant_model(analytics):
    provider_model = "anthropic.claude-haiku-4-5-20251001-v1:0"
    usage = {
        "inputTokens": 10,
        "outputTokens": 5,
        "cacheReadInputTokens": 0,
        "cacheCreationInputTokens": 0,
        "webSearchRequests": 0,
        "contextWindow": 200000,
        "maxOutputTokens": 32000,
        "costUSD": 0.02,
        "provider": "bedrock",
    }
    script = [
        assistant("a1", provider_model, [{"type": "text", "text": "Done."}]),
        {**result_frame(), "modelUsage": {"claude-haiku-4-5": usage}},
    ]
    async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script), user_id="u"):
        pass
    p = analytics.one("ai_response_received")["properties"]
    assert p["primary_model"] == "claude-haiku-4-5" and p["primary_provider"] == "aws.bedrock"
    assert p["usage_breakdown"] == [
        {
            "provider": "aws.bedrock",
            "model": "claude-haiku-4-5",
            "call_count": 1,
            "input_tokens": 10,
            "output_tokens": 5,
            "cached_input_tokens": 0,
            "cache_write_tokens": 0,
            "error_count": 0,
            "cost_usd": 0.02,
            "cost_source": "reported",
            "total_tokens": 15,
        }
    ]


async def test_primary_provider_follows_the_main_models_usage_entry(analytics):
    usage = {**MODEL_USAGE[MAIN], "provider": "bedrock"}
    script = [*SCRIPT[:-1], {**result_frame(), "modelUsage": {MAIN: usage, SUB: MODEL_USAGE[SUB]}}]
    async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script), user_id="u"):
        pass
    p = analytics.one("ai_response_received")["properties"]
    assert p["primary_model"] == MAIN_MODEL and p["primary_provider"] == "aws.bedrock"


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
    assert p["response_status"] == "incomplete" and p["error_type"] == "max_turns"


async def test_query_inside_a_paused_caller_interaction_resumes_when_it_starts(analytics):
    with ai_interaction(user_id="u") as interaction:
        interaction.pause()
        messages = tracked_query(prompt="q", transport=ScriptedCLITransport(SCRIPT))
        async for _ in messages:
            assert not interaction.paused
            break
        await messages.aclose()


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
    assert p["response_status"] == "incomplete" and p["error_type"] == "max_turns"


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


async def test_tracked_messages_later_turn_is_the_persons(analytics):
    """No prompt is known to tracked_messages: a turn that starts with its reply is user, as in Node.js."""

    result = _shared_result

    async def stream():
        yield result()
        yield AssistantMessage(content=[TextBlock(text="again")], model="claude-sonnet-4-5")
        yield result()

    async for _ in tracked_messages(stream(), user_id="u", conversation_id="c"):
        pass
    assert [e["properties"]["trigger"] for e in analytics.named("ai_response_received")] == ["user", "user"]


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
    assert p["response_status"] == "incomplete" and p["error_type"] == "max_turns"
    assert p["primary_model"] == MAIN_MODEL  # highest-cost model fallback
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
    assert calls == {MAIN_MODEL: 4, SUB_MODEL: 1}  # the most expensive model gets num_turns


# Two turns of one real session (claude-agent-sdk 0.2.165, CLI-reported shapes). Turn 2 ran with
# options.resume: its modelUsage and total_cost_usd are rebuilt from the transcript, so they cover
# both turns; its `usage` and its assistant messages cover turn 2 only (the assistant messages'
# output_tokens are the stream-start count, not the final one).
HAIKU, HAIKU_DATED, INTERNAL = "claude-haiku-4-5", "claude-haiku-4-5-20251001", "claude-haiku-5-5"
INTERNAL_ROW = {
    "inputTokens": 1183,
    "outputTokens": 14,
    "cacheReadInputTokens": 0,
    "cacheCreationInputTokens": 0,
    "webSearchRequests": 0,
    "costUSD": 0.0001253,
    "contextWindow": 1000000,
    "maxOutputTokens": 128000,
}
TURN1 = {
    "usage": {
        "input_tokens": 10,
        "cache_creation_input_tokens": 18664,
        "cache_read_input_tokens": 0,
        "output_tokens": 391,
    },
    "modelUsage": {
        INTERNAL: {**INTERNAL_ROW, "provider": "firstParty"},
        HAIKU: {
            "inputTokens": 10,
            "outputTokens": 391,
            "cacheReadInputTokens": 0,
            "cacheCreationInputTokens": 18664,
            "webSearchRequests": 0,
            "costUSD": 0.025295,
            "contextWindow": 200000,
            "maxOutputTokens": 32000,
            "provider": "firstParty",
        },
    },
    "total_cost_usd": 0.0254203,
}
TURN2 = {
    "usage": {
        "input_tokens": 10,
        "cache_creation_input_tokens": 668,
        "cache_read_input_tokens": 18664,
        "output_tokens": 125,
    },
    "modelUsage": {
        INTERNAL: INTERNAL_ROW,  # restored from the transcript: no new call this turn
        HAIKU: {
            "inputTokens": 20,
            "outputTokens": 516,
            "cacheReadInputTokens": 18664,
            "cacheCreationInputTokens": 19332,
            "webSearchRequests": 0,
            "costUSD": 0.0286314,
            "contextWindow": 200000,
            "maxOutputTokens": 32000,
            "provider": "firstParty",
        },
    },
    "total_cost_usd": 0.0287567,
}
TURN2_ALONE = {"input": 10 + 18664 + 668, "output": 125, "cached": 18664, "cost": 0.0286314 - 0.025295}


def turn_script(turn, message_id="msg_t2", subagent=()):
    start_usage = {**turn["usage"], "output_tokens": 4}  # the assistant message's usage at stream start
    frame = assistant(message_id, HAIKU_DATED, [{"type": "text", "text": "Orange, green, purple"}])
    frame["message"]["usage"] = start_usage
    script = [frame, {**frame}]  # one API response, two content blocks: the same message ID twice
    script[1:1] = subagent
    result = {**result_frame(), "num_turns": 1, **turn}
    result["modelUsage"] = turn["modelUsage"]
    return [*script, result]


async def run_turn(script, **kwargs):
    async for message in tracked_query(
        prompt="q", transport=ScriptedCLITransport(script), user_id="u", **kwargs
    ):
        if isinstance(message, ResultMessage):
            last = message
    return last


async def test_resumed_turn_without_baseline_reports_only_this_turns_tokens(analytics):
    from claude_agent_sdk import ClaudeAgentOptions

    await run_turn(turn_script(TURN2), options=ClaudeAgentOptions(resume="sess_1"))
    p = analytics.one("ai_response_received")["properties"]
    assert p["total_input_tokens"] == TURN2_ALONE["input"]
    assert p["total_output_tokens"] == TURN2_ALONE["output"]  # the result's usage, not the stream-start count
    assert p["total_cached_input_tokens"] == TURN2_ALONE["cached"]
    assert p["llm_call_count"] == 1 and p["primary_model"] == "claude-haiku-4-5"
    assert [e["model"] for e in p["usage_breakdown"]] == ["claude-haiku-4-5"]  # restored internal row dropped
    assert "total_cost_usd" not in p  # the SDK's cost is the session's: never reported as the turn's


async def test_resumed_turn_without_baseline_is_priced_from_registered_prices(analytics):
    from claude_agent_sdk import ClaudeAgentOptions

    from rudderstack.ai import register_price

    register_price(
        HAIKU, input_per_mtok=1, output_per_mtok=5, cached_input_per_mtok=0.1, cache_write_per_mtok=1.25
    )
    await run_turn(turn_script(TURN2), options=ClaudeAgentOptions(resume="sess_1"))
    p = analytics.one("ai_response_received")["properties"]
    assert p["total_cost_usd"] == pytest.approx((10 * 1 + 18664 * 0.1 + 668 * 1.25 + 125 * 5) / 1e6)


async def test_resumed_turn_counts_subagent_tokens_from_its_messages(analytics):
    from claude_agent_sdk import ClaudeAgentOptions

    poet = "claude-sonnet-5-5"
    sub = assistant("msg_sub", poet, [{"type": "text", "text": "A line."}], parent="t1")
    sub["message"]["usage"] = {"input_tokens": 2, "output_tokens": 6, "cache_creation_input_tokens": 3797}
    later = assistant("msg_sub", poet, [{"type": "text", "text": "More."}], parent="t1")
    later["message"]["usage"] = {**sub["message"]["usage"], "output_tokens": 9}  # same call, later block
    turn = {**TURN2, "modelUsage": {**TURN2["modelUsage"], poet: {**MODEL_USAGE[SUB], "inputTokens": 99}}}
    await run_turn(turn_script(turn, subagent=[sub, later]), options=ClaudeAgentOptions(resume="sess_1"))
    rows = {e["model"]: e for e in analytics.one("ai_response_received")["properties"]["usage_breakdown"]}
    assert rows[poet]["input_tokens"] == 2 + 3797 and rows[poet]["call_count"] == 1
    assert rows[poet]["output_tokens"] == 9  # the highest count seen for the message
    assert rows[poet]["provider"] == "aws.bedrock"  # from the session's usage row
    assert rows["claude-haiku-4-5"]["input_tokens"] == TURN2_ALONE["input"]


async def test_usage_baseline_subtracts_the_previous_turns_snapshot(analytics):
    from claude_agent_sdk import ClaudeAgentOptions

    from rudderstack.ai.claude_agent_sdk import usage_snapshot

    first = await run_turn(turn_script(TURN1, "msg_t1"))
    baseline = usage_snapshot(first)
    assert baseline == {"model_usage": TURN1["modelUsage"], "total_cost_usd": TURN1["total_cost_usd"]}
    json.dumps(baseline)  # storable with the session between requests
    await run_turn(turn_script(TURN2), options=ClaudeAgentOptions(resume="sess_1"), usage_baseline=baseline)
    turn1, turn2 = (e["properties"] for e in analytics.named("ai_response_received"))
    assert turn1["total_cost_usd"] == pytest.approx(TURN1["modelUsage"][HAIKU]["costUSD"])
    assert turn2["total_input_tokens"] == TURN2_ALONE["input"]
    assert turn2["total_output_tokens"] == TURN2_ALONE["output"]
    assert turn2["total_cost_usd"] == pytest.approx(TURN2_ALONE["cost"])
    assert [e["model"] for e in turn2["usage_breakdown"]] == ["claude-haiku-4-5"]


def test_record_result_with_baseline_also_accepts_a_result_message(analytics):
    def result_message(turn):
        return ResultMessage(
            subtype="success",
            duration_ms=1,
            duration_api_ms=1,
            is_error=False,
            num_turns=1,
            session_id="s",
            total_cost_usd=turn["total_cost_usd"],
            usage=turn["usage"],
            model_usage=turn["modelUsage"],
        )

    record_claude_result(result_message(TURN2), usage_baseline=result_message(TURN1), user_id="u")
    p = analytics.one("ai_response_received")["properties"]
    assert p["total_output_tokens"] == TURN2_ALONE["output"]
    assert p["total_cost_usd"] == pytest.approx(TURN2_ALONE["cost"])


def test_baseline_without_model_usage_subtracts_the_total_cost(analytics):
    message = ResultMessage(
        subtype="success",
        duration_ms=1,
        duration_api_ms=1,
        is_error=False,
        num_turns=1,
        session_id="s",
        total_cost_usd=0.03,
        usage={"input_tokens": 5, "output_tokens": 2},
    )
    record_claude_result(message, usage_baseline={"total_cost_usd": 0.01}, user_id="u")
    assert analytics.one("ai_response_received")["properties"]["total_cost_usd"] == pytest.approx(0.02)


def test_baseline_from_another_session_is_ignored_per_model(analytics):
    bigger = {HAIKU: {**TURN2["modelUsage"][HAIKU], "outputTokens": 10_000, "costUSD": 9.0}}
    message = ResultMessage(
        subtype="success",
        duration_ms=1,
        duration_api_ms=1,
        is_error=False,
        num_turns=1,
        session_id="s",
        model_usage=TURN1["modelUsage"],
    )
    record_claude_result(message, usage_baseline={"model_usage": bigger}, user_id="u")
    rows = {e["model"]: e for e in analytics.one("ai_response_received")["properties"]["usage_breakdown"]}
    assert rows[HAIKU]["output_tokens"] == 391  # smaller than the baseline: not this session's history


async def test_resumed_turn_counts_other_main_loop_models_from_their_messages(analytics):
    from claude_agent_sdk import ClaudeAgentOptions

    fallback = assistant("msg_fb", "claude-sonnet-5-5", [{"type": "text", "text": "Retrying."}])
    fallback["message"]["usage"] = {"input_tokens": 7, "output_tokens": 3}
    await run_turn(turn_script(TURN2, subagent=[fallback]), options=ClaudeAgentOptions(resume="sess_1"))
    p = analytics.one("ai_response_received")["properties"]
    rows = {e["model"]: e for e in p["usage_breakdown"]}
    assert rows["claude-sonnet-5-5"]["input_tokens"] == 7 and p["primary_model"] == "claude-haiku-4-5"
    assert rows["claude-haiku-4-5"]["output_tokens"] == TURN2_ALONE["output"]


def tool_results(*results, parent=None):
    return {
        "type": "user",
        "parent_tool_use_id": parent,
        "session_id": "sess_1",
        "message": {"role": "user", "content": list(results)},
    }


async def test_tool_breakdown_times_each_call_from_tool_use_to_tool_result(analytics):
    import rudderstack.ai

    rudderstack.ai.configure(tool_breakdown=True)
    content = [{"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}}]
    script = [
        *SCRIPT[:3],  # Task (t1) runs a subagent that calls lookup_order (t2)
        tool_results(
            {"type": "tool_result", "tool_use_id": "t2", "content": "boom", "is_error": True}, parent="t1"
        ),
        tool_results({"type": "tool_result", "tool_use_id": "t1", "content": "done"}),
        assistant("m4", MAIN, content),  # a server tool: no result block, so not measured
        *SCRIPT[3:],
    ]
    async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script), user_id="u"):
        pass
    p = analytics.one("ai_response_received")["properties"]
    entries = {e["tool_name"]: e for e in p["tool_breakdown"]}
    assert [e["tool_name"] for e in p["tool_breakdown"]] == ["Task", "lookup_order", "web_search"]
    assert entries["web_search"] == {"tool_name": "web_search", "call_count": 1}
    assert entries["lookup_order"]["error_count"] == 1 and entries["Task"]["error_count"] == 0
    assert entries["lookup_order"]["duration_ms"] >= 0 and entries["Task"]["duration_ms"] >= 0
    assert sum(e["call_count"] for e in p["tool_breakdown"]) == p["tool_call_count"] == 3


async def test_task_subagent_inherits_name_from_parent_tool_use_id(analytics):
    import rudderstack.ai

    rudderstack.ai.configure(tool_breakdown=True)
    script = [
        assistant(
            "task_parent",
            MAIN,
            [
                {
                    "type": "tool_use",
                    "id": "task_1",
                    "name": "Task",
                    "input": {"subagent_type": " researcher ", "description": "Look up the order"},
                }
            ],
        ),
        assistant(
            "task_child",
            SUB,
            [{"type": "tool_use", "id": "lookup_1", "name": "lookup_order", "input": {}}],
            parent="task_1",
        ),
        tool_results({"type": "tool_result", "tool_use_id": "lookup_1", "content": "ok"}, parent="task_1"),
        tool_results({"type": "tool_result", "tool_use_id": "task_1", "content": "done"}),
        result_frame(),
    ]
    async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script), user_id="u"):
        pass
    props = analytics.one("ai_response_received")["properties"]
    rows = {e["model"]: e for e in props["usage_breakdown"]}
    assert rows[SUB_MODEL]["agent_name"] == "researcher"
    assert rows[SUB_MODEL]["call_count"] == 1
    tools = {e["tool_name"]: e for e in props["tool_breakdown"]}
    assert tools["lookup_order"]["agent_name"] == "researcher"
    assert tools["lookup_order"]["parent_tool"] == "Task"  # the launching tool, as named


async def test_subagent_message_falls_back_to_its_own_subagent_type(analytics):
    # The launching call was not seen; an SDK that exposes subagent_type on the message still names it.
    async def stream():
        message = AssistantMessage(
            content=[TextBlock(text="helper reply")],
            model=SUB,
            parent_tool_use_id="task_unseen",
            usage={"input_tokens": 5, "output_tokens": 2},
            message_id="helper_1",
        )
        message.subagent_type = "critic"  # type: ignore[attr-defined]
        yield message
        yield ResultMessage(
            subtype="success",
            duration_ms=1,
            duration_api_ms=1,
            is_error=False,
            num_turns=1,
            session_id="normal_agent",
            total_cost_usd=0.01,
            model_usage={SUB: {**MODEL_USAGE[SUB], "inputTokens": 5, "outputTokens": 2, "costUSD": 0.01}},
        )

    async for _ in tracked_messages(stream(), user_id="u", agent_name="main"):
        pass
    (row,) = analytics.one("ai_response_received")["properties"]["usage_breakdown"]
    assert row["agent_name"] == "critic"
    assert row["call_count"] == 1


async def test_resumed_message_rows_count_calls_per_model_and_agent(analytics):
    from claude_agent_sdk import ClaudeAgentOptions

    turn = {
        **TURN2,
        "usage": {"input_tokens": 10, "output_tokens": 5},
        "modelUsage": {HAIKU: {**TURN2["modelUsage"][HAIKU], "inputTokens": 999, "outputTokens": 99}},
    }
    main = assistant(
        "same_main",
        HAIKU_DATED,
        [{"type": "tool_use", "id": "task_same", "name": "Task", "input": {"subagent_type": "researcher"}}],
    )
    main["message"]["usage"] = {"input_tokens": 10, "output_tokens": 1}
    child = assistant("same_child", HAIKU_DATED, [{"type": "text", "text": "child"}], parent="task_same")
    child["message"]["usage"] = {"input_tokens": 2, "output_tokens": 3}
    await run_turn(
        [main, child, {**result_frame(), "num_turns": 1, **turn}], options=ClaudeAgentOptions(resume="sess_1")
    )
    rows = {
        e.get("agent_name"): e for e in analytics.one("ai_response_received")["properties"]["usage_breakdown"]
    }
    assert rows[None]["call_count"] == 1
    assert rows["researcher"]["call_count"] == 1


async def test_declared_tool_events_get_input_result_and_duration(analytics):
    import rudderstack.ai

    rudderstack.ai.configure(
        event_rules={
            "tools": {
                "lookup_order": {
                    "event": "order_looked_up",
                    "properties": lambda args, result: {"r": result},
                },
                "web_search": "web_searched",
            }
        }
    )
    content = [{"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}}]
    script = [
        *SCRIPT[:3],
        tool_results(
            {"type": "tool_result", "tool_use_id": "t2", "content": "boom", "is_error": True}, parent="t1"
        ),
        tool_results({"type": "tool_result", "tool_use_id": "t1", "content": "done"}),
        assistant("m4", MAIN, content),
        *SCRIPT[3:],
    ]
    async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script), user_id="u"):
        pass
    looked_up = analytics.one("order_looked_up")["properties"]
    assert (looked_up["tool_call_id"], looked_up["tool_status"], looked_up["r"]) == ("t2", "error", "boom")
    assert looked_up["tool_duration_ms"] >= 0
    searched = analytics.one("web_searched")["properties"]
    assert searched["tool_status"] == "unknown" and "tool_duration_ms" not in searched
    names = analytics.names()
    assert names.index("web_searched") < names.index("ai_response_received")


class MultiTurnTransport(ScriptedCLITransport):
    """One script per user message, the way the CLI answers each turn of one session."""

    def __init__(self, scripts, end_after_last=True):
        super().__init__([])
        self.scripts = list(scripts)
        self.end_after_last = end_after_last

    async def write(self, data):
        message = json.loads(data)
        if message.get("type") != "user":
            await super().write(data)
            return
        self.prompts.append(message["message"]["content"])
        for frame in self.scripts.pop(0):
            await self.queue.put(frame)
        if not self.scripts and self.end_after_last:
            await self.queue.put(None)

    async def close(self):
        await self.queue.put(None)
        await super().close()


def cumulative_turn(message_id, usage, model_usage_row, total_cost, session="sess_1"):
    """One turn as the CLI reports it: per-turn ``usage``, session-cumulative ``modelUsage`` and cost."""
    frame = assistant(message_id, HAIKU_DATED, [{"type": "text", "text": "Hi"}])
    frame["session_id"] = session
    frame["message"]["usage"] = {**usage, "output_tokens": 1}
    result = {
        **result_frame(),
        "session_id": session,
        "num_turns": 1,
        "usage": usage,
        "modelUsage": {HAIKU: {**model_usage_row, "provider": "firstParty"}},
        "total_cost_usd": total_cost,
    }
    return [frame, result]


def row(inp, out, cost):
    return {
        "inputTokens": inp,
        "outputTokens": out,
        "cacheReadInputTokens": 0,
        "cacheCreationInputTokens": 0,
        "costUSD": cost,
    }


TURN_A = cumulative_turn("ma", {"input_tokens": 100, "output_tokens": 10}, row(100, 10, 0.01), 0.01)
TURN_B = cumulative_turn("mb", {"input_tokens": 150, "output_tokens": 20}, row(250, 30, 0.03), 0.03)


async def user_messages(*texts):
    for text in texts:
        yield {"type": "user", "message": {"role": "user", "content": text}, "parent_tool_use_id": None}


async def test_claude_sdk_client_turns_report_only_their_own_usage(analytics):
    from claude_agent_sdk import ClaudeSDKClient

    transport = MultiTurnTransport([TURN_A, TURN_B], end_after_last=False)
    async with ClaudeSDKClient(transport=transport) as client:
        for text in ("one", "two"):
            await client.query(text)
            async for _ in tracked_messages(client.receive_response(), user_id="u", conversation_id="c"):
                pass
    turn1, turn2 = (e["properties"] for e in analytics.named("ai_response_received"))
    assert (turn1["total_input_tokens"], turn1["total_output_tokens"]) == (100, 10)
    assert turn1["total_cost_usd"] == pytest.approx(0.01)
    assert (turn2["total_input_tokens"], turn2["total_output_tokens"]) == (150, 20)
    assert turn2["total_cost_usd"] == pytest.approx(0.02) and turn2["llm_call_count"] == 1


async def test_claude_sdk_client_resumed_turn_without_a_previous_result_uses_turn_usage(analytics):
    # A client resumed in a new process needs an explicit resumed flag without a snapshot.
    from claude_agent_sdk import ClaudeSDKClient

    transport = MultiTurnTransport([TURN_B], end_after_last=False)
    async with ClaudeSDKClient(transport=transport) as client:
        await client.query("two")
        async for _ in tracked_messages(client.receive_response(), user_id="u", resumed=True):
            pass
    p = analytics.one("ai_response_received")["properties"]
    assert (p["total_input_tokens"], p["total_output_tokens"]) == (150, 20)
    assert "total_cost_usd" not in p  # the SDK's cost is the session's


def test_record_claude_result_uses_the_sessions_previous_result(analytics):
    def message(turn):
        frame = turn[-1]
        return ResultMessage(
            subtype="success",
            duration_ms=1,
            duration_api_ms=1,
            is_error=False,
            num_turns=1,
            session_id=frame["session_id"],
            total_cost_usd=frame["total_cost_usd"],
            usage=frame["usage"],
            model_usage=frame["modelUsage"],
        )

    record_claude_result(message(TURN_A), user_id="u")
    record_claude_result(message(TURN_B), user_id="u")
    second = analytics.named("ai_response_received")[1]["properties"]
    assert second["total_input_tokens"] == 150 and second["total_cost_usd"] == pytest.approx(0.02)


async def test_streaming_input_owned_reports_one_answer_per_turn(analytics):
    import rudderstack.ai

    rudderstack.ai.configure(capture_content=True)
    transport = MultiTurnTransport([TURN_A, TURN_B])
    async for _ in tracked_query(prompt=user_messages("one", "two"), transport=transport, user_id="u"):
        pass
    answers = [e["properties"] for e in analytics.named("ai_response_received")]
    assert [(a["total_input_tokens"], a["total_output_tokens"]) for a in answers] == [(100, 10), (150, 20)]
    assert [a["total_cost_usd"] for a in answers] == [pytest.approx(0.01), 0.02]
    assert answers[0]["interaction_id"] != answers[1]["interaction_id"]
    assert answers[0]["conversation_id"] == answers[1]["conversation_id"]
    prompts = [e["properties"] for e in analytics.named("ai_user_prompt_created")]
    assert [p["prompt_text"] for p in prompts] == ["one", "two"]
    assert all("time_to_first_token_ms" in answer for answer in answers)


class InitFirstTransport(MultiTurnTransport):
    """The CLI's system init frame arrives before the SDK reads the first user message."""

    async def connect(self):
        await super().connect()
        await self.queue.put({"type": "system", "subtype": "init", "session_id": "sess_1"})


async def test_streaming_input_system_init_before_the_first_prompt(analytics):
    import rudderstack.ai

    rudderstack.ai.configure(capture_content=True)
    transport = InitFirstTransport([TURN_A, TURN_B])
    init_seen = asyncio.Event()

    async def after_init():
        await init_seen.wait()  # the app sends its first message only after the init frame was handled
        async for message in user_messages("one", "two"):
            yield message

    async for _ in tracked_query(prompt=after_init(), transport=transport, user_id="u"):
        init_seen.set()
    prompts = analytics.named("ai_user_prompt_created")
    answers = analytics.named("ai_response_received")
    assert [p["properties"]["prompt_text"] for p in prompts] == ["one", "two"]
    assert [a["properties"]["trigger"] for a in answers] == ["user", "user"]
    assert [a["properties"]["interaction_id"] for a in answers] == [
        p["properties"]["interaction_id"] for p in prompts
    ]
    assert [a["properties"]["total_input_tokens"] for a in answers] == [100, 150]


async def test_streaming_input_inside_an_interaction_sums_per_turn_deltas(analytics):
    transport = MultiTurnTransport([TURN_A, TURN_B])
    with ai_interaction(user_id="u"):
        async for _ in tracked_query(prompt=user_messages("one", "two"), transport=transport):
            pass
    p = analytics.one("ai_response_received")["properties"]
    assert (p["total_input_tokens"], p["total_output_tokens"]) == (250, 30)
    assert p["total_cost_usd"] == pytest.approx(0.03) and p["llm_call_count"] == 2


def test_per_call_cost_is_rounded_half_up(analytics):
    import rudderstack.ai

    rudderstack.ai.configure(emit_llm_calls=True)
    message = ResultMessage(
        subtype="success",
        duration_ms=1,
        duration_api_ms=1,
        is_error=False,
        num_turns=1,
        session_id="r1",
        total_cost_usd=0.03,
        model_usage={HAIKU: row(20, 2, 0.03)},
    )
    record_claude_result(message, usage_baseline={"model_usage": {HAIKU: row(10, 1, 0.01)}}, user_id="u")
    assert analytics.one("ai_llm_response_received")["properties"]["cost_usd"] == 0.02  # not 0.019999...


def test_zero_framework_cost_is_a_float(analytics):
    message = ResultMessage(
        subtype="success",
        duration_ms=1,
        duration_api_ms=1,
        is_error=False,
        num_turns=1,
        session_id="z1",
        total_cost_usd=0,
        model_usage={HAIKU: row(10, 1, 0)},
    )
    record_claude_result(message, user_id="u")
    cost = analytics.one("ai_response_received")["properties"]["total_cost_usd"]
    assert cost == 0 and isinstance(cost, float)


def test_baseline_the_result_does_not_include_is_dropped(analytics):
    # SDK versions that do not restore usage on resume report this run alone: 150/20, not 150-100.
    message = ResultMessage(
        subtype="success",
        duration_ms=1,
        duration_api_ms=1,
        is_error=False,
        num_turns=1,
        session_id="nb",
        usage={"input_tokens": 150, "output_tokens": 20},
        model_usage={HAIKU: row(150, 20, 0.02)},
    )
    record_claude_result(message, usage_baseline={"model_usage": {HAIKU: row(100, 10, 0.01)}}, user_id="u")
    p = analytics.one("ai_response_received")["properties"]
    assert (p["total_input_tokens"], p["total_output_tokens"]) == (150, 20)


def test_cache_counter_drop_alone_is_not_a_reset(analytics):
    # Node's rule: only input, output or cost going down means a new session.
    base = {**row(100, 10, 0.01), "cacheReadInputTokens": 50}
    now = {**row(150, 20, 0.02), "cacheReadInputTokens": 40}
    message = ResultMessage(
        subtype="success",
        duration_ms=1,
        duration_api_ms=1,
        is_error=False,
        num_turns=1,
        session_id="cr",
        model_usage={HAIKU: now},
    )
    record_claude_result(message, usage_baseline={"model_usage": {HAIKU: base}}, user_id="u")
    p = analytics.one("ai_response_received")["properties"]
    assert (p["total_input_tokens"], p["total_output_tokens"]) == (50, 10)


async def test_stream_event_delta_marks_first_token_for_a_tool_only_answer(analytics):
    delta = {
        "type": "stream_event",
        "uuid": "u1",
        "session_id": "sess_1",
        "event": {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta"}},
    }
    script = [
        delta,
        assistant("m1", MAIN, [{"type": "tool_use", "id": "t9", "name": "x", "input": {}}]),
        result_frame(),
    ]
    async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script), user_id="u"):
        pass
    assert "time_to_first_token_ms" in analytics.one("ai_response_received")["properties"]


async def test_tracked_query_takes_every_interaction_option(analytics):
    async for _ in tracked_query(
        prompt="q",
        transport=ScriptedCLITransport(SCRIPT),
        user_id="u",
        account_id="acct",
        on_behalf_of="owner",
        trigger_source="api",
        task_name="t",
        tool_breakdown=True,
    ):
        pass
    p = analytics.one("ai_response_received")["properties"]
    assert (p["account_id"], p["on_behalf_of"], p["trigger_source"], p["task_name"]) == (
        "acct",
        "owner",
        "api",
        "t",
    )
    assert "tool_breakdown" in p


async def test_resumed_flag_on_tracked_messages_counts_the_turn_from_its_messages(analytics):
    from claude_agent_sdk import query

    stream = query(prompt="q", transport=ScriptedCLITransport(turn_script(TURN2)))
    async for _ in tracked_messages(stream, user_id="u", resumed=True):
        pass
    p = analytics.named("ai_response_received")[-1]["properties"]
    assert p["total_input_tokens"] == TURN2_ALONE["input"] and "total_cost_usd" not in p


async def test_detached_tool_call_result_is_not_taken_as_its_outcome(analytics):
    import rudderstack.ai

    rudderstack.ai.configure(tool_breakdown=True)
    detached = tool_results(
        {"type": "tool_result", "tool_use_id": "t1", "content": "started", "is_error": True}
    )
    detached["tool_use_result"] = {"detachedToolCall": True}
    script = [SCRIPT[1], detached, SCRIPT[3], result_frame()]
    async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script), user_id="u"):
        pass
    (entry,) = analytics.one("ai_response_received")["properties"]["tool_breakdown"]
    assert entry == {"tool_name": "Task", "call_count": 1}  # outcome and duration still unknown


async def test_query_turns_are_classified_only_on_request(analytics):
    """An integration-opened turn is not an explicit interaction: classify=True opts it in."""
    import rudderstack.ai

    rudderstack.ai.configure(classifier={"classify": lambda turn: {"intent": "x", "outcome": "resolved"}})
    _ = [m async for m in tracked_query(prompt="hi", transport=ScriptedCLITransport(SCRIPT), user_id="u")]
    assert await rudderstack.ai.aflush(5)
    assert analytics.named("ai_interaction_classified") == []
    _ = [
        m
        async for m in tracked_query(
            prompt="hi", transport=ScriptedCLITransport(SCRIPT), user_id="u", classify=True
        )
    ]
    assert await rudderstack.ai.aflush(5)
    assert len(analytics.named("ai_interaction_classified")) == 1


async def test_resuming_a_session_seen_in_this_process_uses_its_last_result(analytics):
    from claude_agent_sdk import ClaudeAgentOptions

    first = cumulative_turn(
        "ra", {"input_tokens": 100, "output_tokens": 10}, row(100, 10, 0.01), 0.01, "sess_r"
    )
    second = cumulative_turn(
        "rb", {"input_tokens": 150, "output_tokens": 20}, row(250, 30, 0.03), 0.03, "sess_r"
    )
    _ = [m async for m in tracked_query(prompt="one", transport=ScriptedCLITransport(first))]
    options = ClaudeAgentOptions(resume="sess_r")
    _ = [
        m async for m in tracked_query(prompt="two", options=options, transport=ScriptedCLITransport(second))
    ]
    turn1, turn2 = (e["properties"] for e in analytics.named("ai_response_received"))
    assert turn2["total_cost_usd"] == pytest.approx(0.02)  # the SDK's own cost, not re-priced
    assert (turn2["total_input_tokens"], turn2["total_output_tokens"]) == (150, 20)
    # A resumed session stays in the conversation its first query used.
    assert turn2["conversation_id"] == turn1["conversation_id"]


async def test_a_zeroed_result_records_no_call(analytics):
    zero = {
        **result_frame(),
        "session_id": "sess_z",
        "usage": {"input_tokens": 0, "output_tokens": 0},
        "modelUsage": {},
        "total_cost_usd": 0,
    }
    _ = [m async for m in tracked_query(prompt="hi", transport=ScriptedCLITransport([zero]))]
    props = analytics.one("ai_response_received")["properties"]
    assert props["llm_call_count"] == 0 and "usage_breakdown" not in props


async def test_resumed_tracked_messages_of_a_known_session_use_its_last_result(analytics):
    from claude_agent_sdk import query

    first = cumulative_turn(
        "ka", {"input_tokens": 100, "output_tokens": 10}, row(100, 10, 0.01), 0.01, "sess_k"
    )
    second = cumulative_turn(
        "kb", {"input_tokens": 150, "output_tokens": 20}, row(250, 30, 0.03), 0.03, "sess_k"
    )
    async for _ in tracked_messages(query(prompt="one", transport=ScriptedCLITransport(first))):
        pass
    async for _ in tracked_messages(
        query(prompt="two", transport=ScriptedCLITransport(second)), resumed=True
    ):
        pass
    _, turn2 = (e["properties"] for e in analytics.named("ai_response_received"))
    assert turn2["total_cost_usd"] == pytest.approx(0.02)


async def test_a_last_answer_cut_off_at_max_tokens_is_incomplete_owned_or_enclosed(analytics):
    script = [*SCRIPT[:1], result_frame(stop_reason="max_tokens")]
    async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script), user_id="u"):
        pass
    with ai_interaction(user_id="u"):
        async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script)):
            pass
    for p in (e["properties"] for e in analytics.named("ai_response_received")):
        assert (p["response_status"], p["error_type"]) == ("incomplete", "length")
        assert p["finish_reason"] == "max_tokens"


async def test_accept_output_clears_the_cap_the_adapter_reported(analytics):
    script = [*SCRIPT[:1], result_frame(stop_reason="max_tokens")]
    with ai_interaction(user_id="u") as interaction:
        async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script)):
            pass
        interaction.accept_output()
    with ai_interaction(user_id="u") as interaction:
        async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script)):
            pass
        interaction.accept_output()
        interaction.end(status="error", error_type="app_error")
    with ai_interaction(user_id="u") as interaction:
        async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script)):
            pass
        interaction.note_outcome("error", "rate_limit")
        interaction.accept_output()
    success, app_error, unrelated = (e["properties"] for e in analytics.named("ai_response_received"))
    assert (success["response_status"], success["finish_reason"]) == ("success", "max_tokens")
    assert (app_error["response_status"], app_error["error_type"]) == ("error", "app_error")
    assert (unrelated["response_status"], unrelated["error_type"]) == ("error", "rate_limit")


async def test_a_budget_cap_is_incomplete(analytics):
    script = [*SCRIPT[:1], result_frame(is_error=True, subtype="error_max_budget_usd")]
    async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script), user_id="u"):
        pass
    p = analytics.one("ai_response_received")["properties"]
    assert (p["response_status"], p["error_type"]) == ("incomplete", "max_budget_usd")


@pytest.mark.parametrize(
    "extra",
    [
        {"terminal_reason": "tool_deferred"},
        {"deferred_tool_use": {"id": "toolu_9", "name": "deploy", "input": {}}},
    ],
)
async def test_a_deferred_tool_pauses_the_answer(analytics, extra):
    if "terminal_reason" in extra and "terminal_reason" not in {
        f.name for f in dataclasses.fields(ResultMessage)
    }:
        pytest.skip("claude-agent-sdk before 0.2.126 drops ResultMessage.terminal_reason")
    script = [*SCRIPT[:1], result_frame(**extra)]
    with ai_interaction(user_id="u"):
        async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script)):
            pass
    p = analytics.one("ai_response_received")["properties"]
    assert (p["response_status"], p["pause_reason"]) == ("paused", "deferred_tool")
    assert "error_type" not in p


async def test_main_loop_tier_web_searches_and_one_hour_writes(analytics):
    rudderstack.ai.configure(emit_llm_calls=True)
    usage = {
        "input_tokens": 50,
        "output_tokens": 900,
        "service_tier": "standard",
        "server_tool_use": {"web_search_requests": 3},
        "cache_creation_input_tokens": 400,
        "cache_creation": {"ephemeral_1h_input_tokens": 100},
    }
    script = [*SCRIPT[:-1], result_frame(usage=usage)]
    async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script), user_id="u"):
        pass
    calls = [e["properties"] for e in analytics.named("ai_llm_response_received")]
    main = [c for c in calls if c.get("server_tool_call_count")]
    assert len(main) == 1
    assert (main[0]["service_tier"], main[0]["server_tool_call_count"]) == ("standard", 3)


# --------------------------------------------------------------------------- containment


@pytest.fixture
def errors():
    seen = []
    rudderstack.ai.configure(on_error=lambda error, info: seen.append((error, info)))
    yield seen
    rudderstack.ai.configure(on_error=None)


def test_a_failing_record_claude_result_never_raises(analytics, errors, monkeypatch):
    from rudderstack.ai import claude_agent_sdk as module

    def broken(*args, **kwargs):
        raise RuntimeError("tracking bug")

    monkeypatch.setattr(module, "_conclude", broken)
    assert record_claude_result(_result(), user_id="u") is None
    assert errors[0][1] == {"kind": "internal", "where": "claude_agent_sdk.record_claude_result"}


def test_usage_snapshot_of_a_bad_result_never_raises(errors):
    from rudderstack.ai.claude_agent_sdk import usage_snapshot

    class Bad:
        model_usage = 42  # not a mapping

    assert usage_snapshot(Bad()) == {"model_usage": {}, "total_cost_usd": None}
    assert errors[0][1] == {"kind": "internal", "where": "claude_agent_sdk.usage_snapshot"}


async def test_a_bad_usage_baseline_never_fails_the_stream(analytics, errors):
    async def stream():
        yield _result()

    out = [m async for m in tracked_messages(stream(), usage_baseline={"model_usage": 42}, user_id="u")]
    assert len(out) == 1
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1
    assert errors[0][1] == {"kind": "internal", "where": "claude_agent_sdk.usage_baseline"}


async def test_a_failing_stream_keeps_the_users_error_when_tracking_fails(analytics, errors, monkeypatch):
    from rudderstack.ai import claude_agent_sdk as module

    def broken(*args, **kwargs):
        raise RuntimeError("tracking bug")

    monkeypatch.setattr(module, "status_for_exception", broken)
    failure = ValueError("the user's")

    async def stream():
        yield AssistantMessage(content=[TextBlock(text="hi")], model="claude-sonnet-4-5")
        raise failure

    with pytest.raises(ValueError, match="the user's") as raised:
        async for _ in tracked_messages(stream(), user_id="u"):
            pass
    assert raised.value is failure
    assert errors[0][1]["kind"] == "internal"


@pytest.mark.parametrize(
    ("store", "where"),
    [("seen", "claude-agent-sdk.seenMessages"), ("tool_started", "claude-agent-sdk.toolStarts")],
)
def test_a_streams_per_message_state_is_bounded(analytics, errors, store, where):
    from claude_agent_sdk import ToolUseBlock

    from rudderstack.ai.claude_agent_sdk import _Recorder

    rudderstack.ai.configure(limits={"max_map_entries": 2})
    recorder = _Recorder(calls_by_model={})
    with ai_interaction(user_id="u") as interaction:
        for n in range(3):
            if store == "seen":
                message = AssistantMessage(content=[], model="claude-x", message_id=f"m{n}")
            else:  # tool calls whose result never arrives
                message = AssistantMessage(
                    content=[ToolUseBlock(id=f"t{n}", name="Read", input={})], model="m"
                )
            recorder.observe(interaction, message)
    assert len(getattr(recorder, store)) == 2
    assert [info for _, info in errors] == [{"kind": "limit_reached", "where": where}]


def test_prompts_sent_before_the_stream_is_read_are_bounded(errors):
    from rudderstack.ai.claude_agent_sdk import _PromptWatch

    rudderstack.ai.configure(limits={"max_map_entries": 2})
    watch = _PromptWatch()
    for n in range(3):
        watch._sent({"type": "user", "message": {"content": f"p{n}"}})
    assert [p.text for p in watch.pending] == ["p1", "p2"]
    assert [info for _, info in errors] == [
        {"kind": "limit_reached", "where": "claude-agent-sdk.pendingPrompts"}
    ]


def _with_usage(frame, **usage):
    return {**frame, "message": {**frame["message"], "usage": usage}}


FAILED_RUN = [
    _with_usage(SCRIPT[0], input_tokens=100, output_tokens=5, cache_read_input_tokens=1000),
    # The same API response's next content block repeats its usage: counted once, highest output kept.
    _with_usage(SCRIPT[1], input_tokens=100, output_tokens=40, cache_read_input_tokens=1000),
    _with_usage(SCRIPT[2], input_tokens=30, output_tokens=7, cache_creation_input_tokens=200),
]


@pytest.mark.parametrize(
    ("fail_with", "status", "error_type"),
    # A RuntimeError: older claude-agent-sdk versions re-raise a transport error as a plain Exception.
    [(RuntimeError("CLI died"), "error", "api_error"), (None, "error", "no_result")],
)
async def test_a_run_ending_without_a_result_keeps_the_usage_its_messages_reported(
    analytics, fail_with, status, error_type
):
    rudderstack.ai.configure(emit_llm_calls=True)
    transport = ScriptedCLITransport(FAILED_RUN, fail_with=fail_with)
    with contextlib.suppress(Exception):
        async for _ in tracked_query(prompt="q", transport=transport, user_id="u"):
            pass
    p = analytics.one("ai_response_received")["properties"]
    assert (p["response_status"], p["error_type"]) == (status, error_type)
    assert p["llm_call_count"] == 2
    assert (p["total_input_tokens"], p["total_output_tokens"]) == (100 + 1000 + 30 + 200, 47)
    assert (p["total_cached_input_tokens"], p["total_cache_write_tokens"]) == (1000, 200)
    calls = {c["properties"]["model"]: c["properties"] for c in analytics.named("ai_llm_response_received")}
    assert calls[MAIN_MODEL]["output_tokens"] == 40 and calls[SUB_MODEL]["input_tokens"] == 230


async def test_a_run_failing_inside_a_caller_interaction_keeps_its_usage(analytics):
    transport = ScriptedCLITransport(FAILED_RUN[:2], fail_with=RuntimeError("CLI died"))
    with pytest.raises(Exception, match="CLI died"), ai_interaction(user_id="u"):
        async for _ in tracked_query(prompt="q", transport=transport):
            pass
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["total_input_tokens"], p["total_output_tokens"]) == (1, 1100, 40)


async def test_an_unfinished_runs_calls_are_priced_one_by_one(analytics):
    # Two calls under the long-context threshold must not be priced at its rates once added up.
    rudderstack.ai.register_price(
        MAIN,
        input_per_mtok=1,
        output_per_mtok=1,
        long_context={"threshold_tokens": 200, "input_per_mtok": 100, "output_per_mtok": 100},
    )
    script = [
        _with_usage(SCRIPT[0], input_tokens=150, output_tokens=10),
        _with_usage(SCRIPT[3], input_tokens=150, output_tokens=10),
    ]
    async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script), user_id="u"):
        pass
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["total_input_tokens"]) == (2, 300)
    assert p["total_cost_usd"] == pytest.approx(320 / 1e6)


async def test_an_unfinished_runs_call_without_usage_leaves_the_answer_unpriced(analytics):
    rudderstack.ai.register_price(MAIN, input_per_mtok=1, output_per_mtok=1)
    script = [_with_usage(SCRIPT[0], input_tokens=150, output_tokens=10), SCRIPT[3]]
    async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script), user_id="u"):
        pass
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["total_input_tokens"]) == (2, 150)
    assert "total_cost_usd" not in p


@pytest.mark.parametrize("enclosed", [False, True])
async def test_a_transport_failure_is_api_error_owned_or_enclosed(analytics, enclosed):
    transport = ScriptedCLITransport(SCRIPT[:1], fail_with=RuntimeError("CLI crashed"))

    async def run():
        async for _ in tracked_query(prompt="q", transport=transport, user_id="u"):
            pass

    async def enclosed_run():
        async with ai_interaction(user_id="u"):
            await run()

    with pytest.raises(Exception, match="CLI crashed"):
        await (enclosed_run() if enclosed else run())
    assert analytics.one("ai_response_received")["properties"]["error_type"] == "api_error"


async def test_a_turn_after_a_result_that_ends_without_one_fails_the_callers_interaction(analytics):
    script = [
        SCRIPT[0],
        result_frame(is_error=True, subtype="error_during_execution"),
        _with_usage(
            assistant("m9", MAIN, [{"type": "text", "text": "More."}]), input_tokens=10, output_tokens=2
        ),
    ]
    async with ai_interaction(user_id="u"):
        async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script)):
            pass
    p = analytics.one("ai_response_received")["properties"]
    assert (p["response_status"], p["error_type"]) == ("error", "no_result")


def _turn_frames(message_id, inputs, outputs, cumulative=None, session="sess_r"):
    frame = _with_usage(
        {**assistant(message_id, MAIN, [{"type": "text", "text": "ok"}]), "session_id": session},
        input_tokens=inputs,
        output_tokens=outputs,
    )
    if cumulative is None:
        return [frame]
    total_in, total_out, cost = cumulative
    result = {
        **result_frame(),
        "session_id": session,
        "num_turns": 1,
        "usage": {"input_tokens": inputs, "output_tokens": outputs},
        "modelUsage": {MAIN: {"inputTokens": total_in, "outputTokens": total_out, "costUSD": cost}},
        "total_cost_usd": cost,
    }
    return [frame, result]


async def test_a_resumed_turn_after_an_unfinished_one_reports_only_its_own_usage(analytics):
    from claude_agent_sdk import ClaudeAgentOptions

    # Turn A completes, turn B ends without a result (its calls are recorded from its messages),
    # then turn C resumes the session: its cumulative usage includes B, which was already reported.
    first = [*_turn_frames("a1", 100, 10, (100, 10, 0.01)), *_turn_frames("b1", 200, 20)]
    async for _ in tracked_query(prompt="a", transport=ScriptedCLITransport(first), user_id="u"):
        pass
    resumed = _turn_frames("c1", 300, 30, (600, 60, 0.06))
    async for _ in tracked_query(
        prompt="c",
        transport=ScriptedCLITransport(resumed),
        user_id="u",
        options=ClaudeAgentOptions(resume="sess_r"),
    ):
        pass
    a, b, c = (e["properties"] for e in analytics.named("ai_response_received"))
    assert (a["total_input_tokens"], b["total_input_tokens"]) == (100, 200)
    assert (c["total_input_tokens"], c["total_output_tokens"]) == (300, 30)
    assert "total_cost_usd" not in c  # the session's cost covers B too: never reported as C's


def test_completed_then_unfinished_sessions_keep_both_caches_bounded(monkeypatch):
    import rudderstack.ai.claude_agent_sdk as claude

    monkeypatch.setattr(claude, "_MAX_SESSIONS", 3)
    monkeypatch.setattr(claude, "_conversations", type(claude._conversations)())
    for n in range(10):
        session = f"sess_{n}"
        claude._remember({"session_id": session, "modelUsage": {}}, f"conv_{n}")  # a completed turn
        claude._forget(session)  # then an unfinished one drops its snapshot
    assert len(claude._sessions) <= 3 and len(claude._conversations) <= 3
    assert claude._conversation_of("sess_9") == "conv_9"  # retained sessions keep their conversation
    assert claude._conversation_of("sess_0") is None


@pytest.mark.parametrize("entry_point", ["query", "messages"])
async def test_first_turn_title_call_keeps_sdk_cost(analytics, entry_point):
    frames = json.loads(
        (Path(__file__).parents[1] / "spec/fixtures/claude-title-call-v0.1.json").read_text()
    )["messages"]
    if entry_point == "query":
        stream = tracked_query(prompt="q", transport=ScriptedCLITransport(frames), user_id="u")
    else:
        from claude_agent_sdk import query

        stream = tracked_messages(query(prompt="q", transport=ScriptedCLITransport(frames)), user_id="u")
    async for _ in stream:
        pass
    p = analytics.one("ai_response_received")["properties"]
    assert p["total_cost_usd"] == pytest.approx(0.0048)
    assert p["llm_call_count"] == 1


RESTORED_USAGE = json.loads(
    (Path(__file__).parents[1] / "spec/fixtures/claude-restored-usage-v0.1.json").read_text()
)


@pytest.mark.parametrize("case", RESTORED_USAGE["cases"], ids=lambda case: case["name"])
async def test_unknown_restored_usage_matches_shared_threshold(analytics, case):
    for model, price in RESTORED_USAGE["prices"].items():
        rudderstack.ai.register_price(
            model,
            input_per_mtok=price["inputPerMtok"],
            output_per_mtok=price["outputPerMtok"],
            cached_input_per_mtok=price["cachedInputPerMtok"],
        )
    session_id = str(uuid4())
    frames = [{**message, "session_id": session_id} for message in case["messages"]]
    async for _ in lifecycle_stream("messages", frames):
        pass
    properties = analytics.one("ai_response_received")["properties"]
    assert properties["total_cost_usd"] == pytest.approx(case["expected"]["total_cost_usd"])
    assert properties["llm_call_count"] == case["expected"]["llm_call_count"]


REASONING_WITHOUT_OUTPUT = json.loads(
    (Path(__file__).parents[1] / "spec/fixtures/claude-reasoning-without-output-v0.1.json").read_text()
)


def _reasoning_totals(properties):
    return {key: properties.get(key) for key in REASONING_WITHOUT_OUTPUT["cases"][0]["expected"]}


@pytest.mark.parametrize("case", REASONING_WITHOUT_OUTPUT["cases"], ids=lambda case: case["name"])
@pytest.mark.parametrize("entry_point", ["query", "messages"])
@pytest.mark.parametrize("capture_content", [False, True])
async def test_thinking_without_output_total_streamed(analytics, case, entry_point, capture_content):
    rudderstack.ai.configure(emit_llm_calls=True, capture_content=capture_content)
    session_id = str(uuid4())
    frames = [{**message, "session_id": session_id} for message in case["messages"]]
    async for _ in lifecycle_stream(entry_point, frames):
        pass
    assert _reasoning_totals(analytics.one("ai_response_received")["properties"]) == case["expected"]


@pytest.mark.parametrize("case", REASONING_WITHOUT_OUTPUT["cases"], ids=lambda case: case["name"])
async def test_thinking_without_output_total_standalone(analytics, case):
    from claude_agent_sdk._internal.message_parser import parse_message

    rudderstack.ai.configure(emit_llm_calls=True)
    record_claude_result(parse_message({**case["messages"][-1], "session_id": str(uuid4())}), user_id="u")
    assert _reasoning_totals(analytics.one("ai_response_received")["properties"]) == case["expected"]


@pytest.mark.parametrize("entry_point", ["query", "messages"])
@pytest.mark.parametrize("early_break", [False, True])
async def test_snapshot_callback_after_unfinished_cleanup_with_aclosing(analytics, entry_point, early_break):
    observations = []

    def callback(snapshot):
        observations.append((snapshot, analytics.one("ai_response_received")["properties"]))

    async with contextlib.aclosing(
        lifecycle_stream(entry_point, SCRIPT if early_break else SCRIPT[:1], on_usage_snapshot=callback)
    ) as stream:
        async for _ in stream:
            if early_break:
                break
        if early_break:
            assert observations == []
    assert len(observations) == 1
    snapshot, properties = observations[0]
    assert snapshot is None
    assert properties["response_status"] == ("cancelled" if early_break else "error")
    assert properties["llm_call_count"] == 1


@pytest.mark.parametrize("entry_point", ["query", "messages"])
async def test_concurrent_tracker_close_keeps_outer_successful(analytics, entry_point):
    def frames():
        title = json.loads(
            (Path(__file__).parents[1] / "spec/fixtures/claude-title-call-v0.1.json").read_text()
        )
        session_id = str(uuid4())
        return [{**message, "session_id": session_id} for message in title["messages"]]

    with ai_interaction(user_id="u"):
        a = lifecycle_stream(entry_point, frames())
        b = lifecycle_stream(entry_point, frames())
        await anext(a)
        await anext(b)
        await b.aclose()
        async for _ in a:
            pass
    properties = analytics.one("ai_response_received")["properties"]
    assert properties["response_status"] == "success"
    assert properties["llm_call_count"] == 2


async def test_require_interaction_warning_rearms_with_classifier_configure(analytics, caplog):
    for config in ({}, {"capture_content": False}, {"classifier": None}):
        rudderstack.ai.configure(**config)
        async for _ in lifecycle_stream("messages", SCRIPT, require_interaction=True):
            pass
    warnings = [r for r in caplog.records if r.levelname == "WARNING" and "require_interaction" in r.message]
    assert len(warnings) == 2
    assert analytics.events == []


@pytest.mark.parametrize("has_id", [False, True])
async def test_empty_assistant_with_usage_counts_as_a_call(analytics, has_id):
    from claude_agent_sdk import query

    frames = _turn_frames("nonempty", 100, 10)
    empty = _with_usage(assistant("empty" if has_id else None, MAIN, []), input_tokens=110, output_tokens=0)
    result = _turn_frames("unused", 210, 10, (210, 10, 0.02))[-1]
    stream = query(prompt="q", transport=ScriptedCLITransport([*frames, empty, result]))
    async for _ in tracked_messages(stream, user_id="u"):
        pass
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["total_input_tokens"], p["total_output_tokens"]) == (2, 210, 10)


@pytest.mark.parametrize("per_model", [False, True])
@pytest.mark.parametrize(
    ("model", "provider"),
    [
        ("us.anthropic.claude-sonnet-4-20250514-v1:0", "aws.bedrock"),
        ("eu.anthropic.claude-sonnet-4-20250514-v1:0", "aws.bedrock"),
        ("claude-sonnet-4@20250514", "gcp.vertex_ai"),
    ],
)
async def test_result_provider_is_inferred_from_model_id(analytics, model, provider, per_model):
    frame = _with_usage(assistant("cloud", model, []), input_tokens=100, output_tokens=10)
    row = {"inputTokens": 100, "outputTokens": 10, "costUSD": 0.01}
    result = result_frame(
        num_turns=1,
        usage={"input_tokens": 100, "output_tokens": 10},
        modelUsage={model: row} if per_model else {},
        total_cost_usd=0.01,
    )
    async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport([frame, result]), user_id="u"):
        pass
    p = analytics.one("ai_response_received")["properties"]
    assert p["primary_provider"] == provider
    assert p["total_cost_usd"] == pytest.approx(0.01)
    assert p["usage_breakdown"][0]["provider"] == provider


def lifecycle_stream(entry_point, frames, **kwargs):
    if entry_point == "query":
        return tracked_query(prompt="q", transport=ScriptedCLITransport(frames), user_id="u", **kwargs)
    from claude_agent_sdk import query

    return tracked_messages(query(prompt="q", transport=ScriptedCLITransport(frames)), user_id="u", **kwargs)


@pytest.mark.parametrize("entry_point", ["query", "messages"])
@pytest.mark.parametrize("ending", ["aclose", "athrow", "never iterated"])
@pytest.mark.parametrize("outer", [False, True])
async def test_pre_start_closure_has_no_tracking_resources(
    analytics, monkeypatch, entry_point, ending, outer
):
    import rudderstack.ai.claude_agent_sdk as claude

    initialized = []

    def unexpected(*args, **kwargs):
        initialized.append(True)
        pytest.fail("tracking or SDK input started before the first read")

    monkeypatch.setattr(claude, "query", unexpected)
    monkeypatch.setattr(claude, "start_interaction", unexpected)
    monkeypatch.setattr(claude, "_PromptWatch", unexpected)
    monkeypatch.setattr(claude, "_RunStream", unexpected)
    snapshots = []

    async def unread():
        unexpected()
        yield

    with ai_interaction(user_id="u") if outer else contextlib.nullcontext():
        stream = (
            tracked_query(prompt=unread(), on_usage_snapshot=snapshots.append)
            if entry_point == "query"
            else tracked_messages(unread(), on_usage_snapshot=snapshots.append)
        )
        if ending == "never iterated":
            del stream
            gc.collect()
        else:
            if ending == "athrow":
                failure = RuntimeError("closed before reading")
                with pytest.raises(RuntimeError) as raised:
                    await stream.athrow(failure)
                assert raised.value is failure
            else:
                await stream.aclose()
            await stream.aclose()
            with pytest.raises(StopAsyncIteration):
                await anext(stream)
        # Initialization is lazy: no accepted prompt, owned turn, listener, or baseline write.
        assert initialized == []
        assert snapshots == []
        assert analytics.events == []


@pytest.mark.parametrize("entry_point", ["query", "messages"])
@pytest.mark.parametrize(
    ("is_error", "api_error_status"), [(False, None), (True, None), (True, 401), (True, 504)]
)
async def test_usage_snapshot_callback_gets_result_once(analytics, entry_point, is_error, api_error_status):
    from rudderstack.ai.claude_agent_sdk import usage_snapshot

    snapshots = []
    frames = [*SCRIPT[:-1], result_frame(is_error=is_error, api_error_status=api_error_status)]
    out = [m async for m in lifecycle_stream(entry_point, frames, on_usage_snapshot=snapshots.append)]
    assert snapshots == [usage_snapshot(out[-1])]
    # It is an independent JSON-serialisable snapshot, as with the existing API.
    assert json.loads(json.dumps(snapshots[0])) == snapshots[0]


@pytest.mark.parametrize("entry_point", ["query", "messages"])
@pytest.mark.parametrize("ending", ["empty", "early", "close", "throw", "cancel"])
async def test_usage_snapshot_callback_clears_missing_result(analytics, entry_point, ending):
    snapshots = []
    frames = [] if ending == "empty" else SCRIPT[:1]
    if ending in {"throw", "cancel"}:
        error = RuntimeError("failed") if ending == "throw" else asyncio.CancelledError()

        async def failing():
            yield AssistantMessage(content=[], model=MAIN, usage={"input_tokens": 1})
            raise error

        # tracked_query's real transport failure is tested below; deterministic cancellation uses
        # the public tracked_messages entry point rather than cancelling the SDK's worker task.
        stream = tracked_messages(failing(), user_id="u", on_usage_snapshot=snapshots.append)
        with pytest.raises(type(error)):
            async for _ in stream:
                pass
    else:
        stream = lifecycle_stream(entry_point, frames, on_usage_snapshot=snapshots.append)
        if ending == "close":
            await anext(stream)
            await stream.aclose()
        else:
            async for _ in stream:
                pass
    assert snapshots == [None]


@pytest.mark.parametrize("require_interaction", [False, True])
@pytest.mark.parametrize("freshness", ["result", "missing", "later output"])
@pytest.mark.parametrize("ending", ["break", "return", "iterate"])
async def test_usage_snapshot_callback_preserves_fresh_result_on_consumer_close_failure(
    analytics, require_interaction, freshness, ending
):
    from rudderstack.ai.claude_agent_sdk import usage_snapshot

    snapshots = []
    failure = RuntimeError("source close failed")
    final = _result()
    reply = AssistantMessage(content=[], model=MAIN)
    items = [final] if freshness == "result" else [reply] if freshness == "missing" else [final, reply]
    closed = []

    async def source():
        try:
            for item in items:
                yield item
        finally:
            closed.append(True)
            raise failure

    seen = []

    async def consume():
        async with contextlib.aclosing(
            tracked_messages(
                source(),
                user_id="u",
                require_interaction=require_interaction,
                on_usage_snapshot=snapshots.append,
            )
        ) as stream:
            async for item in stream:
                seen.append(item)
                if len(seen) == len(items):
                    if ending == "break":
                        break
                    if ending == "return":
                        return

    with pytest.raises(RuntimeError) as raised:
        await consume()
    assert raised.value is failure
    assert seen == items
    assert closed == [True]
    assert snapshots == [usage_snapshot(final) if freshness == "result" and ending != "iterate" else None]


@pytest.mark.parametrize("entry_point", ["query", "messages"])
@pytest.mark.parametrize("owned", [False, True])
@pytest.mark.parametrize("ending", ["athrow", "aclose"])
async def test_consumer_exception_after_assistant_is_error(analytics, entry_point, owned, ending):
    observations = []
    failure = RuntimeError("consumer failed")

    def callback(snapshot):
        observations.append(snapshot)

    with contextlib.nullcontext() if owned else ai_interaction(user_id="u"):
        stream = lifecycle_stream(entry_point, SCRIPT, on_usage_snapshot=callback)
        assert isinstance(await anext(stream), AssistantMessage)
        assert observations == []
        if ending == "athrow":
            with pytest.raises(RuntimeError) as raised:
                await stream.athrow(failure)
            assert raised.value is failure
        else:
            await stream.aclose()
        await stream.aclose()

    properties = analytics.one("ai_response_received")["properties"]
    assert (properties["response_status"], properties["error_type"]) == (
        ("error", "app_error") if ending == "athrow" else ("cancelled", "cancelled")
    )
    assert observations == [None]


@pytest.mark.parametrize("cleanup_failure", [None, RuntimeError, asyncio.CancelledError])
async def test_usage_snapshot_callback_clears_fresh_result_on_injected_exception(
    analytics, errors, cleanup_failure
):
    snapshots = []
    closed = []
    failure = RuntimeError("consumer failed")
    cleanup_error = cleanup_failure("source cleanup failed") if cleanup_failure else None
    final = _result()

    async def source():
        try:
            yield final
        finally:
            closed.append(True)
            if cleanup_error is not None:
                raise cleanup_error

    def callback(snapshot):
        assert closed == [True]
        snapshots.append(snapshot)

    stream = tracked_messages(source(), user_id="u", on_usage_snapshot=callback)
    assert await anext(stream) is final
    with pytest.raises(RuntimeError) as raised:
        await stream.athrow(failure)
    assert raised.value is failure
    await stream.aclose()
    assert closed == [True]
    assert snapshots == [None]
    expected_errors = (
        [(cleanup_error, {"kind": "internal", "where": "claude_agent_sdk.stream_close"})]
        if cleanup_error is not None
        else []
    )
    assert errors == expected_errors
    assert analytics.one("ai_response_received")["properties"]["response_status"] == "success"


async def test_query_usage_snapshot_callback_clears_transport_failure(analytics):
    snapshots = []
    transport = ScriptedCLITransport(SCRIPT[:1], fail_with=RuntimeError("CLI died"))
    with pytest.raises(Exception, match="CLI died"):
        async for _ in tracked_query(prompt="q", transport=transport, on_usage_snapshot=snapshots.append):
            pass
    assert snapshots == [None]


@pytest.mark.parametrize("entry_point", ["query", "messages"])
@pytest.mark.parametrize("with_result", [False, True])
async def test_usage_snapshot_callback_failure_is_reported(analytics, errors, entry_point, with_result):
    calls = []
    failure = ValueError("callback failed")

    def callback(snapshot):
        calls.append(snapshot)
        raise failure

    frames = SCRIPT if with_result else SCRIPT[:1]
    out = [m async for m in lifecycle_stream(entry_point, frames, on_usage_snapshot=callback)]
    assert len(out) == len(frames) and len(calls) == 1
    assert errors == [(failure, {"kind": "user_callback", "where": "claude_agent_sdk.on_usage_snapshot"})]


@pytest.mark.parametrize("unfinished", [False, True])
async def test_usage_snapshot_callback_multi_turn_uses_latest_fresh_result(analytics, unfinished):
    from rudderstack.ai.claude_agent_sdk import usage_snapshot

    snapshots = []
    frames = [
        *_turn_frames("one", 100, 10, (100, 10, 0.01)),
        *_turn_frames("two", 200, 20, None if unfinished else (300, 30, 0.03)),
    ]
    out = [m async for m in lifecycle_stream("messages", frames, on_usage_snapshot=snapshots.append)]
    assert snapshots == [None if unfinished else usage_snapshot(out[-1])]


@pytest.mark.parametrize("entry_point", ["query", "messages"])
@pytest.mark.parametrize("early_close", [False, True])
async def test_async_usage_snapshot_callback_does_not_delay_close(analytics, entry_point, early_close):
    import rudderstack.ai.claude_agent_sdk as claude

    release = asyncio.Event()
    started = asyncio.Event()
    calls = []

    async def callback(snapshot):
        calls.append(snapshot)
        started.set()
        await release.wait()

    async def consume():
        async with contextlib.aclosing(
            lifecycle_stream(entry_point, SCRIPT, on_usage_snapshot=callback)
        ) as stream:
            out = []
            async for message in stream:
                out.append(message)
                if early_close:
                    break
            return out

    try:
        out = await asyncio.wait_for(consume(), timeout=2)
        await asyncio.wait_for(started.wait(), timeout=2)
        assert len(out) == (1 if early_close else len(SCRIPT))
        assert calls == [None if early_close else claude.usage_snapshot(out[-1])]
        assert len(claude._snapshot_callbacks) == 1
    finally:
        release.set()
        await asyncio.gather(*claude._snapshot_callbacks)
        await asyncio.sleep(0)  # allow completion callbacks to release their references
    assert not claude._snapshot_callbacks


@pytest.mark.parametrize("entry_point", ["query", "messages"])
@pytest.mark.parametrize("with_result", [False, True])
async def test_async_usage_snapshot_callback_failure_is_reported(analytics, errors, entry_point, with_result):
    import rudderstack.ai.claude_agent_sdk as claude

    failure = ValueError("async callback failed")
    calls = []

    async def callback(snapshot):
        calls.append(snapshot)
        await asyncio.sleep(0)
        raise failure

    frames = SCRIPT if with_result else SCRIPT[:1]
    out = [m async for m in lifecycle_stream(entry_point, frames, on_usage_snapshot=callback)]
    await asyncio.gather(*claude._snapshot_callbacks, return_exceptions=True)
    await asyncio.sleep(0)
    assert len(out) == len(frames) and len(calls) == 1
    assert isinstance(out[0], AssistantMessage) and out[0].model == MAIN
    assert calls == [claude.usage_snapshot(out[-1]) if with_result else None]
    assert errors == [(failure, {"kind": "user_callback", "where": "claude_agent_sdk.on_usage_snapshot"})]
    assert not claude._snapshot_callbacks


@pytest.mark.parametrize("awaitable_kind", ["coroutine", "future", "custom"])
async def test_async_usage_snapshot_callback_preserves_stream_error(analytics, errors, awaitable_kind):
    import rudderstack.ai.claude_agent_sdk as claude

    stream_error = RuntimeError("original stream error")
    callback_error = ValueError("callback failed")
    message = AssistantMessage(content=[], model=MAIN, usage={"input_tokens": 1})
    calls = []

    async def failing():
        yield message
        raise stream_error

    async def reject():
        await asyncio.sleep(0)
        raise callback_error

    class Awaitable:
        def __await__(self):
            return reject().__await__()

    def callback(snapshot):
        calls.append(snapshot)
        if awaitable_kind == "future":
            return asyncio.ensure_future(reject())
        if awaitable_kind == "custom":
            return Awaitable()
        return reject()

    out = []

    async def consume():
        async for yielded in tracked_messages(failing(), user_id="u", on_usage_snapshot=callback):
            out.append(yielded)

    with pytest.raises(RuntimeError) as caught:
        await consume()
    assert caught.value is stream_error
    assert out == [message] and out[0] is message
    await asyncio.gather(*claude._snapshot_callbacks, return_exceptions=True)
    await asyncio.sleep(0)
    assert calls == [None]
    assert errors == [
        (callback_error, {"kind": "user_callback", "where": "claude_agent_sdk.on_usage_snapshot"})
    ]
    assert not claude._snapshot_callbacks


@pytest.mark.parametrize("entry_point", ["query", "messages"])
@pytest.mark.parametrize("result_kind", ["zeroed", "cancelled_zeroed", "cancelled_nonzero"])
async def test_empty_usage_snapshot_callback_resumes_with_only_current_turn(
    analytics, monkeypatch, entry_point, result_kind
):
    from claude_agent_sdk import ClaudeAgentOptions

    import rudderstack.ai.claude_agent_sdk as claude

    if result_kind.startswith("cancelled") and "terminal_reason" not in {
        f.name for f in dataclasses.fields(ResultMessage)
    }:
        pytest.skip("this claude-agent-sdk version does not report terminal_reason")
    snapshots = []
    result = result_frame()
    if result_kind != "cancelled_nonzero":
        result.update(modelUsage={}, usage={}, total_cost_usd=0)
    if result_kind.startswith("cancelled"):
        result["terminal_reason"] = "aborted_streaming"
    # A previous successful result must also be invalidated by this final empty/cancelled result.
    frames = [*_turn_frames("previous", 100, 10, (100, 10, 0.01), session="sess_1"), result]
    out = [m async for m in lifecycle_stream(entry_point, frames, on_usage_snapshot=snapshots.append)]
    assert len(out) == len(frames) and isinstance(out[-1], ResultMessage)
    assert snapshots == [None]

    # Simulate a new worker receiving the persisted callback value, without process-local history.
    monkeypatch.setattr(claude, "_sessions", type(claude._sessions)())
    resumed = _turn_frames("current", 10, 2, (110, 12, 0.02), session="sess_1")
    kwargs = {"usage_baseline": snapshots[0], "on_usage_snapshot": snapshots.append}
    if entry_point == "query":
        kwargs["options"] = ClaudeAgentOptions(resume="sess_1")
    else:
        kwargs["resumed"] = True
    resumed_out = [m async for m in lifecycle_stream(entry_point, resumed, **kwargs)]
    properties = analytics.named("ai_response_received")[-1]["properties"]
    assert (properties["total_input_tokens"], properties["total_output_tokens"]) == (10, 2)
    assert snapshots == [None, claude.usage_snapshot(resumed_out[-1])]


@pytest.mark.parametrize("entry_point", ["query", "messages"])
async def test_require_interaction_passes_through_and_warns_once(analytics, caplog, entry_point):
    snapshots = []
    for _ in range(2):
        out = [
            m
            async for m in lifecycle_stream(
                entry_point,
                SCRIPT,
                require_interaction=True,
                agent_name="ignored",
                primary=True,
                on_usage_snapshot=snapshots.append,
            )
        ]
        assert len(out) == len(SCRIPT)
    assert not analytics.events
    assert len(snapshots) == 2 and all(s is not None for s in snapshots)
    assert (
        sum(
            "require_interaction leaves it untracked" in r.message and r.levelname == "WARNING"
            for r in caplog.records
        )
        == 1
    )


@pytest.mark.parametrize("entry_point", ["query", "messages"])
async def test_require_interaction_tracks_inside_outer_interaction(analytics, entry_point):
    with ai_interaction(user_id="u") as interaction:
        async for _ in lifecycle_stream(entry_point, SCRIPT, require_interaction=True):
            pass
        assert not interaction.ended
    assert len(analytics.named("ai_response_received")) == 1
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 3


async def test_empty_assistant_calls_without_ids_count_on_every_turn(analytics):
    async def stream():
        for total in (1, 2):
            yield AssistantMessage(content=[], model=MAIN, usage={"input_tokens": 5, "output_tokens": 0})
            yield ResultMessage(
                subtype="success",
                duration_ms=1,
                duration_api_ms=1,
                is_error=False,
                num_turns=1,
                session_id="empty-session",
                total_cost_usd=total * 0.01,
                usage={"input_tokens": 5, "output_tokens": 0},
                model_usage={MAIN: {"inputTokens": total * 5, "outputTokens": 0, "costUSD": total * 0.01}},
            )

    async for _ in tracked_messages(stream(), user_id="u"):
        pass
    assert [e["properties"]["llm_call_count"] for e in analytics.named("ai_response_received")] == [1, 1]


@pytest.mark.parametrize("entry_point", ["query", "messages"])
@pytest.mark.parametrize("explicit_status", [None, "success"])
async def test_ending_outer_interaction_before_claude_result_is_empty_cancelled(
    analytics, entry_point, explicit_status
):
    with ai_interaction(user_id="u") as interaction:
        stream = lifecycle_stream(entry_point, SCRIPT)
        await anext(stream)
        interaction.end(status=explicit_status)
        async for _ in stream:
            pass
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == (explicit_status or "cancelled")
    assert p.get("total_tokens", 0) == 0 and "response_text" not in p


@pytest.mark.parametrize("entry_point", ["query", "messages"])
@pytest.mark.parametrize("close_before_end", [False, True])
async def test_new_user_turn_after_result_is_cancelled(analytics, entry_point, close_before_end):
    snapshots = []
    frames = [
        *SCRIPT,
        {"type": "user", "message": {"role": "user", "content": "next turn"}, "parent_tool_use_id": None},
    ]
    with ai_interaction(user_id="u") as interaction:
        stream = lifecycle_stream(entry_point, frames, on_usage_snapshot=snapshots.append)
        for _ in frames:
            await anext(stream)
        if close_before_end:
            await stream.aclose()
        interaction.end()
        if not close_before_end:
            await stream.aclose()
    properties = analytics.one("ai_response_received")["properties"]
    assert properties["response_status"] == "cancelled"
    assert snapshots == [None]


@pytest.mark.parametrize("entry_point", ["query", "messages"])
@pytest.mark.parametrize("close_before_end", [False, True])
async def test_completed_turn_stays_success_on_close(analytics, entry_point, close_before_end):
    from rudderstack.ai.claude_agent_sdk import usage_snapshot

    snapshots = []
    with ai_interaction(user_id="u") as interaction:
        stream = lifecycle_stream(entry_point, SCRIPT, on_usage_snapshot=snapshots.append)
        for _ in SCRIPT:
            result = await anext(stream)
        if close_before_end:
            await stream.aclose()
        interaction.end()
        if not close_before_end:
            await stream.aclose()
    assert analytics.one("ai_response_received")["properties"]["response_status"] == "success"
    assert snapshots == [usage_snapshot(result)]


async def test_classify_error_preserves_error_recorded_by_adapter(analytics):
    from rudderstack.ai import classify_error

    error = RuntimeError("CLI failed")
    assert classify_error(error) == "app_error"

    async def stream():
        yield AssistantMessage(content=[], model=MAIN)
        raise error

    with pytest.raises(RuntimeError) as raised:
        async for _ in tracked_messages(stream(), user_id="u"):
            pass
    assert raised.value is error
    assert classify_error(error) == "api_error"
    wrapper = RuntimeError("wrapper")
    wrapper.__cause__ = error
    assert classify_error(wrapper) == "api_error"


async def test_usage_snapshot_callback_clears_result_followed_by_user_message(analytics):
    from claude_agent_sdk import UserMessage, query

    snapshots = []

    async def stream():
        async for message in query(prompt="q", transport=ScriptedCLITransport(SCRIPT)):
            yield message
        yield UserMessage(content="next turn")

    async for _ in tracked_messages(stream(), user_id="u", on_usage_snapshot=snapshots.append):
        pass
    assert snapshots == [None]


async def three_named_runs(entry_point, named):
    expected = []
    model = "claude-sonnet-4-5"
    with ai_interaction(user_id="u", prompt_text="Handle this request"):
        for i, agent_name in enumerate(["router", "main", "summarizer"]):
            inputs, outputs, cost = (i + 1) * 10, (i + 1) * 5, (i + 1) * 0.01
            frames = [
                _with_usage(
                    {**assistant(agent_name, model, []), "session_id": agent_name},
                    input_tokens=inputs,
                    output_tokens=outputs,
                ),
                result_frame(
                    session_id=agent_name,
                    num_turns=1,
                    usage={"input_tokens": inputs, "output_tokens": outputs},
                    modelUsage={model: {"inputTokens": inputs, "outputTokens": outputs, "costUSD": cost}},
                    total_cost_usd=cost,
                ),
            ]
            kwargs = {"agent_name": agent_name} if named else {}
            out = [m async for m in lifecycle_stream(entry_point, frames, **kwargs)]
            assert isinstance(out[-1], ResultMessage)
            expected.append(
                {
                    **({"agent_name": agent_name} if named else {}),
                    "provider": "anthropic",
                    "model": model,
                    "call_count": 1,
                    "input_tokens": inputs,
                    "output_tokens": outputs,
                    "cost_usd": cost,
                }
            )
    return expected


@pytest.mark.parametrize("entry_point", ["query", "messages"])
async def test_splits_three_named_runs_in_one_interaction_by_agent_name_with_tokens_and_cost(
    analytics, entry_point
):
    expected = await three_named_runs(entry_point, True)
    properties = analytics.one("ai_response_received")["properties"]
    rows = properties["usage_breakdown"]
    assert len(rows) == 3
    for row in expected:
        actual = next(r for r in rows if r["agent_name"] == row["agent_name"])
        assert {key: actual[key] for key in row} == {**row, "cost_usd": pytest.approx(row["cost_usd"])}
    assert properties["total_cost_usd"] == pytest.approx(0.06)


@pytest.mark.parametrize("entry_point", ["query", "messages"])
async def test_merges_three_runs_in_one_interaction_into_one_unnamed_group_when_agent_name_is_omitted(
    analytics, entry_point
):
    expected = await three_named_runs(entry_point, False)
    (row,) = analytics.one("ai_response_received")["properties"]["usage_breakdown"]
    assert "agent_name" not in row
    for key in ["call_count", "input_tokens", "output_tokens", "cost_usd"]:
        assert row[key] == pytest.approx(sum(r[key] for r in expected))


@pytest.mark.parametrize("entry_point", ["query", "messages"])
async def test_keeps_claude_subagent_names_ahead_of_the_run_agent_name(analytics, entry_point):
    from claude_agent_sdk import query

    rudderstack.ai.configure(tool_breakdown=True)
    model = "claude-sonnet-4-5"
    frames = [
        _with_usage(
            assistant(
                "main",
                model,
                [
                    {
                        "type": "tool_use",
                        "id": "task_1",
                        "name": "Agent",
                        "input": {"subagent_type": "researcher"},
                    }
                ],
            ),
            input_tokens=3,
            output_tokens=2,
        ),
        _with_usage(
            assistant(
                "sub",
                model,
                [{"type": "tool_use", "id": "tool_1", "name": "tool", "input": {}}],
                parent="task_1",
            ),
            input_tokens=7,
            output_tokens=4,
        ),
        result_frame(
            num_turns=1,
            usage={"input_tokens": 3, "output_tokens": 2},
            modelUsage={model: {"inputTokens": 10, "outputTokens": 6, "costUSD": 0.00012}},
            total_cost_usd=0.00012,
        ),
    ]

    # The parent launch's name wins over the message fallback as well as the run name.
    async def messages():
        async for message in query(prompt="q", transport=ScriptedCLITransport(frames)):
            if isinstance(message, AssistantMessage) and message.parent_tool_use_id:
                message.subagent_type = "message_fallback"
            yield message

    stream = (
        lifecycle_stream(entry_point, frames, agent_name="main")
        if entry_point == "query"
        else tracked_messages(messages(), user_id="u", agent_name="main")
    )
    async for _ in stream:
        pass
    properties = analytics.one("ai_response_received")["properties"]
    rows = properties["usage_breakdown"]
    assert [r["agent_name"] for r in rows] == ["researcher", "main"]
    assert [(r["call_count"], r["input_tokens"], r["output_tokens"]) for r in rows] == [(1, 7, 4), (1, 3, 2)]
    assert [r["cost_usd"] for r in rows] == [0.000081, 0.000039]
    assert properties["tool_breakdown"] == [
        {"agent_name": "main", "tool_name": "Agent", "call_count": 1},
        {"agent_name": "researcher", "tool_name": "tool", "parent_tool": "Agent", "call_count": 1},
    ]


@pytest.mark.parametrize("mode", ["result only", "main-loop usage only", "resumed", "unfinished"])
async def test_names_every_recorded_call_when_the_stream_is(analytics, prices, mode):
    from claude_agent_sdk import query

    rudderstack.ai.configure(emit_llm_calls=True)
    frames = _turn_frames("main", 10, 5, (10, 5, 0.01), session=mode)
    if mode in {"result only", "main-loop usage only"}:
        frames = frames[-1:]
    if mode == "main-loop usage only":
        frames[-1]["modelUsage"] = {}
    if mode == "unfinished":
        frames = frames[:1]
    async for _ in tracked_messages(
        query(prompt="q", transport=ScriptedCLITransport(frames)),
        user_id="u",
        agent_name="router",
        resumed=mode == "resumed",
    ):
        pass
    rows = analytics.one("ai_response_received")["properties"]["usage_breakdown"]
    assert rows and all(row["agent_name"] == "router" for row in rows)
    calls = analytics.named("ai_llm_response_received")
    assert calls and all(event["properties"]["agent_name"] == "router" for event in calls)


async def test_ignores_agent_name_without_an_interaction_when_require_interaction_is_true(analytics):
    rudderstack.ai.configure(emit_llm_calls=True, tool_breakdown=True)
    items = [AssistantMessage(content=[], model=MAIN), _result()]

    async def messages():
        for item in items:
            yield item

    seen = [
        m
        async for m in tracked_messages(
            messages(), require_interaction=True, agent_name="ignored", primary=True
        )
    ]
    assert seen == items
    assert analytics.names() == []


def test_names_every_model_in_a_standalone_result_with_agent_name(analytics):
    result = ResultMessage(
        subtype="success",
        duration_ms=1,
        duration_api_ms=1,
        is_error=False,
        num_turns=1,
        session_id="standalone",
        total_cost_usd=0.2415,
        usage={},
        model_usage=MODEL_USAGE,
    )
    record_claude_result(result, user_id="u", agent_name="main")
    rows = analytics.one("ai_response_received")["properties"]["usage_breakdown"]
    assert len(rows) == 2 and all(row["agent_name"] == "main" for row in rows)


@pytest.mark.parametrize("entry_point", ["query", "messages"])
@pytest.mark.parametrize(
    ("primary", "named", "mark_router", "expected"),
    [
        (False, False, False, "claude-haiku-4-5"),
        (True, False, False, "claude-sonnet-4-5"),
        (True, True, False, "claude-sonnet-4-5"),
        (True, True, True, "claude-sonnet-4-5"),
    ],
)
async def test_primary_router_main_summarizer(analytics, entry_point, primary, named, mark_router, expected):
    with ai_interaction(user_id="u"):
        for name in ["router", "main", "summarizer"]:
            model = "claude-sonnet-4-5" if name == "main" else "claude-haiku-4-5"
            frames = [
                _with_usage(
                    {**assistant(name, model, []), "session_id": name}, input_tokens=3, output_tokens=2
                ),
                result_frame(
                    session_id=name,
                    num_turns=1,
                    usage={"input_tokens": 3, "output_tokens": 2},
                    modelUsage={model: row(3, 2, 0.01)},
                    total_cost_usd=0.01,
                ),
            ]
            kwargs = {"primary": name == "main" or (name == "router" and mark_router)} if primary else {}
            if named:
                kwargs["agent_name"] = name
            async for _ in lifecycle_stream(entry_point, frames, **kwargs):
                pass
    props = analytics.one("ai_response_received")["properties"]
    assert props["primary_model"] == expected and props["primary_provider"] == "anthropic"
    if named:
        assert {r["agent_name"] for r in props["usage_breakdown"]} == {"router", "main", "summarizer"}


@pytest.mark.parametrize("mode", ["failed result", "stream error", "empty", "zeroed", "unfinished"])
async def test_primary_marked_run_fallbacks(analytics, mode):
    from claude_agent_sdk._internal.message_parser import parse_message

    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(model="router", provider="openai")
        final = result_frame(is_error=mode == "failed result", session_id=str(uuid4()))
        if mode == "zeroed":
            final.update(modelUsage={}, usage={}, total_cost_usd=0)

        async def main():
            if mode == "empty":
                return
            yield parse_message(assistant("main", MAIN, []))
            if mode == "stream error":
                raise RuntimeError("run failed")
            if mode == "unfinished":
                return
            yield parse_message(final)

        async def consume():
            async for _ in tracked_messages(main(), primary=True, agent_name="main"):
                pass

        if "error" in mode:
            with pytest.raises(RuntimeError, match="run failed"):
                await consume()
        else:
            await consume()
        interaction.record_call(model="summarizer", provider="openai")
    props = analytics.one("ai_response_received")["properties"]
    assert props["primary_model"] == "summarizer" and props["primary_provider"] == "openai"


@pytest.mark.parametrize("mode", ["stream error", "injected consumer error"])
async def test_primary_successful_marked_result_survives_later_error(analytics, mode):
    from claude_agent_sdk._internal.message_parser import parse_message

    failure = RuntimeError("consumer failed")
    final = parse_message(result_frame(session_id=str(uuid4())))
    with ai_interaction(user_id="u") as interaction:

        async def main():
            yield parse_message(assistant("main", MAIN, []))
            yield final
            raise failure

        async with contextlib.aclosing(tracked_messages(main(), primary=True, agent_name="main")) as stream:
            await anext(stream)
            assert await anext(stream) is final
            fail = stream.athrow(failure) if mode == "injected consumer error" else anext(stream)
            with pytest.raises(RuntimeError) as raised:
                await fail
            assert raised.value is failure
        interaction.record_call(model="summarizer", provider="openai")
    props = analytics.one("ai_response_received")["properties"]
    assert props["primary_model"] == MAIN_MODEL and props["primary_provider"] == "anthropic"


async def test_primary_consumer_closes_at_successful_result(analytics):
    with ai_interaction(user_id="u") as interaction:
        async with contextlib.aclosing(lifecycle_stream("messages", SCRIPT, primary=True)) as stream:
            async for message in stream:
                if isinstance(message, ResultMessage):
                    break
        interaction.record_call(model="summarizer", provider="openai")
    assert analytics.one("ai_response_received")["properties"]["primary_model"] == MAIN_MODEL


@pytest.mark.parametrize("entry_point", ["query", "messages"])
async def test_primary_newer_marked_run_requalifies_after_failed_result(analytics, entry_point):
    def run(model, fails_first=False):
        session_id = str(uuid4())
        frames = []
        if fails_first:
            frames.extend(
                [
                    assistant(f"{model}-failed", model, []),
                    result_frame(
                        session_id=session_id,
                        is_error=True,
                        modelUsage={model: row(3, 2, 0.01)},
                        total_cost_usd=0.01,
                    ),
                ]
            )
        scale = 2 if fails_first else 1
        frames.extend(
            [
                assistant(model, model, []),
                result_frame(
                    session_id=session_id,
                    modelUsage={model: row(3 * scale, 2 * scale, 0.01 * scale)},
                    total_cost_usd=0.01 * scale,
                ),
            ]
        )
        return lifecycle_stream(entry_point, frames, primary=True)

    with ai_interaction(user_id="u") as interaction:
        async for _ in run(MAIN):
            pass
        async for _ in run(SUB, fails_first=True):
            pass
        interaction.record_call(model="summarizer", provider="openai")
    props = analytics.one("ai_response_received")["properties"]
    assert props["primary_model"] == SUB_MODEL and props["primary_provider"] == "anthropic"


@pytest.mark.parametrize("entry_point", ["query", "messages"])
@pytest.mark.parametrize("last", ["cleanup", "result", "first read"])
async def test_primary_marked_runs_follow_creation_order(analytics, entry_point, last):
    def run(model):
        frames = [
            assistant(model, model, [{"type": "text", "text": model}]),
            result_frame(modelUsage={model: MODEL_USAGE[MAIN]}),
        ]
        return lifecycle_stream(entry_point, frames, primary=True)

    with ai_interaction(user_id="u") as interaction:
        older = run(MAIN)
        if last != "first read":
            await anext(older)
        if last == "cleanup":
            await anext(older)
        newer = run(SUB)
        async for _ in newer:
            pass
        async for _ in older:
            pass
        interaction.record_call(model="summarizer", provider="openai")
    properties = analytics.one("ai_response_received")["properties"]
    assert properties["primary_model"] == SUB_MODEL
    assert properties["primary_provider"] == "anthropic"


async def test_primary_served_main_model_ahead_of_more_expensive_subagent(analytics):
    model = "claude-sonnet-4-5-20250929"
    frames = [
        assistant("main", model, []),
        assistant("subagent", MAIN, [], parent="task_1"),
        result_frame(modelUsage={MAIN: MODEL_USAGE[MAIN], "claude-sonnet-4-5": MODEL_USAGE[SUB]}),
    ]
    with ai_interaction(user_id="u") as interaction:
        async for _ in lifecycle_stream("messages", frames, primary=True, agent_name="main"):
            pass
        interaction.record_call(model="summarizer", provider="openai")
    props = analytics.one("ai_response_received")["properties"]
    assert props["primary_model"] == "claude-sonnet-4-5" and props["primary_provider"] == "aws.bedrock"


def test_standalone_result_keeps_other_model_usage_with_only_main_call_count(analytics):
    from claude_agent_sdk._internal.message_parser import parse_message

    props = record_claude_result(parse_message(result_frame()), user_id="u", calls_by_model={MAIN: 3})
    rows = {r["model"]: r for r in props["usage_breakdown"]}
    assert rows[MAIN_MODEL]["call_count"] == 3 and rows[MAIN_MODEL]["cost_usd"] == 0.2385
    assert rows[SUB_MODEL]["input_tokens"] == 1500 and rows[SUB_MODEL]["output_tokens"] == 100
    assert rows[SUB_MODEL]["cost_usd"] == 0.003
    assert props["total_cost_usd"] == pytest.approx(0.2415)


@pytest.mark.parametrize("mode", ["outer first", "stream first", "untracked", "new result"])
async def test_snapshot_stale_when_second_streaming_prompt_accepted_before_output(analytics, mode):
    from rudderstack.ai.claude_agent_sdk import usage_snapshot

    release, accepted = asyncio.Event(), asyncio.Event()

    async def prompts():
        yield {"type": "user", "message": {"role": "user", "content": "first"}, "parent_tool_use_id": None}
        await release.wait()
        yield {"type": "user", "message": {"role": "user", "content": "second"}, "parent_tool_use_id": None}
        accepted.set()

    snapshots = []
    transport = MultiTurnTransport([TURN_A, TURN_B if mode == "new result" else []], end_after_last=False)
    outer = ai_interaction(user_id="u") if mode != "untracked" else contextlib.nullcontext()
    outer.__enter__()
    stream = tracked_query(
        prompt=prompts(), transport=transport, require_interaction=True, on_usage_snapshot=snapshots.append
    )
    try:
        async for message in stream:
            if isinstance(message, ResultMessage):
                final = message
                break
        release.set()
        # Accepted by the SDK, before the tracker receives any second-turn output.
        await asyncio.wait_for(accepted.wait(), timeout=5)
        if mode == "new result":
            async for message in stream:
                if isinstance(message, ResultMessage):
                    final = message
                    break
        if mode == "outer first":
            outer.__exit__(None, None, None)
    finally:
        await stream.aclose()
        if mode != "outer first":
            outer.__exit__(None, None, None)
    assert snapshots == [usage_snapshot(final) if mode == "new result" else None]
    if mode == "untracked":
        assert analytics.events == []
    else:
        props = analytics.one("ai_response_received")["properties"]
        assert props["response_status"] == ("success" if mode == "new result" else "cancelled")


@pytest.mark.parametrize("mode", ["owned", "outer first", "stream first", "untracked"])
@pytest.mark.parametrize("result_count", [1, 2])
async def test_queued_streaming_prompts_need_one_result_each(analytics, mode, result_count):
    from rudderstack.ai.claude_agent_sdk import usage_snapshot

    class QueuedPromptsTransport(MultiTurnTransport):
        """Accept both inputs before returning any result through the real SDK."""

        async def write(self, data):
            message = json.loads(data)
            if message.get("type") != "user":
                await super().write(data)
                return
            self.prompts.append(message["message"]["content"])
            if len(self.prompts) == 2:
                for frame in [TURN_A[-1], TURN_B[-1]][:result_count]:
                    await self.queue.put(frame)

    snapshots = []
    transport = QueuedPromptsTransport([], end_after_last=False)
    outer = ai_interaction(user_id="u") if "first" in mode else contextlib.nullcontext()
    outer.__enter__()
    stream = tracked_query(
        prompt=user_messages("first", "second"),
        transport=transport,
        user_id="u",
        require_interaction=mode == "untracked",
        on_usage_snapshot=snapshots.append,
    )
    try:
        for _ in range(result_count):
            final = await asyncio.wait_for(anext(stream), timeout=5)
            assert isinstance(final, ResultMessage)
        assert transport.prompts == ["first", "second"]
        if mode == "outer first":
            outer.__exit__(None, None, None)
    finally:
        await stream.aclose()
        if mode != "outer first":
            outer.__exit__(None, None, None)
    assert snapshots == [usage_snapshot(final) if result_count == 2 else None]
    if mode == "untracked":
        assert analytics.events == []
    else:
        statuses = [e["properties"]["response_status"] for e in analytics.named("ai_response_received")]
        last_status = "success" if result_count == 2 else "cancelled"
        assert statuses == (["success", last_status] if mode == "owned" else [last_status])


async def test_restored_history_is_detected_against_the_matching_raw_row(analytics):
    older, newer = "claude-haiku-4-5-20251001", "claude-haiku-4-5-20251002"
    frames = [
        _with_usage(assistant("older", older, []), input_tokens=100, output_tokens=10),
        _with_usage(assistant("newer", newer, []), input_tokens=100, output_tokens=10),
        result_frame(
            session_id=str(uuid4()),
            num_turns=2,
            usage={"input_tokens": 200, "output_tokens": 20},
            modelUsage={older: row(100, 10, 0.01), newer: row(250, 25, 0.025)},
            total_cost_usd=0.035,
        ),
    ]
    async for _ in lifecycle_stream("messages", frames):
        pass
    props = analytics.one("ai_response_received")["properties"]
    assert (props["total_input_tokens"], props["total_output_tokens"], props["llm_call_count"]) == (
        200,
        20,
        2,
    )


@pytest.mark.parametrize("older_delta", [0, 5])
@pytest.mark.parametrize("current_alias", [False, True])
def test_primary_row_prefers_current_deployed_id(analytics, older_delta, current_alias):
    from claude_agent_sdk._internal.message_parser import parse_message

    from rudderstack.ai.claude_agent_sdk import _Recorder

    older, newer = "claude-haiku-4-5-20251001", "claude-haiku-4-5-20251002"
    current = "claude-haiku-4-5" if current_alias else newer
    rudderstack.ai.configure(emit_llm_calls=True)
    with ai_interaction(user_id="u") as interaction:
        recorder = _Recorder(resumed=False, remembered=False, env={})
        recorder.observe(interaction, parse_message(assistant("older", older, [])))
        recorder.observe(interaction, parse_message(assistant("newer", newer, [])))
        recorder.record(
            interaction,
            parse_message(
                result_frame(
                    modelUsage={older: row(older_delta, 0, 0), current: row(7, 2, 0.01)},
                    usage={"input_tokens": 7 + older_delta, "output_tokens": 2, "service_tier": "standard"},
                    stop_reason="end_turn",
                    total_cost_usd=0.01,
                )
            ),
        )
    calls = [e["properties"] for e in analytics.named("ai_llm_response_received")]
    primary = next(c for c in calls if c["input_tokens"] == 7)
    assert primary["finish_reason"] == "end_turn"
    assert primary["service_tier"] == "standard"
    assert all("finish_reason" not in c for c in calls if c is not primary)
    # Both rows' calls ran in the main loop: the turn's tier covers each of them.
    assert all(c["service_tier"] == "standard" for c in calls)


@pytest.mark.parametrize("reported_cost", [None, 0.02])
@pytest.mark.parametrize("raw_rows", [False, True])
async def test_alias_prices_and_credits_each_deployed_raw_id_with_its_usage(
    analytics, reported_cost, raw_rows
):
    older, newer, alias = "claude-haiku-4-5-20251001", "claude-haiku-4-5-20251002", "claude-haiku-4-5"
    credited = []
    for model, rate in [(older, 1), (newer, 5)]:
        rudderstack.ai.register_price(model, input_per_mtok=rate, output_per_mtok=rate)

    def credits(call):
        credited.append((call.model, call.input_tokens, call.output_tokens, call.call_count))
        return {older: 1, newer: 3}[call.model]

    rudderstack.ai.configure(emit_llm_calls=True, credits=credits)
    usage = (
        {older: row(300, 60, None), newer: row(100, 20, None)}
        if raw_rows
        else {alias: row(400, 80, reported_cost)}
    )
    frames = [
        _with_usage(assistant("older", older, []), input_tokens=300, output_tokens=60),
        _with_usage(assistant("newer", newer, []), input_tokens=100, output_tokens=20),
        result_frame(
            num_turns=2,
            usage={"input_tokens": 400, "output_tokens": 80},
            modelUsage=usage,
            total_cost_usd=reported_cost,
        ),
    ]
    await run_turn(frames)
    props = analytics.one("ai_response_received")["properties"]
    assert sorted(credited) == [(older, 300, 60, 1), (newer, 100, 20, 1)]
    assert props["total_credits"] == 4
    assert props["total_cost_usd"] == pytest.approx(0.00096 if raw_rows or reported_cost is None else 0.02)
    assert props["llm_call_count"] == 2
    assert len(props["usage_breakdown"]) == 1
    calls = analytics.named("ai_llm_response_received")
    assert len(calls) == 2 and all(c["properties"]["model"] == alias for c in calls)


@pytest.mark.parametrize(
    ("alias", "deployed", "emitted"),
    [
        ("claude-sonnet-4-5-latest", "claude-sonnet-4-5-20250929", "claude-sonnet-4-5"),
        ("claude-3-5-sonnet", "claude-3-5-sonnet-v2@20241022", "claude-3-5-sonnet-v2"),
    ],
)
async def test_usage_alias_matches_before_canonicalising_emitted_values(analytics, alias, deployed, emitted):
    credited = []

    def credits(call):
        credited.append(call)
        return 2

    rudderstack.ai.configure(emit_llm_calls=True, credits=credits)
    rudderstack.ai.register_price(deployed, input_per_mtok=3, output_per_mtok=15)
    frames = [
        *[
            _with_usage(assistant(message_id, deployed, []), input_tokens=30, output_tokens=10)
            for message_id in ["first", "second"]
        ],
        result_frame(
            usage={"input_tokens": 60, "output_tokens": 20},
            modelUsage={alias: row(60, 20, None)},
            total_cost_usd=None,
        ),
    ]
    await run_turn(frames)
    assert len(credited) == 1
    call = credited[0]
    assert (call.model, call.call_count, call.input_tokens, call.output_tokens) == (deployed, 2, 60, 20)
    assert call.cost_usd == pytest.approx(0.00048)
    props = analytics.one("ai_response_received")["properties"]
    assert props["primary_model"] == emitted
    assert (props["llm_call_count"], props["total_input_tokens"], props["total_output_tokens"]) == (2, 60, 20)
    assert props["total_cost_usd"] == pytest.approx(0.00048)
    assert props["total_credits"] == 2
    assert [(r["model"], r["call_count"]) for r in props["usage_breakdown"]] == [(emitted, 2)]
    assert analytics.one("ai_llm_response_received")["properties"]["model"] == emitted


@pytest.mark.parametrize("resumed", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
async def test_turn_extras_are_conserved_across_deployed_ids(analytics, resumed, reverse):
    from claude_agent_sdk._internal.message_parser import parse_message

    from rudderstack.ai.claude_agent_sdk import _Recorder

    older, newer = "claude-sonnet-4-5-20250929", "claude-sonnet-4-5-20251001"
    credited = []

    def credits(call):
        credited.append(call)
        return 1

    rudderstack.ai.configure(emit_llm_calls=True, credits=credits)
    for model in [older, newer]:
        rudderstack.ai.register_price(
            model,
            input_per_mtok=1,
            output_per_mtok=2,
            cache_write_per_mtok=5,
            cache_write_1h_per_mtok=10,
            server_tool_per_call={"web_search": 0.01, "web_fetch": 0.02},
        )
    final = result_frame(
        usage={
            "input_tokens": 30,
            "output_tokens": 6,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 10,
            "cache_creation": {"ephemeral_1h_input_tokens": 8},
            "server_tool_use": {"web_search_requests": 2, "web_fetch_requests": 1},
            "service_tier": "standard",
        },
        modelUsage={"claude-sonnet-4-5-latest": {**row(30, 6, None), "cacheCreationInputTokens": 10}},
        total_cost_usd=None,
    )
    messages = [(older, 10, 2, 3), (newer, 20, 4, 7)]
    with ai_interaction(user_id="u") as interaction:
        recorder = _Recorder(resumed=resumed, remembered=False, env={})
        for model, inp, out, write in reversed(messages) if reverse else messages:
            recorder.observe(
                interaction,
                parse_message(
                    _with_usage(
                        assistant(model, model, []),
                        input_tokens=inp,
                        output_tokens=out,
                        cache_creation_input_tokens=write,
                    )
                ),
            )
        recorder.record(interaction, parse_message(final))
    assert len(credited) == 2
    costs = {call.model: call.cost_usd for call in credited}
    assert costs == pytest.approx({older: 0.000039, newer: 0.040093})
    props = analytics.one("ai_response_received")["properties"]
    assert (props["llm_call_count"], props["total_input_tokens"], props["total_output_tokens"]) == (2, 40, 6)
    assert props["total_cost_usd"] == pytest.approx(0.040132)
    assert len(props["usage_breakdown"]) == 1
    usage = props["usage_breakdown"][0]
    assert usage["model"] == "claude-sonnet-4-5"
    assert (usage["cache_write_tokens"], usage["cache_write_1h_tokens"], usage["server_tool_call_count"]) == (
        10,
        8,
        3,
    )
    assert usage["server_tool_cost_usd"] == pytest.approx(0.04)
    events = [e["properties"] for e in analytics.named("ai_llm_response_received")]
    assert sum(bool(e.get("server_tool_call_count")) for e in events) == 1
    assert sorted(e["cache_write_1h_tokens"] for e in events) == [2, 6]
    for event in events:
        assert event["cache_write_1h_tokens"] <= event["cache_write_tokens"]
        assert event["service_tier"] == "standard"


@pytest.mark.parametrize(
    ("cloud_model", "provider"),
    [
        ("us.anthropic.claude-haiku-4-5-20251001-v1:0", "aws.bedrock"),
        ("claude-haiku-4-5@20251001", "gcp.vertex_ai"),
    ],
)
async def test_inferred_provider_survives_short_alias_and_unfinished_turn(
    analytics, monkeypatch, cloud_model, provider
):
    monkeypatch.delenv("CLAUDE_CODE_USE_BEDROCK", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_USE_VERTEX", raising=False)
    alias = "claude-haiku-4-5"
    frames = [
        _with_usage(assistant("cloud", cloud_model, []), input_tokens=100, output_tokens=10),
        result_frame(
            modelUsage={alias: row(100, 10, 0.01)}, usage={"input_tokens": 100, "output_tokens": 10}
        ),
        _with_usage(assistant("short", alias, []), input_tokens=50, output_tokens=5),
    ]
    async for _ in lifecycle_stream("messages", frames):
        pass
    responses = analytics.named("ai_response_received")
    assert len(responses) == 2
    for response, tokens in zip(responses, [100, 50], strict=True):
        props = response["properties"]
        assert props["primary_provider"] == provider
        assert [(r["provider"], r["input_tokens"]) for r in props["usage_breakdown"]] == [(provider, tokens)]


@pytest.mark.parametrize("flag", ["CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX"])
@pytest.mark.parametrize("explicit_env", [False, True])
async def test_query_empty_env_does_not_use_process_provider_flags(
    analytics, monkeypatch, flag, explicit_env
):
    from claude_agent_sdk import ClaudeAgentOptions

    monkeypatch.delenv("CLAUDE_CODE_USE_BEDROCK", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_USE_VERTEX", raising=False)
    monkeypatch.setenv(flag, "1")
    options = ClaudeAgentOptions(env={}) if explicit_env else None
    async for _ in tracked_query(
        prompt="q",
        transport=ScriptedCLITransport(
            [_with_usage(assistant("short", "claude-haiku-4-5", []), input_tokens=10, output_tokens=1)]
        ),
        options=options,
        user_id="u",
    ):
        pass
    props = analytics.one("ai_response_received")["properties"]
    expected = "anthropic" if explicit_env else "aws.bedrock" if flag.endswith("BEDROCK") else "gcp.vertex_ai"
    assert props["primary_provider"] == expected
    assert props["usage_breakdown"][0]["provider"] == expected


@pytest.mark.parametrize("baseline_key", ["claude-haiku-4-5", "claude-haiku-4-5-20251001"])
def test_baseline_subtraction_requires_identical_raw_keys(analytics, baseline_key):
    from claude_agent_sdk._internal.message_parser import parse_message

    raw = "claude-haiku-4-5-20251001"
    record_claude_result(
        parse_message(
            result_frame(
                modelUsage={raw: row(30, 3, 0.03)},
                usage={"input_tokens": 20, "output_tokens": 2},
                total_cost_usd=0.03,
            )
        ),
        usage_baseline={"model_usage": {baseline_key: row(10, 1, 0.01)}, "total_cost_usd": 0.01},
        user_id="u",
    )
    props = analytics.one("ai_response_received")["properties"]
    same_key = baseline_key == raw
    assert props["total_cost_usd"] == pytest.approx(0.02 if same_key else 0.03)
    assert props["total_input_tokens"] == (20 if same_key else 30)
