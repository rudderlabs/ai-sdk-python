"""Per-call input and output of ``ai_llm_response_received`` for the Claude Agent SDK."""

import json

from claude_agent_sdk import ClaudeAgentOptions

from rudderstack.ai import configure
from rudderstack.ai.claude_agent_sdk import tracked_query
from test_claude_agent_sdk import ScriptedCLITransport

MODEL = "claude-sonnet-4-5"
CONTENT_FIELDS = ("input_messages", "input_truncated", "output_text", "output_tool_calls")
TOOL_USE = {"type": "tool_use", "id": "tu_1", "name": "lookup_order", "input": {"orderId": "7"}}


def usage(input_tokens, output_tokens):
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    }


def assistant(message_id, content, *, tokens=(10, 5), parent=None):
    return {
        "type": "assistant",
        "parent_tool_use_id": parent,
        "session_id": "s",
        "message": {
            "id": message_id,
            "model": MODEL,
            "role": "assistant",
            "content": content,
            "usage": usage(*tokens),
        },
    }


def tool_result(tool_use_id, content, parent=None):
    block = {"type": "tool_result", "tool_use_id": tool_use_id, "content": content}
    return {
        "type": "user",
        "parent_tool_use_id": parent,
        "session_id": "s",
        "message": {"role": "user", "content": [block]},
    }


def result(input_tokens, output_tokens):
    return {
        "type": "result",
        "subtype": "success",
        "duration_ms": 100,
        "duration_api_ms": 80,
        "is_error": False,
        "num_turns": 2,
        "session_id": "s",
        "total_cost_usd": 0.01,
        "stop_reason": "end_turn",
        "usage": usage(input_tokens, output_tokens),
        "result": "Order 7 shipped.",
        "modelUsage": {
            MODEL: {
                "inputTokens": input_tokens,
                "outputTokens": output_tokens,
                "cacheReadInputTokens": 0,
                "cacheCreationInputTokens": 0,
                "costUSD": 0.01,
                "provider": "firstParty",
            }
        },
    }


TURN = [
    assistant("m1", [{"type": "text", "text": "Let me look."}, TOOL_USE]),
    tool_result("tu_1", "shipped"),
    assistant("m2", [{"type": "text", "text": "Order 7 shipped."}], tokens=(30, 7)),
    result(40, 12),
]


async def run(script, prompt="Where is order 7 for jane@example.com?", **options):
    transport = ScriptedCLITransport(script)
    query_options = ClaudeAgentOptions(**options) if options else None
    async for _ in tracked_query(prompt=prompt, options=query_options, transport=transport, user_id="u"):
        pass


def llm_calls(analytics):
    return [e["properties"] for e in analytics.named("ai_llm_response_received")]


async def test_one_event_per_assistant_message(analytics):
    configure(emit_llm_calls=True, capture_content=True)
    await run(TURN)
    first, second = llm_calls(analytics)
    assert first["call_index"] == 1
    assert first["input_messages"] == [
        {"role": "user", "parts": [{"type": "text", "content": "Where is order 7 for [email]?"}]}
    ]
    assert first["output_text"] == "Let me look."
    assert first["output_tool_calls"] == [
        {"id": "tu_1", "name": "lookup_order", "arguments": {"orderId": "7"}}
    ]
    assert second["call_index"] == 2 and second["output_text"] == "Order 7 shipped."
    assert second["input_messages"][1:] == [
        {
            "role": "assistant",
            "parts": [
                {"type": "text", "content": "Let me look."},
                {"type": "tool_call", "id": "tu_1", "name": "lookup_order", "arguments": {"orderId": "7"}},
            ],
        },
        {"role": "tool", "parts": [{"type": "tool_call_response", "id": "tu_1", "response": "shipped"}]},
    ]
    assert "output_tool_calls" not in second
    # The split keeps the SDK's totals.
    assert sum(c["input_tokens"] for c in llm_calls(analytics)) == 40
    assert sum(c["output_tokens"] for c in llm_calls(analytics)) == 12
    assert sum(c["cost_usd"] for c in llm_calls(analytics)) == 0.01
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 2
    assert "jane@example.com" not in json.dumps(analytics.events)


async def test_a_large_tool_input_keeps_a_later_text_block(analytics):
    configure(emit_llm_calls=True, capture_content=True)
    big = {"type": "tool_use", "id": "tu_9", "name": "bulk", "input": {"rows": [0] * 100_005}}
    await run([assistant("m1", [big, {"type": "text", "text": "tail"}]), result(10, 5)])
    assert llm_calls(analytics)[0]["output_text"] == "tail"  # each block is its own captured value


async def test_totals_are_the_same_with_content_off(analytics):
    configure(emit_llm_calls=True, capture_content=True)
    await run(TURN)
    on = analytics.one("ai_response_received")["properties"]
    configure(emit_llm_calls=True, capture_content=False)
    await run(TURN)
    off = analytics.named("ai_response_received")[-1]["properties"]
    for key in ("llm_call_count", "total_input_tokens", "total_output_tokens", "total_cost_usd"):
        assert on[key] == off[key]


async def test_capture_off_only_call_index(analytics):
    configure(emit_llm_calls=True, capture_content=False)
    await run(TURN)
    calls = llm_calls(analytics)
    assert [c["call_index"] for c in calls] == [1]
    assert not any(f in calls[0] for f in CONTENT_FIELDS)


async def test_emit_llm_calls_off_sends_no_per_call_events(analytics):
    configure(emit_llm_calls=False, capture_content=True)
    await run(TURN)
    assert llm_calls(analytics) == []


async def test_history_starts_at_what_the_stream_shows_without_a_prompt(analytics):
    configure(emit_llm_calls=True, capture_content=True)
    await run(TURN, prompt="")
    first, second = llm_calls(analytics)
    assert "input_messages" not in first
    assert [m["role"] for m in second["input_messages"]] == ["assistant", "tool"]


async def test_custom_system_prompt_and_tool_result_blocks_without_image_bytes(analytics):
    configure(emit_llm_calls=True, capture_content=True)
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
    script = [
        assistant("m1", [TOOL_USE]),
        tool_result("tu_1", [{"type": "text", "text": "chart"}, image]),
        assistant("m2", [{"type": "text", "text": "ok"}]),
        result(40, 12),
    ]
    await run(script, prompt="draw", system_prompt="You draw charts.")
    first, second = llm_calls(analytics)
    assert first["input_messages"] == [
        {"role": "system", "parts": [{"type": "text", "content": "You draw charts."}]},
        {"role": "user", "parts": [{"type": "text", "content": "draw"}]},
    ]
    assert second["input_messages"][-1] == {
        "role": "tool",
        "parts": [
            {
                "type": "tool_call_response",
                "id": "tu_1",
                "response": [
                    {"type": "text", "text": "chart"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png"}},
                ],
            }
        ],
    }
    assert "AAAA" not in json.dumps(analytics.events)


async def test_preset_system_prompt_is_not_shown(analytics):
    configure(emit_llm_calls=True, capture_content=True)
    preset = {"type": "preset", "preset": "claude_code", "append": "Be brief."}
    await run(TURN, prompt="hi", system_prompt=preset)
    assert [m["role"] for m in llm_calls(analytics)[0]["input_messages"]] == ["user"]


async def test_subagent_history_starts_with_the_prompt_it_was_launched_with(analytics):
    configure(emit_llm_calls=True, capture_content=True)
    launch = {
        "type": "tool_use",
        "id": "tu_task",
        "name": "Task",
        "input": {"subagent_type": "researcher", "prompt": "Find order 7"},
    }
    script = [
        assistant("main-1", [launch]),
        assistant("sub-1", [{"type": "text", "text": "Found it."}], parent="tu_task"),
        tool_result("tu_task", "Found it."),
        assistant("main-2", [{"type": "text", "text": "Done."}]),
        result(30, 15),
    ]
    await run(script, prompt="Research order 7")
    by_output = {c.get("output_text"): c for c in llm_calls(analytics)}
    assert by_output["Found it."]["input_messages"] == [
        {"role": "user", "parts": [{"type": "text", "content": "Find order 7"}]}
    ]
    assert [m["role"] for m in by_output["Done."]["input_messages"]] == ["user", "assistant", "tool"]


async def test_a_run_without_a_result_still_reports_each_message(analytics):
    configure(emit_llm_calls=True, capture_content=True)
    script = [
        assistant("m1", [{"type": "text", "text": "Working"}, TOOL_USE]),
        tool_result("tu_1", "shipped"),
        assistant("m2", [{"type": "text", "text": "Almost"}]),
    ]
    await run(script, prompt="go")
    calls = llm_calls(analytics)
    assert [c["output_text"] for c in calls] == ["Working", "Almost"]
    assert len(calls[1]["input_messages"]) == 3
