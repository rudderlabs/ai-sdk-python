"""SDK-6111 (Claude Agent SDK adapter): turn extras across deployed-ID rows, provider hints, dated rows."""

from uuid import uuid4

import pytest
from claude_agent_sdk._internal.message_parser import parse_message

import rudderstack.ai
from rudderstack.ai import ai_interaction
from rudderstack.ai.claude_agent_sdk import record_claude_result, tracked_messages

OLDER, NEWER = "claude-sonnet-4-5-20250929", "claude-sonnet-4-5-20251001"


def _assistant(session, message_id, model, inp, out, write=0):
    return {
        "type": "assistant",
        "session_id": session,
        "uuid": str(uuid4()),
        "parent_tool_use_id": None,
        "message": {
            "id": message_id,
            "role": "assistant",
            "model": model,
            "content": [{"type": "text", "text": "Hello"}],
            "usage": {
                "input_tokens": inp,
                "output_tokens": out,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": write,
            },
        },
    }


def _row(inp, out, write, provider, cost=None):
    row = {
        "inputTokens": inp,
        "outputTokens": out,
        "cacheReadInputTokens": 0,
        "cacheCreationInputTokens": write,
        "provider": provider,
        "webSearchRequests": 0,
        "contextWindow": 200000,
        "maxOutputTokens": 32000,
    }
    if cost is not None:
        row["costUSD"] = cost
    return row


def _result(session, usage, model_usage, total_cost=None):
    frame = {
        "type": "result",
        "subtype": "success",
        "session_id": session,
        "uuid": str(uuid4()),
        "is_error": False,
        "num_turns": 2,
        "duration_ms": 100,
        "duration_api_ms": 90,
        "stop_reason": "end_turn",
        "result": "Hello",
        "permission_denials": [],
        "usage": usage,
        "modelUsage": model_usage,
    }
    if total_cost is not None:
        frame["total_cost_usd"] = total_cost
    return frame


TURN_EXTRAS_USAGE = {
    "input_tokens": 30,
    "output_tokens": 6,
    "cache_read_input_tokens": 0,
    "cache_creation_input_tokens": 10,
    "cache_creation": {"ephemeral_1h_input_tokens": 8},
    "server_tool_use": {"web_search_requests": 2, "web_fetch_requests": 1},
    "service_tier": "standard",
}


def c1_frames(session, reverse=False):
    """One fresh turn, two main-loop deployed IDs of one family, each with its own modelUsage row."""
    calls = [("call-0", OLDER, 10, 2, 3), ("call-1", NEWER, 20, 4, 7)]
    if reverse:
        calls.reverse()
    return [
        *(_assistant(session, *call) for call in calls),
        _result(
            session,
            TURN_EXTRAS_USAGE,
            {
                OLDER: _row(10, 2, 3, "firstParty", 0.0001),
                NEWER: _row(20, 4, 7, "firstParty", 0.0002),
            },
            total_cost=0.0003,
        ),
    ]


def c2_frames(session, first_label="bedrock", second_label="firstParty"):
    """A resumed turn (no baseline): two dated IDs of one family whose rows carry different providers."""
    return [
        _assistant(session, "call-0", OLDER, 100, 20),
        _assistant(session, "call-1", NEWER, 100, 20),
        _result(
            session,
            {
                "input_tokens": 200,
                "output_tokens": 40,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
            },
            {OLDER: _row(1000, 200, 0, first_label, 0.0024), NEWER: _row(1000, 200, 0, second_label, 0.012)},
            total_cost=0.0144,
        ),
    ]


async def _run(frames, resumed):
    async def messages():
        for frame in frames:
            yield parse_message(frame)

    with ai_interaction(user_id="u"):
        async for _ in tracked_messages(messages(), resumed=resumed):
            pass


def _assert_turn_extras_conserved(analytics):
    events = [e["properties"] for e in analytics.named("ai_llm_response_received")]
    breakdown = analytics.one("ai_response_received")["properties"]["usage_breakdown"]
    # result.usage's 1-hour writes, tier and server tools cover the whole main loop: none may be dropped.
    got = {
        "events": len(events),
        "event_1h_total": sum(e.get("cache_write_1h_tokens") or 0 for e in events),
        "event_1h_within_writes": all(
            (e.get("cache_write_1h_tokens") or 0) <= e["cache_write_tokens"] for e in events
        ),
        "event_tiers": sorted(str(e.get("service_tier")) for e in events),
        "event_server_tools": sum(e.get("server_tool_call_count") or 0 for e in events),
        # one row: a non-primary call without the tier would split the breakdown
        "breakdown": [
            (r["model"], r.get("cache_write_1h_tokens"), r.get("server_tool_call_count")) for r in breakdown
        ],
    }
    assert got == {
        "events": 2,
        "event_1h_total": 8,
        "event_1h_within_writes": True,
        "event_tiers": ["standard", "standard"],
        "event_server_tools": 3,
        "breakdown": [("claude-sonnet-4-5", 8, 3)],
    }


@pytest.mark.parametrize("reverse", [False, True])
async def test_c1_turn_extras_allocated_across_separate_deployed_id_rows(analytics, reverse):
    rudderstack.ai.configure(emit_llm_calls=True)
    await _run(c1_frames(f"sdk-6111-c1-{uuid4()}", reverse), resumed=False)
    _assert_turn_extras_conserved(analytics)


@pytest.mark.parametrize("primary_model", [None, NEWER])
def test_c1_standalone_result_turn_extras_across_separate_deployed_id_rows(analytics, primary_model):
    """record_claude_result (no stream): the main model's family rows share the extras."""
    rudderstack.ai.configure(emit_llm_calls=True)
    final = parse_message(c1_frames(f"sdk-6111-c1s-{uuid4()}")[-1])
    record_claude_result(final, user_id="u", primary_model=primary_model)
    _assert_turn_extras_conserved(analytics)


@pytest.mark.parametrize("primary_model", [None, NEWER])
def test_dated_rows_standalone_result_credits_each_row_as_its_own_deployed_id(analytics, primary_model):
    credited = []

    def credits(call):
        credited.append((call.model, call.call_count))

    rudderstack.ai.configure(emit_llm_calls=True, credits=credits)
    final = parse_message(c1_frames(f"sdk-6111-dated-{uuid4()}")[-1])
    record_claude_result(final, user_id="u", primary_model=primary_model)
    # num_turns for the most expensive row, 1 for the others
    assert sorted(credited) == [(OLDER, 1), (NEWER, 2)]


@pytest.mark.parametrize(
    ("first_label", "second_label"), [("bedrock", "firstParty"), ("firstParty", "bedrock")]
)
async def test_c2_resumed_provider_hints_keyed_by_deployed_id(analytics, first_label, second_label):
    rudderstack.ai.configure(emit_llm_calls=True)
    await _run(c2_frames(f"sdk-6111-c2-{uuid4()}", first_label, second_label), resumed=True)
    providers = [e["properties"]["provider"] for e in analytics.named("ai_llm_response_received")]
    expected = {"bedrock": "aws.bedrock", "firstParty": "anthropic"}
    assert sorted(providers) == sorted([expected[first_label], expected[second_label]])
    breakdown = analytics.one("ai_response_received")["properties"]["usage_breakdown"]
    assert sorted((r["provider"], r["call_count"]) for r in breakdown) == sorted(
        [(expected[first_label], 1), (expected[second_label], 1)]
    )


def test_dated_rows_standalone_result_with_partial_call_counts_keeps_the_primary_provider(analytics):
    """The costliest row is the primary; its provider stays its own when another row has counts."""
    rudderstack.ai.configure(emit_llm_calls=True)
    usage = {"input_tokens": 30, "output_tokens": 6}
    model_usage = {
        OLDER: _row(10, 2, 0, "firstParty", cost=0.002),
        NEWER: _row(20, 4, 0, "bedrock", cost=0.001),
    }
    final = parse_message(_result(f"sdk-6111-primary-{uuid4()}", usage, model_usage, 0.003))
    record_claude_result(final, user_id="u", calls_by_model={NEWER: 2})
    assert analytics.one("ai_response_received")["properties"]["primary_provider"] == "anthropic"
