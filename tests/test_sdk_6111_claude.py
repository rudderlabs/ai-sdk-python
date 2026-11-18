"""SDK-6111 (Claude Agent SDK adapter): turn extras across deployed-ID rows, provider hints, dated rows."""

import asyncio
import copy
import json
from pathlib import Path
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


CANONICAL = "claude-sonnet-4-5"
BEDROCK_NEWER, VERTEX_OLDER = f"us.anthropic.{NEWER}-v1:0", "claude-sonnet-4-5@20250929"


def _standalone(model_usage, **options):
    credited = []

    def credits(call):
        credited.append((call.model, call.call_count))
        return call.call_count

    rudderstack.ai.configure(emit_llm_calls=True, credits=credits)
    usage = {"input_tokens": 30, "output_tokens": 6}
    total = sum(row["costUSD"] for row in model_usage.values())
    final = parse_message(_result(f"sdk-6111-f4-{uuid4()}", usage, model_usage, total))
    return record_claude_result(final, user_id="u", **options), sorted(credited)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    ("primary_model", "expected"),
    [
        # A family name covers both rows: its costliest row is the main agent's, as with no primary.
        (CANONICAL, [(OLDER, 1), (NEWER, 2)]),
        (OLDER, [(OLDER, 2), (NEWER, 1)]),
        (NEWER, [(OLDER, 1), (NEWER, 2)]),
        # Another spelling of one row's snapshot names that row only.
        (BEDROCK_NEWER, [(OLDER, 1), (BEDROCK_NEWER, 2)]),
        (VERTEX_OLDER, [(VERTEX_OLDER, 2), (NEWER, 1)]),
    ],
)
def test_standalone_result_primary_model_never_renames_another_dated_row(
    analytics, primary_model, expected, reverse
):
    rows = {OLDER: _row(10, 2, 0, "firstParty", 0.0001), NEWER: _row(20, 4, 0, "firstParty", 0.0002)}
    if reverse:
        rows = dict(reversed(rows.items()))
    props, credited = _standalone(rows, primary_model=primary_model)
    assert credited == sorted(expected)
    assert (props["llm_call_count"], props["total_credits"]) == (3, 3)
    assert (props["total_input_tokens"], props["total_output_tokens"]) == (30, 6)
    assert props["primary_model"] == CANONICAL
    assert len(analytics.named("ai_llm_response_received")) == 2


@pytest.mark.parametrize("reverse", [False, True])
def test_standalone_result_family_primary_model_takes_its_costliest_rows_provider(analytics, reverse):
    rows = {OLDER: _row(10, 2, 0, "firstParty", 0.002), NEWER: _row(20, 4, 0, "bedrock", 0.001)}
    if reverse:
        rows = dict(reversed(rows.items()))
    props, credited = _standalone(rows, primary_model=CANONICAL)
    assert credited == [(OLDER, 2), (NEWER, 1)]
    assert props["primary_provider"] == "anthropic"


def test_standalone_result_alias_row_still_takes_the_dated_primary_model(analytics):
    rows = {
        CANONICAL: _row(20, 4, 0, "firstParty", 0.0002),
        "claude-haiku-4-5": _row(10, 2, 0, "firstParty", 0.0001),
    }
    props, credited = _standalone(rows, primary_model=NEWER)
    assert credited == [("claude-haiku-4-5", 1), (NEWER, 2)]
    assert props["llm_call_count"] == 3


def _shared_case(name):
    path = Path(__file__).parent.parent / "spec/fixtures/audit-normalisation-v0.1.json"
    cases = json.loads(path.read_text())["calls"]
    return next(case for case in cases if case["name"] == name)["input"]["messages"]


@pytest.mark.parametrize(
    ("name", "main", "sub", "resumed"),
    [
        ("claude subagent result on an older dated id", NEWER, OLDER, False),
        ("claude subagent result on a newer dated id", OLDER, NEWER, False),
        ("claude subagent result on another dated id under one alias row", NEWER, OLDER, False),
        ("claude resumed subagent result on an older dated id", NEWER, OLDER, True),
    ],
)
async def test_subagent_result_on_another_dated_id_keeps_its_own_calls_tokens_and_agent(
    analytics, name, main, sub, resumed
):
    credited = []

    def credits(call):
        credited.append((call.model, call.call_count, call.agent_name))

    rudderstack.ai.configure(emit_llm_calls=True, credits=credits)
    await _run(_shared_case(name), resumed=resumed)
    assert credited == [(sub, 1, "researcher"), (main, 2, None)]
    props = analytics.one("ai_response_received")["properties"]
    assert [
        (r.get("agent_name"), r["call_count"], r["input_tokens"], r["output_tokens"])
        for r in props["usage_breakdown"]
    ] == [("researcher", 1, 50, 5), (None, 2, 220, 30)]
    assert props["finish_reason"] == "end_turn"


async def test_alias_subagent_result_takes_the_streamed_id_not_an_earlier_subagent_results(analytics):
    """Only assistant messages name API model IDs: a subagent result's model never renames an alias."""
    frames = copy.deepcopy(_shared_case("claude subagent result on a newer dated id"))
    launch, answer = frames[0]["message"]["content"][0], copy.deepcopy(frames[1])
    writer = {**launch["input"], "subagent_type": "writer"}
    frames[0]["message"]["content"].append({**launch, "id": "toolu_writer", "input": writer})
    answer["message"]["content"][0]["tool_use_id"] = "toolu_writer"
    answer["tool_use_result"].update(agentType="writer", resolvedModel=CANONICAL)
    answer["tool_use_result"]["usage"].update(input_tokens=40, output_tokens=4)
    frames.insert(2, answer)
    frames[-1]["modelUsage"] = {CANONICAL: _row(310, 39, 0, "firstParty", 0.005)}
    credited = []

    def credits(call):
        credited.append((call.model, call.call_count, call.agent_name))

    rudderstack.ai.configure(emit_llm_calls=True, credits=credits)
    await _run(frames, resumed=False)
    assert len(credited) == 3
    assert set(credited) == {(NEWER, 1, "researcher"), (OLDER, 1, "writer"), (OLDER, 2, None)}
    props = analytics.one("ai_response_received")["properties"]
    assert (props["llm_call_count"], props["total_input_tokens"], props["total_output_tokens"]) == (
        4,
        310,
        39,
    )


@pytest.mark.parametrize(
    ("rows", "options", "expected"),
    [
        # Counts are per model_usage key: another ID's count neither renames a row nor counts for it.
        (
            {CANONICAL: 0.0002, "claude-haiku-4-5": 0.0001},
            {"calls_by_model": {NEWER: 3}},
            [("claude-haiku-4-5", 1), (CANONICAL, 1)],
        ),
        ({OLDER: 0.0001, NEWER: 0.0002}, {"calls_by_model": {CANONICAL: 3}}, [(OLDER, 1), (NEWER, 1)]),
        ({CANONICAL: 0.0002}, {"calls_by_model": {CANONICAL: 3}}, [(CANONICAL, 3)]),
        # The row's count follows it to the primary model's dated ID.
        ({CANONICAL: 0.0002}, {"calls_by_model": {CANONICAL: 3}, "primary_model": NEWER}, [(NEWER, 3)]),
    ],
)
def test_standalone_result_call_counts_are_per_usage_key_and_never_rename_a_row(
    analytics, rows, options, expected
):
    model_usage = {alias: _row(10, 2, 0, "firstParty", cost) for alias, cost in rows.items()}
    props, credited = _standalone(model_usage, **options)
    assert credited == sorted(expected)
    assert props["llm_call_count"] == sum(count for _, count in expected)


TURN_EDGES = json.loads(
    (Path(__file__).parent.parent / "spec/fixtures/audit-normalisation-v0.1.json").read_text()
)["claude_turn_edges"]


@pytest.mark.parametrize("entry", TURN_EDGES, ids=lambda entry: entry["name"])
@pytest.mark.parametrize("mode", ["in-process", "json"])
@pytest.mark.parametrize("reverse", [False, True])
async def test_gd_alias_group_order_and_models_seen_across_results(analytics, entry, mode, reverse):
    credited = []

    def credits(call):
        credited.append([call.model, call.agent_name, call.input_tokens])
        return 1

    rudderstack.ai.configure(emit_llm_calls=True, credits=credits)
    interaction = rudderstack.ai.start_interaction(user_id="u")
    snapshot = interaction.pause()
    if mode == "json":
        interaction = rudderstack.ai.start_interaction(resume=json.loads(json.dumps(snapshot)))
    else:
        interaction.resume()
    frames = copy.deepcopy(entry["input"]["messages"])
    session = str(uuid4())
    for frame in frames:
        frame["session_id"] = session
    if reverse:
        start, end = entry["input"]["reverse_range"]
        frames[start:end] = reversed(frames[start:end])

    async def messages():
        for frame in frames:
            yield parse_message(frame)

    with interaction.activate():
        async for _ in tracked_messages(messages(), usage_baseline={"model_usage": {}, "total_cost_usd": 0}):
            pass
    interaction.end()
    expected = entry["expected"]
    assert credited == (
        expected.get("reverse_credit_calls", expected["credit_calls"])
        if reverse
        else expected["credit_calls"]
    )
    last = analytics.named("ai_response_received")[-1]["properties"]
    assert {key: last[key] for key in expected["response"]} == expected["response"]
    assert [event["properties"]["input_tokens"] for event in analytics.named("ai_llm_response_received")] == [
        call[2] for call in credited
    ]


@pytest.mark.parametrize("outer", [False, True])
@pytest.mark.parametrize("after_result", [False, True])
@pytest.mark.parametrize("error_class", [ValueError, TypeError, TimeoutError])
async def test_r7_consumer_injected_exceptions_stay_app_errors(analytics, outer, after_result, error_class):
    error = error_class("application failed")
    session = str(uuid4())

    async def consume():
        async def messages():
            if after_result:
                yield parse_message(_assistant(session, "first", OLDER, 10, 2))
                yield parse_message(
                    _result(
                        session,
                        {"input_tokens": 10, "output_tokens": 2},
                        {OLDER: _row(10, 2, 0, "firstParty", 0.01)},
                        0.01,
                    )
                )
            yield parse_message(_assistant(session, "next", OLDER, 20, 4))

        tracked = tracked_messages(messages(), user_id="u")
        await anext(tracked)
        if after_result:
            await anext(tracked)
            await anext(tracked)
        with pytest.raises(error_class) as raised:
            await tracked.athrow(error)
        assert raised.value is error

    if outer:
        with ai_interaction(user_id="u"):
            await consume()
    else:
        await consume()
    response = analytics.named("ai_response_received")[-1]["properties"]
    assert response["response_status"] == "error"
    assert response["error_type"] == "app_error"


async def test_r7_provider_iteration_errors_keep_provider_classification(analytics):
    error = ValueError("provider failed")

    async def messages():
        yield parse_message(_assistant(str(uuid4()), "first", OLDER, 10, 2))
        raise error

    tracked = tracked_messages(messages(), user_id="u")
    await anext(tracked)
    with pytest.raises(ValueError, match="provider failed") as raised:
        await anext(tracked)
    assert raised.value is error
    response = analytics.named("ai_response_received")[-1]["properties"]
    assert response["error_type"] == "api_error"


class AbortError(Exception):
    pass


class CancelledError(Exception):
    pass


@pytest.mark.parametrize("outer", [False, True])
@pytest.mark.parametrize(
    "error_class", [asyncio.CancelledError, AbortError, CancelledError, KeyboardInterrupt]
)
async def test_injected_cancellation_stays_cancelled(analytics, outer, error_class):
    failure = error_class()

    async def consume():
        async def messages():
            yield parse_message(_assistant(str(uuid4()), "first", OLDER, 10, 2))

        stream = tracked_messages(messages(), user_id="u")
        await anext(stream)
        with pytest.raises(error_class) as raised:
            await stream.athrow(failure)
        assert raised.value is failure

    if outer:
        with ai_interaction(user_id="u"):
            await consume()
    else:
        await consume()
    response = analytics.named("ai_response_received")[-1]["properties"]
    assert (response["response_status"], response["error_type"]) == ("cancelled", "cancelled")
