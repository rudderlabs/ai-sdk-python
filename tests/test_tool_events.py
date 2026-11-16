"""Declared tool events: ``configure(event_rules={"tools": {...}})`` turns tool calls into named events."""

from __future__ import annotations

from typing import Any

import anthropic
import openai
import pytest
from langchain_core.tools import tool

import rudderstack.ai
from rudderstack.ai import ai_context, ai_interaction, ai_task
from rudderstack.ai.anthropic import wrap_anthropic
from rudderstack.ai.langchain import RudderStackCallbackHandler
from rudderstack.ai.openai import wrap_openai

SDK_KEYS = {"tool_name", "tool_call_id", "tool_status", "tool_duration_ms"}


def rules(tools: dict[str, Any]) -> None:
    rudderstack.ai.configure(event_rules={"tools": tools})


# ------------------------------------------------------------------ core


def test_string_rule_fires_once_per_call_when_the_result_is_known(analytics):
    rules({"save_memory": "memory_captured"})
    with ai_context(user_id="u1", account_id="acme", context={"sessionId": 42}):
        with ai_interaction(conversation_id="c1", feature="chat") as interaction:
            interaction.record_tool_call(tool_call_ids=["t1", "t2"], tool_names=["save_memory", "search"])
            interaction.record_tool_call(tool_call_ids=["t1"], tool_names=["save_memory"])  # same call again
            interaction.record_tool_result("t1", error=False, duration_ms=12.6)
            assert analytics.names() == ["ai_user_prompt_created", "memory_captured"]
            interaction.record_tool_result("t1", error=True)  # a later source: already sent
    event = analytics.one("memory_captured")
    assert event["userId"] == "u1"
    assert event["context"]["sessionId"] == 42
    assert event["context"]["wrapperLibrary"]["name"] == "rudderstack-ai"
    assert event["properties"] == {
        "conversation_id": "c1",
        "interaction_id": interaction.id,
        "feature": "chat",
        "account_id": "acme",
        "trigger": "user",
        "tool_name": "save_memory",
        "tool_call_id": "t1",
        "tool_status": "success",
        "tool_duration_ms": 13,
    }


def test_an_oversized_event_is_sent_without_its_properties_output(analytics):
    rules({"save_memory": {"event": "memory_captured", "properties": lambda a, r: {"blob": "x" * 31_000}}})
    with ai_interaction(user_id="u1") as interaction:
        interaction.record_tool_call(tool_call_ids=["t1"], tool_names=["save_memory"])
        interaction.record_tool_result("t1", error=False)
    p = analytics.one("memory_captured")["properties"]
    assert "blob" not in p and (p["tool_name"], p["tool_status"]) == ("save_memory", "success")


@pytest.mark.parametrize("sdk_versions", [True, False])
@pytest.mark.parametrize("padding", [0, 40_000])
def test_trimming_custom_properties_preserves_sdk_fields(analytics, sdk_versions, padding):
    expected = {
        "conversation_id": "c1",
        "interaction_id": "i1",
        "feature": "support",
        "surface": "web",
        "account_id": "acme",
        "on_behalf_of": "owner",
        "trigger_source": "api",
        "task_name": "lookup",
        "trigger_event_id": "e1",
        "parent_interaction_id": "parent",
        "trigger": "user",
        "agent_name": "planner",
        "tool_name": "search",
        "tool_call_id": "t1",
        "tool_status": "success",
        "tool_duration_ms": 12,
        "mcp_server": "crm",
        "result_size_bytes": 6,
    }
    rules(
        {
            "search": {
                "event": "searched",
                "properties": lambda a, r: {
                    **dict.fromkeys(expected, "custom"),
                    "agent_version": "custom-version",
                    "variant": "custom-variant",
                    "padding": "x" * padding,
                },
            }
        }
    )
    versions = {"agent_version": "v1", "variant": "treatment"} if sdk_versions else {}
    with ai_interaction(
        user_id="u1",
        conversation_id="c1",
        interaction_id="i1",
        feature="support",
        surface="web",
        account_id="acme",
        on_behalf_of="owner",
        trigger_source="api",
        task_name="lookup",
        trigger_event_id="e1",
        parent_interaction_id="parent",
        **versions,
    ) as interaction:
        interaction.record_tool_call(
            tool_call_ids=["t1"], tool_names=["search"], agent_name="planner", mcp_servers=["crm"]
        )
        interaction.record_tool_result("t1", error=False, duration_ms=12, result="héllo")
    expected.update(versions)
    if padding == 0:
        expected["padding"] = ""
        if not sdk_versions:
            expected.update(agent_version="custom-version", variant="custom-variant")
    assert analytics.one("searched")["properties"] == expected


def test_unresolved_calls_fire_at_the_end_as_unknown(analytics):
    rules({"open_pr": "pr_opened"})
    with ai_task("nightly", account_id="acme", trigger_source="schedule") as interaction:
        interaction.record_tool_call(tool_call_ids=["a"], tool_names=["open_pr"])
        interaction.record_tool_call(tool_names=["open_pr"])  # no ID
    events = analytics.named("pr_opened")
    assert len(events) == 2
    first, second = (e["properties"] for e in events)
    assert first["tool_status"] == "unknown" and "tool_duration_ms" not in first
    assert first["tool_call_id"] == "a" and "tool_call_id" not in second
    assert first["task_name"] == "nightly" and first["trigger"] == "system"
    assert first["trigger_source"] == "schedule"
    assert events[0]["anonymousId"] == "ai_system"


@pytest.mark.parametrize("sdk_version", [None, "v1"])
@pytest.mark.parametrize("alias", ["AgentVersion", "agentVersion", "agent-version", "AGENT_VERSION"])
@pytest.mark.parametrize("deferred", [False, True])
def test_optional_sdk_field_aliases_are_dropped_when_sdk_sets_field(analytics, sdk_version, alias, deferred):
    rules({"search": {"event": "searched", "properties": lambda a, r: {alias: "custom", "plan": "pro"}}})
    with ai_interaction(user_id="u", agent_version=sdk_version) as interaction:
        interaction.record_tool_call(tool_call_ids=["t1"], tool_names=["search"])
        if not deferred:
            interaction.record_tool_result("t1", error=False)
    props = analytics.one("searched")["properties"]
    assert (props.get(alias) == "custom") == (sdk_version is None)
    assert props.get("agent_version") == sdk_version
    assert props["plan"] == "pro"


def test_error_status(analytics):
    rules({"refund": "refund_attempted"})
    with ai_interaction() as interaction:
        interaction.record_tool_call(tool_call_ids=["a"], tool_names=["refund"])
        interaction.record_tool_result("a", error=True)
    assert analytics.one("refund_attempted")["properties"]["tool_status"] == "error"


def test_properties_and_when_get_args_and_result(analytics):
    seen: list[tuple[Any, Any]] = []

    def properties(args: Any, result: Any) -> dict[str, Any]:
        seen.append((args, result))
        return {"priority": args["priority"], "tool_name": "spoofed", "interaction_id": "x"}

    rules(
        {
            "create_ticket": {
                "event": "ticket_created",
                "properties": properties,
                "when": lambda args, result: result != "duplicate",
            }
        }
    )
    with ai_interaction() as interaction:
        interaction.record_tool_call(
            tool_call_ids=["a", "b"], tool_names=["create_ticket"] * 2, tool_args=[{"priority": "high"}, {}]
        )
        interaction.record_tool_result("a", error=False, result="T-1")
        interaction.record_tool_result("b", error=False, result="duplicate")
    props = analytics.one("ticket_created")["properties"]
    assert props["priority"] == "high"
    assert props["tool_name"] == "create_ticket" and props["interaction_id"] == interaction.id  # SDK wins
    assert seen == [({"priority": "high"}, "T-1")]


def test_a_throwing_properties_sends_without_custom_properties_and_a_throwing_when_sends_nothing(analytics):
    def boom(args: Any, result: Any) -> Any:
        raise RuntimeError("bug")

    rules({"a": {"event": "a_done", "properties": boom}, "b": {"event": "b_done", "when": boom}})
    with ai_interaction() as interaction:
        interaction.record_tool_call(tool_call_ids=["1", "2"], tool_names=["a", "b"])
    assert set(analytics.one("a_done")["properties"]) >= {"tool_name", "tool_status"}
    assert analytics.named("b_done") == []  # a broken filter can't say the call qualifies


def test_non_mapping_properties_are_ignored(analytics):
    rules({"a": {"event": "a_done", "properties": lambda args, result: ["x"]}})
    with ai_interaction() as interaction:
        interaction.record_tool_call(tool_call_ids=["1"], tool_names=["a"])
    assert analytics.one("a_done")["properties"]["tool_name"] == "a"


def test_args_and_results_are_never_copied(analytics):
    rules({"a": "a_done"})
    with ai_interaction() as interaction:
        interaction.record_tool_call(tool_call_ids=["1"], tool_names=["a"], tool_args=[{"secret": "x"}])
        interaction.record_tool_result("1", error=False, result={"secret": "y"})
    assert "secret" not in str(analytics.one("a_done")["properties"])


def test_no_rules_no_events(analytics):
    with ai_interaction() as interaction:
        interaction.record_tool_call(tool_call_ids=["1"], tool_names=["a"])
    assert analytics.names() == ["ai_user_prompt_created", "ai_response_received"]


@pytest.mark.parametrize(
    "tools",
    [
        {"a": "ai_custom"},
        {"a": {"event": "ai_x"}},
        {"a": {"event": ""}},
        {"a": {}},
        {"a": 3},
        {"a": {"event": "ok", "when": "yes"}},
        {"a": {"event": "ok", "properties": 1}},
        {"a": {"event": "ok", "typo": 1}},
    ],
)
def test_invalid_rules_are_rejected_at_configure_time(tools):
    with pytest.raises((ValueError, TypeError)):
        rules(tools)


def test_none_clears_the_rules(analytics):
    rules({"a": "a_done"})
    rudderstack.ai.configure(event_rules=None)
    with ai_interaction() as interaction:
        interaction.record_tool_call(tool_call_ids=["1"], tool_names=["a"])
    assert analytics.named("a_done") == []


# ------------------------------------------------------------------ integrations


def test_anthropic_args_and_results(analytics, server):
    rules({"lookup_order": {"event": "order_looked_up", "properties": lambda a, r: {"id": a["id"], "r": r}}})
    server.script(
        "messages",
        {
            "json": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-4-5",
                "content": [{"type": "tool_use", "id": "t1", "name": "lookup_order", "input": {"id": "7"}}],
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 10, "output_tokens": 5},
            }
        },
    )
    client = wrap_anthropic(anthropic.Anthropic(api_key="sk-test", base_url=server.url, max_retries=0))
    messages: list[dict[str, Any]] = [{"role": "user", "content": "where is order 7"}]
    with ai_interaction():
        first = client.messages.create(model="claude-haiku-4-5", max_tokens=100, messages=messages)
        messages += [
            {"role": "assistant", "content": [b.model_dump() for b in first.content]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "shipped"}]},
        ]
        client.messages.create(model="claude-haiku-4-5", max_tokens=100, messages=messages)
    props = analytics.one("order_looked_up")["properties"]
    assert (props["tool_status"], props["id"], props["r"]) == ("success", "7", "shipped")


def test_openai_chat_args_and_results(analytics, server):
    rules({"lookup_order": {"event": "order_looked_up", "properties": lambda a, r: {"id": a["id"], "r": r}}})
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "lookup_order", "arguments": '{"id": "7"}'},
    }
    server.script(
        "chat",
        {
            "json": {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": None, "tool_calls": [call]},
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
        },
    )
    client = wrap_openai(openai.OpenAI(api_key="sk-test", base_url=f"{server.url}/v1", max_retries=0))
    messages: list[Any] = [{"role": "user", "content": "where is order 7"}]
    with ai_interaction():
        client.chat.completions.create(model="gpt-4o-mini", messages=messages)
        messages += [
            {"role": "assistant", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_1", "content": "shipped"},
        ]
        client.chat.completions.create(model="gpt-4o-mini", messages=messages)
    props = analytics.one("order_looked_up")["properties"]
    # OpenAI tool messages carry no error flag: the outcome stays unknown.
    assert (props["tool_status"], props["id"], props["r"]) == ("unknown", "7", "shipped")


def test_openai_responses_args_and_results(analytics, server):
    rules({"lookup_order": {"event": "order_looked_up", "properties": lambda a, r: {"id": a["id"], "r": r}}})
    reply = {
        "json": {
            "id": "resp_1",
            "object": "response",
            "created_at": 1,
            "model": "gpt-4.1",
            "status": "completed",
            "output": [
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "lookup_order",
                    "arguments": '{"id": "7"}',
                    "status": "completed",
                }
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        }
    }
    server.script("responses", reply, reply)
    client = wrap_openai(openai.OpenAI(api_key="sk-test", base_url=f"{server.url}/v1", max_retries=0))
    with ai_interaction():
        client.responses.create(model="gpt-4.1", input="where is order 7")
        client.responses.create(
            model="gpt-4.1",
            previous_response_id="resp_1",
            input=[{"type": "function_call_output", "call_id": "call_1", "output": "shipped"}],
        )
    props = analytics.one("order_looked_up")["properties"]
    assert (props["tool_status"], props["id"], props["r"]) == ("unknown", "7", "shipped")


@tool
def save_memory(note: str) -> str:
    """Save a note."""
    return f"saved {note}"


@tool
def failing(note: str) -> str:
    """Always fails."""
    raise ValueError("down")


def test_langchain_args_result_status_and_duration(analytics):
    rules(
        {
            "save_memory": {
                "event": "memory_captured",
                "properties": lambda a, r: {"note": a["note"], "r": r},
            },
            "failing": "failing_called",
        }
    )
    config: Any = {"callbacks": [RudderStackCallbackHandler()]}
    with ai_interaction():
        save_memory.invoke(
            {"name": "save_memory", "args": {"note": "hi"}, "id": "c1", "type": "tool_call"}, config
        )
        with pytest.raises(ValueError, match="down"):
            failing.invoke({"note": "x"}, config=config)
    props = analytics.one("memory_captured")["properties"]
    assert (props["tool_call_id"], props["tool_status"], props["note"], props["r"]) == (
        "c1",
        "success",
        "hi",
        "saved hi",
    )
    assert isinstance(props["tool_duration_ms"], int)
    failed = analytics.one("failing_called")["properties"]
    assert failed["tool_status"] == "error" and isinstance(failed["tool_duration_ms"], int)


SCHEMA = {"type": "object", "properties": {"order_id": {"type": "string"}}}


def test_openai_chat_stream_args(analytics, server):
    rules({"lookup_order": {"event": "order_looked_up", "properties": lambda a, r: {"id": a["order_id"]}}})
    client = wrap_openai(openai.OpenAI(api_key="sk-test", base_url=f"{server.url}/v1", max_retries=0))
    tools = [{"type": "function", "function": {"name": "lookup_order", "parameters": SCHEMA}}]
    with ai_interaction():
        stream = client.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "x"}], tools=tools, stream=True
        )
        for _ in stream:
            pass
    props = analytics.one("order_looked_up")["properties"]
    assert (props["id"], props["tool_status"]) == ("7", "unknown")


def test_anthropic_stream_args(analytics, server):
    rules({"lookup_order": {"event": "order_looked_up", "properties": lambda a, r: {"id": a["order_id"]}}})
    client = wrap_anthropic(anthropic.Anthropic(api_key="sk-test", base_url=server.url, max_retries=0))
    tools = [{"name": "lookup_order", "input_schema": SCHEMA}]
    with ai_interaction():
        with client.messages.stream(
            model="claude-haiku-4-5", max_tokens=100, messages=[{"role": "user", "content": "x"}], tools=tools
        ) as stream:
            stream.get_final_message()
    assert analytics.one("order_looked_up")["properties"]["id"] == "7"


def test_a_call_outside_any_interaction_still_fires(analytics, server):
    rules({"lookup_order": "order_looked_up"})
    client = wrap_openai(openai.OpenAI(api_key="sk-test", base_url=f"{server.url}/v1", max_retries=0))
    tools = [{"type": "function", "function": {"name": "lookup_order", "parameters": SCHEMA}}]
    client.chat.completions.create(
        model="gpt-4o-mini", messages=[{"role": "user", "content": "x"}], tools=tools
    )
    event = analytics.one("order_looked_up")
    response = analytics.one("ai_response_received")
    assert event["properties"]["interaction_id"] == response["properties"]["interaction_id"]
    assert event["context"]["wrapperLibrary"]["integration"] == "openai"


def test_tool_rule_dataclass(analytics):
    rules({"a": rudderstack.ai.ToolRule("a_done", properties=lambda args, result: {"n": args["n"]})})
    with ai_interaction() as interaction:
        interaction.record_tool_call(tool_call_ids=["1"], tool_names=["a"], tool_args=[{"n": 2}])
    assert analytics.one("a_done")["properties"]["n"] == 2


def test_sdk_owned_names_are_dropped_from_custom_properties(analytics):
    rules(
        {
            "a": {
                "event": "a_done",
                "properties": lambda args, result: {"feature": "x", "agent_name": "y", "k": 1},
            }
        }
    )
    with ai_interaction() as interaction:
        interaction.record_tool_call(tool_call_ids=["1"], tool_names=["a"])
    props = analytics.one("a_done")["properties"]
    assert props["k"] == 1 and "feature" not in props and "agent_name" not in props


def test_agent_name_and_zero_duration_of_an_unknown_outcome(analytics):
    rules({"a": "a_done"})
    with ai_interaction() as interaction:
        interaction.record_tool_call(tool_call_ids=["1"], tool_names=["a"], agent_name="researcher")
        interaction.record_tool_result("1", duration_ms=0)  # neither an outcome nor a result: not settled
        assert analytics.named("a_done") == []
        interaction.record_tool_result("1", result=None)  # explicit JSON null settles the result
        assert analytics.one("a_done")["properties"]["result_size_bytes"] == 4
    props = analytics.one("a_done")["properties"]
    assert props["agent_name"] == "researcher" and props["tool_status"] == "unknown"
    assert "tool_duration_ms" not in props


def test_no_event_after_the_interaction_ended(analytics):
    rules({"a": "a_done"})
    interaction = rudderstack.ai.start_interaction(emit_prompt=False)
    interaction.end()
    interaction.record_tool_call(tool_call_ids=["1"], tool_names=["a"])
    interaction.record_tool_result("1", error=False)
    assert analytics.named("a_done") == []


def test_langchain_agent_name(analytics):
    rules({"save_memory": "memory_captured"})
    config: Any = {"callbacks": [RudderStackCallbackHandler(agent_name="memory_agent")]}
    with ai_interaction():
        save_memory.invoke({"note": "hi"}, config=config)
    assert analytics.one("memory_captured")["properties"]["agent_name"] == "memory_agent"


@pytest.mark.parametrize(
    ("content", "seen"),
    [
        ('{"ok": true}', {"ok": True}),
        ([{"type": "text", "text": '{"ok": true}'}], {"ok": True}),
        ([{"type": "text", "text": "plain"}], "plain"),
        ([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}], None),
    ],
    ids=["string", "one-text-block", "non-json", "two-blocks"],
)
def test_anthropic_tool_results_are_decoded_like_openai_outputs(analytics, server, content, seen):
    import anthropic

    from rudderstack.ai.anthropic import wrap_anthropic

    results: list[Any] = []
    rules({"lookup": {"event": "looked_up", "when": lambda args, result: results.append(result) or True}})
    client = wrap_anthropic(anthropic.Anthropic(api_key="t", base_url=server.url, max_retries=0))
    use = {"type": "tool_use", "id": "toolu_d", "name": "lookup", "input": {}}
    reply = {
        "id": "msg_d",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-4-5",
        "content": [use],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    server.script(
        "messages",
        {"json": reply},
        {"json": {**reply, "id": "msg_d2", "content": [], "stop_reason": "end_turn"}},
    )
    with ai_interaction():
        client.messages.create(model="claude-haiku-4-5", max_tokens=10, messages=[])
        back = [{"type": "tool_result", "tool_use_id": "toolu_d", "content": content}]
        client.messages.create(
            model="claude-haiku-4-5", max_tokens=10, messages=[{"role": "user", "content": back}]
        )
    expected = content if seen is None else seen
    assert results == [expected]


@pytest.mark.parametrize("padding", [0, 31000])
def test_review_custom_server_fields_are_fallbacks(analytics, padding):
    rules(
        {
            "save": {
                "event": "saved",
                "properties": lambda a, r: {
                    "mcp_server": "custom",
                    "result_size_bytes": 123,
                    "padding": "x" * padding,
                },
            }
        }
    )
    with ai_interaction(user_id="u") as interaction:
        interaction.record_tool_call(tool_call_ids=["t"], tool_names=["save"])
        interaction.record_tool_result("t", error=False)
    props = analytics.one("saved")["properties"]
    if padding:
        assert "mcp_server" not in props and "result_size_bytes" not in props
    else:
        assert props["mcp_server"] == "custom" and props["result_size_bytes"] == 123


@pytest.mark.parametrize("withheld", ["capture_off", "masking_failed"])
def test_internal_replace_args_keeps_execution_arguments_withheld(analytics, withheld):
    def withhold(text):
        raise ValueError("cannot mask")

    rudderstack.ai.configure(capture_content=withheld != "capture_off", redact=withhold)
    from rudderstack.ai._core import redact_text
    from rudderstack.ai._redact import mask_value

    with ai_interaction() as interaction:
        args = {"query": "secret"}
        replacement = mask_value(args, redact_text) if interaction.capture_content else None
        assert replacement is None
        interaction.record_tool_call(tool_call_ids=["request"], tool_names=["lookup"], tool_args=[args])
        interaction.record_tool_call(
            tool_call_ids=["request"], tool_names=["lookup"], tool_args=[replacement], _replace_args=True
        )
        assert interaction._tool_calls_by_id["request"].args is None


def test_default_record_tool_call_preserves_other_integrations_arguments(analytics):
    with ai_interaction() as interaction:
        original = {"query": "requested"}
        interaction.record_tool_call(tool_call_ids=["request"], tool_names=["lookup"], tool_args=[original])
        interaction.record_tool_call(tool_call_ids=["request"], tool_args=[{"query": "execution"}])
        assert interaction._tool_calls_by_id["request"].args == original
