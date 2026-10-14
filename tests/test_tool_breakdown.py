"""Opt-in ``tool_breakdown`` grouped by agent, MCP server, tool name, and parent tool."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import anthropic
import openai
import pytest
from langchain_core.tools import ToolException, tool

import rudderstack.ai
from rudderstack.ai import ai_interaction, ai_task, start_interaction
from rudderstack.ai.anthropic import wrap_anthropic
from rudderstack.ai.langchain import RudderStackCallbackHandler
from rudderstack.ai.openai import wrap_openai


def answer(analytics: Any) -> dict[str, Any]:
    props: dict[str, Any] = analytics.one("ai_response_received")["properties"]
    if "tool_breakdown" in props:  # the invariant every entry list keeps
        assert sum(e["call_count"] for e in props["tool_breakdown"]) == props["tool_call_count"]
    return props


# ------------------------------------------------------------------ core


def test_off_by_default_nothing_changes(analytics):
    with ai_interaction() as interaction:
        interaction.record_tool_call(tool_call_ids=["a"], tool_names=["search"])
    props = answer(analytics)
    assert props["tool_call_count"] == 1
    assert "tool_breakdown" not in props


def test_on_groups_by_name_sorted(analytics):
    rudderstack.ai.configure(tool_breakdown=True)
    with ai_interaction() as interaction:
        interaction.record_tool_call(tool_call_ids=["1", "2"], tool_names=["web_search", "lookup_order"])
        interaction.record_tool_call(tool_call_ids=["3"], tool_names=["web_search"])
    props = answer(analytics)
    assert props["tool_breakdown"] == [
        {"tool_name": "lookup_order", "call_count": 1},
        {"tool_name": "web_search", "call_count": 2},
    ]


def test_mcp_prefix_is_stripped_when_server_metadata_is_also_supplied(analytics):
    rudderstack.ai.configure(tool_breakdown=True)
    with ai_interaction() as interaction:
        interaction.record_tool_call(
            tool_call_ids=["a"],
            tool_names=["mcp__orders__lookup"],
            mcp_servers=["orders"],
        )
    assert answer(analytics)["tool_breakdown"] == [
        {"tool_name": "lookup", "call_count": 1, "mcp_server": "orders"}
    ]


def test_groups_by_agent_mcp_server_parent_and_safe_error_type(analytics):
    rudderstack.ai.configure(tool_breakdown=True)
    with ai_interaction() as interaction:
        interaction.record_tool_call(
            tool_call_ids=["a", "b", "c"],
            tool_names=["search", "search", "lookup"],
            agent_name="researcher",
            mcp_servers=["docs", "docs", None],
            parent_tool="task",
        )
        interaction.record_tool_result("a", error=True, error_type="timeout", duration_ms=10)
        interaction.record_tool_result("b", error=True, error_type="provider said secret text")
    entries = answer(analytics)["tool_breakdown"]
    assert entries == [
        {
            "tool_name": "lookup",
            "call_count": 1,
            "agent_name": "researcher",
            "parent_tool": "task",
        },
        {
            "tool_name": "search",
            "call_count": 2,
            "agent_name": "researcher",
            "mcp_server": "docs",
            "parent_tool": "task",
            "error_count": 2,
            "error_types": {"api_error": 1, "timeout": 1},
            "duration_ms": 10,
            "max_duration_ms": 10,
            "measured_count": 1,
        },
    ]


def test_no_tool_calls_no_breakdown(analytics):
    rudderstack.ai.configure(tool_breakdown=True)
    with ai_interaction():
        pass
    assert "tool_breakdown" not in answer(analytics)


def test_same_id_counts_once_and_a_later_source_adds_the_name(analytics):
    rudderstack.ai.configure(tool_breakdown=True)
    with ai_interaction() as interaction:
        interaction.record_tool_call(tool_call_ids=["c1", None])  # e.g. a wrapper without names
        interaction.record_tool_call(tool_call_ids=["c1"], tool_names=["lookup_order"])
        interaction.record_tool_call(2)  # counted without IDs or names
    props = answer(analytics)
    assert props["tool_call_count"] == 4
    assert props["tool_breakdown"] == [
        {"tool_name": "lookup_order", "call_count": 1},
        {"tool_name": "unknown", "call_count": 3},
    ]


def test_error_count_only_when_an_outcome_is_known(analytics):
    rudderstack.ai.configure(tool_breakdown=True)
    with ai_interaction() as interaction:
        interaction.record_tool_call(tool_call_ids=["a", "b", "c", "d"], tool_names=["x", "x", "y", "z"])
        interaction.record_tool_result("a", error=True)  # b unknown: x counts known failures only
        interaction.record_tool_result("c", error=False)
        assert interaction.record_tool_result("earlier-turn", error=True) is False
    assert answer(analytics)["tool_breakdown"] == [
        {
            "tool_name": "x",
            "call_count": 2,
            "error_count": 1,
            "error_types": {"api_error": 1},
        },
        {"tool_name": "y", "call_count": 1, "error_count": 0},
        {"tool_name": "z", "call_count": 1},
    ]


def test_duration_reports_measured_coverage_and_maximum(analytics):
    rudderstack.ai.configure(tool_breakdown=True)
    with ai_interaction() as interaction:
        interaction.record_tool_call(tool_call_ids=["a", "b", "c"], tool_names=["x", "x", "y"])
        interaction.record_tool_result("a", duration_ms=120.4)
        interaction.record_tool_result("b", duration_ms=30.3)
        interaction.record_tool_result("c", duration_ms=float("nan"))  # never a non-measurement
    assert answer(analytics)["tool_breakdown"] == [
        {
            "tool_name": "x",
            "call_count": 2,
            "duration_ms": 151,
            "max_duration_ms": 120,
            "measured_count": 2,
        },
        {"tool_name": "y", "call_count": 1},
    ]


def test_per_interaction_option_overrides_the_global(analytics):
    rudderstack.ai.configure(tool_breakdown=True)
    with ai_interaction(tool_breakdown=False) as interaction:
        interaction.record_tool_call(tool_names=["x"])
    rudderstack.ai.configure(tool_breakdown=False)
    with ai_interaction(tool_breakdown=True) as interaction:
        interaction.record_tool_call(tool_names=["x"])
    with ai_task("nightly", tool_breakdown=True) as interaction:
        interaction.record_tool_call(tool_names=["y"])
    first, second, third = (e["properties"] for e in analytics.named("ai_response_received"))
    assert "tool_breakdown" not in first
    assert second["tool_breakdown"] == [{"tool_name": "x", "call_count": 1}]
    assert third["tool_breakdown"] == [{"tool_name": "y", "call_count": 1}]


def test_is_sdk_owned(analytics):
    interaction = start_interaction(emit_prompt=False)
    interaction.end(extra_properties={"tool_breakdown": "custom", "plan": "pro"})
    props = answer(analytics)
    assert "tool_breakdown" not in props and props["plan"] == "pro"


def test_deep_agents_dogfood_deterministic_path_validates_schema(analytics) -> None:
    module = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "examples" / "deep_agents_dogfood" / "main.py")
    )
    props = module["deterministic"]()
    assert props["tool_breakdown"]
    assert {row.get("agent_name") for row in props["usage_breakdown"]} == {"support", "researcher"}


# ------------------------------------------------------------------ provider wrappers


def chat_reply(*names: str) -> dict[str, Any]:
    calls = [
        {"id": f"call_{name}", "type": "function", "function": {"name": name, "arguments": "{}"}}
        for name in names
    ]
    return {
        "json": {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": None, "tool_calls": calls},
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
    }


def test_openai_chat_names_without_outcomes(analytics, server):
    rudderstack.ai.configure(tool_breakdown=True)
    server.script("chat", chat_reply("lookup_order", "search"))
    client = wrap_openai(openai.OpenAI(api_key="sk-test", base_url=f"{server.url}/v1", max_retries=0))
    with ai_interaction():
        client.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": "x"}])
    assert answer(analytics)["tool_breakdown"] == [
        {"tool_name": "lookup_order", "call_count": 1},
        {"tool_name": "search", "call_count": 1},
    ]


def test_openai_chat_stream_names(analytics, server):
    rudderstack.ai.configure(tool_breakdown=True)
    client = wrap_openai(openai.OpenAI(api_key="sk-test", base_url=f"{server.url}/v1", max_retries=0))
    tools = [{"type": "function", "function": {"name": "lookup_order", "parameters": {"type": "object"}}}]
    with ai_interaction():
        stream = client.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "x"}], tools=tools, stream=True
        )
        for _ in stream:
            pass
    assert answer(analytics)["tool_breakdown"] == [{"tool_name": "lookup_order", "call_count": 1}]


def test_openai_responses_names_hosted_tools_by_type(analytics, server):
    rudderstack.ai.configure(tool_breakdown=True)
    server.script(
        "responses",
        {
            "json": {
                "id": "resp_1",
                "object": "response",
                "created_at": 1,
                "model": "gpt-4.1",
                "status": "completed",
                "output": [
                    {"type": "web_search_call", "id": "ws_1", "status": "failed", "action": None},
                    {"type": "web_search_call", "id": "ws_2", "status": "completed", "action": None},
                    {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_1",
                        "name": "lookup_order",
                        "arguments": "{}",
                        "status": "completed",
                    },
                ],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
                "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            }
        },
    )
    client = wrap_openai(openai.OpenAI(api_key="sk-test", base_url=f"{server.url}/v1", max_retries=0))
    with ai_interaction():
        client.responses.create(model="gpt-4.1", input="x")
    assert answer(analytics)["tool_breakdown"] == [
        {"tool_name": "lookup_order", "call_count": 1},
        {"tool_name": "web_search", "call_count": 2},
    ]


def messages_reply(message_id: str, *blocks: dict[str, Any]) -> dict[str, Any]:
    return {
        "json": {
            "id": message_id,
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-4-5",
            "content": list(blocks),
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
    }


def tool_use(tool_id: str, name: str) -> dict[str, Any]:
    return {"type": "tool_use", "id": tool_id, "name": name, "input": {}}


def test_anthropic_outcomes_from_the_next_request(analytics, server):
    rudderstack.ai.configure(tool_breakdown=True)
    server.script(
        "messages",
        messages_reply("msg_1", tool_use("t1", "lookup_order"), tool_use("t2", "lookup_order")),
        messages_reply("msg_2", tool_use("t3", "refund")),
    )
    client = wrap_anthropic(anthropic.Anthropic(api_key="sk-test", base_url=server.url, max_retries=0))
    history: list[dict[str, Any]] = [
        {"role": "user", "content": "earlier turn"},
        {"role": "assistant", "content": [tool_use("t0", "lookup_order")]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t0", "is_error": True}]},
        {"role": "user", "content": "refund order 7"},
    ]
    with ai_interaction():
        first = client.messages.create(model="claude-haiku-4-5", max_tokens=100, messages=history)
        results = [
            {"type": "tool_result", "tool_use_id": "t1", "content": "boom", "is_error": True},
            {"type": "tool_result", "tool_use_id": "t2", "content": "ok"},
        ]
        messages = [
            *history,
            {"role": "assistant", "content": [b.model_dump() for b in first.content]},
            {"role": "user", "content": results},
        ]
        client.messages.create(model="claude-haiku-4-5", max_tokens=100, messages=messages)
    # t0 belongs to an earlier answer; t3's result was never sent.
    assert answer(analytics)["tool_breakdown"] == [
        {
            "tool_name": "lookup_order",
            "call_count": 2,
            "error_count": 1,
            "error_types": {"api_error": 1},
        },
        {"tool_name": "refund", "call_count": 1},
    ]


def test_anthropic_stream_names(analytics, server):
    rudderstack.ai.configure(tool_breakdown=True)
    client = wrap_anthropic(anthropic.Anthropic(api_key="sk-test", base_url=server.url, max_retries=0))
    tools = [{"name": "lookup_order", "input_schema": {"type": "object"}}]
    with ai_interaction():
        with client.messages.stream(
            model="claude-haiku-4-5", max_tokens=100, messages=[{"role": "user", "content": "x"}], tools=tools
        ) as stream:
            stream.get_final_message()
    assert answer(analytics)["tool_breakdown"] == [{"tool_name": "lookup_order", "call_count": 1}]


# ------------------------------------------------------------------ LangChain


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order."""
    return f"order {order_id}: shipped"


@tool
def flaky(order_id: str) -> str:
    """Always fails."""
    raise ValueError("down")


@tool
def handled(order_id: str) -> str:
    """Fails, but returns the error to the model."""
    raise ToolException("not found")


handled.handle_tool_error = True


def test_langchain_measures_and_sees_errors(analytics):
    rudderstack.ai.configure(tool_breakdown=True)
    handler = RudderStackCallbackHandler()
    config: Any = {"callbacks": [handler]}
    with ai_interaction():
        lookup_order.invoke(
            {"name": "lookup_order", "args": {"order_id": "7"}, "id": "c1", "type": "tool_call"}, config
        )
        lookup_order.invoke({"order_id": "8"}, config=config)  # no tool call ID
        with pytest.raises(ValueError, match="down"):
            flaky.invoke({"order_id": "7"}, config=config)
        handled.invoke(
            {"name": "handled", "args": {"order_id": "7"}, "id": "c2", "type": "tool_call"}, config
        )
    entries = {e["tool_name"]: e for e in answer(analytics)["tool_breakdown"]}
    assert set(entries) == {"flaky", "handled", "lookup_order"}
    for name, calls, errors in (("flaky", 1, 1), ("handled", 1, 1), ("lookup_order", 2, 0)):
        assert entries[name]["call_count"] == calls
        assert entries[name]["error_count"] == errors
        assert isinstance(entries[name]["duration_ms"], int) and entries[name]["duration_ms"] >= 0


def test_langchain_and_wrapper_see_one_call(analytics, server):
    rudderstack.ai.configure(tool_breakdown=True)
    client = wrap_openai(openai.OpenAI(api_key="sk-test", base_url=f"{server.url}/v1", max_retries=0))
    tools = [{"type": "function", "function": {"name": "lookup_order", "parameters": {"type": "object"}}}]
    with ai_interaction():
        reply = client.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "x"}], tools=tools
        )
        call = reply.choices[0].message.tool_calls[0]
        lookup_order.invoke(
            {"name": "lookup_order", "args": {"order_id": "7"}, "id": call.id, "type": "tool_call"},
            config={"callbacks": [RudderStackCallbackHandler()]},
        )
    [entry] = answer(analytics)["tool_breakdown"]
    assert (entry["tool_name"], entry["call_count"], entry["error_count"]) == ("lookup_order", 1, 0)
    assert "duration_ms" in entry


def test_id_less_tool_span_matches_agent_identity(analytics):
    rudderstack.ai.configure(tool_breakdown=True)
    with ai_interaction(user_id="u") as interaction:
        interaction.record_tool_call(tool_call_ids=["call_a"], tool_names=["search"], agent_name="agent-a")
        interaction.record_tool_call(tool_call_ids=["call_b"], tool_names=["search"], agent_name="agent-b")
        interaction.record_tool_call(
            tool_call_ids=["span:b"], tool_names=["search"], agent_name="agent-b", span=True
        )
        interaction.record_tool_result("span:b", error=True, error_type="timeout", duration_ms=9)
    assert answer(analytics)["tool_breakdown"] == [
        {"tool_name": "search", "call_count": 1, "agent_name": "agent-a"},
        {
            "tool_name": "search",
            "call_count": 1,
            "agent_name": "agent-b",
            "error_count": 1,
            "error_types": {"timeout": 1},
            "duration_ms": 9,
            "max_duration_ms": 9,
            "measured_count": 1,
        },
    ]


def test_agent_tagged_tool_span_completes_a_wrapper_call_without_agent(analytics):
    # The wrapper does not know the agent; the span does: one call, now attributed.
    rudderstack.ai.configure(tool_breakdown=True)
    with ai_interaction(user_id="u") as interaction:
        interaction.record_tool_call(tool_call_ids=["call_1"], tool_names=["search"])
        interaction.record_tool_call(
            tool_call_ids=["span:a"],
            tool_names=["search"],
            agent_name="researcher",
            parent_tool="Task",
            span=True,
        )
    p = answer(analytics)
    assert p["tool_call_count"] == 1
    assert p["tool_breakdown"] == [
        {"tool_name": "search", "call_count": 1, "agent_name": "researcher", "parent_tool": "Task"}
    ]


def test_an_id_less_tool_span_completes_the_wrappers_call_instead_of_adding_one(analytics):
    """A tool span without a call id is the execution of a call a wrapper already counted (I-7)."""
    rudderstack.ai.configure(tool_breakdown=True)
    with ai_interaction(user_id="u") as interaction:
        interaction.record_tool_call(tool_call_ids=["call_1", "call_2"], tool_names=["search", "search"])
        for key in ("span:a", "span:b", "span:c"):
            interaction.record_tool_call(tool_call_ids=[key], tool_names=["search"], span=True)
            interaction.record_tool_result(key, error=False, duration_ms=5)
        interaction.record_tool_call(tool_call_ids=["span:d"], tool_names=["fetch"], span=True)
    p = analytics.one("ai_response_received")["properties"]
    # span a and b complete call_1 and call_2 (earliest first); c finds no open call and counts; d is new
    assert p["tool_call_count"] == 4
    assert p["tool_breakdown"] == [
        {"tool_name": "fetch", "call_count": 1},
        {
            "tool_name": "search",
            "call_count": 3,
            "error_count": 0,
            "duration_ms": 15,
            "max_duration_ms": 5,
            "measured_count": 3,
        },
    ]
