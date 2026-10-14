"""Agent framework examples (LangGraph, Deep Agents, Claude Agent SDK subagents) end to end.

``-m e2e`` replays each example's cassette (spec/fixtures/cassettes/examples/python-<example>.json)
through the mock LLM server; ``-m live`` runs it against the real API through the recording proxy and
writes the recording to artifacts/cassettes/examples/. Either way the events are checked against the
calls in the cassette, never against hard-coded copies of what the SDK sent.
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from collections import Counter
from collections.abc import Iterator
from typing import Any

import pytest
from test_examples import ROOT, events_for, example_env, run_script

from assert_events import IDENTITY, assert_ai_events, assert_cassette_events, assert_cassette_runs
from cassettes import RecordingProxy, expected_interactions, provider_facts, read_cassette, replay_cassette
from conftest import conformance_errors
from mock_server import MockServer

# Cassettes these tests own; test_examples.test_every_python_cassette_has_an_example counts them.
AGENT_CASSETTES: set[str] = {
    "python-langgraph-checkpoint",
    "python-deep-agents",
    "python-claude-agent-sdk-subagents",
}


@pytest.fixture(scope="module")
def data_plane() -> Iterator[MockServer]:
    with MockServer() as server:
        yield server


# ---------------------------------------------------------------- Deep Agents (examples/deep-agents)

_DEEP_AGENTS_ROOT = "support_agent"  # the example's create_deep_agent(name=...)


def _deep_agents_shares(cassette: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The recorded calls split between the root agent and the subagent its ``task`` call started.

    The subagent makes the calls after ``task`` up to and including its own final answer (a call
    without tool calls); its name is the ``subagent_type`` the model asked for.
    """
    shares: dict[str, dict[str, Any]] = {}
    agent = _DEEP_AGENTS_ROOT
    for fact, interaction in zip(provider_facts(cassette), cassette["interactions"], strict=True):
        share = shares.setdefault(agent, {"calls": 0, "input": 0, "output": 0, "cached": 0, "tools": []})
        share["calls"] += 1
        for key in ("input", "output", "cached"):
            share[key] += fact["usage"][key]
        share["tools"] += fact["tools"]
        content = interaction["response"].get("body", {}).get("content", [])
        task = next((b for b in content if b.get("type") == "tool_use" and b.get("name") == "task"), None)
        if task is not None:
            agent = task["input"]["subagent_type"]
        elif not fact["tools"]:
            agent = _DEEP_AGENTS_ROOT
    return shares


def _deep_agents_check(events: list[dict[str, Any]], cassette: dict[str, Any]) -> None:
    assert [e["event"] for e in events] == ["ai_user_prompt_created", "ai_response_received"]
    for event in events:
        assert not conformance_errors(event), (event["event"], conformance_errors(event))
        assert event["context"]["wrapperLibrary"]["integration"] == "langchain"
    assert_cassette_events(events, cassette, "anthropic")

    props = events[1]["properties"]
    shares = _deep_agents_shares(cassette)
    assert len(shares) == 2, "the recording delegates to a subagent"
    assert {"write_todos", "task", "write_file"} <= {t for s in shares.values() for t in s["tools"]}

    # One usage row per agent, with that agent's calls and tokens.
    rows = props["usage_breakdown"]
    assert len(rows) == len(shares)
    for agent, share in shares.items():
        (row,) = [r for r in rows if r.get("agent_name") == agent]
        assert (row["call_count"], row["input_tokens"], row["output_tokens"], row["cached_input_tokens"]) == (
            share["calls"],
            share["input"],
            share["output"],
            share["cached"],
        ), agent

    # Tool rows by agent; the subagent's tools name the root's ``task`` call as their parent.
    tool_rows = {(r.get("agent_name"), r["tool_name"]): r for r in props["tool_breakdown"]}
    for agent, share in shares.items():
        for name, count in Counter(share["tools"]).items():
            row = tool_rows[(agent, name)]
            assert row["call_count"] == count, (agent, name)
            assert row.get("parent_tool") == (None if agent == _DEEP_AGENTS_ROOT else "task"), (agent, name)


@pytest.mark.e2e
def test_deep_agents_matches_its_recording(data_plane: MockServer) -> None:
    """examples/deep-agents against python-deep-agents.json, recorded from the real Anthropic API."""
    cassette = read_cassette("examples/python-deep-agents.json")
    write_key = f"wk_deep_agents_{uuid.uuid4().hex[:6]}"
    replay_cassette(data_plane, cassette)
    try:
        result = run_script("deep-agents", example_env(data_plane, write_key, False, "ANTHROPIC"))
        assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
        assert data_plane.unserved == 0, "every replayed reply is served"
        events = events_for(data_plane, write_key, 2)
    finally:
        data_plane.reset()  # drop unserved replies
    _deep_agents_check(events, cassette)


@pytest.mark.live
def test_deep_agents_live(data_plane: MockServer) -> None:
    """examples/deep-agents against the live API, recorded to artifacts/cassettes/examples/."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(summary, "a", encoding="utf-8") as out:
                out.write("- deep-agents skipped: no key (ANTHROPIC_API_KEY)\n")
        pytest.skip("skipped: no key (ANTHROPIC_API_KEY)")
    write_key = f"wk_deep_agents_live_{uuid.uuid4().hex[:6]}"
    with RecordingProxy("https://api.anthropic.com") as proxy:
        env = example_env(data_plane, write_key, False, "ANTHROPIC") | {
            "ANTHROPIC_API_KEY": key,
            "ANTHROPIC_BASE_URL": proxy.url,
        }
        if os.environ.get("ANTHROPIC_MODEL"):
            env["ANTHROPIC_MODEL"] = os.environ["ANTHROPIC_MODEL"]
        result = run_script("deep-agents", env)
        cassette = proxy.cassette(env)
    path = ROOT / "artifacts" / "cassettes" / "examples" / "python-deep-agents.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cassette, indent=2) + "\n")  # kept for promotion, also when a check fails
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    _deep_agents_check(events_for(data_plane, write_key, 2), cassette)


# ---------------------------------------------------------------- LangGraph (examples/langgraph-checkpoint)


def _langgraph_pause_and_resume(
    server: MockServer, env: dict[str, str], tmp_path: Any
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Run the example, then its resume in a new process; return each process's events and the thread."""
    write_key = env["RUDDERSTACK_WRITE_KEY"]
    thread_id = f"thread-{uuid.uuid4()}"
    env = env | {"LANGGRAPH_DB": str(tmp_path / "checkpoint.sqlite"), "LANGGRAPH_THREAD_ID": thread_id}
    calls_before = len(server.requests)
    paused = run_script("langgraph-checkpoint", env)
    assert paused.returncode == 0, f"{paused.stdout}\n{paused.stderr}"
    assert "paused for approval" in paused.stdout
    first = events_for(server, write_key, 2)
    first_calls = len(server.requests) - calls_before
    resumed = run_script("langgraph-checkpoint", env, "resume")
    assert resumed.returncode == 0, f"{resumed.stdout}\n{resumed.stderr}"
    events = events_for(server, write_key, 3)
    second = events[len(first) :]
    for event in events:
        assert not conformance_errors(event), (event["event"], conformance_errors(event))
        assert event["context"]["wrapperLibrary"]["integration"] == "langchain"
    # One answer: one prompt, paused in the first process, answered by the resume, nothing else.
    assert [e["event"] for e in first] == ["ai_user_prompt_created", "ai_response_received"]
    assert [e["event"] for e in second] == ["ai_response_received"]
    for event in events:
        assert event["properties"]["interaction_id"] == f"report-{thread_id}"
        assert event["properties"]["conversation_id"] == thread_id
    # The paused answer counts every call its process made: the plan and both Send branches of
    # the section subgraph.
    assert first[1]["properties"]["llm_call_count"] == first_calls
    return first, second, thread_id


def _langgraph_final_text(cassette: dict[str, Any]) -> str:
    """Text of the last recorded model reply: the report the resumed run answers with."""
    body = cassette["interactions"][-1]["response"]["body"]
    if "choices" in body:
        return str(body["choices"][0]["message"]["content"])
    return "".join(block.get("text", "") for block in body["content"])


def check_langgraph_recorded(
    server: MockServer,
    needs: str,
    upstream: str,
    env: dict[str, str],
    tmp_path: Any,
    override: tuple[str, dict[str, Any]] | None = None,
    save_as: str | None = None,
) -> None:
    """Pause and resume through a recording proxy to ``upstream``; check both processes against it."""
    write_key = f"wk_langgraph_rec_{uuid.uuid4().hex[:6]}"
    with RecordingProxy(upstream, override) as proxy:
        base_url = f"{proxy.url}/v1" if needs == "OPENAI" else proxy.url
        run_env = example_env(server, write_key, False, needs) | {f"{needs}_BASE_URL": base_url} | env
        try:
            first, second, thread_id = _langgraph_pause_and_resume(server, run_env, tmp_path)
        finally:
            cassette = proxy.cassette(run_env)
            if save_as:  # kept for promotion, also when a check fails
                path = ROOT / "artifacts" / "cassettes" / "examples" / f"{save_as}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(cassette, indent=2) + "\n")
    assert_cassette_runs(
        [first, second],
        cassette,
        needs.lower(),
        [
            {"status": "paused", "conversation_id": thread_id},
            {"status": "success", "conversation_id": thread_id, "response": _langgraph_final_text(cassette)},
        ],
    )


@pytest.mark.e2e
def test_langgraph_pauses_and_resumes_one_answer_from_its_recording(data_plane: MockServer, tmp_path):
    """examples/langgraph-checkpoint against python-langgraph-checkpoint.json (real Anthropic API)."""
    cassette = read_cassette("examples/python-langgraph-checkpoint.json")
    write_key = f"wk_langgraph_{uuid.uuid4().hex[:6]}"
    replay_cassette(data_plane, cassette)
    try:
        env = example_env(data_plane, write_key, False, "ANTHROPIC")
        first, second, thread_id = _langgraph_pause_and_resume(data_plane, env, tmp_path)
        assert data_plane.unserved == 0, "every replayed reply is served"
    finally:
        data_plane.reset()  # drop unserved replies
    assert_cassette_runs(
        [first, second],
        cassette,
        "anthropic",
        [
            {"status": "paused", "conversation_id": thread_id},
            {"status": "success", "conversation_id": thread_id, "response": _langgraph_final_text(cassette)},
        ],
    )


@pytest.mark.e2e
def test_langgraph_pauses_and_resumes_with_an_openai_compatible_model(data_plane: MockServer, tmp_path):
    write_key = f"wk_langgraph_openai_{uuid.uuid4().hex[:6]}"
    first, second, _ = _langgraph_pause_and_resume(
        data_plane, example_env(data_plane, write_key, False, "OPENAI"), tmp_path
    )
    assert (first[1]["properties"]["response_status"], first[1]["properties"]["primary_provider"]) == (
        "paused",
        "openai",
    )
    assert (second[0]["properties"]["response_status"], second[0]["properties"]["llm_call_count"]) == (
        "success",
        1,
    )


@pytest.mark.live
def test_langgraph_live(data_plane: MockServer, tmp_path) -> None:
    """examples/langgraph-checkpoint against the live API, recorded to artifacts/cassettes/examples/."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(summary, "a", encoding="utf-8") as out:
                out.write("- langgraph-checkpoint skipped: no key (ANTHROPIC_API_KEY)\n")
        pytest.skip("skipped: no key (ANTHROPIC_API_KEY)")
    env = {"ANTHROPIC_API_KEY": key}
    if os.environ.get("ANTHROPIC_MODEL"):
        env["ANTHROPIC_MODEL"] = os.environ["ANTHROPIC_MODEL"]
    check_langgraph_recorded(
        data_plane,
        "ANTHROPIC",
        "https://api.anthropic.com",
        env,
        tmp_path,
        save_as="python-langgraph-checkpoint",
    )


# ---------------------------------------------------------------- Claude Agent SDK subagents


def _claude_subagents_check(events: list[dict[str, Any]], cassette: dict[str, Any]) -> None:
    assert [e["event"] for e in events] == ["ai_user_prompt_created", "ai_response_received"]
    for event in events:
        assert not conformance_errors(event), (event["event"], conformance_errors(event))
        assert event["context"]["wrapperLibrary"]["integration"] == "claude-agent-sdk"
    calls = provider_facts(cassette)
    (expected,) = expected_interactions(calls, events[1:])
    # The Claude Agent SDK integration reports no reasoning tokens (its modelUsage has no thinking split).
    usage = expected["usage"] | {"reasoning": 0}
    assert_ai_events(events, expected | {"usage": usage, "identity": IDENTITY, "provider": "anthropic"})

    # Foreground delegation: the calls after the main loop's Agent call, up to its final answer,
    # are the subagent's.
    launch = next(i for i, call in enumerate(calls) if "Agent" in call["tools"])
    subagent = calls[launch + 1 : -1]
    assert subagent, "the recording delegates to the subagent"
    props = events[1]["properties"]
    (row,) = [r for r in props["usage_breakdown"] if r.get("agent_name") == "researcher"]
    assert (row["call_count"], row["input_tokens"], row["output_tokens"]) == (
        len(subagent),
        sum(c["usage"]["input"] for c in subagent),
        sum(c["usage"]["output"] for c in subagent),
    )
    tool_rows = {r["tool_name"]: r for r in props["tool_breakdown"]}
    for name in (n for c in subagent for n in c["tools"]):
        server, tool = name.split("__")[1:]
        assert (tool_rows[tool].get("agent_name"), tool_rows[tool].get("parent_tool")) == (
            "researcher",
            "Agent",
        )
        assert tool_rows[tool].get("mcp_server") == server
    assert "agent_name" not in tool_rows["Agent"]


def _claude_env(server: MockServer, write_key: str) -> dict[str, str]:
    # A fresh Claude Code config directory: no local login, settings or session history.
    return example_env(server, write_key, False, "ANTHROPIC") | {
        "CLAUDE_CONFIG_DIR": tempfile.mkdtemp(prefix="claude-example-")
    }


@pytest.mark.e2e
def test_claude_subagents_match_their_recording(data_plane: MockServer) -> None:
    """examples/claude-agent-sdk-subagents against its recording (real Anthropic API via the CLI)."""
    cassette = read_cassette("examples/python-claude-agent-sdk-subagents.json")
    write_key = f"wk_claude_subagents_{uuid.uuid4().hex[:6]}"
    replay_cassette(data_plane, cassette)
    try:
        result = run_script("claude-agent-sdk-subagents", _claude_env(data_plane, write_key))
        assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
        assert data_plane.unserved == 0, "every replayed reply is served"
        events = events_for(data_plane, write_key, 2)
    finally:
        data_plane.reset()  # drop unserved replies
    _claude_subagents_check(events, cassette)


@pytest.mark.live
def test_claude_subagents_live(data_plane: MockServer) -> None:
    """examples/claude-agent-sdk-subagents against the live API, recorded to artifacts/cassettes/examples/."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(summary, "a", encoding="utf-8") as out:
                out.write("- claude-agent-sdk-subagents skipped: no key (ANTHROPIC_API_KEY)\n")
        pytest.skip("skipped: no key (ANTHROPIC_API_KEY)")
    write_key = f"wk_claude_subagents_live_{uuid.uuid4().hex[:6]}"
    with RecordingProxy("https://api.anthropic.com") as proxy:
        env = _claude_env(data_plane, write_key) | {"ANTHROPIC_API_KEY": key, "ANTHROPIC_BASE_URL": proxy.url}
        if os.environ.get("ANTHROPIC_MODEL"):
            env["ANTHROPIC_MODEL"] = os.environ["ANTHROPIC_MODEL"]
        result = run_script("claude-agent-sdk-subagents", env)
        cassette = proxy.cassette(env)
    path = ROOT / "artifacts" / "cassettes" / "examples" / "python-claude-agent-sdk-subagents.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cassette, indent=2) + "\n")  # kept for promotion, also when a check fails
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    _claude_subagents_check(events_for(data_plane, write_key, 2), cassette)
