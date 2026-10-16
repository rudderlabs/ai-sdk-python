"""Agent framework examples (LangGraph, Deep Agents, Claude Agent SDK subagents and MCP) end to end.

``-m e2e`` replays each example's cassette (spec/fixtures/cassettes/examples/python-<example>.json)
through the mock LLM server; ``-m live`` runs it against the real API through the recording proxy and
writes the recording to artifacts/cassettes/examples/. Either way the events are checked against the
calls in the cassette, never against hard-coded copies of what the SDK sent.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest
from test_examples import EXAMPLES, ROOT, events_for, example_env, run_script

from assert_events import IDENTITY, assert_ai_events, assert_cassette_runs
from cassettes import RecordingProxy, expected_interactions, provider_facts, read_cassette, replay_cassette
from conftest import conformance_errors
from mock_server import MockServer

# Cassettes these tests own; test_examples.test_every_python_cassette_has_an_example counts them.
AGENT_CASSETTES: set[str] = {
    "python-langgraph-checkpoint",
    "python-deep-agents",
    "python-claude-agent-sdk-subagents",
    "python-claude-agent-sdk-mcp",
}


@pytest.fixture(scope="module")
def data_plane() -> Iterator[MockServer]:
    with MockServer() as server:
        yield server


# ---------------------------------------------------------------- Deep Agents (examples/deep-agents)

_DEEP_AGENTS_ROOT = "support"  # the example's create_deep_agent(name=...)
_DEEP_AGENTS_CONVERSATION = "support-thread-1001"
_DEEP_AGENTS_QUESTION = "My invoice INV-42 looks wrong and I want to know how refunds work."
# The prices main.py registers, USD per 1M tokens, by LangChain's provider label.
_DEEP_AGENTS_PRICES = {
    "anthropic": {"input": 1, "output": 5, "cached": 0.1, "cache_write": 1.25},
    "gcp.gemini": {"input": 0.3, "output": 2.5, "cached": 0.3, "cache_write": 0.3},
}


def _task_targets(response: dict[str, Any]) -> list[str]:
    """``subagent_type`` of every ``task`` call in an Anthropic reply (JSON body or stream)."""
    if "events" not in response:
        content = (response.get("body") or {}).get("content") or []
        return [
            b["input"]["subagent_type"]
            for b in content
            if b.get("type") == "tool_use" and b.get("name") == "task"
        ]
    blocks: dict[int, str] = {}  # streamed: a task block's input arrives as input_json_delta fragments
    for entry in response["events"]:
        p = entry["payload"]
        if not isinstance(p, dict):
            continue
        block = p.get("content_block") or {}
        if (
            p.get("type") == "content_block_start"
            and block.get("type") == "tool_use"
            and block.get("name") == "task"
        ):
            blocks[p["index"]] = ""
        elif p.get("type") == "content_block_delta" and p.get("index") in blocks:
            blocks[p["index"]] += (p.get("delta") or {}).get("partial_json", "")
    return [json.loads(raw)["subagent_type"] for raw in blocks.values()]


def _deep_agents_calls(cassette: dict[str, Any]) -> list[dict[str, Any]]:
    """Each recorded call with the agent that made it, its provider label, cost and ``task`` targets.

    Gemini calls are the researcher's (the only agent on Gemini). Anthropic calls are the root's, except
    that after the root asks for ``billing``, the calls up to and including billing's final answer (no
    tool calls) are billing's.
    """
    calls = []
    billing = 0
    for interaction in cassette["interactions"]:
        facts = provider_facts({"interactions": [interaction]})
        if not facts:
            continue
        (fact,) = facts
        provider = "gcp.gemini" if fact["api"].startswith("google.") else "anthropic"
        tasks = _task_targets(interaction["response"]) if provider == "anthropic" else []
        agent = "researcher"
        if provider == "anthropic":
            agent = "billing" if billing else _DEEP_AGENTS_ROOT
            if agent == _DEEP_AGENTS_ROOT:
                billing += tasks.count("billing")
            elif not fact["tools"]:
                billing -= 1
        price, u = _DEEP_AGENTS_PRICES[provider], fact["usage"]
        cost = round(
            (
                max(u["input"] - u["cached"] - u["cache_write"], 0) * price["input"]
                + u["cached"] * price["cached"]
                + u["cache_write"] * price["cache_write"]
                + u["output"] * price["output"]
            )
            / 1e6,
            8,
        )
        calls.append({"agent": agent, "provider": provider, "fact": fact, "cost": cost, "tasks": tasks})
    return calls


def _deep_agents_check(events: list[dict[str, Any]], cassette: dict[str, Any]) -> None:
    assert [e["event"] for e in events] == ["ai_user_prompt_created", "ai_response_received"]
    for event in events:
        assert not conformance_errors(event), (event["event"], conformance_errors(event))
        assert event["context"]["wrapperLibrary"]["integration"] == "langchain"
    calls = _deep_agents_calls(cassette)
    (expected,) = expected_interactions(provider_facts(cassette), events[1:])
    assert_ai_events(
        events,
        expected
        | {
            "identity": IDENTITY,
            "conversation_id": _DEEP_AGENTS_CONVERSATION,
            "provider": "anthropic",
            "cost_usd": round(sum(c["cost"] for c in calls), 8),
            "prompt": _DEEP_AGENTS_QUESTION,
        },
    )

    # The root delegated to both subagents through ``task``.
    delegated = {t for c in calls if c["agent"] == _DEEP_AGENTS_ROOT for t in c["tasks"]}
    assert delegated == {"billing", "researcher"}

    props = events[1]["properties"]
    rows = props["usage_breakdown"]
    agents = list(dict.fromkeys(c["agent"] for c in calls))
    assert sorted(r.get("agent_name") for r in rows) == sorted(agents)
    for agent in agents:
        own = [c for c in calls if c["agent"] == agent]
        total = {
            k: sum(c["fact"]["usage"][k] for c in own) for k in ("input", "output", "cached", "reasoning")
        }
        (row,) = [r for r in rows if r.get("agent_name") == agent]
        assert {
            "provider": row["provider"],
            "model": row["model"],
            "call_count": row["call_count"],
            "input_tokens": row["input_tokens"],
            "output_tokens": row["output_tokens"],
            "cached_input_tokens": row["cached_input_tokens"],
            "reasoning_tokens": row.get("reasoning_tokens", 0),
            "cost_usd": row["cost_usd"],
        } == {
            "provider": own[0]["provider"],
            "model": own[-1]["fact"]["model"],
            "call_count": len(own),
            "input_tokens": total["input"],
            "output_tokens": total["output"],
            "cached_input_tokens": total["cached"],
            "reasoning_tokens": total["reasoning"],
            "cost_usd": pytest.approx(sum(c["cost"] for c in own), abs=1e-9),
        }, agent

    # Tool rows by agent; a subagent's tools name the root's ``task`` call as their parent.
    tool_rows = {(r.get("agent_name"), r["tool_name"]): r for r in props["tool_breakdown"]}
    wanted = Counter((c["agent"], name) for c in calls for name in c["fact"]["tools"])
    assert len(props["tool_breakdown"]) == len(wanted)
    for (agent, name), count in wanted.items():
        row = tool_rows[(agent, name)]
        assert row["call_count"] == count, (agent, name)
        assert row.get("parent_tool") == (None if agent == _DEEP_AGENTS_ROOT else "task"), (agent, name)

    # Totals are the sums of the breakdown rows.
    def rows_sum(key: str) -> float:
        return sum(r.get(key, 0) for r in rows)

    assert props["llm_call_count"] == rows_sum("call_count")
    assert props["total_input_tokens"] == rows_sum("input_tokens")
    assert props["total_output_tokens"] == rows_sum("output_tokens")
    assert props["total_cached_input_tokens"] == rows_sum("cached_input_tokens")
    assert props.get("total_reasoning_tokens", 0) == rows_sum("reasoning_tokens")
    assert props["total_cost_usd"] == pytest.approx(rows_sum("cost_usd"), abs=1e-9)
    assert props["tool_call_count"] == sum(r["call_count"] for r in props["tool_breakdown"])


@pytest.mark.e2e
def test_deep_agents_matches_its_recording(data_plane: MockServer) -> None:
    """examples/deep-agents against python-deep-agents.json, a real Anthropic and Gemini recording."""
    cassette = read_cassette("examples/python-deep-agents.json")
    # The recording covers every agent on both providers.
    assert {(c["agent"], c["provider"]) for c in _deep_agents_calls(cassette)} == {
        ("support", "anthropic"),
        ("billing", "anthropic"),
        ("researcher", "gcp.gemini"),
    }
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
    """examples/deep-agents against the live Anthropic and Gemini APIs, recorded to artifacts/cassettes."""
    keys = {name: os.environ.get(name) for name in ("ANTHROPIC_API_KEY", "GOOGLE_API_KEY")}
    if missing := [name for name, value in keys.items() if not value]:
        if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(summary, "a", encoding="utf-8") as out:
                out.write(f"- deep-agents skipped: no key ({', '.join(missing)})\n")
        pytest.skip(f"skipped: no key ({', '.join(missing)})")
    write_key = f"wk_deep_agents_live_{uuid.uuid4().hex[:6]}"

    def upstream(path: str) -> str:  # each provider's model route to its own API
        google = path.split("?", 1)[0].endswith((":generateContent", ":streamGenerateContent"))
        return "https://generativelanguage.googleapis.com" if google else "https://api.anthropic.com"

    with RecordingProxy(upstream) as proxy:
        env = example_env(data_plane, write_key, False, "ANTHROPIC")
        env.pop("GEMINI_API_KEY", None)
        env |= {
            "ANTHROPIC_API_KEY": str(keys["ANTHROPIC_API_KEY"]),
            "ANTHROPIC_BASE_URL": proxy.url,
            "GOOGLE_API_KEY": str(keys["GOOGLE_API_KEY"]),
            "GEMINI_BASE_URL": proxy.url,
        }
        for name in ("ANTHROPIC_MODEL", "GEMINI_MODEL"):
            if os.environ.get(name):
                env[name] = os.environ[name]
        result = run_script("deep-agents", env)
        print(result.stdout)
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


# ---------------------------------------------------------------- Claude Agent SDK over MCP

_MCP_EXAMPLE = "claude-agent-sdk-quickstart"


@contextmanager
def _mcp_transport(env: dict[str, str], transport: str) -> Iterator[dict[str, str]]:
    """The example's env for ``transport``; over HTTP, with the local MCP server it connects to running."""
    if transport == "stdio":  # the SDK starts mcp_server.py itself
        yield env | {"MCP_TRANSPORT": "stdio"}
        return
    server = subprocess.Popen(
        [sys.executable, "mcp_server.py", "http"],
        cwd=EXAMPLES / _MCP_EXAMPLE,
        env=env | {"MCP_HTTP_PORT": "0"},
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        assert server.stdout is not None
        line = server.stdout.readline()
        assert line.startswith("MCP_HTTP_URL="), line
        url = line.split("=", 1)[1].strip()
        port = int(url.rsplit(":", 1)[1].split("/", 1)[0])
        deadline = time.monotonic() + 30
        while True:  # listening once uvicorn is up
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                assert server.poll() is None and time.monotonic() < deadline, "MCP server did not start"
                time.sleep(0.1)
        yield env | {"MCP_TRANSPORT": "http", "MCP_HTTP_URL": url}
    finally:
        server.terminate()
        server.wait(timeout=30)


def _claude_mcp_check(events: list[dict[str, Any]], cassette: dict[str, Any]) -> None:
    assert [e["event"] for e in events] == ["ai_user_prompt_created", "ai_response_received"]
    for event in events:
        assert not conformance_errors(event), (event["event"], conformance_errors(event))
        assert event["context"]["wrapperLibrary"]["integration"] == "claude-agent-sdk"
    (expected,) = expected_interactions(provider_facts(cassette), events[1:])
    # The Claude Agent SDK integration reports no reasoning tokens (its modelUsage has no thinking split).
    usage = expected["usage"] | {"reasoning": 0}
    # `mcp__orders__lookup_order` matches the `lookup_order` row whose mcp_server is `orders`.
    assert_ai_events(events, expected | {"usage": usage, "identity": IDENTITY, "provider": "anthropic"})
    # Content capture is on; the cost is the SDK's own estimate.
    prompt, answer = (e["properties"] for e in events)
    assert prompt.get("prompt_text") and answer.get("response_text"), events
    assert answer["total_cost_usd"] > 0


@pytest.mark.e2e
@pytest.mark.parametrize("transport", ["stdio", "http"])
def test_claude_mcp_matches_its_recording(data_plane: MockServer, transport: str) -> None:
    """A real local MCP server over stdio or Streamable HTTP; both send the model the same requests."""
    cassette = read_cassette("examples/python-claude-agent-sdk-mcp.json")
    write_key = f"wk_claude_mcp_{transport}_{uuid.uuid4().hex[:6]}"
    replay_cassette(data_plane, cassette)
    try:
        with _mcp_transport(_claude_env(data_plane, write_key), transport) as env:
            result = run_script(_MCP_EXAMPLE, env)
        assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
        assert data_plane.unserved == 0, "every replayed reply is served"
        events = events_for(data_plane, write_key, 2)
    finally:
        data_plane.reset()  # drop unserved replies
    _claude_mcp_check(events, cassette)


@pytest.mark.live
def test_claude_mcp_live(data_plane: MockServer) -> None:
    """The MCP example over stdio against the live API, recorded to artifacts/cassettes/examples/."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(summary, "a", encoding="utf-8") as out:
                out.write(f"- {_MCP_EXAMPLE} skipped: no key (ANTHROPIC_API_KEY)\n")
        pytest.skip("skipped: no key (ANTHROPIC_API_KEY)")
    write_key = f"wk_claude_mcp_live_{uuid.uuid4().hex[:6]}"
    with RecordingProxy("https://api.anthropic.com") as proxy:
        env = _claude_env(data_plane, write_key) | {"ANTHROPIC_API_KEY": key, "ANTHROPIC_BASE_URL": proxy.url}
        if os.environ.get("ANTHROPIC_MODEL"):
            env["ANTHROPIC_MODEL"] = os.environ["ANTHROPIC_MODEL"]
        with _mcp_transport(env, "stdio") as run_env:
            result = run_script(_MCP_EXAMPLE, run_env)
        cassette = proxy.cassette(env)
    path = ROOT / "artifacts" / "cassettes" / "examples" / "python-claude-agent-sdk-mcp.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cassette, indent=2) + "\n")  # kept for promotion, also when a check fails
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    _claude_mcp_check(events_for(data_plane, write_key, 2), cassette)
