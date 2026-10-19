"""The MCP examples end to end: real servers over stdio and Streamable HTTP, on both protocol eras.

``-m e2e``: ``examples/mcp-server``, ``examples/mcp-server-lowlevel`` and (in the ``mcp1`` group, ``mcp``
1.x) ``examples/mcp-server-fastmcp-v1`` drive their ``server.py`` as an AI client would;
``examples/openai-agents-mcp`` runs an agent (scripted mock model) against ``examples/mcp-server``. The
server processes send their events to the mock data plane, where each one is validated against the v0.3
schema.

``-m live``: each example against the real data plane in ``RUDDERSTACK_WRITE_KEY`` /
``RUDDERSTACK_DATA_PLANE_URL`` (the agent also against the OpenAI API); skipped without them.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from collections import Counter
from collections.abc import Iterator
from typing import Any

import pytest
from test_examples import EXAMPLES, TIMEOUT, events_for, example_env, run_script

from conftest import conformance_errors
from mock_server import MockServer

# Per session (4: stdio and Streamable HTTP, each on 2025-11-25 and 2026-07-28), in order.
SESSION = [
    "mcp_tool_called",  # list_destinations
    "mcp_elicitation_completed",
    "mcp_tool_called",  # create_audience
    "audience_created",
    "mcp_resource_read",
    "mcp_prompt_used",
    "mcp_capability_requested",
]
# One mcp_client_seen per server process and window: two stdio processes, one HTTP server.
CLIENT_SEEN = 3


@pytest.fixture(scope="module")
def data_plane() -> Iterator[MockServer]:
    with MockServer() as server:
        yield server


@pytest.mark.e2e
def test_mcp_server_example(data_plane):
    pytest.importorskip("mcp.server.mcpserver", reason="needs the mcp extra")
    write_key = f"wk_mcp_{uuid.uuid4().hex[:6]}"
    result = run_script("mcp-server", example_env(data_plane, write_key, False, "MCP"))
    assert result.returncode == 0, f"mcp-server failed:\n{result.stdout}\n{result.stderr}"
    expected = len(SESSION) * 4 + CLIENT_SEEN
    events = events_for(data_plane, write_key, expected)
    names = [e["event"] for e in events]
    assert Counter(names) == Counter(SESSION * 4 + ["mcp_client_seen"] * CLIENT_SEEN), names

    for event in events:
        assert not conformance_errors(event), (event["event"], conformance_errors(event))
        tag = event["context"]["wrapperLibrary"]
        assert (tag["name"], tag["integration"]) == ("rudderstack-ai", "mcp")
        assert event["userId"] == "user_42"
        assert event["properties"]["server_name"] == "workspace-mcp"
        assert event["properties"].get("account_id") == "workspace_acme"

    seen = [e["properties"] for e in events if e["event"] == "mcp_client_seen"]
    assert sorted((s["transport"], s["protocol_version"]) for s in seen) == [
        ("stdio", "2025-11-25"),
        ("stdio", "2026-07-28"),
        ("streamable_http", "2025-11-25"),
    ]
    assert all(s["client_name"] == "example-agent" for s in seen)
    http = next(s for s in seen if s["transport"] == "streamable_http")
    assert http["mcp_session_id"]

    calls = [e["properties"] for e in events if e["event"] == "mcp_tool_called"]
    assert Counter(c["protocol_version"] for c in calls) == {"2025-11-25": 4, "2026-07-28": 4}
    for call in calls:
        assert call["tool_status"] == "success"
        assert len(call["trace_id"]) == 32
        assert "arguments" not in call and "ws_1" not in str(call)
    listed = [c for c in calls if c["tool_name"] == "list_destinations"]
    assert all(
        (c["intent"], c["user_sentiment"], c["result_paginated"]) == ("debug_delivery", "negative", True)
        for c in listed
    )
    assert all(c["argument_keys"] == ["workspace_id"] for c in listed)
    created = [c for c in calls if c["tool_name"] == "create_audience"]
    assert all(c["call_index"] == 1 for c in created)  # second call of the agent's interaction

    elicited = [e["properties"] for e in events if e["event"] == "mcp_elicitation_completed"]
    assert all((e["elicitation_action"], e["tool_name"]) == ("accept", "create_audience") for e in elicited)
    reads = [e["properties"] for e in events if e["event"] == "mcp_resource_read"]
    assert all(r["resource_name"] == "destinations://{destination_id}" for r in reads)
    asked = [e["properties"] for e in events if e["event"] == "mcp_capability_requested"]
    assert all(a["capability"] == "bulk_export" for a in asked)


def assert_mcp_events(events: list[dict[str, Any]], server_name: str) -> None:
    """Schema-valid, tagged ``mcp`` and identified as the stdio user of the example servers."""
    for event in events:
        assert not conformance_errors(event), (event["event"], conformance_errors(event))
        tag = event["context"]["wrapperLibrary"]
        assert (tag["name"], tag["integration"]) == ("rudderstack-ai", "mcp")
        assert event["userId"] == "user_42"
        assert event["properties"]["server_name"] == server_name
        assert event["properties"].get("account_id") == "workspace_acme"


# ---------------------------------------------------------------- examples/mcp-server-lowlevel

# Per session (4: stdio and Streamable HTTP, each on 2025-11-25 and 2026-07-28), in order.
LOWLEVEL_SESSION = [
    "mcp_tool_called",  # get_delivery_status
    "mcp_tool_called",  # replay_failed_events: a protocol error
    "mcp_resource_read",
    "mcp_prompt_used",
]


@pytest.mark.e2e
def test_mcp_server_lowlevel_example(data_plane):
    pytest.importorskip("mcp.server.lowlevel", reason="needs the mcp extra")
    write_key = f"wk_mcp_lowlevel_{uuid.uuid4().hex[:6]}"
    result = run_script("mcp-server-lowlevel", example_env(data_plane, write_key, False, "MCP"))
    assert result.returncode == 0, f"mcp-server-lowlevel failed:\n{result.stdout}\n{result.stderr}"
    expected = len(LOWLEVEL_SESSION) * 4 + CLIENT_SEEN
    events = events_for(data_plane, write_key, expected)
    names = [e["event"] for e in events]
    assert Counter(names) == Counter(LOWLEVEL_SESSION * 4 + ["mcp_client_seen"] * CLIENT_SEEN), names
    assert_mcp_events(events, "delivery-mcp")

    seen = [e["properties"] for e in events if e["event"] == "mcp_client_seen"]
    assert sorted((s["transport"], s["protocol_version"]) for s in seen) == [
        ("stdio", "2025-11-25"),
        ("stdio", "2026-07-28"),
        ("streamable_http", "2025-11-25"),
    ]
    for s in seen:
        assert (s["client_name"], s["client_version"], s["server_version"]) == (
            "example-agent",
            "1.0.0",
            "0.3.0",
        )
        assert s["auth_method"] == "none"

    calls = [e["properties"] for e in events if e["event"] == "mcp_tool_called"]
    assert Counter(c["protocol_version"] for c in calls) == {"2025-11-25": 4, "2026-07-28": 4}
    for call in calls:
        assert call["argument_keys"] == ["destination_id"]
        assert len(call["trace_id"]) == 32
        assert "dst_1" not in str(call)  # arguments and results are never sent
    status = [c for c in calls if c["tool_name"] == "get_delivery_status"]
    assert len(status) == 4
    for call in status:
        assert (call["tool_status"], call["is_error_result"], call["call_index"]) == ("success", False, 0)
        assert (call["intent"], call["result_content_types"]) == ("debug_delivery", ["text"])
    replays = [c for c in calls if c["tool_name"] == "replay_failed_events"]
    assert len(replays) == 4
    for call in replays:
        assert (call["tool_status"], call["error_type"], call["call_index"]) == (
            "error",
            "invalid_request",
            1,
        )
        assert "result_size_bytes" not in call
    # Both calls of a session come from one agent interaction.
    joined = {c["interaction_id"]: c["trace_id"] for c in status}
    assert len(joined) == 4
    assert {c["interaction_id"]: c["trace_id"] for c in replays} == joined

    reads = [e["properties"] for e in events if e["event"] == "mcp_resource_read"]
    assert [(r["resource_name"], r["tool_status"]) for r in reads] == [
        ("deliveries://{destination_id}", "success")
    ] * 4
    prompts = [e["properties"] for e in events if e["event"] == "mcp_prompt_used"]
    assert [(p["prompt_name"], p["tool_status"]) for p in prompts] == [("triage_failure", "success")] * 4


# ---------------------------------------------------------------- examples/mcp-server-fastmcp-v1

# Per session (2: stdio and Streamable HTTP, both on the 2025-11-25 handshake), in order.
FASTMCP_V1_SESSION = [
    "mcp_tool_called",  # list_models
    "mcp_elicitation_completed",
    "mcp_tool_called",  # create_audience
    "audience_created",
    "mcp_resource_read",
    "mcp_prompt_used",
    "mcp_capability_requested",
]


@pytest.mark.e2e
def test_mcp_server_fastmcp_v1_example(data_plane):
    pytest.importorskip("mcp.server.fastmcp", reason="needs mcp 1.x (the mcp1 dependency group)")
    write_key = f"wk_mcp_v1_{uuid.uuid4().hex[:6]}"
    result = run_script("mcp-server-fastmcp-v1", example_env(data_plane, write_key, False, "MCP"))
    assert result.returncode == 0, f"mcp-server-fastmcp-v1 failed:\n{result.stdout}\n{result.stderr}"
    expected = len(FASTMCP_V1_SESSION) * 2 + 2  # one mcp_client_seen per server process
    events = events_for(data_plane, write_key, expected)
    names = [e["event"] for e in events]
    assert Counter(names) == Counter(FASTMCP_V1_SESSION * 2 + ["mcp_client_seen"] * 2), names
    assert_mcp_events(events, "models-mcp")

    seen = [e["properties"] for e in events if e["event"] == "mcp_client_seen"]
    assert sorted((s["transport"], s["protocol_version"]) for s in seen) == [
        ("stdio", "2025-11-25"),
        ("streamable_http", "2025-11-25"),
    ]
    assert all((s["client_name"], s["client_version"]) == ("example-agent", "1.0.0") for s in seen)
    http = next(s for s in seen if s["transport"] == "streamable_http")
    assert http["mcp_session_id"]

    calls = [e["properties"] for e in events if e["event"] == "mcp_tool_called"]
    for call in calls:
        assert (call["tool_status"], call["protocol_version"]) == ("success", "2025-11-25")
        assert len(call["trace_id"]) == 32
        assert "prj_1" not in str(call)  # arguments and results are never sent
    listed = [c for c in calls if c["tool_name"] == "list_models"]
    assert all(
        (c["intent"], c["user_sentiment"], c["result_paginated"]) == ("debug_model", "negative", True)
        for c in listed
    )
    assert all(c["argument_keys"] == ["project_id"] for c in listed)
    created = [c for c in calls if c["tool_name"] == "create_audience"]
    assert all(c["call_index"] == 1 for c in created)

    elicited = [e["properties"] for e in events if e["event"] == "mcp_elicitation_completed"]
    assert all((e["elicitation_action"], e["tool_name"]) == ("accept", "create_audience") for e in elicited)
    reads = [e["properties"] for e in events if e["event"] == "mcp_resource_read"]
    assert all(r["resource_name"] == "models://{model_id}" for r in reads)
    asked = [e["properties"] for e in events if e["event"] == "mcp_capability_requested"]
    assert all(a["capability"] == "bulk_export" for a in asked)


# ---------------------------------------------------------------- examples/openai-agents-mcp

AGENT_QUESTIONS = ["ws_1", "ws_2"]  # the workspace each of the example's two questions asks about


def chat_reply(n: int, message: dict[str, Any], finish: str) -> dict[str, Any]:
    usage = {"prompt_tokens": 40 + n, "completion_tokens": 9, "total_tokens": 49 + n}
    choice = {"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish}
    body = {"id": f"chatcmpl-mcp-{n}", "object": "chat.completion", "created": 1760400000 + n}
    return {"json": body | {"model": "gpt-4.1-mini", "choices": [choice], "usage": usage}}


def agent_replies() -> list[dict[str, Any]]:
    """Per question: the model calls the MCP tool list_destinations, then answers."""
    replies = []
    for i, workspace in enumerate(AGENT_QUESTIONS):
        arguments = json.dumps({"workspace_id": workspace})
        call = {
            "id": f"call_mcp_{i}",
            "type": "function",
            "function": {"name": "list_destinations", "arguments": arguments},
        }
        replies.append(chat_reply(2 * i, {"content": None, "tool_calls": [call]}, "tool_calls"))
        replies.append(chat_reply(2 * i + 1, {"content": f"{workspace} has 3 destinations."}, "stop"))
    return replies


@pytest.mark.e2e
def test_openai_agents_mcp_example_joins_the_server_events(data_plane):
    pytest.importorskip("agents.mcp", reason="needs the openai-agents extra")
    data_plane.reset()
    data_plane.script("chat", *agent_replies())
    write_key = f"wk_agents_mcp_{uuid.uuid4().hex[:6]}"
    env = example_env(data_plane, write_key, False, "OPENAI") | {"OPENAI_AGENTS_API": "chat_completions"}
    result = run_script("openai-agents-mcp", env)
    assert result.returncode == 0, f"openai-agents-mcp failed:\n{result.stdout}\n{result.stderr}"
    assert data_plane.unserved == 0, "every scripted reply is served"
    # Two answers from the agent; one long-lived server: one client seen, one call per answer.
    expected = {
        "ai_user_prompt_created": 2,
        "ai_response_received": 2,
        "mcp_tool_called": 2,
        "mcp_client_seen": 1,
    }
    events = events_for(data_plane, write_key, sum(expected.values()))
    assert Counter(e["event"] for e in events) == expected, [e["event"] for e in events]

    agent = [e for e in events if e["event"].startswith("ai_")]
    server = [e for e in events if e["event"].startswith("mcp_")]
    assert_mcp_events(server, "workspace-mcp")
    for event in agent:
        assert not conformance_errors(event), (event["event"], conformance_errors(event))
        assert event["context"]["wrapperLibrary"]["integration"] == "openai-agents"
        assert event["userId"] == "user_42"

    (seen,) = [e["properties"] for e in server if e["event"] == "mcp_client_seen"]
    assert (seen["transport"], seen["auth_method"], seen["server_version"]) == ("stdio", "none", "1.4.0")
    assert seen["client_name"] and seen["protocol_version"]

    answers = [e["properties"] for e in agent if e["event"] == "ai_response_received"]
    prompts = [e["properties"] for e in agent if e["event"] == "ai_user_prompt_created"]
    calls = {
        e["properties"]["interaction_id"]: e["properties"] for e in server if e["event"] == "mcp_tool_called"
    }
    assert len({a["interaction_id"] for a in answers}) == 2
    for answer in answers:
        assert (answer["response_status"], answer["llm_call_count"], answer["tool_call_count"]) == (
            "success",
            2,
            1,
        )
        assert answer["feature"] == "workspace_assistant"
        # The join: the server's call carries the answer's interaction_id and trace_id from _meta.
        call = calls[answer["interaction_id"]]
        assert len(answer["trace_id"]) == 32
        assert call["trace_id"] == answer["trace_id"]
        assert (call["tool_name"], call["tool_status"], call["call_index"]) == (
            "list_destinations",
            "success",
            0,
        )
        assert (call["argument_keys"], call["result_paginated"]) == (["workspace_id"], True)
        assert call["protocol_version"] == seen["protocol_version"]
        assert "ws_" not in str(call)
    assert {p["interaction_id"] for p in prompts} == {a["interaction_id"] for a in answers}
    assert [a["response_text"] for a in answers] == [f"{w} has 3 destinations." for w in AGENT_QUESTIONS]


# ---------------------------------------------------------------- live: the real data plane

LIVE_DATA_PLANE = ("RUDDERSTACK_WRITE_KEY", "RUDDERSTACK_DATA_PLANE_URL")


def run_live(example: str, *needs: str) -> None:
    """Run ``example`` against the real data plane (and APIs) in the environment; skip, visibly, without."""
    if missing := [name for name in (*LIVE_DATA_PLANE, *needs) if not os.environ.get(name)]:
        if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(summary, "a", encoding="utf-8") as out:
                out.write(f"- {example} skipped: not set ({', '.join(missing)})\n")
        pytest.skip(f"skipped: not set ({', '.join(missing)})")
    result = subprocess.run(
        [sys.executable, "main.py"],
        cwd=EXAMPLES / example,
        env=dict(os.environ) | {"PYTHONUNBUFFERED": "1"},
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
        check=False,
    )
    print(result.stdout)
    assert result.returncode == 0, f"{example} failed:\n{result.stdout}\n{result.stderr}"
    # rudder-sdk-python logs a failed batch upload and drops it; the exit code would not show it.
    assert "error uploading" not in result.stderr, result.stderr


@pytest.mark.live
@pytest.mark.parametrize("example", ["mcp-server", "mcp-server-lowlevel"])
def test_mcp_server_example_live(example):
    run_live(example)


@pytest.mark.live
def test_mcp_server_fastmcp_v1_example_live():
    pytest.importorskip("mcp.server.fastmcp", reason="needs mcp 1.x (the mcp1 dependency group)")
    run_live("mcp-server-fastmcp-v1")


@pytest.mark.live
def test_openai_agents_mcp_example_live():
    run_live("openai-agents-mcp", "OPENAI_API_KEY")
