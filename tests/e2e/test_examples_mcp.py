"""The MCP server example end to end: a real server over stdio and Streamable HTTP, on both protocol eras.

``examples/mcp-server/main.py`` drives ``server.py`` as an AI client would; the server process sends the
events to the mock data plane, where each one is validated against the v0.3 schema.
"""

from __future__ import annotations

import uuid
from collections import Counter
from collections.abc import Iterator

import pytest
from test_examples import events_for, example_env, run_script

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
