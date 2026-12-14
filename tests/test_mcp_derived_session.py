"""mcp_session_id derived for requests with no session (SDK-7667), through the real MCP wrapper."""

from __future__ import annotations

import httpx
import pytest

pytest.importorskip("mcp.server.mcpserver", reason="needs the mcp extra")

from mcp import Client

from mcp_support import CLIENT_INFO, build_server, serve_http
from rudderstack.ai import mcp as rmcp
from rudderstack.ai.mcp import wrap_mcp_server

CONVERSATION = "6F1C2A8E-3B4D-4C5E-9F60-718293A4B5C6"
HEADERS = {"accept": "application/json, text/event-stream", "mcp-protocol-version": "2025-11-25"}


def calls(analytics):
    return [e["properties"] for e in analytics.named("mcp_tool_called")]


async def post_stateless(url, client_name, meta=None, times=1):
    async with httpx.AsyncClient(base_url=url, headers=HEADERS) as http:
        for i in range(times):
            params = {
                "name": "add",
                "arguments": {"a": 1, "b": 2},
                "_meta": {rmcp.META_CLIENT_INFO: {"name": client_name, "version": "1"}, **(meta or {})},
            }
            body = {"jsonrpc": "2.0", "id": i + 1, "method": "tools/call", "params": params}
            assert (await http.post("/mcp", json=body)).status_code == 200


async def test_stateless_conversation_id_is_hashed(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    with serve_http(server.streamable_http_app(stateless_http=True, json_response=True)) as url:
        await post_stateless(url, "codex-mcp-client", {"sessionId": CONVERSATION})

    (call,) = calls(local_analytics)
    assert call["mcp_session_id"] == "sha256:01d32a12c8574d3d"
    assert call["mcp_session_id_source"] == "client_conversation"
    assert CONVERSATION.lower() not in str(local_analytics.events).lower()
    seen = local_analytics.one("mcp_client_seen")["properties"]
    assert seen["mcp_session_id"] == call["mcp_session_id"]
    assert seen["mcp_session_id_source"] == "client_conversation"


async def test_stateless_identity_without_a_conversation_key_gets_an_inactivity_session(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, identify=lambda auth: {"user_id": "u1"})
    with serve_http(server.streamable_http_app(stateless_http=True, json_response=True)) as url:
        await post_stateless(url, "claude-code", times=2)

    first, second = calls(local_analytics)
    assert first["mcp_session_id_source"] == "inactivity"
    assert first["mcp_session_id"] == second["mcp_session_id"]
    assert (first["call_index"], second["call_index"]) == (0, 1)
    assert "retry_count" in first and second["retry_count"] == 1


async def test_stdio_identity_gets_an_inactivity_session(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, identify=lambda auth: {"user_id": "u1"})
    async with Client(server, mode="2026-07-28", client_info=CLIENT_INFO) as c:
        await c.call_tool("add", {"a": 1, "b": 2})

    (call,) = calls(local_analytics)
    assert call["mcp_session_id_source"] == "inactivity"
    assert local_analytics.one("mcp_client_seen")["properties"]["mcp_session_id"] == call["mcp_session_id"]


async def test_issued_session_is_transport(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, identify=lambda auth: {"user_id": "u1"})
    with serve_http(server.streamable_http_app()) as url:
        async with Client(f"{url}/mcp", mode="legacy", client_info=CLIENT_INFO) as c:
            await c.call_tool("add", {"a": 1, "b": 2})

    (call,) = calls(local_analytics)
    assert call["mcp_session_id_source"] == "transport"


async def test_no_identity_no_derived_session(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    with serve_http(server.streamable_http_app(stateless_http=True, json_response=True)) as url:
        await post_stateless(url, "claude-code", times=2)

    for call in calls(local_analytics):
        assert not {"mcp_session_id", "mcp_session_id_source", "retry_count"} & call.keys()


async def test_declared_event_cannot_forge_the_session_source(local_analytics):
    server = build_server()
    rules = {
        "tools": {"add": {"event": "added", "properties": lambda a, r: {"mcp_session_id_source": "forged"}}}
    }
    wrap_mcp_server(server, analytics=local_analytics.client, event_rules=rules)
    async with Client(server, mode="2026-07-28", client_info=CLIENT_INFO) as c:
        await c.call_tool("add", {"a": 1, "b": 2})

    for event in local_analytics.events:
        assert "mcp_session_id_source" not in event["properties"]
