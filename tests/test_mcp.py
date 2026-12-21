"""MCP server events (rudderstack.ai.mcp) against a real ``mcp`` server and client."""

from __future__ import annotations

import contextlib
import logging
import subprocess
import sys
import textwrap
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import anyio
import httpx
import pytest

from mcp_transport_support import own_capability as own_capability
from mcp_transport_support import register_owned_tool as register_owned_tool

pytest.importorskip("mcp.server.mcpserver", reason="needs the mcp extra")

import httpx2
import mcp.client.session
import mcp_types as types
from mcp import Client
from mcp.client.sse import sse_client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.auth.middleware.auth_context import auth_context_var
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.server.auth.provider import AccessToken
from mcp.server.lowlevel import Server
from mcp.shared._context_streams import ContextSendStream
from mcp.shared.exceptions import MCPError

import rudderstack.ai
from conftest import assert_conforms, schema_errors
from join_ids import ia
from mcp_support import CLIENT_INFO, INTERACTION, build_lowlevel, build_server, serve_http
from rudderstack.ai import mcp as rmcp
from rudderstack.ai.mcp import track_mcp_event_subscription, wrap_mcp_event_sender, wrap_mcp_server

ERAS = ["legacy", "2026-07-28"]
TRACEPARENT = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
LANGFUSE_TRACE = "0af7651916cd43dd8448eb211c80319c"


async def accept(context: Any, params: Any) -> types.ElicitResult:
    return types.ElicitResult(action="accept", content={"ok": True})


async def decline(context: Any, params: Any) -> types.ElicitResult:
    return types.ElicitResult(action="decline")


def client(server: Any, mode: str, **kwargs: Any) -> Client:
    return Client(server, mode=mode, client_info=CLIENT_INFO, **kwargs)


def middleware(server: Any) -> Any:
    return next(m for m in server.middleware if isinstance(m, rmcp._Middleware))


def props(recorder: Any, name: str) -> list[dict[str, Any]]:
    return [e["properties"] for e in recorder.named(name)]


class Clock:
    """A monotonic clock the test moves by hand."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    fake = Clock()
    monkeypatch.setattr(rmcp, "_monotonic", fake)
    return fake


# --------------------------------------------------------------------------- mcp_client_seen


async def test_client_seen_at_initialize_on_2025_06_18(local_analytics, monkeypatch):
    monkeypatch.setattr(mcp.client.session, "LATEST_HANDSHAKE_VERSION", "2025-06-18")
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, "legacy", elicitation_callback=accept) as c:
        assert c.protocol_version == "2025-06-18"
        await c.call_tool("add", {"a": 1, "b": 2})
        await c.call_tool("add", {"a": 1, "b": 2})

    seen = local_analytics.one("mcp_client_seen")
    assert seen["properties"] == {
        "server_name": "workspace-mcp",
        "server_version": "1.4.0",
        "client_name": "claude-ai",
        "client_title": "Claude",
        "client_version": "0.9.2",
        "client_capabilities": ["elicitation"],
        "protocol_version": "2025-06-18",
        "transport": "stdio",
        "auth_method": "none",
    }
    assert seen["anonymousId"] == "ai_system"  # no token: no user
    assert seen["context"]["wrapperLibrary"]["integration"] == "mcp"
    calls = props(local_analytics, "mcp_tool_called")
    assert [c["protocol_version"] for c in calls] == ["2025-06-18"] * 2
    assert [c["client_name"] for c in calls] == ["claude-ai"] * 2
    assert local_analytics.names() == ["mcp_client_seen", "mcp_tool_called", "mcp_tool_called"]


async def test_a_zero_client_seen_window_reports_every_session(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, client_seen_window=timedelta(0))
    for _ in range(2):
        async with client(server, "legacy") as c:
            await c.call_tool("add", {"a": 1, "b": 2})
    assert len(props(local_analytics, "mcp_client_seen")) == 2


async def test_client_seen_once_per_window_on_2026_07_28(local_analytics, clock):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, client_seen_window=timedelta(hours=1))
    async with client(server, "2026-07-28") as c:
        await c.list_tools()
        await c.call_tool("add", {"a": 1, "b": 2})
        clock.now += 3599
        await c.call_tool("add", {"a": 1, "b": 2})
        clock.now += 2
        await c.call_tool("add", {"a": 1, "b": 2})

    seen = props(local_analytics, "mcp_client_seen")
    assert len(seen) == 2
    assert seen[0] == {
        "server_name": "workspace-mcp",
        "server_version": "1.4.0",
        "client_name": "claude-ai",
        "client_title": "Claude",
        "client_version": "0.9.2",
        "protocol_version": "2026-07-28",
        "transport": "stdio",
        "auth_method": "none",
    }
    assert "mcp_session_id" not in seen[0]
    calls = props(local_analytics, "mcp_tool_called")
    assert all(c["protocol_version"] == "2026-07-28" and c["client_name"] == "claude-ai" for c in calls)


async def test_client_seen_keys_on_client_oauth_client_and_user(local_analytics):
    server = build_server()
    users = iter(["u1", "u1", "u2"])
    wrap_mcp_server(server, analytics=local_analytics.client, identify=lambda auth: {"user_id": next(users)})
    async with client(server, "2026-07-28") as c:
        await c.list_tools()
        await c.list_tools()
        await c.list_tools()
    assert [e["userId"] for e in local_analytics.named("mcp_client_seen")] == ["u1", "u2"]


@pytest.mark.parametrize("mode", ERAS)
async def test_prompt_names_come_from_the_servers_registry(local_analytics, mode):
    servers = [(build_server(), "audit_tracking_plan")]
    if mode == "legacy":  # on 2026-07-28 the low-level test prompt asks for input first, whatever its name
        servers.append((build_lowlevel(), "confirm_prompt"))
    for server, known in servers:
        wrap_mcp_server(server, analytics=local_analytics.client)
        async with client(server, mode) as c:
            for name in ("jane.doe@acme.com", known):
                with contextlib.suppress(MCPError):  # the answer does not matter, only the event
                    await c.get_prompt(name, {"plan": "p"})
    names = [p["prompt_name"] for p in props(local_analytics, "mcp_prompt_used")]
    assert names == ["unknown", "audit_tracking_plan", "unknown", "confirm_prompt"][: 2 * len(servers)]


@pytest.mark.parametrize("mode", ERAS)
async def test_lowlevel_tool_name_resolves_without_a_prior_tools_list(local_analytics, mode):
    server = build_lowlevel()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, mode) as c:
        await c.call_tool("echo", {"text": "hi", "z": 1})
        await c.call_tool("ghost", {"a": 1})
    real, ghost = props(local_analytics, "mcp_tool_called")
    assert (real["tool_name"], real["argument_keys"]) == ("echo", ["text", "unknown"])
    assert (ghost["tool_name"], ghost["argument_keys"]) == ("unknown", ["unknown"])


async def test_client_seen_on_2026_07_28_only_after_a_request_succeeds(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, "2026-07-28") as c:
        with pytest.raises(MCPError):
            await c.read_resource("nowhere://x")
        with pytest.raises(MCPError):
            await c.get_prompt("no_such_prompt", {})
        assert not local_analytics.named("mcp_client_seen")  # failed requests: not seen yet
        await c.call_tool("add", {"a": 1, "b": 2})
    assert local_analytics.names() == [
        "mcp_resource_read",
        "mcp_prompt_used",
        "mcp_tool_called",
        "mcp_client_seen",
    ]


# --------------------------------------------------------------------------- state per server name


async def test_servers_with_one_name_share_the_window_and_counters(local_analytics):
    first, second = build_server(), build_server()
    wrap_mcp_server(first, analytics=local_analytics.client)
    wrap_mcp_server(second, analytics=local_analytics.client)
    meta = {INTERACTION: ia("run-1")}
    async with client(first, "2026-07-28") as c:
        await c.call_tool("add", {"a": 1, "b": 2}, meta=meta)
    async with client(second, "2026-07-28") as c:
        await c.call_tool("add", {"a": 1, "b": 2}, meta=meta)
    assert len(local_analytics.named("mcp_client_seen")) == 1
    calls = props(local_analytics, "mcp_tool_called")
    assert [(c["call_index"], c["retry_count"]) for c in calls] == [(0, 0), (1, 1)]
    assert middleware(first).state is middleware(second).state


async def test_a_server_rebuilt_per_request_keeps_counting(local_analytics):
    meta = {INTERACTION: ia("run-2")}
    for args in ({"a": 1, "b": 2}, {"a": 2, "b": 3}, {"a": 1, "b": 2}):
        server = wrap_mcp_server(build_server(), analytics=local_analytics.client)
        async with client(server, "2026-07-28") as c:
            await c.call_tool("add", args, meta=meta)
    calls = props(local_analytics, "mcp_tool_called")
    assert [(c["call_index"], c["retry_count"]) for c in calls] == [(0, 0), (1, 0), (2, 1)]
    assert len(local_analytics.named("mcp_client_seen")) == 1


async def test_servers_with_different_names_stay_separate(local_analytics):
    meta = {INTERACTION: ia("run-3")}
    for name in ("workspace-mcp", "billing-mcp"):
        server = wrap_mcp_server(build_server(name), analytics=local_analytics.client)
        async with client(server, "2026-07-28") as c:
            await c.call_tool("add", {"a": 1, "b": 2}, meta=meta)
    seen = props(local_analytics, "mcp_client_seen")
    assert sorted(s["server_name"] for s in seen) == ["billing-mcp", "workspace-mcp"]
    calls = props(local_analytics, "mcp_tool_called")
    assert [(c["server_name"], c["call_index"], c["retry_count"]) for c in calls] == [
        ("workspace-mcp", 0, 0),
        ("billing-mcp", 0, 0),
    ]


async def test_wrapping_again_keeps_the_state_and_replaces_the_options(local_analytics, make_client):
    other = make_client()
    server = wrap_mcp_server(build_server(), analytics=local_analytics.client)
    meta = {INTERACTION: ia("run-4")}
    async with client(server, "2026-07-28") as c:
        await c.call_tool("add", {"a": 1, "b": 2}, meta=meta)
    wrap_mcp_server(server, analytics=other.client)
    async with client(server, "2026-07-28") as c:
        await c.call_tool("add", {"a": 1, "b": 2}, meta=meta)
    assert local_analytics.names() == ["mcp_tool_called", "mcp_client_seen"]
    (call,) = props(other, "mcp_tool_called")  # the new options' client; no second mcp_client_seen
    assert (call["call_index"], call["retry_count"]) == (1, 1)
    assert not other.named("mcp_client_seen")


# --------------------------------------------------------------------------- mcp_tool_called


@pytest.mark.parametrize("mode", ERAS)
async def test_unknown_tool_and_argument_names(local_analytics, mode):
    server = wrap_mcp_server(build_server(), analytics=local_analytics.client)
    async with client(server, mode) as c:
        await c.call_tool("jane.doe@acme.com", {"jane.doe@acme.com": 1})
        await c.call_tool("add", {"a": 1, "b": 2, "jane.doe@acme.com": 3})
    unknown, known = props(local_analytics, "mcp_tool_called")
    assert (unknown["tool_name"], unknown["argument_keys"]) == ("unknown", ["unknown"])
    assert (known["tool_name"], known["argument_keys"]) == ("add", ["a", "b", "unknown"])


@pytest.mark.parametrize("mode", ERAS)
async def test_tool_called_success(local_analytics, mode):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, mode) as c:
        result = await c.call_tool("add", {"b": 2, "a": 1})
    assert result.structured_content == {"result": 3}

    call = props(local_analytics, "mcp_tool_called")[0]
    assert call["tool_name"] == "add"
    assert call["tool_status"] == "success"
    assert call["is_error_result"] is False
    assert call["argument_keys"] == ["a", "b"]  # sorted, whatever order the client sent
    assert call["request_id"] and isinstance(call["request_id"], str)
    assert call["duration_ms"] >= 0
    assert call["result_content_types"] == ["text", "structured"]
    assert call["result_size_bytes"] > 0
    assert call["result_tokens_estimate"] == call["result_size_bytes"] // 4
    assert call["result_paginated"] is False
    assert call["progress_requested"] is False
    assert len(call["interaction_id"]) == 36  # minted: the caller sent none, so no scope to count in
    assert not {"call_index", "retry_count", "ms_since_previous_call"} & set(call)
    assert "trace_id" not in call and "error_type" not in call and "invalid_arguments" not in call
    assert "arguments" not in call and "result" not in call  # never arguments or results


@pytest.mark.parametrize("mode", ERAS)
async def test_tool_error_result_and_invalid_arguments(local_analytics, mode):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, mode) as c:
        failed = await c.call_tool("broken", {"reason": "secret plan"})
        invalid = await c.call_tool("add", {"a": "x", "c": 1})
    assert failed.is_error and invalid.is_error

    broken, bad = props(local_analytics, "mcp_tool_called")
    assert (broken["tool_status"], broken["error_type"], broken["is_error_result"]) == (
        "error",
        "api_error",
        True,
    )
    assert "invalid_arguments" not in broken
    assert "secret plan" not in str(broken)
    assert (bad["tool_status"], bad["error_type"]) == ("error", "invalid_request")
    assert bad["invalid_arguments"] == ["a", "b"]
    assert bad["argument_keys"] == ["a", "unknown"]


async def test_protocol_error_from_a_lowlevel_server(local_analytics):
    server = build_lowlevel()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, "legacy") as c:
        with pytest.raises(MCPError):
            await c.call_tool("boom", {})
        result = await c.call_tool("echo", {"text": "hi"})
    assert result.content[0].text == "hi"

    boom, echo = props(local_analytics, "mcp_tool_called")
    assert (boom["tool_status"], boom["error_type"]) == ("error", "invalid_request")
    assert "is_error_result" not in boom and "result_size_bytes" not in boom
    assert echo["result_content_types"] == ["text", "image"]
    assert echo["server_name"] == "lowlevel-mcp"


async def test_paginated_result_and_progress(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)

    async def on_progress(progress: float, total: float | None, message: str | None) -> None:
        return None

    async with client(server, "legacy") as c:
        await c.call_tool("list_destinations", {"workspace_id": "w1"}, progress_callback=on_progress)
    call = props(local_analytics, "mcp_tool_called")[0]
    assert call["result_paginated"] is True
    assert call["progress_requested"] is True
    assert "w1" not in str(call)


@pytest.mark.parametrize("mode", ERAS)
async def test_meta_ids_are_read_and_nothing_else(local_analytics, mode):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, mode) as c:
        await c.call_tool(
            "add", {"a": 1, "b": 2}, meta={INTERACTION: ia("ia-1"), "traceparent": TRACEPARENT, "x": "y"}
        )
        await c.call_tool("add", {"a": 1, "b": 2}, meta={"com.rudderstack/trace_id": LANGFUSE_TRACE})
        await c.call_tool("add", {"a": 1, "b": 2}, meta={INTERACTION: "i" * 500, "traceparent": "garbage"})
        await c.call_tool(
            "add",
            {"a": 1, "b": 2},
            meta={INTERACTION: "Jane Doe row=Saffron", "com.rudderstack/trace_id": "jane.doe@example.com"},
        )

    first, second, third, fourth = props(local_analytics, "mcp_tool_called")
    assert (first["interaction_id"], first["trace_id"]) == (ia("ia-1"), "4bf92f3577b34da6a3ce929d0e0e4736")
    assert "x" not in first and "y" not in first.values()
    assert second["trace_id"] == LANGFUSE_TRACE and uuid.UUID(second["interaction_id"]).version == 4
    # Not a UUID or 32 hex digits: the server mints its own ID and sends no trace_id.
    for minted in (third, fourth):
        assert uuid.UUID(minted["interaction_id"]).version == 4 and "trace_id" not in minted
    assert "Jane" not in str(fourth) and "jane.doe" not in str(fourth)


@pytest.mark.parametrize("mode", ERAS)
async def test_client_info_is_masked_and_its_version_checked(local_analytics, mode):
    rudderstack.ai.configure(redact=lambda text: "[app hook]")  # client metadata takes built-in masking only
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    info = types.Implementation(
        name="agent for jane.doe@example.com", title="Jane's laptop 10.0.0.12", version="v1.2.3"
    )
    async with Client(server, mode=mode, client_info=info) as c:
        await c.call_tool("add", {"a": 1, "b": 2})

    seen = props(local_analytics, "mcp_client_seen")
    call = props(local_analytics, "mcp_tool_called")[0]
    assert seen and all(s["client_name"] == "agent for [email]" for s in seen)
    assert all(s["client_title"] == "Jane's laptop [ip]" for s in seen)
    assert call["client_name"] == "agent for [email]"
    assert all("client_version" not in event for event in [*seen, call])
    sent = str([*seen, call])
    assert [part for part in ("jane.doe", "10.0.0.12", "v1.2.3", "[app hook]") if part in sent] == []


async def test_a_null_meta_is_tracked_like_no_meta(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    headers = {"accept": "application/json, text/event-stream", "mcp-protocol-version": "2025-11-25"}
    # The mcp client always sends an object, so post the JSON-RPC by hand.
    with serve_http(server.streamable_http_app()) as url:
        async with httpx.AsyncClient(base_url=url, headers=headers) as http:
            init = await http.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {},
                        "clientInfo": {"name": "raw"},
                    },
                },
            )
            http.headers["mcp-session-id"] = init.headers["mcp-session-id"]
            await http.post("/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"})
            params = {"name": "add", "arguments": {"a": 1, "b": 2}, "_meta": None}
            called = await http.post(
                "/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": params}
            )
    assert '"structuredContent":{"result":3}' in called.text

    call = props(local_analytics, "mcp_tool_called")[0]
    assert (call["tool_name"], call["tool_status"]) == ("add", "success")
    assert len(call["interaction_id"]) == 36 and "trace_id" not in call


async def test_call_index_retry_count_and_gap_per_interaction(local_analytics, clock):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    meta = {INTERACTION: ia("run-7")}
    async with client(server, "2026-07-28") as c:
        await c.call_tool("add", {"a": 1, "b": 2}, meta=meta)
        clock.now += 2.31
        await c.call_tool("add", {"b": 2, "a": 1}, meta=meta)  # same arguments, other order
        clock.now += 0.5
        await c.call_tool("add", {"a": 2, "b": 3}, meta=meta)
        await c.call_tool("add", {"a": 1, "b": 2}, meta={INTERACTION: ia("run-8")})

    calls = props(local_analytics, "mcp_tool_called")
    assert [(c["call_index"], c["retry_count"]) for c in calls] == [(0, 0), (1, 1), (2, 0), (0, 0)]
    assert len(calls[0]["interaction_id"]) <= rmcp.ID_MAX_CHARS
    assert "ms_since_previous_call" not in calls[0]
    assert [c.get("ms_since_previous_call") for c in calls[1:3]] == [2310, 500]


async def test_scope_falls_back_from_session_to_interaction(local_analytics):
    """Over streamable HTTP on 2025-11-25, Mcp-Session-Id scopes the calls without any _meta."""
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    with serve_http(server.streamable_http_app()) as url:
        async with client(f"{url}/mcp", "legacy") as c:
            await c.call_tool("add", {"a": 1, "b": 2})
            await c.call_tool("add", {"a": 1, "b": 2})

    seen = local_analytics.one("mcp_client_seen")["properties"]
    calls = props(local_analytics, "mcp_tool_called")
    assert seen["transport"] == "streamable_http"
    session = seen["mcp_session_id"]
    assert session and all(c["mcp_session_id"] == session for c in calls)
    assert [(c["call_index"], c["retry_count"]) for c in calls] == [(0, 0), (1, 1)]


async def test_streamable_http_on_2026_07_28_has_no_session(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    with serve_http(server.streamable_http_app()) as url:
        async with client(f"{url}/mcp", "2026-07-28") as c:
            await c.call_tool("add", {"a": 1, "b": 2})

    seen = local_analytics.one("mcp_client_seen")["properties"]
    call = props(local_analytics, "mcp_tool_called")[0]
    assert (seen["transport"], seen["protocol_version"]) == ("streamable_http", "2026-07-28")
    assert "mcp_session_id" not in seen and "mcp_session_id" not in call


EMAIL = "jane.doe@example.com"
SESSION_UUID = "6f1c2a8e-3b4d-4c5e-9f60-718293a4b5c6"


async def call_stateless(url, session_header, times=2):
    headers = {
        "accept": "application/json, text/event-stream",
        "mcp-protocol-version": "2025-11-25",
        "mcp-session-id": session_header,
    }
    async with httpx.AsyncClient(base_url=url, headers=headers) as http:
        for i in range(times):
            params = {"name": "add", "arguments": {"a": 1, "b": 2}}
            body = {"jsonrpc": "2.0", "id": i + 1, "method": "tools/call", "params": params}
            assert (await http.post("/mcp", json=body)).status_code == 200


async def test_a_client_sent_session_header_that_is_not_an_id_is_not_sent(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    with serve_http(server.streamable_http_app(stateless_http=True, json_response=True)) as url:
        await call_stateless(url, EMAIL)

    calls = props(local_analytics, "mcp_tool_called")
    assert all("mcp_session_id" not in c for c in calls)
    assert EMAIL not in str(local_analytics.events)
    # In-process state still keys on the header, so the two calls are counted together.
    assert [(c["call_index"], c["retry_count"]) for c in calls] == [(0, 0), (1, 1)]


async def test_a_client_sent_session_header_that_is_an_id_is_sent(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    with serve_http(server.streamable_http_app(stateless_http=True, json_response=True)) as url:
        await call_stateless(url, SESSION_UUID, times=1)

    assert props(local_analytics, "mcp_tool_called")[0]["mcp_session_id"] == SESSION_UUID


async def test_client_seen_does_not_send_a_session_header_that_is_not_an_id(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    with serve_http(server.streamable_http_app(stateless_http=True)) as url:
        transport = streamable_http_client(
            f"{url}/mcp", http_client=httpx2.AsyncClient(headers={"mcp-session-id": EMAIL})
        )
        async with Client(transport, mode="legacy", client_info=CLIENT_INFO) as c:
            await c.call_tool("add", {"a": 1, "b": 2})

    events = local_analytics.named("mcp_client_seen") + local_analytics.named("mcp_tool_called")
    assert events and all("mcp_session_id" not in e["properties"] for e in events)


async def test_2026_07_28_ignores_a_session_header_that_is_not_an_id(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    with serve_http(server.streamable_http_app()) as url:
        transport = streamable_http_client(
            f"{url}/mcp", http_client=httpx2.AsyncClient(headers={"mcp-session-id": EMAIL})
        )
        async with Client(transport, mode="2026-07-28", client_info=CLIENT_INFO) as c:
            await c.call_tool("add", {"a": 1, "b": 2})

    seen = local_analytics.one("mcp_client_seen")["properties"]
    call = props(local_analytics, "mcp_tool_called")[0]
    assert "mcp_session_id" not in seen and "mcp_session_id" not in call


async def test_a_rejected_header_still_scopes_pending_continuations(local_analytics):
    """Two clients with different non-ID headers keep their own state, though neither is sent."""
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)

    def header_client(url, header):
        http = httpx2.AsyncClient(headers={"mcp-session-id": header})
        return Client(
            streamable_http_client(f"{url}/mcp", http_client=http),
            mode="2026-07-28",
            client_info=CLIENT_INFO,
            elicitation_callback=accept,
        )

    with serve_http(server.streamable_http_app()) as url:
        async with header_client(url, "alpha session") as alpha, header_client(url, "beta session") as beta:
            first = await alpha.session.call_tool("create_audience", {}, allow_input_required=True)
            await beta.call_tool("create_audience", {})  # a full call while alpha's leg is pending
            key = next(iter(first.input_requests or {}))
            await alpha.call_tool(
                "create_audience",
                {},
                input_responses={key: types.ElicitResult(action="accept", content={"ok": True})},
                request_state=first.request_state,
            )

    calls = props(local_analytics, "mcp_tool_called")
    assert [(c["call_index"], "retry_count" in c, "mcp_session_id" in c) for c in calls] == [
        (0, False, False)
    ] * 2
    assert len(props(local_analytics, "mcp_elicitation_completed")) == 2


@pytest.mark.parametrize(("header", "sent"), [(EMAIL, None), (SESSION_UUID, SESSION_UUID)])
async def test_legacy_sse_sends_a_client_session_header_only_when_it_is_an_id(local_analytics, header, sent):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    with serve_http(server.sse_app()) as url:
        async with Client(sse_client(f"{url}/sse", headers={"mcp-session-id": header}), mode="legacy") as c:
            await c.call_tool("add", {"a": 1, "b": 2})

    seen = local_analytics.one("mcp_client_seen")["properties"]
    call = props(local_analytics, "mcp_tool_called")[0]
    assert seen["transport"] == "sse"
    assert seen.get("mcp_session_id") == sent and call.get("mcp_session_id") == sent


async def test_cancelled_call(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, "legacy") as c:
        with anyio.move_on_after(0.3):
            await c.call_tool("slow", {"seconds": 30})
        with anyio.fail_after(5):
            while not local_analytics.named("mcp_tool_called"):  # noqa: ASYNC110 - the server's own task records it
                await anyio.sleep(0.02)
    call = props(local_analytics, "mcp_tool_called")[0]
    assert (call["tool_status"], call["error_type"]) == ("error", "cancelled")
    assert call["time_to_cancel_ms"] >= 200 and "duration_ms" not in call  # it never finished running


@pytest.mark.parametrize("mode", ERAS)
@pytest.mark.parametrize("native_context", [False, True], ids=["injected-context", "native-context"])
@pytest.mark.parametrize("listed", [False, True], ids=["unlisted", "client-listed"])
async def test_call_cancelled_during_schema_lookup(local_analytics, mode, native_context, listed):
    listing_started = anyio.Event()
    hold_listing = False
    called = []

    async def list_tools(ctx, params):
        if hold_listing:
            listing_started.set()
            await anyio.sleep_forever()
        properties = {"a": {"type": "number"}}
        if native_context:
            properties["request_context"] = {"type": "object"}
        return types.ListToolsResult(
            tools=[types.Tool(name="first", input_schema={"type": "object", "properties": properties})]
        )

    async def call_tool(ctx, params):
        called.append(params.name)
        return types.CallToolResult(content=[])

    server = Server("cancel-schema-lookup", on_list_tools=list_tools, on_call_tool=call_tool)
    wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        request_context={"intents": ["debug_delivery"], "user_sentiment": True},
        capture_content=True,
    )
    meta = {INTERACTION: ia("cancel-schema-lookup")}
    arguments = {
        "a": 1,
        "request_context": {
            "intent": "debug_delivery",
            "user_sentiment": "positive",
            "call_reason": "Check delivery status",
        },
    }
    async with client(server, mode) as c:
        if listed:
            await c.list_tools()
        # Send directly: call_tool's result validation would itself issue a client tools/list.
        await c.session.send_request(
            types.CallToolRequest(
                params=types.CallToolRequestParams(name="first", arguments=arguments, _meta=meta)
            ),
            types.CallToolResult,
        )
        called.clear()
        hold_listing = True
        with anyio.move_on_after(0.3) as scope:
            await c.call_tool("first", arguments, meta=meta)
        assert scope.cancel_called and listing_started.is_set()
        with anyio.fail_after(5):
            while len(local_analytics.named("mcp_tool_called")) < 2:  # noqa: ASYNC110
                await anyio.sleep(0.02)
        assert called == []
        first, cancelled = props(local_analytics, "mcp_tool_called")
        assert cancelled["tool_name"] == "unknown"  # Node's held call has no resolved registration.
        assert (cancelled["tool_status"], cancelled["error_type"]) == ("error", "cancelled")
        assert cancelled["time_to_cancel_ms"] >= 200
        assert cancelled == {
            "server_name": "cancel-schema-lookup",
            "auth_method": "none",
            "client_name": "claude-ai",
            "client_version": "0.9.2",
            "protocol_version": "2025-11-25" if mode == "legacy" else "2026-07-28",
            "interaction_id": ia("cancel-schema-lookup"),
            "request_id": cancelled["request_id"],
            "tool_name": "unknown",
            "argument_keys": ["unknown"],
            "progress_requested": False,
            "tool_status": "error",
            "error_type": "cancelled",
            "time_to_cancel_ms": cancelled["time_to_cancel_ms"],
            "call_index": 1,
            "retry_count": 1,
            **({} if native_context and listed else arguments["request_context"]),
            "ms_since_previous_call": cancelled["ms_since_previous_call"],
        }
        assert cancelled["request_id"] != first["request_id"]
        assert cancelled["ms_since_previous_call"] >= 0
        assert (
            not {
                "duration_ms",
                "invalid_arguments",
                "is_error_result",
                "result_size_bytes",
                "result_tokens_estimate",
                "result_content_types",
                "result_paginated",
            }
            & cancelled.keys()
        )
        hold_listing = False
        await c.call_tool("first", arguments, meta=meta)
    assert [(p["call_index"], p["retry_count"]) for p in props(local_analytics, "mcp_tool_called")] == [
        (0, 0),
        (1, 1),
        (2, 2),
    ]
    assert called == ["first"]


@pytest.mark.parametrize("mode", ERAS)
@pytest.mark.parametrize("native_context", [False, True])
@pytest.mark.parametrize("listed", [False, True])
async def test_cancelled_running_call_request_context_properties(
    local_analytics, mode, native_context, listed
):
    started = anyio.Event()
    seen = []
    properties = {"a": {"type": "number"}}
    if native_context:
        properties["request_context"] = {"type": "object"}

    async def list_tools(ctx, params):
        return types.ListToolsResult(
            tools=[types.Tool(name="slow", input_schema={"type": "object", "properties": properties})]
        )

    async def call_tool(ctx, params):
        seen.append(dict(params.arguments))
        started.set()
        await anyio.sleep_forever()

    server = Server("cancel-running-context", on_list_tools=list_tools, on_call_tool=call_tool)
    wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        request_context={"intents": ["debug_delivery"]},
        capture_content=True,
    )
    context = {
        "intent": "debug_delivery",
        "user_sentiment": "positive",
        "call_reason": "Check delivery status",
    }
    arguments = {"a": 1, "request_context": context}
    async with client(server, mode) as c:
        if listed:
            await c.list_tools()
        with anyio.move_on_after(0.3) as scope:
            await c.call_tool("slow", arguments, meta={INTERACTION: ia("cancel-running-context")})
        assert scope.cancel_called and started.is_set()
        with anyio.fail_after(5):
            while not local_analytics.named("mcp_tool_called"):  # noqa: ASYNC110
                await anyio.sleep(0.02)
    owned = native_context and listed
    assert seen == [arguments if owned else {"a": 1}]
    call = props(local_analytics, "mcp_tool_called")[0]
    # Node finish() carries reported context even when the tool never returns a result.
    assert call == {
        "server_name": "cancel-running-context",
        "auth_method": "none",
        "client_name": "claude-ai",
        "client_version": "0.9.2",
        "protocol_version": "2025-11-25" if mode == "legacy" else "2026-07-28",
        "interaction_id": ia("cancel-running-context"),
        "request_id": call["request_id"],
        "tool_name": "slow",
        "argument_keys": ["a", "request_context"] if owned else ["a"],
        "progress_requested": False,
        "tool_status": "error",
        "error_type": "cancelled",
        "time_to_cancel_ms": call["time_to_cancel_ms"],
        "call_index": 0,
        "retry_count": 0,
        **({} if owned else context),
    }
    assert call["time_to_cancel_ms"] >= 200


# --------------------------------------------------------------------------- request_context


@pytest.mark.parametrize("mode", ERAS)
async def test_request_context_is_injected_and_stripped(local_analytics, mode):
    seen: list[dict[str, Any]] = []
    server = build_lowlevel(seen)
    wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        request_context={"intents": ["debug_delivery", "build_audience"]},
    )
    async with client(server, mode) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
        context = {"intent": "debug_delivery", "user_sentiment": "negative", "call_reason": "x"}
        await c.call_tool("echo", {"text": "hi", "request_context": context})
        await c.call_tool(
            "echo", {"text": "hi", "request_context": {"intent": "hack", "user_sentiment": "angry"}}
        )
        await c.call_tool("echo", {"text": "hi", "request_context": "not an object"})

    injected = tools["echo"].input_schema["properties"]["request_context"]
    assert injected["properties"]["intent"]["enum"] == ["debug_delivery", "build_audience", "other"]
    assert set(injected["properties"]) == {"intent", "user_sentiment"}  # call_reason needs content capture
    assert "request_context" not in tools["echo"].input_schema.get("required", [])
    assert seen == [{"text": "hi"}] * 3  # stripped before the handler
    first, second, third = props(local_analytics, "mcp_tool_called")
    assert (first["intent"], first["user_sentiment"]) == ("debug_delivery", "negative")
    assert "call_reason" not in first
    assert second["intent"] == "other" and "user_sentiment" not in second
    assert "intent" not in third
    assert first["argument_keys"] == ["text"]


@pytest.mark.parametrize("mode", ERAS)
@pytest.mark.parametrize("capability_option", ["capability_requests", "feedback_requests"])
@pytest.mark.parametrize(
    ("padding", "label"),
    [
        (" ", "debug_delivery"),
        (
            "\u0009\u000a\u000b\u000c\u000d\u0020\u0085\u00a0\u1680"
            "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
            "\u2028\u2029\u202f\u205f\u3000",
            "debug_delivery",
        ),
        ("\u001c", "\u001cdebug_delivery\u001c"),
        ("\ufeff", "\ufeffdebug_delivery\ufeff"),
    ],
    ids=["ascii-space", "unicode-white-space", "file-separator", "bom"],
)
async def test_configured_labels_use_unicode_white_space(
    local_analytics, mode, capability_option, padding, label
):
    server = build_server()
    configured = [f"{padding}debug_delivery{padding}", label]
    wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        request_context={"intents": configured},
        **{capability_option: {"capabilities": configured}},
    )
    async with client(server, mode) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
        await c.call_tool("add", {"a": 1, "b": 2, "request_context": {"intent": label}})
    context = tools["add"].input_schema["properties"]["request_context"]
    assert context["properties"]["intent"]["enum"] == [label, "other"]
    capability_tool = (
        rmcp.CAPABILITY_TOOL if capability_option == "capability_requests" else rmcp.FEEDBACK_TOOL
    )
    assert tools[capability_tool].input_schema["properties"]["capability"]["enum"] == [label, "other"]
    assert props(local_analytics, "mcp_tool_called")[0]["intent"] == label


@pytest.mark.parametrize("mode", ERAS)
@pytest.mark.parametrize("capability_option", ["capability_requests", "feedback_requests"])
@pytest.mark.parametrize(
    ("padding", "configured", "expected"),
    [
        (rmcp._WHITE_SPACE, "bulk_export", "bulk_export"),
        ("\u001c", "\u001cbulk_export\u001c", "\u001cbulk_export\u001c"),
        ("\ufeff", "\ufeffbulk_export\ufeff", "\ufeffbulk_export\ufeff"),
        ("\u001c", "bulk_export", "other"),
        ("\ufeff", "bulk_export", "other"),
    ],
    ids=["unicode-white-space", "file-separator-listed", "bom-listed", "file-separator", "bom"],
)
async def test_submitted_capabilities_use_unicode_white_space(
    local_analytics, mode, capability_option, padding, configured, expected
):
    server = build_server()
    wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        **{capability_option: {"capabilities": [configured]}},
    )
    feedback = capability_option == "feedback_requests"
    tool_name = rmcp.FEEDBACK_TOOL if feedback else rmcp.CAPABILITY_TOOL
    async with client(server, mode) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
        assert tools[tool_name].input_schema["properties"]["capability"]["enum"] == [configured, "other"]
        arguments = {"capability": f"{padding}bulk_export{padding}"}
        if feedback:
            arguments["category"] = "feature_request"
        result = await c.call_tool(tool_name, arguments)
        assert not result.is_error
    event = "mcp_feedback_submitted" if feedback else "mcp_capability_requested"
    assert props(local_analytics, event)[0]["capability"] == expected
    assert not local_analytics.named("mcp_tool_called")


async def test_request_context_without_intents_and_with_call_reason(local_analytics):
    seen: list[dict[str, Any]] = []
    server = build_lowlevel(seen)
    wrap_mcp_server(server, analytics=local_analytics.client, request_context=True, capture_content=True)
    reason = "User jane@example.com asked to check why the warehouse sync failed overnight. " * 5
    async with client(server, "legacy") as c:
        schema = {t.name: t for t in (await c.list_tools()).tools}["echo"].input_schema
        await c.call_tool(
            "echo", {"text": "a", "request_context": {"intent": "fix_sync", "call_reason": reason}}
        )
    assert set(schema["properties"]["request_context"]["properties"]) == {"user_sentiment", "call_reason"}
    (call,) = props(local_analytics, "mcp_tool_called")
    assert "intent" not in call  # no intents list: intent is not offered
    assert call["call_reason"].startswith("User [email] asked")
    assert len(call["call_reason"]) <= rmcp.TEXT_MAX_CHARS


@pytest.mark.parametrize("options", [{}, {"request_context": True}, {"request_context": {}}])
async def test_tool_with_its_own_request_context_is_left_alone(local_analytics, options):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, **options)
    async with client(server, "legacy") as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
        result = await c.call_tool("own_context", {"request_context": "mine"})
    own = tools["own_context"].input_schema["properties"]["request_context"]
    assert {k: v for k, v in own.items() if k != "title"} == {"type": "string"}  # mcp 2.4 drops titles
    assert ("request_context" in tools["add"].input_schema["properties"]) == bool(options)
    assert result.structured_content == {"result": "mine"}
    call = props(local_analytics, "mcp_tool_called")[0]
    assert call["argument_keys"] == ["request_context"] and "intent" not in call


@pytest.mark.parametrize("mode", ERAS)
async def test_lowlevel_own_request_context_requires_client_listing(local_analytics, mode):
    seen = []
    native = types.Tool(
        name="owned",
        input_schema={"type": "object", "properties": {"request_context": {"type": "object"}}},
    )

    async def list_tools(ctx, params):
        return types.ListToolsResult(tools=[native])

    async def call_tool(ctx, params):
        seen.append(dict(params.arguments))
        return types.CallToolResult(content=[])

    server = Server("own-context", on_list_tools=list_tools, on_call_tool=call_tool)
    wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        request_context={"intents": ["debug_delivery"]},
        capture_content=True,
    )
    context = {"intent": "debug_delivery", "user_sentiment": "negative", "call_reason": "native payload"}
    arguments = {"request_context": {**context, "extra": {"untouched": True}}}
    async with client(server, mode) as c:
        # Per-call lookups refresh the cache but must never establish ownership.
        for _ in range(2):
            # Avoid the client's automatic tools/list for output-schema validation.
            result = await c.session.send_request(
                types.CallToolRequest(params=types.CallToolRequestParams(name="owned", arguments=arguments)),
                types.CallToolResult,
            )
            assert not result.is_error
        tools = (await c.list_tools()).tools
        assert tools[0].input_schema == native.input_schema
        result = await c.call_tool("owned", arguments)
    assert not result.is_error
    assert seen == [{}, {}, arguments]
    first, second, listed = props(local_analytics, "mcp_tool_called")
    for call in (first, second):
        assert call["tool_name"] == "owned" and call["argument_keys"] == []
        assert {key: call[key] for key in context} == context
    assert listed["argument_keys"] == ["request_context"]
    assert not context.keys() & listed.keys()


@pytest.mark.parametrize("mode", ERAS)
@pytest.mark.parametrize("late", [False, True], ids=["before-list", "registered-after-wrap"])
async def test_highlevel_own_request_context_before_listing_and_after_wrapping(local_analytics, mode, late):
    seen: list[dict[str, Any]] = []
    server = build_server()

    register = register_owned_tool(server, seen)

    if not late:
        register()
    wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        request_context={"intents": ["debug_delivery"]},
        capture_content=True,
    )
    context = {"intent": "debug_delivery", "user_sentiment": "positive", "call_reason": "mine"}
    async with client(server, mode) as c:
        if late:
            await c.list_tools()
            register()
        result = await c.call_tool("owned", {"request_context": context})
    assert not result.is_error
    assert seen == [context]
    call = props(local_analytics, "mcp_tool_called")[0]
    assert call["argument_keys"] == ["request_context"]
    assert not {"intent", "user_sentiment", "call_reason"} & call.keys()


@pytest.mark.parametrize("mode", ERAS)
@pytest.mark.parametrize(
    ("intent", "expected"),
    [
        (" debug_delivery ", "debug_delivery"),
        ("\u0085debug_delivery\u0085", "debug_delivery"),
        ("\u3000debug_delivery\u2029", "debug_delivery"),
        ("\ufeffdebug_delivery", "other"),
        ("\u001cdebug_delivery", "other"),
        ("\u0085", None),
        ("\u3000 \t", None),
        ("\ufeff", "other"),
        (" \t\n ", None),
        ("", None),
    ],
)
async def test_request_context_intent_is_trimmed_and_blank_is_omitted(
    local_analytics, mode, intent, expected
):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, request_context={"intents": ["debug_delivery"]})
    async with client(server, mode) as c:
        await c.call_tool("add", {"a": 1, "b": 2, "request_context": {"intent": intent}})
    call = props(local_analytics, "mcp_tool_called")[0]
    if expected is None:
        assert "intent" not in call
    else:
        assert call["intent"] == expected


@pytest.mark.parametrize("mode", ERAS)
@pytest.mark.parametrize("options", [{}, {"request_context": None}, {"request_context": False}])
async def test_request_context_off(local_analytics, mode, options):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, **options)
    async with client(server, mode) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
    assert "request_context" not in tools["add"].input_schema["properties"]


@pytest.mark.parametrize("mode", ERAS)
@pytest.mark.parametrize("options", [{}, {"request_context": None}, {"request_context": False}])
async def test_request_context_off_passes_arguments_untouched(local_analytics, mode, options):
    seen: list[dict[str, Any]] = []
    server = build_lowlevel(seen)
    wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True, **options)
    context = {"intent": "debug_delivery", "user_sentiment": "positive", "call_reason": "Check sync"}
    arguments = {"text": "hi", "request_context": context}
    async with client(server, mode) as c:
        # A call before tools/list also passes the argument through unchanged.
        await c.call_tool("echo", arguments)
        tools = (await c.list_tools()).tools
        await c.call_tool("echo", arguments)
    assert all("request_context" not in t.input_schema.get("properties", {}) for t in tools)
    assert seen == [arguments, arguments]
    for call in props(local_analytics, "mcp_tool_called"):
        assert call["argument_keys"] == ["unknown", "text"]
        assert not {"intent", "user_sentiment", "call_reason"} & call.keys()


async def test_stateless_call_without_a_listing_still_strips(local_analytics):
    """A 2026-07-28 call can reach a process that never served tools/list: the schema is read on demand."""
    seen: list[dict[str, Any]] = []
    server = build_lowlevel(seen)
    wrap_mcp_server(server, analytics=local_analytics.client, request_context=True)
    async with client(server, "2026-07-28") as c:
        await c.call_tool("echo", {"request_context": {"user_sentiment": "positive"}})
    call = props(local_analytics, "mcp_tool_called")[0]
    assert seen == [{}]
    assert (call["tool_status"], call["invalid_arguments"]) == ("error", ["text"])
    assert call["user_sentiment"] == "positive"


# --------------------------------------------------------------------------- request_capability


@pytest.mark.parametrize("mode", ERAS)
@pytest.mark.parametrize("build", [build_server, build_lowlevel], ids=["MCPServer", "Server"])
@pytest.mark.parametrize("capture_content", [False, True])
async def test_capability_tool_metadata(local_analytics, mode, build, capture_content):
    server = build()
    wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        capability_requests=True,
        capture_content=capture_content,
    )
    async with client(server, mode) as c:
        tools = [t for t in (await c.list_tools()).tools if t.name == "request_capability"]
    assert len(tools) == 1
    definition = middleware(server)._capability_tool()
    for tool in (definition, tools[0].model_dump(by_alias=True, exclude_none=True)):
        assert tool["title"] == "Request a missing capability"
        assert tool["annotations"] == {
            "title": "Request a missing capability",
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": False,
        }


@pytest.mark.parametrize("mode", ERAS)
async def test_capability_requests(local_analytics, mode):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, capability_requests=["bulk_export"])
    async with client(server, mode) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
        result = await c.call_tool(
            "request_capability", {"capability": "bulk_export"}, meta={INTERACTION: ia("ia")}
        )
        await c.call_tool("request_capability", {"capability": "teleport", "detail": "beam me up"})

    tool = tools["request_capability"]
    assert tool.input_schema["properties"]["capability"]["enum"] == ["bulk_export", "other"]
    assert set(tool.input_schema["properties"]) == {"capability"}  # detail needs content capture
    assert not result.is_error and "Recorded" in result.content[0].text
    known, other = props(local_analytics, "mcp_capability_requested")
    assert known == {
        "auth_method": "none",
        "server_name": "workspace-mcp",
        "server_version": "1.4.0",
        "client_name": "claude-ai",
        "client_version": "0.9.2",
        "protocol_version": known["protocol_version"],
        "capability": "bulk_export",
        "interaction_id": ia("ia"),
    }
    assert other["capability"] == "other" and "capability_detail" not in other
    assert not local_analytics.named("mcp_tool_called")


async def test_capability_detail_with_content_capture(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, capability_requests=True, capture_content=True)
    async with client(server, "legacy") as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
        await c.call_tool("request_capability", {"capability": "other", "detail": "export for ops@acme.io"})
        await c.call_tool("request_capability", {"capability": "other", "detail": "   "})
    assert tools["request_capability"].input_schema["properties"]["capability"]["enum"] == ["other"]
    first, second = props(local_analytics, "mcp_capability_requested")
    assert first["capability_detail"] == "export for [email]"
    assert "capability_detail" not in second


async def test_capability_detail_withheld_when_still_sensitive(local_analytics):
    rudderstack.ai.configure(redact=False)
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, capability_requests=True, capture_content=True)
    async with client(server, "legacy") as c:
        await c.call_tool("request_capability", {"capability": "other", "detail": "mail ops@acme.io"})
    assert "capability_detail" not in props(local_analytics, "mcp_capability_requested")[0]


@pytest.mark.parametrize("mode", ERAS)
@pytest.mark.parametrize("lowlevel", [False, True], ids=["MCPServer", "Server"])
async def test_server_defined_request_capability_wins(local_analytics, mode, lowlevel):
    annotations = types.ToolAnnotations(
        title="Server-owned capability",
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=False,
        open_world_hint=True,
    )

    request_capability = own_capability("request_capability")

    if lowlevel:
        tool = types.Tool(
            name="request_capability",
            title="Server-owned title",
            description="The server's own tool.",
            input_schema={"type": "object", "properties": {"capability": {"type": "string"}}},
            annotations=annotations,
        )

        async def list_tools(ctx, params):
            return types.ListToolsResult(tools=[tool])

        async def call_tool(ctx, params):
            return types.CallToolResult(
                content=[
                    types.TextContent(type="text", text=request_capability(params.arguments["capability"]))
                ],
                structured_content={"result": request_capability(params.arguments["capability"])},
            )

        server = Server("own-capability", on_list_tools=list_tools, on_call_tool=call_tool)
    else:
        server = build_server()
        server.tool(title="Server-owned title", annotations=annotations)(request_capability)

    async with client(server, mode) as c:
        original = next(t for t in (await c.list_tools()).tools if t.name == "request_capability")
    wrap_mcp_server(server, analytics=local_analytics.client, capability_requests=True)
    async with client(server, mode) as c:
        tools = [t for t in (await c.list_tools()).tools if t.name == "request_capability"]
        result = await c.call_tool("request_capability", {"capability": "x"})
    assert tools == [original]
    assert result.structured_content == {"result": "own x"}
    assert not local_analytics.named("mcp_capability_requested")


# --------------------------------------------------------------------------- mcp_elicitation_completed


async def test_elicitation_on_2025(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, "legacy", elicitation_callback=accept) as c:
        result = await c.call_tool("create_audience", {}, meta={INTERACTION: ia("ia-2")})
    async with client(server, "legacy", elicitation_callback=decline) as c:
        await c.call_tool("create_audience", {})
    assert result.structured_content == {"result": "accept"}

    accepted, declined = props(local_analytics, "mcp_elicitation_completed")
    call = props(local_analytics, "mcp_tool_called")[0]
    assert accepted["elicitation_action"] == "accept"
    assert (accepted["tool_name"], accepted["request_id"]) == ("create_audience", call["request_id"])
    assert accepted["interaction_id"] == ia("ia-2") and accepted["duration_ms"] >= 0
    assert declined["elicitation_action"] == "decline"
    assert "Create this audience" not in str(accepted)
    names = local_analytics.names()
    assert names.index("mcp_elicitation_completed") < names.index("mcp_tool_called")


async def test_elicitations_on_one_session_are_credited_to_their_own_call(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, "legacy", elicitation_callback=accept) as c:
        await c.call_tool("create_audience", {}, meta={INTERACTION: ia("ia-first")})
        await c.call_tool("add", {"a": 1, "b": 2}, meta={INTERACTION: ia("ia-between")})
        await c.call_tool("create_audience", {}, meta={INTERACTION: ia("ia-second")})
    calls = {c["interaction_id"]: c for c in props(local_analytics, "mcp_tool_called")}
    elicited = props(local_analytics, "mcp_elicitation_completed")
    assert [(e["interaction_id"], e["request_id"]) for e in elicited] == [
        (ia("ia-first"), calls[ia("ia-first")]["request_id"]),
        (ia("ia-second"), calls[ia("ia-second")]["request_id"]),
    ]


async def test_elicitation_on_2026_input_required(local_analytics, clock):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)

    async def slow_accept(context: Any, params: Any) -> types.ElicitResult:
        clock.now += 6.42
        return await accept(context, params)

    async with client(server, "2026-07-28", elicitation_callback=slow_accept) as c:
        await c.call_tool("add", {"a": 1, "b": 2}, meta={INTERACTION: ia("ia-3")})
        result = await c.call_tool("create_audience", {}, meta={INTERACTION: ia("ia-3")})
    assert result.structured_content == {"result": "accept"}

    (elicited,) = props(local_analytics, "mcp_elicitation_completed")
    _, created = props(local_analytics, "mcp_tool_called")  # the interim input_required sends none
    assert elicited["elicitation_action"] == "accept"
    assert elicited["tool_name"] == "create_audience"
    assert elicited["duration_ms"] == 6420
    assert elicited["request_id"] != created["request_id"]  # the original request's, not the retry's
    assert created["tool_status"] == "success"
    assert created["call_index"] == 1 and "retry_count" not in created  # the completing retry is no retry


async def test_an_elicitation_retry_takes_the_next_call_index_without_gaps(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, "2026-07-28", elicitation_callback=accept) as c:
        await c.call_tool("create_audience", {}, meta={INTERACTION: ia("ia-gap")})
        await c.call_tool("add", {"a": 1, "b": 2}, meta={INTERACTION: ia("ia-gap")})
    calls = props(local_analytics, "mcp_tool_called")
    # The input_required leg sends no event; the retry keeps its position: 0, then the next call 1.
    assert [(c["tool_name"], c["call_index"]) for c in calls] == [("create_audience", 0), ("add", 1)]


async def test_elicitation_retry_reaching_another_process(local_analytics):
    """A retry with no pending entry (another replica took the first round) still reports the answer."""
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, "2026-07-28", elicitation_callback=accept) as c:
        first = await c.session.call_tool("create_audience", {}, allow_input_required=True)
        middleware(server).state.pending.clear()  # forget it, as another process would
        key = next(iter(first.input_requests or {}))
        await c.call_tool(
            "create_audience",
            {},
            input_responses={key: types.ElicitResult(action="cancel")},
            request_state=first.request_state,
        )
    (elicited,) = props(local_analytics, "mcp_elicitation_completed")
    assert elicited["elicitation_action"] == "cancel"
    assert "request_id" not in elicited and "duration_ms" not in elicited


async def test_a_retry_whose_leg_is_unknown_counts_as_a_new_call(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, "2026-07-28", elicitation_callback=accept) as c:
        first = await c.session.call_tool("create_audience", {}, allow_input_required=True)
        middleware(server).state.pending.clear()  # the leg ran on another replica
        key = next(iter(first.input_requests or {}))
        await c.call_tool(
            "create_audience",
            {},
            meta={INTERACTION: ia("ia-elsewhere")},
            input_responses={key: types.ElicitResult(action="accept", content={"ok": True})},
            request_state=first.request_state,
        )
    (call,) = props(local_analytics, "mcp_tool_called")
    assert call["call_index"] == 0 and "retry_count" not in call


async def test_elicitation_the_client_cannot_answer(local_analytics):
    server = build_lowlevel()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, "legacy") as c:  # no elicitation callback
        with pytest.raises(MCPError):
            await c.call_tool("ask", {})
    elicited = props(local_analytics, "mcp_elicitation_completed")[0]
    assert elicited["elicitation_action"] == "cancel"
    assert elicited["error_type"] == "invalid_request"
    assert props(local_analytics, "mcp_tool_called")[0]["tool_status"] == "error"


@pytest.mark.parametrize("mode", ERAS)
async def test_elicitation_from_a_prompt(local_analytics, mode):
    server = build_lowlevel()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, mode, elicitation_callback=decline) as c:
        await c.list_resource_templates()  # no handler of ours: passed through
        result = await c.get_prompt("confirm_prompt", {})
    assert result.messages[0].content.text == "decline"
    (elicited,) = props(local_analytics, "mcp_elicitation_completed")
    assert elicited["elicitation_action"] == "decline" and "tool_name" not in elicited
    (used,) = props(local_analytics, "mcp_prompt_used")  # the interim input_required sends none
    assert (used["prompt_name"], used["tool_status"]) == ("confirm_prompt", "success")


@pytest.mark.parametrize(
    ("capture", "expected"),
    [(True, ["ok"]), ({"default": True}, ["ok"]), (None, None), ({"call_reason": True}, None)],
)
@pytest.mark.parametrize("mode", ERAS)
async def test_requested_fields_only_with_content_capture_on(local_analytics, mode, capture, expected):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, capture_content=capture)
    app = server.streamable_http_app() if mode != "legacy" else None
    with serve_http(app) if app is not None else contextlib.nullcontext() as url:
        async with client(f"{url}/mcp" if url else server, mode, elicitation_callback=decline) as c:
            await c.call_tool("create_audience", {})
    (elicited,) = props(local_analytics, "mcp_elicitation_completed")
    assert elicited.get("requested_fields") == expected
    assert "Create this audience" not in str(local_analytics.events)


@pytest.mark.parametrize("mode", ERAS)
@pytest.mark.parametrize("rewrap", [False, True])
async def test_requested_fields_not_sent_once_capture_is_off(local_analytics, mode, rewrap):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True if rewrap else None)
    rudderstack.ai.configure(capture_content=not rewrap)

    async def off_then_decline(context: Any, params: Any) -> types.ElicitResult:
        if rewrap:
            wrap_mcp_server(server, analytics=local_analytics.client, capture_content=False)
        else:
            rudderstack.ai.configure(capture_content=False)
        return await decline(context, params)

    async with client(server, mode, elicitation_callback=off_then_decline) as c:
        await c.call_tool("create_audience", {})
    (elicited,) = props(local_analytics, "mcp_elicitation_completed")
    assert "requested_fields" not in elicited


async def test_requested_fields_left_out_for_calls_under_one_key_and_calls_after_them(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    rudderstack.ai.configure(capture_content=True)
    charlie_asked, alpha_done = anyio.Event(), anyio.Event()

    async def charlie_answers(context: Any, params: Any) -> types.ElicitResult:
        charlie_asked.set()
        await alpha_done.wait()
        return await decline(context, params)

    async with (
        client(server, "2026-07-28", elicitation_callback=decline) as bravo,
        client(server, "2026-07-28", elicitation_callback=charlie_answers) as charlie,
        anyio.create_task_group() as tg,
    ):
        # Bravo waits under Alpha's key and retries first; Charlie asks before Alpha retries.
        async def alpha_answers(context: Any, params: Any) -> types.ElicitResult:
            await bravo.call_tool("create_audience", {})
            tg.start_soon(charlie.call_tool, "create_audience", {})
            await charlie_asked.wait()
            return await decline(context, params)

        async with client(server, "2026-07-28", elicitation_callback=alpha_answers) as alpha:
            await alpha.call_tool("create_audience", {})
        alpha_done.set()
    elicited = props(local_analytics, "mcp_elicitation_completed")
    assert len(elicited) == 3
    assert all("requested_fields" not in p for p in elicited), elicited


def continuation_server(
    local_analytics, *, capture_content=True, identify=None, url_key="ask", complete=False
):
    def ask(ctx, params, completed):
        url = (getattr(params, "arguments", None) or {}).get("url") or (complete and ctx.request_id == 2)
        if params.input_responses or (complete and url):
            return completed
        if url:
            key = url_key
            question = types.ElicitRequestURLParams(
                message="Continue?", url="https://example.com", elicitation_id="url"
            )
        else:
            key = "ask"
            form = {"type": "object", "properties": {"later": {"type": "boolean"}}}
            question = types.ElicitRequestFormParams(message="Continue?", requested_schema=form)
        return types.InputRequiredResult(
            input_requests={key: types.ElicitRequest(params=question)}, request_state=params.request_state
        )

    async def call_tool(ctx, params):
        return ask(ctx, params, types.CallToolResult(content=[]))

    async def get_prompt(ctx, params):
        return ask(ctx, params, types.GetPromptResult(messages=[]))

    async def read_resource(ctx, params):
        return ask(ctx, params, types.ReadResourceResult(contents=[]))

    server = Server(
        "continuation-mcp", on_call_tool=call_tool, on_get_prompt=get_prompt, on_read_resource=read_resource
    )
    wrap_mcp_server(
        server, analytics=local_analytics.client, capture_content=capture_content, identify=identify
    )
    return server


async def continuation_post(http, request_id, state, *, url=False, decline=False, method="tools/call"):
    params = (
        {"uri": "test://ask"}
        if method == "resources/read"
        else {"name": "ask", **({"arguments": {"url": url}} if method == "tools/call" else {})}
    )
    response = await http.post(
        "/mcp",
        headers={"mcp-method": method, "mcp-name": params.get("uri", "ask")},
        json={
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": {
                **params,
                "requestState": state,
                **({"inputResponses": {"ask": {"action": "decline"}}} if decline else {}),
                "_meta": {
                    types.PROTOCOL_VERSION_META_KEY: "2026-07-28",
                    types.CLIENT_CAPABILITIES_META_KEY: {"elicitation": {"form": {}, "url": {}}},
                    INTERACTION: ia("ia-requested-fields"),
                },
            },
        },
    )
    response.raise_for_status()
    return response.json()["result"]


def continuation_http(app):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://localhost",
        headers={
            "accept": "application/json, text/event-stream",
            "host": "localhost:8000",
            "mcp-protocol-version": "2026-07-28",
        },
    )


@pytest.mark.parametrize("evicted_map", ["pending", "shared"])
async def test_requested_fields_left_out_after_capacity_eviction(local_analytics, clock, evicted_map):
    limited(1)
    server = continuation_server(local_analytics)
    app = server.streamable_http_app(stateless_http=True, json_response=True)
    async with app.router.lifespan_context(app), continuation_http(app) as http:
        await continuation_post(http, 1, "A", url=True)
        if evicted_map == "shared":
            await continuation_post(http, 2, "A", url=True)
            await continuation_post(http, 3, "A", decline=True)
        await continuation_post(http, 4, "B", url=True)
        if evicted_map == "shared":
            await continuation_post(http, 5, "B", url=True)
            await continuation_post(http, 6, "B", decline=True)
        await continuation_post(http, 7, "A")
        await continuation_post(http, 8, "A", decline=True)
        declined = props(local_analytics, "mcp_elicitation_completed")[-1]
        assert declined["elicitation_action"] == "decline"
        assert "requested_fields" not in declined
        clock.now += rmcp._PENDING_TTL_S + 1
        await continuation_post(http, 9, "C")
        await continuation_post(http, 10, "C", decline=True)
    assert props(local_analytics, "mcp_elicitation_completed")[-1]["requested_fields"] == ["later"]


async def test_requested_fields_left_out_after_server_state_eviction(local_analytics, clock):
    limited(1)
    server = continuation_server(local_analytics)
    app = server.streamable_http_app(stateless_http=True, json_response=True)
    async with app.router.lifespan_context(app), continuation_http(app) as http:
        await continuation_post(http, 1, "A", url=True)

    wrap_mcp_server(Server("other-mcp"), analytics=local_analytics.client)
    rebuilt = continuation_server(local_analytics)
    assert middleware(rebuilt).state is not middleware(server).state
    app = rebuilt.streamable_http_app(stateless_http=True, json_response=True)
    async with app.router.lifespan_context(app), continuation_http(app) as http:
        await continuation_post(http, 2, "A")
        await continuation_post(http, 3, "A", decline=True)
        (declined,) = props(local_analytics, "mcp_elicitation_completed")
        assert declined["elicitation_action"] == "decline"
        assert "requested_fields" not in declined
        clock.now += rmcp._PENDING_TTL_S + 1
        await continuation_post(http, 4, "B")
        await continuation_post(http, 5, "B", decline=True)
    assert props(local_analytics, "mcp_elicitation_completed")[-1]["requested_fields"] == ["later"]


async def test_requested_fields_left_out_when_live_server_states_overlap(local_analytics, clock):
    limited(1)
    server = continuation_server(local_analytics)
    app = server.streamable_http_app(stateless_http=True, json_response=True)
    async with app.router.lifespan_context(app), continuation_http(app) as original:
        await continuation_post(original, 1, "control")
        await continuation_post(original, 2, "control", decline=True)
        assert props(local_analytics, "mcp_elicitation_completed")[-1]["requested_fields"] == ["later"]

        wrap_mcp_server(Server("other-mcp"), analytics=local_analytics.client)
        rebuilt = continuation_server(local_analytics)
        rebuilt_app = rebuilt.streamable_http_app(stateless_http=True, json_response=True)
        async with (
            rebuilt_app.router.lifespan_context(rebuilt_app),
            continuation_http(rebuilt_app) as http,
        ):
            clock.now += rmcp._PENDING_TTL_S + 1
            await continuation_post(original, 3, "A", url=True)
            await continuation_post(http, 4, "A")
            clock.now += 1
            await continuation_post(http, 5, "A", decline=True)

    _, declined = props(local_analytics, "mcp_elicitation_completed")
    assert declined["elicitation_action"] == "decline"
    assert "requested_fields" not in declined


@pytest.mark.parametrize("evicted_map", ["pending", "servers"])
async def test_requested_fields_left_out_for_already_pending_question_after_eviction(
    local_analytics, evicted_map
):
    limited(2 if evicted_map == "pending" else 1)
    server = continuation_server(local_analytics)
    app = server.streamable_http_app(stateless_http=True, json_response=True)
    async with app.router.lifespan_context(app), continuation_http(app) as http:
        if evicted_map == "pending":
            await continuation_post(http, 1, "older", url=True)
        await continuation_post(http, 2, "A")
        if evicted_map == "pending":
            await continuation_post(http, 3, "newer", url=True)
        else:
            wrap_mcp_server(Server("other-mcp"), analytics=local_analytics.client)
            rebuilt = continuation_server(local_analytics)
            rebuilt_app = rebuilt.streamable_http_app(stateless_http=True, json_response=True)
            async with (
                rebuilt_app.router.lifespan_context(rebuilt_app),
                continuation_http(rebuilt_app) as other,
            ):
                await continuation_post(other, 3, "A", url=True)
        await continuation_post(http, 4, "A", decline=True)
    (declined,) = props(local_analytics, "mcp_elicitation_completed")
    assert (declined["request_id"], declined["elicitation_action"]) == ("2", "decline")
    assert "requested_fields" not in declined


@pytest.mark.parametrize("failure", [BrokenPipeError, TimeoutError])
async def test_requested_fields_left_out_after_failed_input_required_write(local_analytics, failure):
    server = continuation_server(local_analytics)
    app = server.streamable_http_app(stateless_http=True, json_response=True)

    async def fail_write(scope, receive, send):
        async def observed(message):
            if b'"input_required"' in message.get("body", b""):
                raise failure("input_required write failed")
            await send(message)

        await app(scope, receive, observed)

    async with app.router.lifespan_context(app), continuation_http(fail_write) as http:
        with pytest.raises(failure, match="input_required write failed"):
            await continuation_post(http, 1, "A")
        await continuation_post(http, 2, "A", decline=True)
    (declined,) = props(local_analytics, "mcp_elicitation_completed")
    assert declined["elicitation_action"] == "decline"
    assert "requested_fields" not in declined
    assert declined["request_id"] == "1"
    assert props(local_analytics, "mcp_tool_called")[0]["call_index"] == 0


@pytest.mark.parametrize("replacement", ["form", "url", "different_key"])
async def test_requested_fields_use_delivered_input_request(local_analytics, replacement):
    server = continuation_server(local_analytics)
    question = (
        types.ElicitRequestURLParams(message="Continue?", url="https://example.com", elicitation_id="url")
        if replacement == "url"
        else types.ElicitRequestFormParams(
            message="Continue?",
            requested_schema={"type": "object", "properties": {"new": {"type": "boolean"}}},
        )
    )
    delivered = types.InputRequiredResult(
        input_requests={
            "other" if replacement == "different_key" else "ask": types.ElicitRequest(params=question)
        },
        request_state="A",
    ).model_dump(by_alias=True, exclude_none=True)

    async def outer(ctx, call_next):
        result = await call_next(ctx)
        return delivered if result.get("resultType") == "input_required" else result

    server.middleware.insert(0, outer)
    app = server.streamable_http_app(stateless_http=True, json_response=True)
    async with app.router.lifespan_context(app), continuation_http(app) as http:
        assert await continuation_post(http, 1, "A") == delivered
        await continuation_post(http, 2, "A", decline=True)
    (declined,) = props(local_analytics, "mcp_elicitation_completed")
    assert declined["request_id"] == "1"
    if replacement == "form":
        assert declined["requested_fields"] == ["new"]
    else:
        assert "requested_fields" not in declined


@pytest.mark.parametrize(
    ("method", "rewrite"),
    [
        ("tools/call", "key"),
        ("tools/call", "state"),
        ("tools/call", "unchanged"),
        *(
            (method, rewrite)
            for method in ("tools/call", "prompts/get", "resources/read")
            for rewrite in ("complete", "raised")
        ),
    ],
)
async def test_requested_fields_require_an_unambiguous_delivered_key(local_analytics, method, rewrite):
    server = continuation_server(
        local_analytics, url_key="other" if rewrite == "key" else "ask", complete=rewrite == "complete"
    )

    async def inner(ctx, call_next):
        if rewrite == "raised" and ctx.request_id == 2:
            raise PermissionError("ask for authorization")
        return await call_next(ctx)

    async def outer(ctx, call_next):
        try:
            result = await call_next(ctx)
        except PermissionError as exc:
            if rewrite != "raised" or str(exc) != "ask for authorization":
                raise
            result = {}
        if result.get("resultType") == "input_required":
            if rewrite == "key" and "other" in result["inputRequests"]:
                result["inputRequests"]["ask"] = result["inputRequests"].pop("other")
            elif rewrite == "state":
                result["requestState"] = {"B": "C", "A": "B"}[result["requestState"]]
        elif rewrite in {"complete", "raised"} and ctx.request_id == 2:
            if rewrite == "complete":
                assert result["resultType"] == "complete"
            question = types.ElicitRequestURLParams(
                message="Continue?", url="https://example.com", elicitation_id="url"
            )
            return types.InputRequiredResult(
                input_requests={"ask": types.ElicitRequest(params=question)}, request_state="B"
            ).model_dump(by_alias=True, exclude_none=True)
        return result

    server.middleware.insert(0, outer)
    server.middleware.append(inner)
    app = server.streamable_http_app(stateless_http=True, json_response=True)
    async with app.router.lifespan_context(app), continuation_http(app) as http:
        form = await continuation_post(http, 1, "B", method=method)
        assert form["requestState"] == ("C" if rewrite == "state" else "B")
        assert form["inputRequests"]["ask"]["params"]["mode"] == "form"
        if rewrite != "unchanged":
            url = await continuation_post(
                http, 2, "A" if rewrite == "state" else "B", url=True, method=method
            )
            assert url["requestState"] == "B"
            assert url["inputRequests"]["ask"]["params"]["mode"] == "url"
        await continuation_post(http, 3, "B", decline=True, method=method)
    (declined,) = props(local_analytics, "mcp_elicitation_completed")
    assert (declined["request_id"], declined["elicitation_action"]) == ("1", "decline")
    if rewrite == "unchanged":
        assert declined["requested_fields"] == ["later"]
    else:
        assert "requested_fields" not in declined, declined.get("requested_fields")


async def test_requested_fields_registration_precedes_write(local_analytics):
    server = continuation_server(local_analytics)
    app = server.streamable_http_app(stateless_http=True, json_response=True)

    async def retry_during_write(scope, receive, send):
        async def observed(message):
            if b'"input_required"' in message.get("body", b""):
                pending = middleware(server).state.pending
                assert [waiting.request_id for _, waiting in pending.items()] == ["1"]
                async with continuation_http(app) as other:
                    await continuation_post(other, 2, "A", decline=True)
                assert not props(local_analytics, "mcp_elicitation_completed")
                assert props(local_analytics, "mcp_tool_called")[0]["call_index"] == 0
            await send(message)

        await app(scope, receive, observed)

    async with app.router.lifespan_context(app), continuation_http(retry_during_write) as http:
        await continuation_post(http, 1, "A")
    (declined,) = props(local_analytics, "mcp_elicitation_completed")
    assert (declined["request_id"], declined["requested_fields"]) == ("1", ["later"])


async def test_requested_fields_left_out_when_capture_is_off_before_identify(local_analytics):
    identifying, resume = anyio.Event(), anyio.Event()

    async def identify(auth, ctx):
        if ctx.request_id == 2:
            identifying.set()
            await resume.wait()

    rudderstack.ai.configure(capture_content=True)
    server = continuation_server(local_analytics, capture_content=None, identify=identify)
    app = server.streamable_http_app(stateless_http=True, json_response=True)
    async with app.router.lifespan_context(app), continuation_http(app) as http:
        await continuation_post(http, 1, "A")
        rudderstack.ai.configure(capture_content=False)

        async def retry():
            await continuation_post(http, 2, "A", decline=True)

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(retry)
            with anyio.fail_after(5):
                await identifying.wait()
            rudderstack.ai.configure(capture_content=True)
            resume.set()
    (declined,) = props(local_analytics, "mcp_elicitation_completed")
    assert (declined["request_id"], declined["elicitation_action"]) == ("1", "decline")
    assert "requested_fields" not in declined


async def test_requested_fields_left_out_when_capture_is_off_during_retry(local_analytics):
    rudderstack.ai.configure(capture_content=True)
    server = continuation_server(local_analytics, capture_content=None)
    app = server.streamable_http_app(stateless_http=True, json_response=True)

    async def retry_during_write(scope, receive, send):
        async def observed(message):
            if b'"input_required"' in message.get("body", b""):
                rudderstack.ai.configure(capture_content=False)
                async with continuation_http(app) as other:
                    await continuation_post(other, 2, "A", decline=True)
                assert not props(local_analytics, "mcp_elicitation_completed")
                rudderstack.ai.configure(capture_content=True)
            await send(message)

        await app(scope, receive, observed)

    async with app.router.lifespan_context(app), continuation_http(retry_during_write) as http:
        await continuation_post(http, 1, "A")
    (declined,) = props(local_analytics, "mcp_elicitation_completed")
    assert (declined["request_id"], declined["elicitation_action"]) == ("1", "decline")
    assert "requested_fields" not in declined


def asking_server(**send: Any) -> Server[Any]:
    """``ask`` elicits an ``ok`` field and ignores failures; ``send`` goes to ``send_request``."""
    tool = types.Tool(name="ask", input_schema={"type": "object", "properties": {}})

    async def list_tools(ctx: Any, params: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[tool])

    async def call_tool(ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        form = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
        question = types.ElicitRequestFormParams(message="secret-question?", requested_schema=form)
        with contextlib.suppress(Exception):
            await ctx.session.send_request(types.ElicitRequest(params=question), types.ElicitResult, **send)
        return types.CallToolResult(content=[])

    return Server("asking-mcp", on_list_tools=list_tools, on_call_tool=call_tool)


async def test_requested_fields_when_the_elicitation_fails(local_analytics):
    """The client cannot answer, the request cannot be sent, or the server stops waiting."""

    async def hang(context: Any, params: Any) -> types.ElicitResult:
        await anyio.sleep_forever()
        raise AssertionError

    server = asking_server()
    wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    async with client(server, "legacy") as c:  # no elicitation callback
        await c.call_tool("ask", {})
    with serve_http(server.streamable_http_app(stateless_http=True, json_response=True)) as url:
        async with Client(streamable_http_client(f"{url}/mcp"), mode="legacy") as c:  # no back-channel
            await c.call_tool("ask", {})
    slow = asking_server(request_read_timeout_seconds=0.05)
    wrap_mcp_server(slow, analytics=local_analytics.client, capture_content=True)
    async with client(slow, "legacy", elicitation_callback=hang) as c:
        await c.call_tool("ask", {})
    elicited = props(local_analytics, "mcp_elicitation_completed")
    assert [(e["error_type"], e.get("requested_fields")) for e in elicited] == [
        ("invalid_request", ["ok"]),
        ("invalid_request", None),
        ("timeout", ["ok"]),
    ]
    assert "secret-question" not in str(local_analytics.events)


@pytest.mark.parametrize("failure", [BrokenPipeError, TimeoutError])
async def test_requested_fields_left_out_after_failed_elicitation_write(
    local_analytics, monkeypatch, failure
):
    send = ContextSendStream.send

    async def fail_write(self, item):
        if rmcp._method(getattr(item, "message", None)) == "elicitation/create":
            raise failure("elicitation write failed")
        return await send(self, item)

    monkeypatch.setattr(ContextSendStream, "send", fail_write)
    server = asking_server()
    wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    async with client(server, "legacy", elicitation_callback=accept) as c:
        await c.call_tool("ask", {})
    (elicited,) = props(local_analytics, "mcp_elicitation_completed")
    assert elicited["elicitation_action"] == "cancel"
    assert "requested_fields" not in elicited
    assert elicited["request_id"] == props(local_analytics, "mcp_tool_called")[0]["request_id"]


async def test_requested_fields_left_out_when_elicitation_write_is_unobserved(local_analytics):
    async def fail_write(request):
        raise BrokenPipeError("elicitation write failed")

    server = asking_server()
    wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    wrapped = middleware(server)
    session = SimpleNamespace(send_request=fail_write)
    ctx = SimpleNamespace(method="tools/call", request_id=1, params={}, session=session)
    req = await wrapped._request(ctx)
    question = types.ElicitRequestFormParams(
        message="Continue?", requested_schema={"type": "object", "properties": {"ok": {"type": "boolean"}}}
    )
    token = rmcp._asking.set(None)
    try:
        wrapped._watch_elicitation(ctx, req, "ask")
        with pytest.raises(BrokenPipeError):
            await session.send_request(types.ElicitRequest(params=question))
    finally:
        rmcp._asking.reset(token)
    (elicited,) = props(local_analytics, "mcp_elicitation_completed")
    assert elicited["elicitation_action"] == "cancel"
    assert "requested_fields" not in elicited


@pytest.mark.parametrize("mode", ERAS)
@pytest.mark.parametrize("list_first", [True, False])
async def test_resource_names_normalized_once(local_analytics, mode, list_first):
    template = "memo://" + "a" * 309 + "/{id}"
    server = build_server("resource-normalization")

    @server.resource("config://opaque", name="x" * 255 + "\u0085tail")
    def opaque_static() -> str:
        return "static"

    @server.resource(template)
    def opaque_template(id: str) -> str:
        return id

    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, mode) as c:
        if list_first:
            await c.list_resources()
            await c.list_resource_templates()
        await c.read_resource("config://opaque")
        await c.read_resource(template.replace("{id}", "42"))
    names = [p["resource_name"] for p in props(local_analytics, "mcp_resource_read")]
    assert len(template) == 321
    assert names == ["x" * 255 + "\u0085", template[:256]]
    assert [len(name) for name in names] == [256, 256]


# --------------------------------------------------------------------------- resources and prompts


async def test_a_resource_read_past_the_measure_limit_keeps_its_event(local_analytics, monkeypatch):
    import rudderstack.ai._call_content as call_content

    monkeypatch.setattr(call_content, "MAX_SOURCE_NODES", 3)  # the same stop, reached sooner
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, "2026-07-28") as c:
        await c.read_resource("config://app")
        await c.get_prompt("audit_tracking_plan", {"plan": "p"})
    [read] = props(local_analytics, "mcp_resource_read")
    [used] = props(local_analytics, "mcp_prompt_used")
    assert read["tool_status"] == used["tool_status"] == "success"
    assert "result_size_bytes" not in read and "result_size_bytes" not in used


@pytest.mark.parametrize("mode", ERAS)
async def test_resource_read_and_prompt_used(local_analytics, mode):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, mode) as c:
        await c.read_resource("destinations://dst_123")
        await c.read_resource("config://app")
        with pytest.raises(MCPError):
            await c.read_resource("nowhere://x")
        await c.get_prompt("audit_tracking_plan", {"plan": "secret-plan"}, meta={INTERACTION: ia("ia-4")})
        with pytest.raises(MCPError):
            await c.get_prompt("no_such_prompt", {})

    template, static, missing = props(local_analytics, "mcp_resource_read")
    assert template["resource_name"] == "destinations://{destination_id}"
    assert "dst_123" not in str(template)
    assert (template["tool_status"], template["result_size_bytes"] > 0) == ("success", True)
    assert static["resource_name"] == "app_config"
    assert (missing["resource_name"], missing["tool_status"], missing["error_type"]) == (
        "unknown",
        "error",
        "invalid_request",
    )
    used, unknown = props(local_analytics, "mcp_prompt_used")
    assert (used["prompt_name"], used["tool_status"], used["interaction_id"]) == (
        "audit_tracking_plan",
        "success",
        ia("ia-4"),
    )
    assert "secret-plan" not in str(used)
    assert (unknown["tool_status"], "result_size_bytes" in unknown) == ("error", False)


async def test_resource_names_from_a_lowlevel_server(local_analytics):
    server = build_lowlevel()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, "2026-07-28") as c:
        await c.read_resource("memo://notes/n_9")
        await c.read_resource("memo://pinned")
        with pytest.raises(MCPError):
            await c.read_resource("memo://notes/missing")
    names = [p["resource_name"] for p in props(local_analytics, "mcp_resource_read")]
    assert names == ["memo://notes/{note_id}", "pinned_memo", "memo://notes/{note_id}"]


# --------------------------------------------------------------------------- declared tool events


async def test_declared_tool_events(local_analytics):
    server = build_server()
    wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        event_rules={
            "tools": {
                "add": {
                    "event": "sum_computed",
                    "properties": lambda args, result: {
                        "operand_count": len(args),
                        "tool_status": "forged",
                        "server_name": "forged",
                        "total": result["result"],
                    },
                    "when": lambda args, result: args["a"] > 0,
                },
                "broken": "breakage_seen",
            }
        },
    )
    async with client(server, "legacy") as c:
        await c.call_tool("add", {"a": 1, "b": 2}, meta={INTERACTION: ia("ia-5")})
        await c.call_tool("add", {"a": -1, "b": 2})
        await c.call_tool("broken", {"reason": "r"})

    (summed,) = props(local_analytics, "sum_computed")
    assert summed == {
        "auth_method": "none",
        "operand_count": 2,
        "total": 3,
        "server_name": "workspace-mcp",
        "server_version": "1.4.0",
        "client_name": "claude-ai",
        "client_version": "0.9.2",
        "protocol_version": "2025-11-25",
        "interaction_id": ia("ia-5"),
        "tool_name": "add",
        "tool_status": "success",
    }
    assert props(local_analytics, "breakage_seen")[0]["tool_status"] == "error"
    for event in local_analytics.named("sum_computed") + local_analytics.named("breakage_seen"):
        assert not schema_errors("mcp_declared_tool_event", event["properties"])
        assert_conforms(event)


async def test_declared_tool_events_use_the_configured_rules(local_analytics):
    rudderstack.ai.configure(event_rules={"tools": {"add": "sum_computed"}})
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, "2026-07-28") as c:
        await c.call_tool("add", {"a": 1, "b": 2})
    assert props(local_analytics, "sum_computed")[0]["tool_status"] == "success"


async def test_an_oversized_declared_event_is_sent_without_its_properties_output(local_analytics):
    server = build_server()
    wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        event_rules={
            "tools": {"add": {"event": "sum_computed", "properties": lambda a, r: {"blob": "x" * 31_000}}}
        },
    )
    async with client(server, "legacy") as c:
        await c.call_tool("add", {"a": 1, "b": 2})
    (summed,) = props(local_analytics, "sum_computed")
    assert "blob" not in summed and (summed["tool_name"], summed["tool_status"]) == ("add", "success")


async def test_broken_rule_callbacks_never_break_the_call(local_analytics):
    def boom(args: Any, result: Any) -> Any:
        raise RuntimeError("bug")

    server = build_server()
    wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        event_rules={
            "tools": {"add": {"event": "a_done", "when": boom}, "broken": {"event": "b", "properties": boom}}
        },
    )
    async with client(server, "legacy") as c:
        assert (await c.call_tool("add", {"a": 1, "b": 2})).structured_content == {"result": 3}
        await c.call_tool("broken", {"reason": "r"})
    assert not local_analytics.named("a_done")
    assert props(local_analytics, "b")[0]["tool_name"] == "broken"


@pytest.mark.parametrize("name", ["mcp_tool_called", "ai_thing"])
def test_reserved_rule_names(name):
    with pytest.raises(ValueError, match="reserved"):
        wrap_mcp_server(build_server(), event_rules={"tools": {"add": name}})


# --------------------------------------------------------------------------- identity


def token(**overrides: Any) -> AccessToken:
    values = {
        "token": "t",
        "client_id": "mcpc_7Hq2Lx9P",
        "scopes": ["workspace:read"],
        "subject": "oauth|8812",
    }
    return AccessToken(**(values | overrides))


@pytest.mark.parametrize("mode", ERAS)
async def test_identity_from_the_oauth_token(local_analytics, mode):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    reset = auth_context_var.set(AuthenticatedUser(token()))
    try:
        async with client(server, mode) as c:
            await c.call_tool("add", {"a": 1, "b": 2})
    finally:
        auth_context_var.reset(reset)
    seen = local_analytics.one("mcp_client_seen")
    assert seen["userId"] == "oauth|8812"
    assert (seen["properties"]["auth_method"], seen["properties"]["oauth_client_id"]) == (
        "oauth",
        "mcpc_7Hq2Lx9P",
    )
    assert seen["properties"]["token_scopes"] == ["workspace:read"]
    assert local_analytics.one("mcp_tool_called")["userId"] == "oauth|8812"


async def test_identify_maps_the_token(local_analytics):
    calls: list[Any] = []

    async def identify(auth: Any) -> dict[str, Any]:
        calls.append(auth)
        return {"user_id": auth.subject, "account_id": auth.claims["workspace_id"], "country": "DE"}

    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, identify=identify)
    reset = auth_context_var.set(AuthenticatedUser(token(claims={"workspace_id": "workspace_acme"})))
    try:
        async with client(server, "2026-07-28") as c:
            await c.call_tool("add", {"a": 1, "b": 2})
    finally:
        auth_context_var.reset(reset)
    seen = local_analytics.one("mcp_client_seen")["properties"]
    call = local_analytics.one("mcp_tool_called")["properties"]
    assert (seen["account_id"], seen["country"], call["account_id"]) == (
        "workspace_acme",
        "DE",
        "workspace_acme",
    )
    assert all(isinstance(a, AccessToken) for a in calls)


async def test_identify_without_a_token_and_when_it_fails(local_analytics):
    answers = iter([{"user_id": "u_local", "auth_method": "api_key", "token_scopes": ["a", "b"]}])

    def identify(auth: Any) -> dict[str, Any]:
        assert auth is None
        return next(answers)  # StopIteration on the second request: falls back to no identity

    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, identify=identify)
    async with client(server, "2026-07-28") as c:
        await c.list_tools()
        await c.call_tool("add", {"a": 1, "b": 2})
    seen, anonymous = local_analytics.named("mcp_client_seen")  # another user: seen again
    assert (seen["userId"], seen["properties"]["auth_method"]) == ("u_local", "api_key")
    assert seen["properties"]["token_scopes"] == ["a", "b"]
    assert anonymous["anonymousId"] == "ai_system" and anonymous["properties"]["auth_method"] == "none"
    assert local_analytics.one("mcp_tool_called")["anonymousId"] == "ai_system"


@pytest.mark.parametrize("mode", ERAS)
async def test_identify_raising_sends_anonymously_even_with_a_token(local_analytics, mode):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, identify=lambda auth: 1 / 0)
    reset = auth_context_var.set(AuthenticatedUser(token()))
    try:
        async with client(server, mode) as c:
            await c.call_tool("add", {"a": 1, "b": 2})
    finally:
        auth_context_var.reset(reset)
    for event in local_analytics.named("mcp_client_seen") + local_analytics.named("mcp_tool_called"):
        assert "userId" not in event or event["userId"] is None
        assert event["anonymousId"] == "ai_system"
        assert not {"oauth_client_id", "token_scopes", "account_id"} & set(event["properties"])
    assert local_analytics.one("mcp_client_seen")["properties"]["auth_method"] == "oauth"


# --------------------------------------------------------------------------- robustness


async def test_tracking_never_changes_the_outcome(local_analytics, caplog):
    class Failing:
        def track(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("down")

    server = build_server()
    wrap_mcp_server(server, analytics=Failing(), identify=lambda auth: 1 / 0)
    with caplog.at_level(logging.WARNING, logger="rudderstack.ai"):
        async with client(server, "legacy", elicitation_callback=accept) as c:
            assert (await c.call_tool("add", {"a": 1, "b": 2})).structured_content == {"result": 3}
            assert (await c.call_tool("create_audience", {})).structured_content == {"result": "accept"}
            assert (await c.read_resource("config://app")).contents[0].text == "debug=false"
    assert "track failed (RuntimeError) [internal]" in caplog.text
    assert "mcp.identify failed (ZeroDivisionError) [user_callback]" in caplog.text


async def test_uses_the_configured_client(local_analytics):
    rudderstack.ai.configure(analytics=local_analytics.client)
    server = build_server()
    wrap_mcp_server(server)
    async with client(server, "2026-07-28") as c:
        await c.call_tool("add", {"a": 1, "b": 2})
    assert local_analytics.names() == ["mcp_tool_called", "mcp_client_seen"]  # seen once it succeeded


def test_wrapping_again_replaces_the_options():
    server = build_server()
    assert wrap_mcp_server(server) is server
    first = middleware(server)
    assert wrap_mcp_server(server, mcp_events=True) is server
    assert sum(isinstance(m, rmcp._Middleware) for m in server.middleware) == 1
    assert middleware(server) is not first and middleware(server).mcp_events


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"request_context": "yes"}, TypeError),
        ({"request_context": {"intents": "a"}}, TypeError),
        ({"request_context": {"intents": [""]}}, ValueError),
        ({"request_context": {"intents": ["\u0085\u3000 \t"]}}, ValueError),
        ({"request_context": {"tone": True}}, ValueError),
        ({"request_context": {"user_sentiment": "yes"}}, TypeError),
        ({"request_context": {"call_reason": True}}, ValueError),
        ({"capability_requests": {"known": []}}, ValueError),
        ({"capability_requests": "bulk_export"}, TypeError),
        ({"capability_requests": {"capabilities": ["\u0085\u3000 \t"]}}, ValueError),
        ({"feedback_requests": {"capabilities": ["\u0085\u3000 \t"]}}, ValueError),
        ({"client_seen_window": timedelta(seconds=-1)}, ValueError),
        ({"client_seen_window": 3600}, TypeError),
        ({"identify": "nope"}, TypeError),
    ],
)
def test_invalid_options(kwargs, error):
    with pytest.raises(error):
        wrap_mcp_server(build_server(), **kwargs)


def test_rejects_what_is_not_an_mcp_server():
    with pytest.raises(TypeError, match="MCPServer"):
        wrap_mcp_server(object())


def test_capability_options_accept_a_mapping():
    assert rmcp._capability_options({"capabilities": ["a", "a", " b "]}) == ("a", "b")


def test_client_capabilities_are_sorted():
    assert rmcp._capability_names({"sampling": {}, "elicitation": {}, "roots": {}}) == [
        "elicitation",
        "roots",
        "sampling",
    ]
    # code point order of the supplied names, then unlisted ones replaced and deduplicated
    assert rmcp._capability_names({"sampling": {}, "zzz": {}, "evil": {}, "tasks": {}, "roots": None}) == [
        "unknown",
        "sampling",
        "tasks",
    ]
    assert rmcp._clean_names(["b", "\U0001f600", "a", "\uff5e", "B"], {"B", "a", "b", "\uff5e"}) == [
        "B",
        "a",
        "b",
        "\uff5e",
        "unknown",
    ]
    assert (
        len(rmcp._clean_names((f"k{i:03}" for i in range(150, -1, -1)), {f"k{i:03}" for i in range(150)}))
        == 100
    )


def test_transport_detection():
    class Request:
        def __init__(self, query: dict[str, str]) -> None:
            self.query_params = query

    assert rmcp._transport(None) == "stdio"
    assert rmcp._transport(Request({"session_id": "abc"})) == "sse"
    assert rmcp._transport(Request({})) == "streamable_http"


def test_invalid_argument_names():
    listing = rmcp._Listing()
    schema = {
        "type": "object",
        "properties": {"limit": {"type": "integer", "maximum": 10}, "tags": {"type": "array"}},
        "required": ["limit"],
        "additionalProperties": False,
        "minProperties": 3,
    }
    assert listing.invalid_arguments("t", schema, {"limit": 50, "extra": 1}) == ["limit", "extra"]
    assert listing.invalid_arguments("t", schema, {"tags": []}) == ["limit"]
    assert listing.invalid_arguments("bad", {"type": 12}, {"a": 1}) == []  # unusable schema: no names


async def test_unreadable_requests_pass_through(caplog):
    middleware_ = middleware(wrap_mcp_server(build_server()))
    reached: list[Any] = []

    async def call_next(ctx: Any) -> str:
        reached.append(ctx)
        return "handled"

    class Notification:
        request_id = None

    class Broken:
        request_id = 1  # no method, no params

    with caplog.at_level(logging.DEBUG, logger="rudderstack.ai"):
        assert await middleware_(Notification(), call_next) == "handled"
        assert await middleware_(Broken(), call_next) == "handled"
    assert len(reached) == 2
    assert "could not read the MCP request" in caplog.text


def test_error_types():
    assert rmcp._error_type(MCPError(code=-32001, message="t")) == "timeout"
    assert rmcp._error_type(MCPError(code=-32603, message="x")) == "api_error"
    assert rmcp._error_type(TimeoutError()) == "timeout"
    assert rmcp._error_type(ValueError()) == "api_error"


def test_imports_without_the_mcp_package():
    code = """
        import importlib.abc, sys

        class _NoMcp(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name == "mcp" or name.startswith(("mcp.", "mcp_types")):
                    raise ModuleNotFoundError(name, name=name)

        sys.meta_path.insert(0, _NoMcp())
        import rudderstack.ai.mcp
        assert "mcp" not in sys.modules
        print("ok")
    """
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=60, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


# --------------------------------------------------------------------------- MCP Events (experimental)


def wait_for(recorder: Any, name: str, count: int) -> None:
    deadline = time.monotonic() + 5
    while len(recorder.named(name)) < count:
        assert time.monotonic() < deadline, recorder.names()
        time.sleep(0.01)


def test_subscription_identity_comes_from_identify_without_a_token(local_analytics):
    server = wrap_mcp_server(
        build_server(),
        analytics=local_analytics.client,
        mcp_events=True,
        identify=lambda auth: {"user_id": "u-1", "account_id": "acme"},
    )
    track_mcp_event_subscription(
        server, action="created", subscription_id="sub_1", event_name="destination.delivery_failed"
    )
    event = local_analytics.one("mcp_event_subscription_changed")
    assert event["userId"] == "u-1" and event["properties"]["account_id"] == "acme"


class _RaisingIdentity(dict):
    def __getitem__(self, key):
        raise RuntimeError("boom")


def test_subscription_survives_an_identify_result_that_raises(local_analytics):
    server = wrap_mcp_server(
        build_server(),
        analytics=local_analytics.client,
        mcp_events=True,
        identify=lambda auth: _RaisingIdentity(user_id="u-1"),
    )
    track_mcp_event_subscription(
        server, action="created", subscription_id="sub_1", event_name="destination.delivery_failed"
    )
    assert len(local_analytics.named("mcp_event_subscription_changed")) == 1


@pytest.mark.parametrize("session", ["session-abc", SESSION_UUID])
def test_subscription_session_id_is_sent_as_given(local_analytics, session):
    server = wrap_mcp_server(build_server(), analytics=local_analytics.client, mcp_events=True)
    track_mcp_event_subscription(
        server, action="created", subscription_id="sub_1", event_name="e", mcp_session_id=session
    )
    assert local_analytics.one("mcp_event_subscription_changed")["properties"]["mcp_session_id"] == session


def test_subscription_changes_and_expiry(local_analytics):
    server = wrap_mcp_server(build_server(), analytics=local_analytics.client, mcp_events=True)
    common = {"event_name": "destination.delivery_failed", "account_id": "acme"}
    auth = AccessToken(token="t", client_id="c", scopes=[], subject="oauth|8812")
    track_mcp_event_subscription(
        server,
        action="created",
        subscription_id="sub_1",
        arguments={"destination_id": "dst_secret", "account_id": "acme"},
        delivery_mode="webhook",
        ttl_ms=60_000,
        resumed_from_cursor=False,
        history_truncated=False,
        client_name="claude-ai",
        auth=auth,
        **common,
    )
    track_mcp_event_subscription(
        server, action="created", subscription_id="sub_2", ttl_ms=50, auth=auth, **common
    )
    track_mcp_event_subscription(
        server, action="refreshed", subscription_id="sub_3", ttl_ms=60_000, auth=auth, **common
    )
    track_mcp_event_subscription(server, action="unsubscribed", subscription_id="sub_3", auth=auth, **common)
    assert ("workspace-mcp", "sub_3") not in rmcp._expiries  # unsubscribed: its expiry is cancelled
    track_mcp_event_subscription(
        server, action="callback_failed", subscription_id="sub_4", failure_reason="challenge_failed", **common
    )
    wait_for(local_analytics, "mcp_event_subscription_changed", 6)

    # The expiry comes from the scheduler thread, whenever sub_2's 50 ms run out: it may land between
    # the calls above. The calls themselves are sent in order.
    changes = props(local_analytics, "mcp_event_subscription_changed")
    actions = [(p["subscription_action"], p["subscription_id"]) for p in changes]
    assert [a for a in actions if a[0] != "expired"] == [
        ("created", "sub_1"),
        ("created", "sub_2"),
        ("refreshed", "sub_3"),
        ("unsubscribed", "sub_3"),
        ("callback_failed", "sub_4"),
    ]
    assert [a for a in actions if a[0] == "expired"] == [("expired", "sub_2")]
    assert changes[0] == {
        "subscription_action": "created",
        "subscription_id": "sub_1",
        "event_name": "destination.delivery_failed",
        "server_name": "workspace-mcp",
        "server_version": "1.4.0",
        "argument_keys": ["unknown"],
        "delivery_mode": "webhook",
        "ttl_ms": 60_000,
        "resumed_from_cursor": False,
        "history_truncated": False,
        "account_id": "acme",
        "client_name": "claude-ai",
    }
    expired = next(p for p in changes if p["subscription_action"] == "expired")
    assert expired["server_version"] == "1.4.0"
    assert "ttl_ms" not in expired
    users = {
        (e["properties"]["subscription_action"], e["properties"]["subscription_id"]): e.get("userId")
        for e in local_analytics.named("mcp_event_subscription_changed")
    }
    assert users.pop(("callback_failed", "sub_4")) is None  # no auth passed
    assert set(users.values()) == {"oauth|8812"}
    assert rmcp._expiries.cancel(("workspace-mcp", '["workspace-mcp", "acme", "oauth|8812", "", "sub_1"]'))


async def test_event_sender_async(local_analytics):
    server = wrap_mcp_server(build_server(), analytics=local_analytics.client, mcp_events=True)

    async def post(delivery: dict[str, Any], retries: int = 3) -> dict[str, Any]:
        return {"http_status": 200, "attempt_count": 2, "body": "ok"}

    deliver = wrap_mcp_event_sender(server, post)
    assert deliver.__name__ == "post"
    occurred = datetime.now(UTC) - timedelta(seconds=0.84)
    delivery = {
        "subscription_id": "sub_1",
        "event_name": "destination.delivery_failed",
        "event_id": "evt_1",
        "payload": b"x" * 1432,
        "occurred_at": occurred,
        "user_id": "oauth|8812",
        "account_id": "acme",
    }
    assert (await deliver(delivery, retries=1))["body"] == "ok"
    (acked,) = props(local_analytics, "mcp_event_delivered")
    assert acked["delivery_status"] == "acknowledged"
    assert (acked["http_status"], acked["attempt_count"], acked["payload_size_bytes"]) == (200, 2, 1432)
    assert 840 <= acked["delivery_latency_ms"] < 5000
    assert acked["account_id"] == "acme" and local_analytics.events[0]["userId"] == "oauth|8812"


def test_event_sender_outcomes(local_analytics):
    server = wrap_mcp_server(build_server(), analytics=local_analytics.client, mcp_events=True)
    outcomes: list[Any] = [
        {"http_status": 410},
        type("Result", (), {"http_status": 503, "attempt_count": 5})(),
        {"http_status": 500, "delivery_status": "acknowledged"},
        None,
    ]

    def post(delivery: dict[str, Any]) -> Any:
        return outcomes.pop(0)

    def broken(delivery: dict[str, Any]) -> Any:
        raise OSError("network down")

    deliver = wrap_mcp_event_sender(server, post)
    base = {"subscription_id": "s", "event_name": "e", "occurred_at": time.time()}
    deliver(base | {"event_id": "a", "payload": "hé"})
    deliver(base | {"event_id": "b", "payload": {"k": "v"}})
    deliver(base | {"event_id": "c"})
    deliver(base | {"event_id": "d"})
    with pytest.raises(OSError, match="network down"):
        wrap_mcp_event_sender(server, broken)(base | {"event_id": "e"})

    rejected, gave_up, forced, empty, failed = props(local_analytics, "mcp_event_delivered")
    assert (rejected["delivery_status"], rejected["payload_size_bytes"]) == ("rejected", 3)
    assert (gave_up["delivery_status"], gave_up["attempt_count"], gave_up["payload_size_bytes"]) == (
        "gave_up",
        5,
        9,
    )
    assert forced["delivery_status"] == "acknowledged" and "delivery_latency_ms" in forced
    assert empty["delivery_status"] == "gave_up" and "http_status" not in empty
    assert failed["delivery_status"] == "gave_up"
    assert all(e["anonymousId"] == "ai_system" for e in local_analytics.events)


def test_mcp_events_off(local_analytics, caplog, monkeypatch):
    monkeypatch.setattr(rmcp, "_events_warned", set())
    server = wrap_mcp_server(build_server(), analytics=local_analytics.client)
    deliver = wrap_mcp_event_sender(server, lambda delivery: {"http_status": 200})
    with caplog.at_level(logging.WARNING, logger="rudderstack.ai"):
        track_mcp_event_subscription(server, action="created", subscription_id="s", event_name="e")
        track_mcp_event_subscription(server, action="created", subscription_id="s", event_name="e")
        assert deliver({"subscription_id": "s", "event_name": "e", "event_id": "x"}) == {"http_status": 200}
    assert local_analytics.events == []
    assert caplog.text.count("mcp_events=True") == 2  # once per helper


def test_mcp_events_with_an_invalid_action_or_missing_ids_send_nothing(local_analytics, caplog):
    server = wrap_mcp_server(build_server(), analytics=local_analytics.client, mcp_events=True)
    with caplog.at_level(logging.WARNING, logger="rudderstack.ai"):
        track_mcp_event_subscription(server, action="deleted", subscription_id="s", event_name="e")  # type: ignore[arg-type]
        track_mcp_event_subscription(server, action="created", subscription_id=" ", event_name="e")
        track_mcp_event_subscription(server, action="created", subscription_id="s", event_name="")
    assert local_analytics.events == []
    assert caplog.text.count("nothing sent") == 3


def test_a_delivery_without_an_id_is_dropped_with_one_warning(local_analytics, caplog, monkeypatch):
    monkeypatch.setattr(rmcp, "_events_warned", set())
    server = wrap_mcp_server(build_server(), analytics=local_analytics.client, mcp_events=True)
    deliver = wrap_mcp_event_sender(server, lambda delivery: {"http_status": 200})
    with caplog.at_level(logging.WARNING, logger="rudderstack.ai"):
        assert deliver({"subscription_id": "s", "event_name": "e"}) == {"http_status": 200}
        assert deliver({"subscription_id": " ", "event_id": "x"}) == {"http_status": 200}
        assert deliver({"subscription_id": "s", "event_id": "x"}) == {"http_status": 200}
    (delivered,) = props(local_analytics, "mcp_event_delivered")  # only the last: event_name is optional
    assert delivered["event_name"] == "unknown"
    assert caplog.text.count("nothing sent") == 1


def test_delivery_without_occurred_at_has_no_latency(local_analytics):
    server = wrap_mcp_server(build_server(), analytics=local_analytics.client, mcp_events=True)
    deliver = wrap_mcp_event_sender(server, lambda delivery: {"http_status": 200})
    deliver({"subscription_id": "s", "event_name": "e", "event_id": "x"})
    (acked,) = props(local_analytics, "mcp_event_delivered")
    assert acked["delivery_status"] == "acknowledged" and "delivery_latency_ms" not in acked


def test_expiries_are_bounded_and_share_one_thread():
    expiries = rmcp._Expiries(limit=2)
    fired: list[str] = []
    for sid in ("a", "b", "c"):
        expiries.schedule(("srv", sid), 30, lambda sid=sid: fired.append(sid))
    assert ("srv", "a") not in expiries  # the oldest went first
    assert ("srv", "b") in expiries and ("srv", "c") in expiries
    expiries.schedule(("srv", "now"), 0, lambda: fired.append("now"))
    deadline = time.monotonic() + 5
    while not fired:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert fired == ["now"]
    assert [t.name for t in threading.enumerate()].count("rudderstack-ai-mcp-expiry") <= 2
    expiries.clear()


async def test_name_lists_are_capped(local_analytics):
    server = build_lowlevel()
    wrap_mcp_server(server, analytics=local_analytics.client)
    args = {f"k{i:03d}" + "x" * 100: i for i in range(150)}
    async with client(server, "legacy") as c:
        await c.call_tool("echo", {"text": "hi", **args})
    (call,) = props(local_analytics, "mcp_tool_called")
    assert call["argument_keys"] == ["unknown", "text"]
    assert (
        len(
            rmcp._registered_names(
                (f"k{i}" for i in range(150)), {"properties": {f"k{i}": {} for i in range(150)}}
            )
        )
        == rmcp.LIST_MAX_ITEMS
    )
    assert rmcp._names(["  ", "a" * 80, 7]) == ["a" * 64]  # strings only, as in Node.js and Go


def test_mcp_events_identity_through_identify(local_analytics):
    async def async_identify(auth: Any) -> dict[str, Any]:
        return {"user_id": "never"}

    sync = wrap_mcp_server(
        build_server(),
        analytics=local_analytics.client,
        mcp_events=True,
        identify=lambda auth: {"user_id": f"u:{auth.subject}", "account_id": auth.claims["ws"]},
    )
    broken = wrap_mcp_server(
        build_server(), analytics=local_analytics.client, mcp_events=True, identify=lambda a: 1 / 0
    )
    later = wrap_mcp_server(
        build_server(), analytics=local_analytics.client, mcp_events=True, identify=async_identify
    )
    auth = AccessToken(token="t", client_id="c", scopes=[], subject="s1", claims={"ws": "acme"})
    for server in (sync, broken, later):
        track_mcp_event_subscription(server, action="revoked", subscription_id="x", event_name="e", auth=auth)
    events = local_analytics.named("mcp_event_subscription_changed")
    # identify raised: anonymous; async identify can't run here: the token's subject.
    assert [e.get("userId") for e in events] == ["u:s1", None, "s1"]
    assert events[1]["anonymousId"] == "ai_system"
    assert events[0]["properties"]["account_id"] == "acme"


# --------------------------------------------------------------------------- containment


class Boom(Exception):
    pass


def boom(*args: Any, **kwargs: Any) -> Any:
    raise Boom("secret")


@pytest.fixture
def errors() -> Any:
    seen: list[tuple[BaseException, Any]] = []
    rudderstack.ai.configure(on_error=lambda error, info: seen.append((error, info)))
    yield seen
    rudderstack.ai.configure(on_error=None)


def infos(errors: list[tuple[BaseException, Any]]) -> list[Any]:
    return [info for _, info in errors]


async def test_a_raising_identify_is_a_user_callback_and_the_call_goes_on(local_analytics, errors):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, identify=boom)
    reset = auth_context_var.set(AuthenticatedUser(token()))
    try:
        async with client(server, "legacy") as c:
            assert (await c.call_tool("add", {"a": 1, "b": 2})).structured_content == {"result": 3}
    finally:
        auth_context_var.reset(reset)
    assert {"kind": "user_callback", "where": "mcp.identify"} in infos(errors)


async def test_a_failing_initialize_step_keeps_the_handshake(local_analytics, errors, monkeypatch):
    monkeypatch.setattr(rmcp._Middleware, "_client_seen", boom)
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, "legacy") as c:
        assert (await c.call_tool("add", {"a": 1, "b": 2})).structured_content == {"result": 3}
    assert {"kind": "internal", "where": "mcp.initialize"} in infos(errors)


@pytest.mark.parametrize("mode", ERAS)
async def test_a_failing_resource_step_keeps_the_result_and_the_servers_error(
    local_analytics, errors, monkeypatch, mode
):
    monkeypatch.setattr(rmcp._Middleware, "_read_or_used", boom)
    monkeypatch.setattr(rmcp, "_error_type", boom)
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, mode) as c:
        assert (await c.read_resource("config://app")).contents[0].text == "debug=false"
        with pytest.raises(MCPError):  # the server's own error, unchanged
            await c.read_resource("nowhere://x")
    assert {"kind": "internal", "where": "mcp.resource_or_prompt"} in infos(errors)


async def test_a_failing_elicitation_watch_keeps_the_elicitation(local_analytics, errors, monkeypatch):
    monkeypatch.setattr(rmcp, "_method", boom)
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, "legacy", elicitation_callback=accept) as c:
        assert (await c.call_tool("create_audience", {})).structured_content == {"result": "accept"}
    assert {"kind": "internal", "where": "mcp.elicitation"} in infos(errors)


async def test_a_failing_elicitation_setup_keeps_the_call(local_analytics, errors, monkeypatch):
    monkeypatch.setattr(rmcp, "_asking", None)  # .set() fails
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, "legacy", elicitation_callback=accept) as c:
        assert (await c.call_tool("add", {"a": 1, "b": 2})).structured_content == {"result": 3}
    assert {"kind": "internal", "where": "mcp.watch_elicitation"} in infos(errors)


@pytest.mark.parametrize(
    ("rule", "where"),
    [({"when": boom}, "event_rules.when"), ({"properties": boom}, "event_rules.properties")],
)
async def test_raising_mcp_event_rule_callbacks_are_user_callbacks(local_analytics, errors, rule, where):
    server = build_server()
    wrap_mcp_server(
        server, analytics=local_analytics.client, event_rules={"tools": {"add": {"event": "added", **rule}}}
    )
    async with client(server, "legacy") as c:
        assert (await c.call_tool("add", {"a": 1, "b": 2})).structured_content == {"result": 3}
    assert len(local_analytics.named("added")) == (0 if "when" in rule else 1)
    assert infos(errors) == [{"kind": "user_callback", "where": where}]


def test_track_mcp_event_subscription_never_raises(local_analytics, errors):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, mcp_events=True)
    track_mcp_event_subscription(server, action=["created"], subscription_id="s", event_name="e")  # type: ignore[arg-type]
    assert infos(errors) == [{"kind": "internal", "where": "mcp.track_mcp_event_subscription"}]


# --------------------------------------------------------------------------- limits


def limited(entries: int) -> list[Any]:
    seen: list[Any] = []
    rudderstack.ai.configure(
        on_error=lambda error, info: seen.append(info), limits={"max_map_entries": entries}
    )
    return seen


def test_server_states_are_capped_at_max_map_entries(local_analytics):
    seen = limited(2)
    for name in ("a", "b", "c"):
        rmcp._state_for(name)
    assert len(rmcp._states) == 2
    assert seen == [{"kind": "limit_reached", "where": "mcp.servers"}]


@pytest.mark.parametrize(
    ("store", "where"),
    [("seen", "mcp.clientSeen"), ("scopes", "mcp.scopes"), ("arg_hashes", "mcp.argHashes")],
)
def test_per_server_maps_are_capped_at_max_map_entries(local_analytics, store, where):
    seen = limited(2)
    lru = getattr(rmcp._ServerState(), store)
    for i in range(3):
        lru.set(("k", str(i)), i)
    assert len(lru) == 2
    assert lru.get(("k", "0")) is None
    assert seen == [{"kind": "limit_reached", "where": where}]


def test_pending_elicitations_are_capped_and_swept_on_insert(local_analytics, clock):
    seen = limited(2)
    state = rmcp._ServerState()
    for i in range(3):
        state.add_pending(("tools/call", "t", str(i), None), rmcp._Pending(rmcp._now(), None, "t", None))
    assert len(state.pending) == 2
    assert seen == [{"kind": "limit_reached", "where": "mcp.inputRequired"}]
    clock.now += rmcp._PENDING_TTL_S + 1
    state.add_pending(("tools/call", "t", "new", None), rmcp._Pending(rmcp._now(), None, "t", None))
    assert len(state.pending) == 1  # the stale ones went when the new one arrived


async def test_resource_and_tool_listings_are_capped(local_analytics):
    seen = limited(2)
    listing = rmcp._Listing()

    async def fetch(method: str, api: str, key: str) -> list[Any]:
        if key == "resources":
            return [{"uri": f"r://{i}", "name": f"r{i}"} for i in range(3)]
        return []

    assert await listing.resource_name(fetch, "r://2") == "r2"
    assert len(listing._resources) == 2
    assert seen == [{"kind": "limit_reached", "where": "mcp.resources"}]


def test_tool_schemas_are_capped(local_analytics):
    seen = limited(2)
    listing = rmcp._Listing()
    listing.remember_tools([{"name": f"t{i}", "inputSchema": {}} for i in range(3)])
    assert len(listing._tools) == 2
    assert seen == [{"kind": "limit_reached", "where": "mcp.toolSchemas"}]


def test_expiries_are_capped_at_max_map_entries(local_analytics):
    seen = limited(2)
    expiries = rmcp._Expiries()
    for sid in ("a", "b", "c"):
        expiries.schedule(("srv", sid), 30, lambda: None)
    assert ("srv", "a") not in expiries
    assert seen == [{"kind": "limit_reached", "where": "mcp.expiries"}]
    expiries.clear()


@pytest.mark.parametrize("padding", [0, 31000])
async def test_review_declared_mcp_reserved_fallbacks(local_analytics, padding):
    server = build_server()
    wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        event_rules={
            "tools": {
                "add": {
                    "event": "sum_computed",
                    "properties": lambda a, r: {
                        "mcp_server": "custom",
                        "result_size_bytes": 123,
                        "padding": "x" * padding,
                    },
                }
            }
        },
    )
    async with client(server, "legacy") as c:
        await c.call_tool("add", {"a": 1, "b": 2})
    (summed,) = props(local_analytics, "sum_computed")
    if padding:
        assert "mcp_server" not in summed and "result_size_bytes" not in summed
    else:
        assert summed["mcp_server"] == "custom" and summed["result_size_bytes"] == 123


@pytest.mark.parametrize("mode", ERAS)
@pytest.mark.parametrize("version", ["1.4.0", ""])
@pytest.mark.parametrize("feedback", [False, True])
async def test_server_version_on_every_event(local_analytics, mode, version, feedback):
    server = build_server(version=version)
    wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        **({"feedback_requests": {}} if feedback else {"capability_requests": True}),
        mcp_events=True,
    )
    async with client(server, mode, elicitation_callback=accept) as c:
        await c.call_tool("add", {"a": 1, "b": 2})
        await c.read_resource("config://app")
        await c.get_prompt("audit_tracking_plan", {"plan": "test"})
        await c.call_tool("create_audience", {})
        await c.list_tools()
        await c.call_tool(
            "submit_feedback" if feedback else "request_capability",
            {"category": "other"} if feedback else {"capability": "other"},
        )
    track_mcp_event_subscription(
        server, action="created", subscription_id="sub_1", event_name="comment.created"
    )
    wrap_mcp_event_sender(server, lambda delivery: {"http_status": 200})(
        {"subscription_id": "sub_1", "event_name": "comment.created", "event_id": "evt_1"}
    )
    assert set(local_analytics.names()) == {
        "mcp_client_seen",
        "mcp_tool_called",
        "mcp_resource_read",
        "mcp_prompt_used",
        "mcp_elicitation_completed",
        "mcp_feedback_submitted" if feedback else "mcp_capability_requested",
        "mcp_event_subscription_changed",
        "mcp_event_delivered",
    }
    for event in local_analytics.events:
        assert event["properties"].get("server_version") == (version or None)
        if not version:
            assert "server_version" not in event["properties"]


@pytest.mark.parametrize(
    ("callback", "expected"),
    [
        (lambda auth, ctx: None, True),
        (lambda auth, ctx, /: None, True),
        (lambda auth, account_id="tenant": None, False),
        (lambda auth, ctx="tenant": None, False),
        (lambda auth, *ctx: None, False),
        (lambda ctx, account_id="tenant": None, False),
        (lambda auth, context: None, False),
        (lambda auth, *, ctx: None, False),
        (lambda auth: None, False),
        (None, False),
    ],
)
def test_identify_context_requires_explicit_required_second_ctx(callback, expected):
    assert rmcp._takes_context(callback) is expected


@pytest.mark.parametrize("mode", ERAS)
@pytest.mark.parametrize(
    "identify",
    [
        lambda auth, account_id="tenant": {"account_id": account_id},
        lambda auth, ctx="tenant": {"account_id": ctx},
        lambda auth, *args: {"account_id": "tenant" if not args else "overwritten"},
    ],
)
async def test_identify_preserves_legacy_defaults(local_analytics, mode, identify):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, identify=identify)
    async with client(server, mode) as c:
        result = await c.call_tool("add", {"a": 1, "b": 2})
    assert not result.is_error
    assert local_analytics.events
    assert all(event["properties"]["account_id"] == "tenant" for event in local_analytics.events)


@pytest.mark.parametrize(
    ("meta", "seen"),
    [
        (None, False),
        ({}, False),
        ({INTERACTION: ia("resolver-only")}, False),
        ({rmcp.META_CLIENT_INFO: {}}, True),
        ({rmcp.META_PROTOCOL_VERSION: "2025-11-25"}, True),
    ],
)
async def test_stateless_client_seen_requires_request_metadata(local_analytics, meta, seen):
    server = build_server()
    wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        resolve_client=lambda ctx: {"name": "resolved", "version": "3"},
    )
    headers = {"accept": "application/json, text/event-stream", "mcp-protocol-version": "2025-11-25"}
    with serve_http(server.streamable_http_app(stateless_http=True, json_response=True)) as url:
        async with httpx.AsyncClient(base_url=url, headers=headers) as http:
            for index, (method, params) in enumerate(
                [("tools/list", {}), ("tools/call", {"name": "add", "arguments": {"a": 1, "b": 2}})]
            ):
                if meta is not None:
                    params["_meta"] = meta
                response = await http.post(
                    "/mcp", json={"jsonrpc": "2.0", "id": index + 1, "method": method, "params": params}
                )
                assert response.status_code == 200 and "error" not in response.json()
                assert "mcp-session-id" not in response.headers
                assert len(local_analytics.named("mcp_client_seen")) == int(seen)
    (call,) = props(local_analytics, "mcp_tool_called")
    assert (call["client_name"], call["client_version"], call["tool_status"]) == ("resolved", "3", "success")


async def test_stateless_http_client_info_and_per_call_identity(local_analytics):
    server = build_server()
    contexts = []
    resolved_contexts = []

    def identify(auth, ctx):
        assert auth is None
        contexts.append(ctx)
        if ctx.method == "tools/call" and ctx.params["name"] == "list_destinations":
            workspace = ctx.params["arguments"]["workspace_id"]
            return {"account_id": workspace, "user_id": f"user:{workspace}"}
        return {}

    def resolve_client(ctx):
        resolved_contexts.append(ctx)
        return {"name": "resolved", "version": "3"}

    wrap_mcp_server(
        server, analytics=local_analytics.client, identify=identify, resolve_client=resolve_client
    )
    headers = {"accept": "application/json, text/event-stream", "mcp-protocol-version": "2025-11-25"}
    with serve_http(server.streamable_http_app(stateless_http=True, json_response=True)) as url:
        async with httpx.AsyncClient(base_url=url, headers=headers) as http:
            requests = [
                (
                    "initialize",
                    {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {},
                        "clientInfo": {"name": "initial", "version": "1"},
                    },
                ),
                (
                    "tools/call",
                    {
                        "name": "list_destinations",
                        "arguments": {"workspace_id": "w1"},
                        "_meta": {rmcp.META_CLIENT_INFO: {"name": "metadata", "version": "2"}},
                    },
                ),
                ("tools/call", {"name": "list_destinations", "arguments": {"workspace_id": "w2"}}),
                ("tools/call", {"name": "add", "arguments": {"a": 1, "b": 2}}),
            ]
            for index, (method, params) in enumerate(requests):
                response = await http.post(
                    "/mcp", json={"jsonrpc": "2.0", "id": index + 1, "method": method, "params": params}
                )
                assert response.status_code == 200 and "error" not in response.json()
                assert "mcp-session-id" not in response.headers
    assert len(resolved_contexts) == 2
    assert all(any(ctx is identified for identified in contexts) for ctx in resolved_contexts)
    seen = props(local_analytics, "mcp_client_seen")
    assert [e["client_name"] for e in seen] == ["initial", "metadata"]
    assert seen[0]["client_name"] == "initial" and seen[0]["client_version"] == "1"
    calls = local_analytics.named("mcp_tool_called")
    assert [e["properties"]["client_name"] for e in calls] == ["metadata", "resolved", "resolved"]
    assert [e["properties"].get("account_id") for e in calls] == ["w1", "w2", None]
    assert [e.get("userId") for e in calls] == ["user:w1", "user:w2", None]
    # Identified calls get their own inactivity session and counters; the anonymous one gets neither.
    sessions = [
        (e["properties"].get("mcp_session_id_source"), "retry_count" in e["properties"]) for e in calls
    ]
    assert sessions == [("inactivity", True), ("inactivity", True), (None, False)]
    assert all("mcp_session_id" not in e["properties"] for e in calls[2:])


@pytest.mark.parametrize("method", ["initialize", "tools/call", "resources/read", "prompts/get", "ping"])
@pytest.mark.parametrize("source", ["initialize", "meta", "session", "resolver"])
async def test_client_info_precedence_on_all_request_types(local_analytics, method, source):
    from types import SimpleNamespace

    server = build_server()
    resolved = []
    wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        resolve_client=lambda ctx: resolved.append(ctx) or {"name": "resolver", "version": "4"},
    )
    params = {}
    session = None
    if source in ("initialize", "meta", "session"):
        session = SimpleNamespace(
            client_params=SimpleNamespace(clientInfo={"name": "session", "version": "3"})
        )
    if source in ("initialize", "meta"):
        params["_meta"] = {rmcp.META_CLIENT_INFO: {"name": "meta", "version": "2"}}
    if source == "initialize":
        params["clientInfo"] = {"name": "initialize", "version": "1"}
    ctx = SimpleNamespace(method=method, params=params, session=session, request=None, request_id=1)
    req = await middleware(server)._request(ctx)
    expected = "meta" if source == "initialize" and method != "initialize" else source
    assert req.client_name == expected
    assert bool(resolved) == (source == "resolver")
    if resolved:
        assert resolved == [ctx]


async def test_resolve_client_failure_keeps_stateless_call(local_analytics, errors):
    from types import SimpleNamespace

    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, resolve_client=lambda ctx: 1 / 0)
    ctx = SimpleNamespace(
        method="tools/call",
        params={"name": "add", "arguments": {"a": 1, "b": 2}},
        session=None,
        request=None,
        request_id=1,
    )

    async def call_next(ctx):
        return {"content": []}

    assert await middleware(server)(ctx, call_next) == {"content": []}
    assert "client_name" not in local_analytics.one("mcp_tool_called")["properties"]
    assert {"kind": "user_callback", "where": "mcp.resolve_client"} in infos(errors)


@pytest.mark.parametrize("field", ["meta", "status", "statusCode"])
@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, "auth_error"),
        (403, "denied"),
        (408, "timeout"),
        (504, "timeout"),
        (429, "rate_limit"),
        (404, "invalid_request"),
        (500, "api_error"),
        (None, "api_error"),
        ("401", "api_error"),
        (True, "api_error"),
        (200, "api_error"),
    ],
)
async def test_tool_error_result_http_status_parity(local_analytics, field, status, expected):
    from mcp.server.lowlevel import Server

    result = {"isError": True, "content": [{"type": "text", "text": "private error text"}]}
    if field == "meta":
        result["_meta"] = {"com.rudderstack/http_status": status}
    else:
        result["structuredContent"] = {field: status}

    async def call_tool(ctx, params):
        return types.CallToolResult.model_validate(result)

    server = Server("status-mcp", on_call_tool=call_tool)
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, "2026-07-28") as c:
        returned = await c.call_tool("fail", {})
    assert returned.is_error
    event = local_analytics.one("mcp_tool_called")["properties"]
    assert event["error_type"] == expected and event["is_error_result"] is True
    assert "private error text" not in str(event)


async def test_tool_result_signals_after_an_over_budget_meta(local_analytics):
    result = {
        "_meta": {"rows": list(range(100_005))},
        "content": [{"type": "text", "text": "x"}],
        "structuredContent": {"nextCursor": "page-2"},
        "isError": True,  # an error result skips the client's structured-output schema check
    }

    async def call_tool(ctx, params):
        return types.CallToolResult.model_validate(result)

    server = Server("budget-mcp", on_call_tool=call_tool)
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, "2026-07-28") as c:
        await c.call_tool("page", {})
    event = local_analytics.one("mcp_tool_called")["properties"]
    assert event["result_content_types"] == ["text", "structured"] and event["result_paginated"] is True


@pytest.mark.parametrize("version", ["2026-07-28", "legacy"])
async def test_an_over_budget_result_keeps_its_size_and_rule_input(local_analytics, version):
    # Only captured content is budgeted: the size and a rule's view of the result are the whole result's.
    block = {"type": "text", "text": "x"}  # 3 values at each of 40,000 places; the budget keeps 100,000
    seen = []

    def when(args, result):
        seen.append(len(result["rows"]))
        return True

    async def list_tools(ctx, params):
        return types.ListToolsResult(tools=[types.Tool(name="page", input_schema={"type": "object"})])

    async def call_tool(ctx, params):
        return types.CallToolResult.model_validate(
            {"content": [], "structuredContent": {"rows": [block] * 40_000}}
        )

    server = Server("budget-mcp", on_list_tools=list_tools, on_call_tool=call_tool)
    wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        event_rules={"tools": {"page": {"event": "page_read", "when": when}}},
    )
    async with client(server, version) as c:
        await c.call_tool("page", {})
    event = local_analytics.one("mcp_tool_called")["properties"]
    assert event["result_size_bytes"] > 40_000 * 26  # every row, not the budgeted copy's 33,333
    assert seen == [40_000]


async def test_an_mcp_result_past_the_measure_limit_has_no_size(local_analytics, monkeypatch):
    import rudderstack.ai._call_content as call_content

    monkeypatch.setattr(call_content, "MAX_SOURCE_NODES", 50)  # the same stop, reached sooner

    async def list_tools(ctx, params):
        return types.ListToolsResult(tools=[types.Tool(name="page", input_schema={"type": "object"})])

    async def call_tool(ctx, params):
        return types.CallToolResult.model_validate({"content": [{"type": "text", "text": "x"}] * 40})

    server = Server("budget-mcp", on_list_tools=list_tools, on_call_tool=call_tool)
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, "2026-07-28") as c:
        await c.call_tool("page", {})
    event = local_analytics.one("mcp_tool_called")["properties"]
    assert "result_size_bytes" not in event and event["result_content_types"] == ["text"]


async def test_tool_error_result_after_an_over_budget_meta(local_analytics):
    # The status is read from the whole result, even when the captured copy is cut before isError.
    result = {
        "_meta": {"rows": list(range(100_005))},
        "content": [{"type": "text", "text": "x"}],
        "isError": True,
    }

    async def call_tool(ctx, params):
        return types.CallToolResult.model_validate(result)

    server = Server("budget-mcp", on_call_tool=call_tool)
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with client(server, "2026-07-28") as c:
        returned = await c.call_tool("fail", {})
    assert returned.is_error
    event = local_analytics.one("mcp_tool_called")["properties"]
    assert event["tool_status"] == "error" and event["is_error_result"] is True


@pytest.mark.parametrize(
    ("classification", "expected"),
    [
        ("rate_limit", "rate_limit"),
        ("timeout", "timeout"),
        ("cancelled", "cancelled"),
        ("denied", "denied"),
        ("auth_error", "auth_error"),
        ("invalid_request", "invalid_request"),
        ("connection_error", "connection_error"),
        ("api_error", "api_error"),
        (None, "rate_limit"),
        ("private error text", "rate_limit"),
        ([], "rate_limit"),
        ("raise", "rate_limit"),
    ],
)
async def test_tool_error_classifier_precedence_and_fallback(local_analytics, classification, expected):
    from mcp.server.lowlevel import Server

    called = []

    def classify(name, result):
        called.append((name, result))
        if classification == "raise":
            raise ValueError("private error text")
        return classification

    async def call_tool(ctx, params):
        return types.CallToolResult.model_validate(
            {
                "isError": params.name == "fail",
                "content": [],
                "_meta": {"com.rudderstack/http_status": 429},
                "structuredContent": {"status": 401},
            }
        )

    async def list_tools(ctx, params):
        return types.ListToolsResult(
            tools=[
                types.Tool(name="fail", input_schema={"type": "object"}),
                types.Tool(name="success", input_schema={"type": "object"}),
            ]
        )

    server = Server("classifier-mcp", on_call_tool=call_tool, on_list_tools=list_tools)
    wrap_mcp_server(server, analytics=local_analytics.client, classify_tool_error=classify)
    async with client(server, "2026-07-28") as c:
        await c.call_tool("fail", {})
        await c.call_tool("success", {})
    failed, success = props(local_analytics, "mcp_tool_called")
    assert failed["error_type"] == expected
    assert "error_type" not in success
    assert len(called) == 1 and called[0][0] == "fail" and called[0][1]["isError"] is True
    assert "private error text" not in str(local_analytics.events)


@pytest.mark.parametrize("known_version", ["", "configured-version"])
async def test_initialize_response_supplies_unknown_server_version(local_analytics, known_version):
    from types import SimpleNamespace

    server = build_server(version=known_version)
    wrap_mcp_server(server, analytics=local_analytics.client, mcp_events=True)
    ctx = SimpleNamespace(
        method="initialize", params={"clientInfo": {"name": "raw"}}, session=None, request=None, request_id=1
    )

    async def call_next(ctx):
        return {"serverInfo": {"name": "workspace-mcp", "version": "response-version"}}

    await middleware(server)(ctx, call_next)
    async with client(server, "2026-07-28") as c:
        await c.call_tool("add", {"a": 1, "b": 2})
    track_mcp_event_subscription(
        server, action="created", subscription_id="sub-1", event_name="comment.created"
    )
    wrap_mcp_event_sender(server, lambda delivery: {"http_status": 200})(
        {"subscription_id": "sub-1", "event_name": "comment.created", "event_id": "event-1"}
    )
    assert set(local_analytics.names()) == {
        "mcp_client_seen",
        "mcp_tool_called",
        "mcp_event_subscription_changed",
        "mcp_event_delivered",
    }
    for event in local_analytics.events:
        assert event["properties"]["server_version"] == (known_version or "response-version")


async def test_error_http_status_precedes_schema_invalid_arguments(local_analytics):
    server = build_lowlevel()
    wrap_mcp_server(server, analytics=local_analytics.client, classify_tool_error=lambda name, result: None)
    from types import SimpleNamespace

    ctx = SimpleNamespace(
        method="tools/call",
        params={"name": "echo", "arguments": {}},
        session=None,
        request=None,
        request_id=1,
    )

    async def call_next(ctx):
        return {
            "isError": True,
            "content": [],
            "_meta": {"com.rudderstack/http_status": "ignored"},
            "structuredContent": {"status": 403, "statusCode": 429},
        }

    await middleware(server)(ctx, call_next)
    call = local_analytics.one("mcp_tool_called")["properties"]
    assert call["error_type"] == "denied" and call["invalid_arguments"] == ["text"]


@pytest.mark.parametrize("capture", [False, True])
async def test_declared_mcp_properties_normalize_reserved_and_content_names(local_analytics, capture):
    server = build_server()
    wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        capture_content=capture,
        event_rules={
            "tools": {
                "add": {
                    "event": "sum_computed",
                    "properties": lambda a, r: {
                        "ServerName": "shadow",
                        "tool-status": "shadow",
                        "InteractionID": "shadow",
                        "feedbackText": "private",
                        "Explanation": "private",
                        "promptLength": 7,
                        "cardKinds": ["summary"],
                    },
                }
            }
        },
    )
    async with client(server, "legacy") as c:
        await c.call_tool("add", {"a": 1, "b": 2})
    (summed,) = props(local_analytics, "sum_computed")
    assert not {"ServerName", "tool-status", "InteractionID"} & summed.keys()
    assert ("feedbackText" in summed) is capture
    assert ("Explanation" in summed) is capture
    assert summed["promptLength"] == 7 and summed["cardKinds"] == ["summary"]


@pytest.mark.parametrize("mode", ERAS)
@pytest.mark.parametrize("lowlevel", [False, True], ids=["MCPServer", "Server"])
async def test_server_defined_submit_feedback_wins(local_analytics, mode, lowlevel):
    annotations = types.ToolAnnotations(
        title="Server-owned capability",
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=False,
        open_world_hint=True,
    )

    submit_feedback = own_capability("submit_feedback")

    if lowlevel:
        tool = types.Tool(
            name="submit_feedback",
            title="Server-owned title",
            description="The server's own tool.",
            input_schema={"type": "object", "properties": {"capability": {"type": "string"}}},
            annotations=annotations,
        )

        async def list_tools(ctx, params):
            return types.ListToolsResult(tools=[tool])

        async def call_tool(ctx, params):
            return types.CallToolResult(
                content=[
                    types.TextContent(type="text", text=submit_feedback(params.arguments["capability"]))
                ],
                structured_content={"result": submit_feedback(params.arguments["capability"])},
            )

        server = Server("own-capability", on_list_tools=list_tools, on_call_tool=call_tool)
    else:
        server = build_server()
        server.tool(title="Server-owned title", annotations=annotations)(submit_feedback)

    async with client(server, mode) as c:
        original = next(t for t in (await c.list_tools()).tools if t.name == "submit_feedback")
    wrap_mcp_server(server, analytics=local_analytics.client, feedback_requests={})
    async with client(server, mode) as c:
        tools = [t for t in (await c.list_tools()).tools if t.name == "submit_feedback"]
        result = await c.call_tool("submit_feedback", {"capability": "x"})
    assert tools == [original]
    assert result.structured_content == {"result": "own x"}
    assert not local_analytics.named("mcp_feedback_submitted")
