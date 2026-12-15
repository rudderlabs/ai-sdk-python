"""mcp_session_id derived for requests with no session (SDK-7667), through the real MCP wrapper."""

from __future__ import annotations

import asyncio

import httpx
import pytest

pytest.importorskip("mcp.server.mcpserver", reason="needs the mcp extra")

import mcp_types as types
from mcp import Client

from mcp_support import CLIENT_INFO, build_server, serve_http
from rudderstack.ai import mcp as rmcp
from rudderstack.ai.mcp import wrap_mcp_server

CONVERSATION = "6F1C2A8E-3B4D-4C5E-9F60-718293A4B5C6"
HEADERS = {"accept": "application/json, text/event-stream", "mcp-protocol-version": "2025-11-25"}


async def accept(context, params):
    return types.ElicitResult(action="accept", content={"ok": True})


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


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def fake_clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(rmcp, "_monotonic", clock)
    return clock


async def test_inactivity_session_uses_arrival_before_async_identify(local_analytics, monkeypatch):
    clock = fake_clock(monkeypatch)
    second_arrival = clock.now + 29 * 60

    async def identify(auth):
        if clock.now == second_arrival:
            await asyncio.sleep(0)
            clock.now += 2 * 60
        return {"user_id": "u1"}

    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, identify=identify)
    async with Client(server, mode="2026-07-28", client_info=CLIENT_INFO) as client:
        await client.call_tool("add", {"a": 1, "b": 2})
        clock.now = second_arrival
        await client.call_tool("add", {"a": 1, "b": 2})

    first, second = calls(local_analytics)
    assert clock.now == second_arrival + 2 * 60
    assert first["mcp_session_id_source"] == second["mcp_session_id_source"] == "inactivity"
    assert second["mcp_session_id"] == first["mcp_session_id"]


def identity_from(identities):
    queue = iter(identities)
    return lambda auth: next(queue)


async def test_blank_user_id_does_not_merge_anonymous_callers(local_analytics):
    server = build_server()
    ids = [{"user_id": " ", "anonymous_id": "anon-a"}, {"user_id": " ", "anonymous_id": "anon-b"}]
    wrap_mcp_server(server, analytics=local_analytics.client, identify=identity_from(ids))
    with serve_http(server.streamable_http_app(stateless_http=True, json_response=True)) as url:
        await post_stateless(url, "claude-code")
        await post_stateless(url, "claude-code")

    first, second = calls(local_analytics)
    assert first["mcp_session_id"] != second["mcp_session_id"]
    assert first["retry_count"] == 0 and second["retry_count"] == 0


async def test_blank_user_id_alone_gets_no_inactivity_session(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, identify=lambda auth: {"user_id": " "})
    with serve_http(server.streamable_http_app(stateless_http=True, json_response=True)) as url:
        await post_stateless(url, "claude-code")

    (call,) = calls(local_analytics)
    assert not {"mcp_session_id", "mcp_session_id_source", "retry_count"} & call.keys()


async def test_oauth_client_ids_differing_after_the_cap_get_separate_sessions(local_analytics):
    server = build_server()
    prefix = "c" * rmcp.ID_MAX_CHARS
    ids = [{"oauth_client_id": prefix + "1"}, {"oauth_client_id": prefix + "2"}]
    wrap_mcp_server(server, analytics=local_analytics.client, identify=identity_from(ids))
    with serve_http(server.streamable_http_app(stateless_http=True, json_response=True)) as url:
        await post_stateless(url, "claude-code")
        await post_stateless(url, "claude-code")

    first, second = calls(local_analytics)
    assert first["oauth_client_id"] == second["oauth_client_id"]  # the event still carries the capped ID
    assert first["mcp_session_id"] != second["mcp_session_id"]
    assert first["retry_count"] == 0 and second["retry_count"] == 0


async def test_input_answered_after_the_window_takes_the_next_position_in_the_new_session(
    local_analytics, monkeypatch
):
    clock = fake_clock(monkeypatch)
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, identify=lambda auth: {"user_id": "u1"})
    async with Client(server, mode="2026-07-28", client_info=CLIENT_INFO, elicitation_callback=accept) as c:
        await c.call_tool("add", {"a": 1, "b": 2})
        first = await c.session.call_tool("create_audience", {}, allow_input_required=True)
        clock.now += 31 * 60
        key = next(iter(first.input_requests or {}))
        await c.call_tool(
            "create_audience",
            {},
            input_responses={key: types.ElicitResult(action="accept", content={"ok": True})},
            request_state=first.request_state,
        )
        await c.call_tool("create_audience", {})

    add, answered, after = calls(local_analytics)
    assert answered["mcp_session_id"] != add["mcp_session_id"]
    assert answered["mcp_session_id"] == after["mcp_session_id"]
    assert (answered["call_index"], after["call_index"]) == (0, 1)
    assert "retry_count" not in answered and "retry_count" not in after  # an answer is no retry


@pytest.mark.parametrize("blank", ["", " \t "])
async def test_blank_identify_override_is_absent_for_the_session_key_as_for_the_event(local_analytics, blank):
    from mcp.server.auth.middleware.auth_context import auth_context_var
    from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
    from mcp.server.auth.provider import AccessToken

    server = build_server()
    wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        identify=lambda auth: {"user_id": "u", "oauth_client_id": blank},
    )
    async with Client(server, mode="2026-07-28", client_info=CLIENT_INFO) as c:
        for client_id in ("app-a", "app-b"):
            token = AccessToken(token="t", client_id=client_id, scopes=[])
            reset = auth_context_var.set(AuthenticatedUser(token))
            try:
                await c.call_tool("add", {"a": 1, "b": 2})
            finally:
                auth_context_var.reset(reset)

    first, second = calls(local_analytics)
    # The override replaces the token's value for the event (no oauth_client_id), so the key has none either.
    assert "oauth_client_id" not in first and "oauth_client_id" not in second
    assert first["mcp_session_id"] == second["mcp_session_id"]


async def test_blank_and_empty_user_ids_share_one_session_and_counter(local_analytics):
    server = build_server()
    ids = [{"user_id": "  ", "anonymous_id": "anon-a"}, {"user_id": "", "anonymous_id": "anon-a"}]
    wrap_mcp_server(server, analytics=local_analytics.client, identify=identity_from(ids))
    with serve_http(server.streamable_http_app(stateless_http=True, json_response=True)) as url:
        await post_stateless(url, "claude-code")
        await post_stateless(url, "claude-code")

    first, second = calls(local_analytics)
    assert first["mcp_session_id"] == second["mcp_session_id"]
    assert (second["call_index"], second["retry_count"]) == (1, 1)
