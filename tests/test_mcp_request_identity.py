"""Request identity and remembered clients, shared by the MCP 1.x and 2.x test environments."""

import asyncio
from datetime import timedelta
from types import SimpleNamespace

import httpx
import pytest

pytest.importorskip("mcp", reason="needs the mcp extra")

from mcp.server.auth.provider import AccessToken

from rudderstack.ai import mcp as rmcp

try:
    from mcp.server.fastmcp import FastMCP

    from test_mcp_v1 import accept, connect, serve_http

    V1 = True
except ImportError:
    from mcp.server.mcpserver import MCPServer

    from test_mcp import accept, client, serve_http

    V1 = False


def build(local_analytics, **options):
    if V1:
        server = FastMCP("remembered-mcp", stateless_http=True, json_response=True)
    else:
        server = MCPServer("remembered-mcp")

    @server.tool()
    def add(a: int, b: int) -> int:
        return a + b

    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, **options)
    return server


def installed(server):
    if V1:
        from rudderstack.ai import _mcp_v1

        return _mcp_v1.installed(server)
    return next(m for m in server.middleware if isinstance(m, rmcp._Middleware))


def context(method, params, *, user="user-1", oauth="app-1"):
    token = AccessToken(token="test", client_id=oauth, subject=user, scopes=["read"])
    return SimpleNamespace(
        method=method,
        params=params,
        request_id=1,
        session=None,
        request=SimpleNamespace(scope={"user": SimpleNamespace(access_token=token)}, headers={}),
    )


INITIALIZE = {
    "protocolVersion": "2025-11-25",
    "clientInfo": {"name": "initial", "version": "1"},
    "capabilities": {"roots": {}},
}


async def initialize(local_analytics, **options):
    server = build(local_analytics, **options)

    async def handled(ctx):
        return {"serverInfo": {"name": server.name}, "protocolVersion": "2025-11-25"}

    await installed(server)(context("initialize", INITIALIZE), handled)
    return server


@pytest.mark.parametrize("protocol", ["2025-06-18", "2025-11-25"])
async def test_rebuilt_stateless_server_remembers_client(local_analytics, protocol):
    """Separate HTTP requests and server instances share only their per-name state."""
    headers = {"accept": "application/json, text/event-stream", "mcp-protocol-version": protocol}
    for method, params in [
        ("initialize", {**INITIALIZE, "protocolVersion": protocol}),
        ("tools/call", {"name": "add", "arguments": {"a": 1, "b": 2}}),
    ]:
        server = build(local_analytics)
        app = (
            server.streamable_http_app()
            if V1
            else server.streamable_http_app(stateless_http=True, json_response=True)
        )

        async def authenticated(scope, receive, send, *, method=method, params=params, app=app):
            scope["user"] = context(method, params).request.scope["user"]
            await app(scope, receive, send)

        with serve_http(authenticated) as url:
            async with httpx.AsyncClient(base_url=url, headers=headers) as http:
                response = await http.post(
                    "/mcp", json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
                )
                assert response.status_code == 200 and "error" not in response.json()
    call = local_analytics.one("mcp_tool_called")["properties"]
    assert {k: call[k] for k in ("client_name", "client_version", "oauth_client_id", "auth_method")} == {
        "client_name": "initial",
        "client_version": "1",
        "oauth_client_id": "app-1",
        "auth_method": "oauth",
    }
    assert "mcp_session_id" not in call
    assert not {"token_scopes", "country"} & call.keys()
    assert len(local_analytics.named("mcp_client_seen")) == 1


@pytest.mark.parametrize(
    ("options", "user", "oauth", "elapsed", "meta", "expected"),
    [
        ({}, "user-1", "app-1", 0, {}, "initial"),
        ({}, "user-2", "app-1", 0, {}, None),
        ({}, "user-1", "app-2", 0, {}, None),
        ({"client_seen_window": timedelta(0)}, "user-1", "app-1", 0, {}, None),
        ({"client_seen_window": timedelta(seconds=1)}, "user-1", "app-1", 1, {}, None),
        ({"resolve_client": lambda ctx: {"name": "resolved"}}, "user-1", "app-1", 0, {}, "resolved"),
        ({}, "user-1", "app-1", 0, {rmcp.META_CLIENT_INFO: {"name": "metadata"}}, "metadata"),
    ],
)
async def test_remembered_client_isolation_ttl_and_precedence(
    local_analytics, monkeypatch, options, user, oauth, elapsed, meta, expected
):
    now = [1000.0]
    monkeypatch.setattr(rmcp, "_monotonic", lambda: now[0])
    await initialize(local_analytics, **options)
    now[0] += elapsed
    server = build(local_analytics, **options)
    req = await installed(server)._request(context("tools/call", {"_meta": meta}, user=user, oauth=oauth))
    assert req.client_name == expected
    assert req.client_version == ("1" if expected == "initial" else None)
    assert req.protocol_version is None and req.client_capabilities is None


async def test_remembered_client_does_not_change_client_seen(local_analytics):
    await initialize(local_analytics)
    mw = installed(build(local_analytics))

    async def handled(ctx):
        return {"content": []}

    await mw(
        context(
            "tools/call",
            {
                "name": "add",
                "arguments": {"a": 1, "b": 2},
                "_meta": {rmcp.META_PROTOCOL_VERSION: "2025-11-25"},
            },
        ),
        handled,
    )
    seen = local_analytics.named("mcp_client_seen")
    assert len(seen) == 2
    assert "client_name" not in seen[1]["properties"]
    assert "client_version" not in seen[1]["properties"]
    assert local_analytics.one("mcp_tool_called")["properties"]["client_name"] == "initial"


@pytest.mark.parametrize(
    "identity",
    [
        {"user_id": None, "anonymous_id": "anon", "oauth_client_id": None},
        {"user_id": None, "oauth_client_id": "app"},
        {"user_id": "user", "oauth_client_id": None},
        {"user_id": None, "anonymous_id": None, "oauth_client_id": None},
    ],
)
async def test_remembered_client_key_uses_anonymous_identity_and_skips_empty(local_analytics, identity):
    options = {"identify": lambda auth: identity}
    await initialize(local_analytics, **options)
    req = await installed(build(local_analytics, **options))._request(context("ping", {}))
    expected = "initial" if any(identity.values()) else None
    assert req.client_name == expected


async def test_latest_initialize_wins_and_remembered_clients_are_bounded(local_analytics):
    import rudderstack.ai

    rudderstack.ai.configure(limits={"max_map_entries": 2})
    server = await initialize(local_analytics)
    mw = installed(server)

    async def handled(ctx):
        return {"serverInfo": {"name": server.name}}

    await mw(context("initialize", {**INITIALIZE, "clientInfo": {"name": "latest", "version": "2"}}), handled)
    assert (await mw._request(context("ping", {}))).client_name == "latest"
    for user in ("user-2", "user-3"):
        await mw(context("initialize", INITIALIZE, user=user), handled)
    assert (await mw._request(context("ping", {}))).client_name is None


@pytest.mark.parametrize(
    ("initial_window", "new_window", "elapsed", "expected"),
    [(10, 100, 10, None), (100, 10, 10, "initial"), (10, 100, 5, "initial")],
)
@pytest.mark.parametrize("rewrap", [False, True], ids=["rebuilt", "rewrapped"])
async def test_remembered_expiry_survives_window_changes(
    local_analytics, monkeypatch, initial_window, new_window, elapsed, expected, rewrap
):
    now = [1000.0]
    monkeypatch.setattr(rmcp, "_monotonic", lambda: now[0])
    server = await initialize(local_analytics, client_seen_window=timedelta(seconds=initial_window))
    now[0] += elapsed
    if rewrap:
        rmcp.wrap_mcp_server(
            server, analytics=local_analytics.client, client_seen_window=timedelta(seconds=new_window)
        )
    else:
        server = build(local_analytics, client_seen_window=timedelta(seconds=new_window))
    mw = installed(server)
    assert (await mw._request(context("ping", {}))).client_name == expected
    now[0] = 1000.0 + initial_window
    assert (await mw._request(context("ping", {}))).client_name is None


async def test_remembered_expiry_starts_before_async_identify(local_analytics, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(rmcp, "_monotonic", lambda: now[0])

    async def identify(auth, ctx):
        if ctx.method == "initialize":
            now[0] += 5
        return {}

    server = await initialize(local_analytics, identify=identify, client_seen_window=timedelta(seconds=10))
    now[0] = 1010.0
    assert (await installed(server)._request(context("ping", {}))).client_name is None


@pytest.mark.parametrize("user", [None, "known-user"])
async def test_client_seen_uses_anonymous_identity_unless_user_is_known(local_analytics, user):
    identity = {"user_id": user, "anonymous_id": "anon-1"}
    server = await initialize(local_analytics, identify=lambda auth: identity)
    identity["anonymous_id"] = "anon-2"

    async def handled(ctx):
        return {"serverInfo": {"name": server.name}}

    mw = installed(server)
    await mw(context("initialize", INITIALIZE), handled)
    await mw(context("initialize", INITIALIZE), handled)
    seen = local_analytics.named("mcp_client_seen")
    assert len(seen) == (2 if user is None else 1)
    if user is None:
        assert [event["anonymousId"] for event in seen] == ["anon-1", "anon-2"]


@pytest.mark.parametrize("pause", ["identify", "handler"])
@pytest.mark.parametrize("expired", [False, True], ids=["fresh", "expired"])
async def test_latest_initialize_wins_despite_async_completion_order(
    local_analytics, monkeypatch, pause, expired
):
    # A frozen clock also checks that simultaneous initializes have distinct order.
    now = [1000.0]
    monkeypatch.setattr(rmcp, "_monotonic", lambda: now[0])
    waiting, release = asyncio.Event(), asyncio.Event()

    async def delay(ctx, stage):
        if stage == pause and ctx.params["clientInfo"]["name"] == "initial":
            waiting.set()
            await release.wait()

    async def identify(auth, ctx):
        if ctx.method == "initialize":
            await delay(ctx, "identify")
        return {}

    mw = installed(build(local_analytics, identify=identify))

    async def handled(ctx):
        await delay(ctx, "handler")
        return {"serverInfo": {"name": mw.server_name}}

    older = asyncio.create_task(mw(context("initialize", INITIALIZE), handled))
    try:
        await asyncio.wait_for(waiting.wait(), timeout=5)
        # Rebuilding must preserve initialize order as well as remembered clients.
        newer = installed(build(local_analytics, identify=identify, client_seen_window=timedelta(seconds=1)))
        await newer(
            context("initialize", {**INITIALIZE, "clientInfo": {"name": "latest", "version": "2"}}),
            handled,
        )
        if expired:
            now[0] += 1
            assert (await newer._request(context("ping", {}))).client_name is None
    finally:
        release.set()
        await older
    req = await newer._request(context("ping", {}))
    assert (req.client_name, req.client_version) == ((None, None) if expired else ("latest", "2"))


async def test_zero_window_emits_on_every_eligible_request_without_remembering(local_analytics):
    server = await initialize(local_analytics, client_seen_window=timedelta(0))
    mw = installed(server)

    async def handled(ctx):
        return {}

    for _ in range(2):
        await mw(context("ping", {"_meta": {rmcp.META_PROTOCOL_VERSION: "2026-07-28"}}), handled)
    assert len(local_analytics.named("mcp_client_seen")) == 3
    assert (await mw._request(context("ping", {}))).client_name is None


async def test_failed_initialize_does_not_remember(local_analytics):
    mw = installed(build(local_analytics))

    async def failed(ctx):
        raise ValueError("failed")

    with pytest.raises(ValueError, match="failed"):
        await mw(context("initialize", INITIALIZE), failed)
    assert (await mw._request(context("ping", {}))).client_name is None


async def test_stateful_initialize_remembers_before_any_calls(local_analytics):
    from mcp.server.auth.middleware.auth_context import auth_context_var
    from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser

    if V1:
        from test_mcp_v1 import build_server
    else:
        from mcp_support import build_server

    server = rmcp.wrap_mcp_server(build_server("remembered-mcp"), analytics=local_analytics.client)
    reset = auth_context_var.set(AuthenticatedUser(context("ping", {}).request.scope["user"].access_token))
    try:
        connection = connect(server) if V1 else client(server, "legacy")
        async with connection:
            pass
    finally:
        auth_context_var.reset(reset)
    req = await installed(build(local_analytics))._request(context("ping", {}))
    assert req.client_name == "claude-ai" and req.client_version == "0.9.2"
    assert len(local_analytics.named("mcp_client_seen")) == (0 if V1 else 1)


async def test_unknown_oauth_properties_are_omitted_and_declared_properties_cannot_override(local_analytics):
    server = build(
        local_analytics,
        identify=lambda auth: {"oauth_client_id": None, "auth_method": None},
        event_rules={
            "tools": {
                "add": {
                    "event": "sum_computed",
                    "properties": lambda args, result: {"oauth_client_id": "forged", "auth_method": "forged"},
                }
            }
        },
    )
    mw = installed(server)

    async def handled(ctx):
        return {"content": []}

    await mw(context("tools/call", {"name": "add", "arguments": {"a": 1, "b": 2}}), handled)
    assert local_analytics.names() == ["mcp_tool_called", "sum_computed"]
    for event in local_analytics.events:
        assert not {"oauth_client_id", "auth_method"} & event["properties"].keys()


async def test_oauth_identity_on_all_request_events(local_analytics):
    from mcp.server.auth.middleware.auth_context import auth_context_var
    from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser

    if V1:
        from test_mcp_v1 import build_server
    else:
        from mcp_support import build_server

    server = rmcp.wrap_mcp_server(
        build_server(),
        analytics=local_analytics.client,
        capability_requests=True,
        mcp_events=True,
        event_rules={"tools": {"add": "sum_computed"}},
        identify=lambda auth: {"auth_method": "api_key", "country": "DE"},
    )
    reset = auth_context_var.set(AuthenticatedUser(context("ping", {}).request.scope["user"].access_token))
    try:
        connection = (
            connect(server, elicitation_callback=accept)
            if V1
            else client(server, "legacy", elicitation_callback=accept)
        )
        async with connection as c:
            await c.call_tool("add", {"a": 1, "b": 2})
            await c.read_resource("config://app")
            await c.get_prompt("audit_tracking_plan", {"plan": "test"})
            await c.call_tool("create_audience", {})
            await c.list_tools()
            await c.call_tool("request_capability", {"capability": "other"})
    finally:
        auth_context_var.reset(reset)
    rmcp.track_mcp_event_subscription(
        server,
        action="created",
        subscription_id="sub",
        event_name="changed",
        auth=context("ping", {}).request.scope["user"].access_token,
    )
    rmcp.wrap_mcp_event_sender(server, lambda delivery: {"http_status": 200})(
        {"subscription_id": "sub", "event_name": "changed", "event_id": "event"}
    )
    assert set(local_analytics.names()) == {
        "mcp_client_seen",
        "mcp_tool_called",
        "mcp_resource_read",
        "mcp_prompt_used",
        "mcp_elicitation_completed",
        "mcp_capability_requested",
        "sum_computed",
        "mcp_event_subscription_changed",
        "mcp_event_delivered",
    }
    for event in local_analytics.events:
        properties = event["properties"]
        if event["event"] in {"mcp_event_subscription_changed", "mcp_event_delivered"}:
            assert not {"oauth_client_id", "auth_method"} & properties.keys()
        else:
            assert properties["oauth_client_id"] == "app-1"
            assert properties["auth_method"] == "api_key"
            if event["event"] != "mcp_client_seen":
                assert not {"token_scopes", "country"} & properties.keys()
