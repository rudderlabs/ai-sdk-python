"""Request identity and remembered clients, shared by the MCP 1.x and 2.x test environments."""

import asyncio
import json
from contextlib import asynccontextmanager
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


@pytest.mark.parametrize("resolved", [None, {}, {"name": "\n", "version": " "}])
async def test_client_info_fallback_used_when_no_earlier_source_resolves(local_analytics, resolved):
    calls = []

    def fallback(ctx):
        calls.append(ctx)
        return {"name": ctx.request.headers["user-agent"], "version": "2"}

    mw = installed(build(local_analytics, resolve_client=lambda ctx: resolved, client_info_fallback=fallback))
    ctx = context(
        "tools/call",
        {
            "name": "add",
            "arguments": {"a": 1, "b": 2},
            "_meta": {rmcp.META_PROTOCOL_VERSION: "2026-07-28"},
        },
    )
    ctx.request.headers["user-agent"] = "fallback-client"

    async def handled(ctx):
        return {"content": []}

    assert await mw(ctx, handled) == {"content": []}
    assert calls == [ctx]
    for name in ("mcp_tool_called", "mcp_client_seen"):
        props = local_analytics.one(name)["properties"]
        assert (props["client_name"], props["client_version"]) == ("fallback-client", "2")


@pytest.mark.parametrize("resolve", [False, True], ids=["remembered-wins", "resolve-client-wins"])
async def test_client_info_fallback_runs_after_resolver_and_remembered_client(local_analytics, resolve):
    calls = []

    def fallback(ctx):
        calls.append(ctx)
        return {"name": "fallback"}

    options = {"client_info_fallback": fallback}
    if resolve:
        options["resolve_client"] = lambda ctx: {"name": "resolved"}
    await initialize(local_analytics, **options)
    mw = installed(build(local_analytics, **options))

    async def handled(ctx):
        return {"content": []}

    await mw(context("tools/call", {"name": "add", "arguments": {"a": 1, "b": 2}}), handled)
    props = local_analytics.one("mcp_tool_called")["properties"]
    assert props["client_name"] == ("resolved" if resolve else "initial")
    assert props.get("client_version") == (None if resolve else "1")
    assert calls == []


async def test_throwing_client_info_fallback_does_not_break_call(local_analytics):
    import rudderstack.ai

    errors = []
    rudderstack.ai.configure(on_error=lambda error, info: errors.append((error, info)))
    calls = []

    def fallback(ctx):
        calls.append(ctx)
        raise RuntimeError("fallback failed")

    mw = installed(build(local_analytics, client_info_fallback=fallback))
    ctx = context("tools/call", {"name": "add", "arguments": {"a": 1, "b": 2}})

    async def handled(ctx):
        return {"content": []}

    assert await mw(ctx, handled) == {"content": []}
    assert calls == [ctx]
    assert "client_name" not in local_analytics.one("mcp_tool_called")["properties"]
    assert {"kind": "user_callback", "where": "mcp.client_info_fallback"} in [info for _, info in errors]


@pytest.mark.parametrize("source", ["initialize", "meta", "session", "resolver"])
@pytest.mark.parametrize("label", ["name", "version"])
async def test_known_client_skips_client_info_fallback(local_analytics, source, label):
    calls = []
    options = {"client_info_fallback": lambda ctx: calls.append(ctx) or {"name": "fallback"}}
    info = {label: "7.1.0"}
    if source == "resolver":
        options["resolve_client"] = lambda ctx: info
    mw = installed(build(local_analytics, **options))
    ctx = context("initialize" if source == "initialize" else "tools/call", {})
    if source == "initialize":
        ctx.params["clientInfo"] = info
    elif source == "meta":
        ctx.params["_meta"] = {rmcp.META_CLIENT_INFO: info}
    elif source == "session":
        ctx.session = SimpleNamespace(client_params=SimpleNamespace(clientInfo=info))
    req = await mw._request(ctx)
    assert getattr(req, f"client_{label}") == "7.1.0"
    assert calls == []


@pytest.mark.parametrize("source", ["initialize", "meta", "session", "resolver"])
async def test_title_only_client_runs_client_info_fallback(local_analytics, source):
    calls = []
    resolver_calls = []
    info = {"title": "7.1.0"}
    options = {
        "client_info_fallback": lambda ctx: calls.append(ctx) or {"name": "fallback", "version": "2"},
        "resolve_client": lambda ctx: resolver_calls.append(ctx) or info,
    }
    mw = installed(build(local_analytics, **options))
    ctx = context("initialize" if source == "initialize" else "tools/call", {})
    if source == "initialize":
        ctx.params["clientInfo"] = info
    elif source == "meta":
        ctx.params["_meta"] = {rmcp.META_CLIENT_INFO: info}
    elif source == "session":
        ctx.session = SimpleNamespace(client_params=SimpleNamespace(clientInfo=info))
    req = await mw._request(ctx)
    assert (req.client_name, req.client_title, req.client_version) == (
        "fallback",
        "7.1.0" if source in ("initialize", "meta") else None,
        "2",
    )
    assert calls == [ctx]
    assert resolver_calls == [ctx]


@pytest.mark.parametrize("source", ["meta", "session", "resolver"])
@pytest.mark.parametrize("fallback_enabled", [False, True])
async def test_version_only_client_keeps_attribution_with_remembered_client(
    local_analytics, source, fallback_enabled
):
    await initialize(local_analytics)
    fallback_calls = []
    resolver_calls = []
    info = {"version": "7.1.0"}
    options = {"resolve_client": lambda ctx: resolver_calls.append(ctx) or info}
    if fallback_enabled:
        options["client_info_fallback"] = lambda ctx: (
            fallback_calls.append(ctx) or {"name": "fallback", "version": "2"}
        )
    mw = installed(build(local_analytics, **options))
    ctx = context("tools/call", {"name": "add", "arguments": {"a": 1, "b": 2}})
    if source == "meta":
        ctx.params["_meta"] = {rmcp.META_CLIENT_INFO: info}
    elif source == "session":
        ctx.session = SimpleNamespace(client_params=SimpleNamespace(clientInfo=info))

    async def handled(ctx):
        return {"content": []}

    req = await mw._request(ctx)
    assert (req.client_name, req.client_title, req.client_version) == (None, None, "7.1.0")
    assert not req.client_remembered
    resolver_calls.clear()
    await mw(ctx, handled)
    props = local_analytics.one("mcp_tool_called")["properties"]
    assert (props.get("client_name"), props.get("client_version")) == (None, "7.1.0")
    assert fallback_calls == []
    assert resolver_calls == ([ctx] if source == "resolver" else [])


@pytest.mark.parametrize("source", ["meta", "session", "resolver"])
@pytest.mark.parametrize("fallback_enabled", [False, True])
async def test_title_only_client_prefers_remembered_client_with_fallback(
    local_analytics, source, fallback_enabled
):
    await initialize(local_analytics)
    fallback_calls = []
    resolver_calls = []
    info = {"title": "7.1.0"}
    options = {"resolve_client": lambda ctx: resolver_calls.append(ctx) or info}
    if fallback_enabled:
        options["client_info_fallback"] = lambda ctx: (
            fallback_calls.append(ctx) or {"name": "fallback", "version": "2"}
        )
    mw = installed(build(local_analytics, **options))
    ctx = context("tools/call", {"name": "add", "arguments": {"a": 1, "b": 2}})
    if source == "meta":
        ctx.params["_meta"] = {rmcp.META_CLIENT_INFO: info}
    elif source == "session":
        ctx.session = SimpleNamespace(client_params=SimpleNamespace(clientInfo=info))

    async def handled(ctx):
        return {"content": []}

    req = await mw._request(ctx)
    assert (req.client_name, req.client_title, req.client_version) == (
        "initial",
        "7.1.0" if source == "meta" else None,
        "1",
    )
    assert req.client_remembered
    resolver_calls.clear()
    await mw(ctx, handled)
    props = local_analytics.one("mcp_tool_called")["properties"]
    assert (props.get("client_name"), props.get("client_version")) == ("initial", "1")
    assert fallback_calls == []
    assert resolver_calls == [ctx]


@pytest.mark.parametrize("info", [{}, {"title": "7.1.0"}])
async def test_blank_initialize_uses_fallback_despite_remembered_client(local_analytics, info):
    await initialize(local_analytics)
    calls = []
    mw = installed(
        build(
            local_analytics,
            client_info_fallback=lambda ctx: calls.append(ctx) or {"name": "fallback", "version": "2"},
        )
    )
    ctx = context("initialize", {**INITIALIZE, "clientInfo": info})
    req = await mw._request(ctx)
    assert (req.client_name, req.client_title, req.client_version) == ("fallback", info.get("title"), "2")
    assert not req.client_remembered
    assert calls == [ctx]


@pytest.mark.parametrize("protocol", ["2025-06-18", "2025-11-25"])
async def test_rebuilt_stateless_server_remembers_client(local_analytics, protocol):
    """Separate HTTP requests and server instances share only their per-name state."""
    headers = {"accept": "application/json, text/event-stream", "mcp-protocol-version": protocol}
    fallback_calls = []
    for method, params in [
        ("initialize", {**INITIALIZE, "protocolVersion": protocol}),
        ("tools/call", {"name": "add", "arguments": {"a": 1, "b": 2}}),
    ]:
        server = build(
            local_analytics,
            client_info_fallback=lambda ctx: fallback_calls.append(ctx) or {"name": "fallback"},
        )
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
    assert call["mcp_session_id_source"] == "inactivity"  # no transport session; an OAuth client ID is enough
    keys = [json.loads(k) for k, _ in rmcp._state_for(call["server_name"]).sessions.items()]
    assert [k[-3:-2] for k in keys] == [["initial"]]  # keyed by the remembered client name
    assert not {"token_scopes", "country"} & call.keys()
    assert len(local_analytics.named("mcp_client_seen")) == 1
    assert fallback_calls == []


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


@asynccontextmanager
async def v1_stateless_rpc(server, before_send=None):
    """A real stateless FastMCP session with OAuth metadata and an optional transport delay."""
    import anyio
    import mcp.types as types
    from mcp.shared.memory import create_client_server_memory_streams
    from mcp.shared.message import ServerMessageMetadata, SessionMessage

    class Transport:
        def __init__(self, stream):
            self.stream = stream

        def __getattr__(self, name):
            return getattr(self.stream, name)

        async def send(self, message):
            if before_send is not None:
                await before_send(message)
            await self.stream.send(message)

    async with create_client_server_memory_streams() as (client_streams, server_streams):
        client_read, client_write = client_streams
        server_read, server_write = server_streams
        lowlevel = server._mcp_server
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(
                lambda: lowlevel.run(
                    server_read,
                    Transport(server_write),
                    lowlevel.create_initialization_options(),
                    stateless=True,
                )
            )

            async def rpc(method, params):
                await client_write.send(
                    SessionMessage(
                        types.JSONRPCMessage(
                            types.JSONRPCRequest(jsonrpc="2.0", id=1, method=method, params=params)
                        ),
                        ServerMessageMetadata(request_context=context(method, params).request),
                    )
                )
                with anyio.fail_after(5):
                    return (await client_read.receive()).message.root

            try:
                yield rpc
            finally:
                tasks.cancel_scope.cancel()


@pytest.mark.skipif(not V1, reason="v1 initialize is handled by the session")
@pytest.mark.parametrize("expired", [False, True], ids=["fresh", "expired-marker"])
async def test_v1_initialize_response_order_uses_receipt(local_analytics, monkeypatch, expired):
    now = [1000.0]
    monkeypatch.setattr(rmcp, "_monotonic", lambda: now[0])
    waiting, release = asyncio.Event(), asyncio.Event()

    async def hold_response(message):
        waiting.set()
        await release.wait()

    async with v1_stateless_rpc(build(local_analytics), hold_response) as older_rpc:
        older = asyncio.create_task(older_rpc("initialize", INITIALIZE))
        try:
            await asyncio.wait_for(waiting.wait(), timeout=5)
            async with v1_stateless_rpc(
                build(local_analytics, client_seen_window=timedelta(seconds=10))
            ) as newer_rpc:
                response = await newer_rpc(
                    "initialize", {**INITIALIZE, "clientInfo": {"name": "newer", "version": "2"}}
                )
                assert response.result["serverInfo"]
            if expired:
                now[0] = 1010.0
                async with v1_stateless_rpc(build(local_analytics)) as rpc:
                    await rpc("tools/call", {"name": "add", "arguments": {"a": 1, "b": 2}})
                assert "client_name" not in local_analytics.one("mcp_tool_called")["properties"]
        finally:
            release.set()
            await older
    async with v1_stateless_rpc(build(local_analytics)) as rpc:
        await rpc("tools/call", {"name": "add", "arguments": {"a": 1, "b": 2}})
    call = local_analytics.named("mcp_tool_called")[-1]["properties"]
    assert call.get("client_name") == (None if expired else "newer")


@pytest.mark.skipif(not V1, reason="v1 initialize is handled by the session")
@pytest.mark.parametrize("elapsed", [9, 10, 11])
async def test_v1_remembered_expiry_starts_at_receipt(local_analytics, monkeypatch, elapsed):
    now = [1000.0]
    monkeypatch.setattr(rmcp, "_monotonic", lambda: now[0])

    async def delayed_send(message):
        now[0] = 1005.0

    async with v1_stateless_rpc(
        build(local_analytics, client_seen_window=timedelta(seconds=10)), delayed_send
    ) as rpc:
        await rpc("initialize", INITIALIZE)
    now[0] = 1000.0 + elapsed
    async with v1_stateless_rpc(build(local_analytics)) as rpc:
        await rpc("tools/call", {"name": "add", "arguments": {"a": 1, "b": 2}})
    call = local_analytics.one("mcp_tool_called")["properties"]
    assert call.get("client_name") == ("initial" if elapsed < 10 else None)


@pytest.mark.skipif(not V1, reason="v1 initialize is handled by the session")
async def test_v1_failed_newer_initialize_keeps_successful_client(local_analytics, monkeypatch):
    import mcp.types as types
    from mcp.server.session import ServerSession

    received_request = ServerSession._received_request

    async def fail_initialize(self, responder):
        req = responder.request.root
        if req.method == "initialize" and req.params.clientInfo.name == "failed":
            with responder:
                await responder.respond(types.ErrorData(code=types.INVALID_PARAMS, message="failed"))
            return
        await received_request(self, responder)

    monkeypatch.setattr(ServerSession, "_received_request", fail_initialize)
    async with v1_stateless_rpc(build(local_analytics)) as rpc:
        await rpc("initialize", INITIALIZE)
    async with v1_stateless_rpc(build(local_analytics)) as rpc:
        response = await rpc("initialize", {**INITIALIZE, "clientInfo": {"name": "failed", "version": "2"}})
        assert response.error.message == "failed"
    async with v1_stateless_rpc(build(local_analytics)) as rpc:
        await rpc("tools/call", {"name": "add", "arguments": {"a": 1, "b": 2}})
    assert local_analytics.one("mcp_tool_called")["properties"]["client_name"] == "initial"


@pytest.mark.skipif(not V1, reason="v1 initialize is handled by the session")
@pytest.mark.parametrize("failure", ["send-error", "cancel-send", "cancel-identify"])
async def test_v1_interrupted_initialize_drops_pending_and_keeps_client(
    local_analytics, monkeypatch, failure
):
    from rudderstack.ai import _mcp_v1

    async with v1_stateless_rpc(build(local_analytics)) as rpc:
        await rpc("initialize", INITIALIZE)
    readers = []
    reader_init = _mcp_v1._InitializeReader.__init__

    def observe_reader(self, *args):
        reader_init(self, *args)
        readers.append(self)

    monkeypatch.setattr(_mcp_v1._InitializeReader, "__init__", observe_reader)
    waiting = asyncio.Event()

    async def interrupted_send(message):
        if getattr(message.message.root, "result", {}).get("serverInfo"):
            if failure == "send-error":
                raise ValueError("send failed")
            if failure == "cancel-send":
                waiting.set()
                await asyncio.Event().wait()

    async def identify(auth, ctx):
        if failure == "cancel-identify" and ctx.method == "initialize":
            waiting.set()
            await asyncio.Event().wait()
        return {}

    async with v1_stateless_rpc(build(local_analytics, identify=identify), interrupted_send) as rpc:
        params = {**INITIALIZE, "clientInfo": {"name": "interrupted", "version": "2"}}
        if failure == "send-error":
            assert (await rpc("initialize", params)).error
        else:
            pending = asyncio.create_task(rpc("initialize", params))
            try:
                await asyncio.wait_for(waiting.wait(), timeout=5)
            finally:
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
    assert readers and all(not reader.pending for reader in readers)
    async with v1_stateless_rpc(build(local_analytics)) as rpc:
        await rpc("tools/call", {"name": "add", "arguments": {"a": 1, "b": 2}})
    assert local_analytics.one("mcp_tool_called")["properties"]["client_name"] == "initial"


@pytest.mark.skipif(not V1, reason="v1 initialize is handled by the session")
@pytest.mark.parametrize(
    ("receipt_window", "send_window", "expected"), [(0, 10, None), (10, 0, "initial"), (10, 100, "initial")]
)
async def test_v1_initialize_captures_window_before_rewrap(
    local_analytics, monkeypatch, receipt_window, send_window, expected
):
    now = [1000.0]
    monkeypatch.setattr(rmcp, "_monotonic", lambda: now[0])
    server = build(local_analytics, client_seen_window=timedelta(seconds=receipt_window))

    async def rewrap_before_send(message):
        rmcp.wrap_mcp_server(
            server, analytics=local_analytics.client, client_seen_window=timedelta(seconds=send_window)
        )

    async with v1_stateless_rpc(server, rewrap_before_send) as rpc:
        await rpc("initialize", INITIALIZE)
    async with v1_stateless_rpc(build(local_analytics)) as rpc:
        await rpc("tools/call", {"name": "add", "arguments": {"a": 1, "b": 2}})
        now[0] = 1010.0
        await rpc("tools/call", {"name": "add", "arguments": {"a": 1, "b": 2}})
    assert [event["properties"].get("client_name") for event in local_analytics.named("mcp_tool_called")] == [
        expected,
        None,
    ]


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


@pytest.mark.parametrize("feedback", [False, True])
async def test_oauth_identity_on_all_request_events(local_analytics, feedback):
    from mcp.server.auth.middleware.auth_context import auth_context_var
    from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser

    if V1:
        from test_mcp_v1 import build_server
    else:
        from mcp_support import build_server

    server = rmcp.wrap_mcp_server(
        build_server(),
        analytics=local_analytics.client,
        **({"feedback_requests": {}} if feedback else {"capability_requests": True}),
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
            await c.call_tool(
                "submit_feedback" if feedback else "request_capability",
                {"category": "other"} if feedback else {"capability": "other"},
            )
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
        "mcp_feedback_submitted" if feedback else "mcp_capability_requested",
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


# every client source goes through the shared client-info rules.
SENT = {
    "name": "agent for jane.doe@acme.com",
    "version": "v1.2.3",
    "title": "Jane's laptop jane.doe@acme.com",
}


@pytest.mark.parametrize("callback", ["resolve_client", "client_info_fallback"])
async def test_callback_clients_are_checked(local_analytics, callback):
    mw = installed(build(local_analytics, **{callback: lambda ctx: SENT}))
    req = await mw._request(context("tools/call", {}))
    assert (req.client_name, req.client_version) == ("agent for [email]", None)


async def test_user_agent_version_is_checked(local_analytics):
    mw = installed(build(local_analytics))
    ctx = context("tools/call", {})
    ctx.request.headers["user-agent"] = "Cursor/10.0.0.12"
    req = await mw._request(ctx)
    assert (req.client_name, req.client_version) == ("Cursor", None)


@pytest.mark.parametrize("named", [True, False], ids=["session-client", "title-only-session"])
async def test_session_client_title_is_checked(local_analytics, named):
    mw = installed(build(local_analytics))
    ctx = context("tools/call", {})
    info = {"name": "session-client", "title": SENT["title"]} if named else {"title": SENT["title"]}
    ctx.session = SimpleNamespace(client_params=SimpleNamespace(clientInfo=info))
    req = await mw._request(ctx)
    assert req.client_title == "Jane's laptop [email]"


async def test_remembered_client_is_stored_checked(local_analytics):
    mw = installed(build(local_analytics))

    async def handled(ctx):
        return {"serverInfo": {"name": "remembered-mcp"}, "protocolVersion": "2025-11-25"}

    await mw(context("initialize", {**INITIALIZE, "clientInfo": SENT}), handled)
    req = await mw._request(context("tools/call", {}))
    assert req.client_remembered
    assert (req.client_name, req.client_version) == ("agent for [email]", None)
