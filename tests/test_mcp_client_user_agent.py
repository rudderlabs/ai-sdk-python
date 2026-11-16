"""Shared User-Agent fixture and HTTP fallback parity on both MCP SDK lines."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

pytest.importorskip("mcp", reason="needs the mcp extra")

from rudderstack.ai import mcp as rmcp
from test_mcp_request_identity import V1, build, context, initialize, installed, serve_http

FIXTURE = json.loads(
    (Path(__file__).parents[1] / "spec/fixtures/mcp-client-user-agent-v0.1.json").read_text()
)


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["name"])
def test_client_from_user_agent(case):
    client = rmcp._client_from_user_agent(case["user_agent"])
    assert (
        {f"client_{key}": value for key, value in client.items()} if client is not None else None
    ) == case["expected"]


def test_products_match_shared_fixture():
    assert FIXTURE["products"] == rmcp._USER_AGENT_CLIENTS
    assert set(FIXTURE["versionless_products"]) == rmcp._USER_AGENT_VERSIONLESS
    assert rmcp._USER_AGENT_VERSION.pattern == FIXTURE["version_pattern"]
    assert rmcp._USER_AGENT_VERSION.flags == re.UNICODE  # no flags beyond the str default


@pytest.mark.parametrize(
    ("user_agent", "expected"),
    [
        ("\u00a0Cursor/1.0", {"name": "other"}),
        ("cur\u017for/1.0", {"name": "other"}),
        ("Cursor/1.0\n", {"name": "Cursor"}),
        ("Cursor/1.0\u00a0node", {"name": "Cursor"}),
        ("\t \t", None),
        ("constructor/1.0", {"name": "other"}),
        ("Cursor/" + "1" * 32, {"name": "Cursor", "version": "1" * 32}),
        ("Cursor/" + "1" * 33, {"name": "Cursor"}),
        ("Cursor/" + "1" * 300, {"name": "Cursor"}),
    ],
)
def test_ascii_token_and_version_boundaries(user_agent, expected):
    assert rmcp._client_from_user_agent(user_agent) == expected


async def call(local_analytics, user_agent, *, meta=None, **options):
    server = build(local_analytics, **options)
    app = (
        server.streamable_http_app()
        if V1
        else server.streamable_http_app(stateless_http=True, json_response=True)
    )
    headers = {
        "accept": "application/json, text/event-stream",
        "mcp-protocol-version": "2025-11-25",
        "user-agent": user_agent,
    }
    params = {"name": "add", "arguments": {"a": 1, "b": 2}}
    if meta is not None:
        params["_meta"] = meta
    with serve_http(app) as url:
        async with httpx.AsyncClient(base_url=url, headers=headers) as http:
            response = await http.post(
                "/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params}
            )
            assert response.status_code == 200 and "error" not in response.json()
    return local_analytics.one("mcp_tool_called")["properties"]


async def test_known_user_agent_names_tool_client(local_analytics):
    props = await call(local_analytics, "claude-code/2.1.322 (cli)")
    assert (props["client_name"], props["client_version"]) == ("claude-code", "2.1.322")
    assert "mcp_session_id" not in props
    assert not local_analytics.named("mcp_client_seen")


async def test_stateless_empty_client_info_names_client_seen(local_analytics):
    await call(local_analytics, "claude-code/2.1.322 (cli)", meta={rmcp.META_CLIENT_INFO: {}})
    for event in ("mcp_tool_called", "mcp_client_seen"):
        props = local_analytics.one(event)["properties"]
        assert (props["client_name"], props["client_version"]) == ("claude-code", "2.1.322")


async def test_unknown_user_agent_never_leaks_header(local_analytics):
    user_agent = "jane.doe@example.com/9.9 secret-agent"
    props = await call(local_analytics, user_agent, meta={rmcp.META_CLIENT_INFO: {}})
    assert props["client_name"] == "other" and "client_version" not in props
    seen = local_analytics.one("mcp_client_seen")["properties"]
    assert seen["client_name"] == "other" and "client_version" not in seen
    assert user_agent not in json.dumps(local_analytics.events)
    assert "jane.doe" not in json.dumps(local_analytics.events)


async def test_app_fallback_wins(local_analytics):
    props = await call(
        local_analytics,
        "claude-code/2.1.322",
        client_info_fallback=lambda ctx: {"name": "app-client", "version": "3"},
    )
    assert (props["client_name"], props["client_version"]) == ("app-client", "3")


@pytest.mark.parametrize("source", ["initialize", "meta", "session", "resolver", "remembered"])
@pytest.mark.parametrize("label", ["name", "version"])
async def test_earlier_client_sources_win(local_analytics, source, label):
    options = {}
    info = {label: "known"}
    if source == "resolver":
        options["resolve_client"] = lambda ctx: info
    if source == "remembered":
        await initialize(local_analytics)
    mw = installed(build(local_analytics, **options))
    ctx = context("initialize" if source == "initialize" else "tools/call", {})
    ctx.request.headers["user-agent"] = "Cursor/1.7.4"
    if source == "initialize":
        ctx.params["clientInfo"] = info
    elif source == "meta":
        ctx.params["_meta"] = {rmcp.META_CLIENT_INFO: info}
    elif source == "session":
        ctx.session = SimpleNamespace(client_params=SimpleNamespace(clientInfo=info))
    req = await mw._request(ctx)
    assert (req.client_name, req.client_version) == (
        ("initial", "1")
        if source == "remembered"
        else ("known", None)
        if label == "name"
        else (None, "known")
    )


async def test_title_only_http_client_prefers_remembered_client(local_analytics):
    await initialize(local_analytics)
    ctx = context("tools/call", {"_meta": {rmcp.META_CLIENT_INFO: {"title": "title"}}})
    ctx.request.headers["user-agent"] = "Cursor/1.7.4"
    req = await installed(build(local_analytics))._request(ctx)
    assert (req.client_name, req.client_title, req.client_version) == ("initial", "title", "1")
    assert req.client_remembered


@pytest.mark.parametrize("request_source", ["initialize", "meta"])
@pytest.mark.parametrize("label", ["name", "version", "both"])
@pytest.mark.parametrize("title", [None, "", " \u0007 ", "Request title"])
async def test_request_client_never_inherits_another_client_title(
    local_analytics, request_source, label, title
):
    info = {"name": "request-client", "version": "2"}
    if label != "both":
        info.pop("version" if label == "name" else "name")
    if title is not None:
        info["title"] = title
    ctx = context("initialize" if request_source == "initialize" else "tools/call", {})
    if request_source == "initialize":
        ctx.params["clientInfo"] = info
        ctx.params["_meta"] = {rmcp.META_CLIENT_INFO: {"title": "Meta title"}}
    else:
        ctx.params["_meta"] = {rmcp.META_CLIENT_INFO: info}
    ctx.session = SimpleNamespace(
        client_params=SimpleNamespace(
            clientInfo={"name": "session-client", "version": "1", "title": "Session title"}
        )
    )
    mw = installed(build(local_analytics))

    req = await mw._request(ctx)
    mw._client_seen(req)
    props = local_analytics.one("mcp_client_seen")["properties"]
    assert (props.get("client_name"), props.get("client_version")) == (info.get("name"), info.get("version"))
    if title == "Request title":
        assert props["client_title"] == title
    else:
        assert "client_title" not in props


@pytest.mark.parametrize("request_source", ["initialize", "meta"])
@pytest.mark.parametrize("source", ["resolver", "remembered", "app", "user-agent"])
@pytest.mark.parametrize("title", [None, "Request title"])
async def test_fallback_never_inherits_non_request_client_title(
    local_analytics, request_source, source, title
):
    options = {}
    if source == "remembered":
        await initialize(local_analytics)
    if source in ("resolver", "app"):
        callback = "resolve_client" if source == "resolver" else "client_info_fallback"
        options[callback] = lambda ctx: {"name": "fallback", "version": "3", "title": "Callback title"}
    ctx = context("initialize" if request_source == "initialize" else "tools/call", {})
    info = {} if title is None else {"title": title}
    if request_source == "initialize":
        ctx.params["clientInfo"] = info
    else:
        ctx.params["_meta"] = {rmcp.META_CLIENT_INFO: info}
    ctx.session = SimpleNamespace(client_params=SimpleNamespace(clientInfo={"title": "Session title"}))
    ctx.request.headers["user-agent"] = "Cursor/1.7.4"
    mw = installed(build(local_analytics, **options))

    req = await mw._request(ctx)
    assert (req.client_name, req.client_version) == (
        ("fallback", "3")
        if source in ("resolver", "app")
        else ("initial", "1")
        if source == "remembered" and request_source == "meta"
        else ("Cursor", "1.7.4")
    )
    assert req.client_title == title
    mw._client_seen(req)
    props = local_analytics.named("mcp_client_seen")[-1]["properties"]
    if title is None:
        assert "client_title" not in props
    else:
        assert props["client_title"] == title


async def test_session_client_keeps_its_own_title(local_analytics):
    ctx = context("tools/call", {})
    ctx.session = SimpleNamespace(
        client_params=SimpleNamespace(
            clientInfo={"name": "session-client", "version": "1", "title": "Session title"}
        )
    )
    mw = installed(build(local_analytics))
    req = await mw._request(ctx)
    mw._client_seen(req)
    props = local_analytics.one("mcp_client_seen")["properties"]
    assert (props["client_name"], props["client_version"], props["client_title"]) == (
        "session-client",
        "1",
        "Session title",
    )


@pytest.mark.parametrize("blank", ["", " \u0007 "])
async def test_stdio_title_only_initialize_keeps_title_on_first_tool_call(local_analytics, blank):
    server = build(local_analytics)
    if V1:
        import mcp.types as types
        from mcp.shared.memory import create_connected_server_and_client_session

        connection = create_connected_server_and_client_session(
            server,
            client_info=types.Implementation(name=blank, version=blank, title="Session title"),
        )
    else:
        import mcp_types as types
        from mcp import Client

        connection = Client(
            server,
            mode="legacy",
            client_info=types.Implementation(name=blank, version=blank, title="Session title"),
        )

    async with connection as client:
        result = await client.call_tool("add", {"a": 1, "b": 2})
        assert not (result.isError if V1 else result.is_error)

    assert local_analytics.one("mcp_tool_called")["properties"]["tool_status"] == "success"
    props = local_analytics.one("mcp_client_seen")["properties"]
    assert props["transport"] == "stdio"
    assert props["client_title"] == "Session title"
    assert "client_name" not in props and "client_version" not in props


@pytest.mark.parametrize("callback", ["resolve_client", "client_info_fallback"])
@pytest.mark.parametrize("resolved", [{}, {"title": "Callback title"}])
async def test_unnamed_callback_keeps_title_only_session(local_analytics, callback, resolved):
    mw = installed(build(local_analytics, **{callback: lambda ctx: resolved}))
    ctx = context("tools/call", {})
    ctx.request = None
    ctx.session = SimpleNamespace(
        client_params=SimpleNamespace(clientInfo={"name": "", "version": "", "title": "Session title"})
    )

    req = await mw._request(ctx)
    assert (req.client_name, req.client_version, req.client_title) == (None, None, "Session title")


@pytest.mark.parametrize("title_source", ["initialize", "meta"])
@pytest.mark.parametrize("source", ["session", "resolver"])
@pytest.mark.parametrize("label", ["name", "version"])
async def test_title_only_request_keeps_earlier_client_source(local_analytics, title_source, source, label):
    resolver_calls = []
    fallback_calls = []
    info = {label: "known"}
    mw = installed(
        build(
            local_analytics,
            resolve_client=lambda ctx: resolver_calls.append(ctx) or info,
            client_info_fallback=lambda ctx: fallback_calls.append(ctx) or {"name": "fallback"},
        )
    )
    ctx = context("initialize" if title_source == "initialize" else "tools/call", {})
    if title_source == "initialize":
        ctx.params["clientInfo"] = {"title": "Request title"}
    else:
        ctx.params["_meta"] = {rmcp.META_CLIENT_INFO: {"title": "Request title"}}
    if source == "session":
        ctx.session = SimpleNamespace(client_params=SimpleNamespace(clientInfo=info))
    ctx.request.headers["user-agent"] = "Cursor/1.7.4"

    req = await mw._request(ctx)
    assert (req.client_name, req.client_version) == (("known", None) if label == "name" else (None, "known"))
    assert req.client_title == "Request title"
    assert resolver_calls == ([ctx] if source == "resolver" else [])
    assert fallback_calls == []


@pytest.mark.parametrize("title_source", ["initialize", "meta"])
@pytest.mark.parametrize("source", ["app", "user-agent", "empty-app", "title-only-app"])
async def test_fallback_keeps_request_client_title(local_analytics, title_source, source):
    options = {}
    if source != "user-agent":
        result = {
            "app": {"name": "app-client", "version": "3", "title": "Fallback title"},
            "empty-app": {},
            "title-only-app": {"title": "Fallback title"},
        }[source]
        options["client_info_fallback"] = lambda ctx: result
    mw = installed(build(local_analytics, **options))
    ctx = context("initialize" if title_source == "initialize" else "tools/call", {})
    title = {"title": "  Request \u0007title "}
    if title_source == "initialize":
        ctx.params["clientInfo"] = title
    else:
        ctx.params["_meta"] = {rmcp.META_CLIENT_INFO: title}
    ctx.request.headers["user-agent"] = "Cursor/1.7.4"

    req = await mw._request(ctx)
    assert (req.client_name, req.client_title, req.client_version) == (
        ("app-client", "Request title", "3") if source == "app" else ("Cursor", "Request title", "1.7.4")
    )
    mw._client_seen(req)
    props = local_analytics.one("mcp_client_seen")["properties"]
    assert (props["client_name"], props["client_title"], props["client_version"]) == (
        req.client_name,
        req.client_title,
        req.client_version,
    )


@pytest.mark.parametrize("source", ["resolver", "app", "user-agent"])
async def test_title_only_http_meta_keeps_title_in_events(local_analytics, source):
    options = {}
    if source != "user-agent":
        callback = "resolve_client" if source == "resolver" else "client_info_fallback"
        options[callback] = lambda ctx: {"name": "known", "version": "2", "title": "Callback title"}
    await call(
        local_analytics,
        "Cursor/1.7.4",
        meta={rmcp.META_CLIENT_INFO: {"title": "Request title"}},
        **options,
    )
    for event in ("mcp_tool_called", "mcp_client_seen"):
        props = local_analytics.one(event)["properties"]
        assert (props["client_name"], props["client_version"]) == (
            ("Cursor", "1.7.4") if source == "user-agent" else ("known", "2")
        )
        if event == "mcp_client_seen":
            assert props["client_title"] == "Request title"


@pytest.mark.parametrize("result", [None, {}, {"name": " ", "version": ""}])
async def test_empty_app_fallback_uses_user_agent(local_analytics, result):
    calls = []
    props = await call(
        local_analytics,
        "Claude/1.0",
        client_info_fallback=lambda ctx: calls.append(ctx) or result,
    )
    assert len(calls) == 1
    assert (props["client_name"], props["client_version"]) == ("Anthropic/ClaudeAI", "1.0")


async def test_raising_app_fallback_uses_user_agent(local_analytics):
    def fallback(ctx):
        raise RuntimeError("boom")

    props = await call(local_analytics, "Cursor/1.7.4", client_info_fallback=fallback)
    assert (props["client_name"], props["client_version"]) == ("Cursor", "1.7.4")


async def test_non_http_request_stays_unnamed(local_analytics):
    ctx = context("tools/call", {"name": "add", "arguments": {"a": 1, "b": 2}})
    ctx.request = None

    async def handled(ctx):
        return {"content": []}

    await installed(build(local_analytics))(ctx, handled)
    assert "client_name" not in local_analytics.one("mcp_tool_called")["properties"]


class _Raising(dict):
    """A client callback result whose getter raises for one key."""

    def __init__(self, key, **values):
        super().__init__(values)
        self.key = key

    def get(self, key, default=None):
        if key == self.key:
            raise RuntimeError("boom")
        return super().get(key, default)


@pytest.mark.parametrize("option", ["resolve_client", "client_info_fallback"])
@pytest.mark.parametrize("result", [_Raising("name"), _Raising("version", name="app-client")])
async def test_raising_callback_result_falls_through_to_user_agent(local_analytics, option, result):
    props = await call(local_analytics, "Cursor/1.7.4", **{option: lambda ctx: result})
    assert (props["client_name"], props["client_version"]) == ("Cursor", "1.7.4")


def _cancelled():
    import asyncio

    future = asyncio.get_running_loop().create_future()
    future.cancel()
    return future.result()


@pytest.mark.parametrize("option", ["resolve_client", "client_info_fallback"])
async def test_callback_raising_cancelled_error_falls_through(local_analytics, option):
    props = await call(local_analytics, "Cursor/1.7.4", **{option: lambda ctx: _cancelled()})
    assert (props["client_name"], props["client_version"]) == ("Cursor", "1.7.4")
