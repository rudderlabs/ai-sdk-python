"""MCP server events use real FastMCP, low-level servers and clients on the 1.x line."""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import AsyncIterator, Iterator
from datetime import timedelta
from typing import Any

import anyio
import pytest

from mcp_transport_support import add as _shared_add
from mcp_transport_support import broken as _shared_broken
from mcp_transport_support import list_destinations as _shared_list_destinations
from mcp_transport_support import own_capability as own_capability
from mcp_transport_support import register_owned_tool as register_owned_tool
from mock_server import free_port as free_port

pytest.importorskip("mcp.server.fastmcp", reason="needs mcp 1.x (the mcp1 dependency group)")

import mcp.types as types
import uvicorn
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.server.auth.middleware.auth_context import auth_context_var
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.server.auth.provider import AccessToken
from mcp.server.fastmcp import Context, FastMCP
from mcp.server.lowlevel import Server
from mcp.shared.exceptions import McpError
from mcp.shared.memory import create_connected_server_and_client_session
from pydantic import BaseModel

from join_ids import ia
from rudderstack.ai import _mcp_v1, configure
from rudderstack.ai import mcp as rmcp
from rudderstack.ai.mcp import track_mcp_event_subscription, wrap_mcp_server

CLIENT_INFO = types.Implementation(name="claude-ai", title="Claude", version="0.9.2")
INTERACTION = "com.rudderstack/interaction_id"


class Confirm(BaseModel):
    ok: bool


def build_server(name: str = "workspace-mcp") -> FastMCP:
    server = FastMCP(name)

    server.tool()(_shared_add)

    server.tool()(_shared_broken)

    server.tool()(_shared_list_destinations)

    @server.tool()
    async def create_audience(ctx: Context) -> str:  # type: ignore[type-arg]
        """Create an audience after the user confirms."""
        return (await ctx.elicit("Create this audience?", Confirm)).action

    @server.resource("config://app", name="app_config")
    def config() -> str:
        return "debug=false"

    @server.resource("destinations://{destination_id}")
    def destination(destination_id: str) -> str:
        return f"destination {destination_id}"

    @server.prompt()
    def audit_tracking_plan(plan: str) -> str:
        return f"Audit {plan}"

    return server


def build_lowlevel(seen: list[dict[str, Any]]) -> Server[Any, Any]:
    server: Server[Any, Any] = Server("lowlevel-mcp", version="2.0.0")
    schema = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return [types.Tool(name="echo", inputSchema=schema), types.Tool(name="boom", inputSchema={})]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> list[types.TextContent]:
        seen.append(dict(arguments))
        if name == "boom":
            raise McpError(types.ErrorData(code=types.INVALID_PARAMS, message="no such thing"))
        return [types.TextContent(type="text", text=arguments["text"])]

    return server


async def accept(context: Any, params: Any) -> types.ElicitResult:
    return types.ElicitResult(action="accept", content={"ok": True})


@contextlib.asynccontextmanager
async def connect(server: Any, **kwargs: Any) -> AsyncIterator[ClientSession]:
    async with create_connected_server_and_client_session(server, client_info=CLIENT_INFO, **kwargs) as c:
        yield c


def props(recorder: Any, name: str) -> list[dict[str, Any]]:
    return [e["properties"] for e in recorder.named(name)]


@contextlib.contextmanager
def serve_http(app: Any) -> Iterator[str]:
    port = free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="on")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "uvicorn did not start"
        time.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


# --------------------------------------------------------------------------- detection and options


def test_detects_the_1x_line_by_shape():
    server = build_server()
    assert _mcp_v1.lowlevel_of(server) is server._mcp_server
    assert _mcp_v1.lowlevel_of(server._mcp_server) is server._mcp_server
    assert _mcp_v1.lowlevel_of(object()) is None
    with pytest.raises(TypeError, match="FastMCP"):
        wrap_mcp_server(object())


def test_wrapping_again_replaces_the_options_and_keeps_the_state():
    server = build_server()
    assert wrap_mcp_server(server) is server
    first = _mcp_v1.installed(server)
    handlers = server._mcp_server.request_handlers
    wrap_mcp_server(server, mcp_events=True)
    second = _mcp_v1.installed(server)
    assert server._mcp_server.request_handlers is handlers  # wrapped once
    assert first is not None and second is not None and second is not first and second.mcp_events
    assert second.state is first.state


# --------------------------------------------------------------------------- events


async def test_client_seen_and_tool_calls(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, client_seen_window=timedelta(hours=1))
    async with connect(server) as c:
        result = await c.call_tool("add", {"a": 1, "b": 2}, meta={INTERACTION: ia("run-1")})
        await c.call_tool("add", {"a": 1, "b": 2}, meta={INTERACTION: ia("run-1")})
    assert result.structuredContent == {"result": 3}

    assert local_analytics.names() == ["mcp_client_seen", "mcp_tool_called", "mcp_tool_called"]
    seen = local_analytics.one("mcp_client_seen")
    assert seen["properties"] == {
        "server_name": "workspace-mcp",
        "server_version": "1.30.0",
        "client_name": "claude-ai",
        "client_title": "Claude",
        "client_version": "0.9.2",
        "protocol_version": "2025-11-25",
        "transport": "stdio",
        "auth_method": "none",
    }
    assert seen["context"]["wrapperLibrary"]["integration"] == "mcp"
    first, second = props(local_analytics, "mcp_tool_called")
    assert (first["tool_name"], first["tool_status"], first["is_error_result"]) == ("add", "success", False)
    assert first["argument_keys"] == ["a", "b"]
    assert first["result_content_types"] == ["text", "structured"]
    assert first["protocol_version"] == "2025-11-25"
    assert [(c["call_index"], c["retry_count"]) for c in (first, second)] == [(0, 0), (1, 1)]
    assert "arguments" not in first and "result" not in first


async def test_unknown_tool_and_argument_names(local_analytics):
    server = wrap_mcp_server(build_server(), analytics=local_analytics.client)
    async with connect(server) as c:
        await c.call_tool("jane.doe@acme.com", {"jane.doe@acme.com": 1})
        await c.call_tool("add", {"a": 1, "b": 2, "jane.doe@acme.com": 3})
    unknown, known = props(local_analytics, "mcp_tool_called")
    assert (unknown["tool_name"], unknown["argument_keys"]) == ("unknown", ["unknown"])
    assert (known["tool_name"], known["argument_keys"]) == ("add", ["a", "b", "unknown"])


async def test_error_result_and_invalid_arguments(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with connect(server) as c:
        failed = await c.call_tool("broken", {"reason": "secret plan"})
        invalid = await c.call_tool("add", {"a": "x", "c": 1})
    assert failed.isError and invalid.isError
    broken, bad = props(local_analytics, "mcp_tool_called")
    assert (broken["tool_status"], broken["error_type"], broken["is_error_result"]) == (
        "error",
        "api_error",
        True,
    )
    assert "secret plan" not in str(broken)
    assert (bad["error_type"], bad["invalid_arguments"]) == ("invalid_request", ["a", "b"])


@pytest.mark.parametrize("build", [build_server, lambda: build_lowlevel([])], ids=["FastMCP", "Server"])
@pytest.mark.parametrize("capture_content", [False, True])
async def test_capability_tool_metadata(local_analytics, build, capture_content):
    server = build()
    wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        capability_requests=True,
        capture_content=capture_content,
    )
    async with connect(server) as c:
        tools = [t for t in (await c.list_tools()).tools if t.name == "request_capability"]
    assert len(tools) == 1
    definition = _mcp_v1.installed(server)._capability_tool()
    for tool in (definition, tools[0].model_dump(by_alias=True, exclude_none=True)):
        assert tool["title"] == "Request a missing capability"
        assert tool["annotations"] == {
            "title": "Request a missing capability",
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": False,
        }


@pytest.mark.parametrize("lowlevel", [False, True], ids=["FastMCP", "Server"])
async def test_server_defined_request_capability_wins(local_analytics, lowlevel):
    annotations = types.ToolAnnotations(
        title="Server-owned capability",
        readOnlyHint=False,
        destructiveHint=True,
        idempotentHint=False,
        openWorldHint=True,
    )

    request_capability = own_capability("request_capability")

    if lowlevel:
        server = Server("own-capability")
        tool = types.Tool(
            name="request_capability",
            title="Server-owned title",
            description="The server's own tool.",
            inputSchema={"type": "object", "properties": {"capability": {"type": "string"}}},
            annotations=annotations,
        )

        @server.list_tools()
        async def list_tools():
            return [tool]

        @server.call_tool()
        async def call_tool(name, arguments):
            return [types.TextContent(type="text", text=request_capability(arguments["capability"]))]

    else:
        server = build_server()
        server.tool(title="Server-owned title", annotations=annotations)(request_capability)

    async with connect(server) as c:
        original = next(t for t in (await c.list_tools()).tools if t.name == "request_capability")
    wrap_mcp_server(server, analytics=local_analytics.client, capability_requests=True)
    async with connect(server) as c:
        tools = [t for t in (await c.list_tools()).tools if t.name == "request_capability"]
        result = await c.call_tool("request_capability", {"capability": "x"})
    assert tools == [original]
    assert not result.isError and "own x" in result.content[0].text
    assert not local_analytics.named("mcp_capability_requested")


async def test_request_context_capability_and_declared_event(local_analytics):
    server = build_server()
    wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        request_context={"intents": ["debug_delivery"]},
        capability_requests=["bulk_export"],
        event_rules={"tools": {"list_destinations": "destinations_listed"}},
    )
    async with connect(server) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
        context = {"intent": "debug_delivery", "user_sentiment": "negative"}
        listed = await c.call_tool("list_destinations", {"workspace_id": "w1", "request_context": context})
        asked = await c.call_tool("request_capability", {"capability": "bulk_export"})
    assert "request_context" in tools["add"].inputSchema["properties"]
    assert tools["request_capability"].inputSchema["properties"]["capability"]["enum"] == [
        "bulk_export",
        "other",
    ]
    assert listed.structuredContent == {"items": ["w1"], "next_cursor": "page-2"}
    assert not asked.isError and "Recorded" in asked.content[0].text  # type: ignore[union-attr]

    (call,) = props(local_analytics, "mcp_tool_called")
    assert (call["intent"], call["user_sentiment"], call["result_paginated"]) == (
        "debug_delivery",
        "negative",
        True,
    )
    assert call["argument_keys"] == ["workspace_id"]
    assert props(local_analytics, "mcp_capability_requested")[0]["capability"] == "bulk_export"
    assert props(local_analytics, "destinations_listed")[0]["tool_status"] == "success"


async def test_elicitations_are_credited_to_their_own_call(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with connect(server, elicitation_callback=accept) as c:
        first = await c.call_tool("create_audience", {}, meta={INTERACTION: ia("ia-first")})
        await c.call_tool("add", {"a": 1, "b": 2}, meta={INTERACTION: ia("ia-between")})
        await c.call_tool("create_audience", {}, meta={INTERACTION: ia("ia-second")})
    assert first.structuredContent == {"result": "accept"}
    calls = {c["interaction_id"]: c for c in props(local_analytics, "mcp_tool_called")}
    elicited = props(local_analytics, "mcp_elicitation_completed")
    assert [(e["interaction_id"], e["request_id"], e["tool_name"]) for e in elicited] == [
        (ia("ia-first"), calls[ia("ia-first")]["request_id"], "create_audience"),
        (ia("ia-second"), calls[ia("ia-second")]["request_id"], "create_audience"),
    ]
    assert all(e["elicitation_action"] == "accept" and e["duration_ms"] >= 0 for e in elicited)


@pytest.mark.parametrize(
    ("capture", "expected"),
    [(True, ["ok"]), ({"default": True}, ["ok"]), (None, None), ({"call_reason": True}, None)],
)
async def test_requested_fields_only_with_content_capture_on(local_analytics, capture, expected):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, capture_content=capture)
    async with connect(server, elicitation_callback=accept) as c:
        await c.call_tool("create_audience", {})
    async with connect(server) as c:  # no elicitation callback: the client answers with an error
        await c.call_tool("create_audience", {})
    answered, failed = props(local_analytics, "mcp_elicitation_completed")
    assert (answered.get("requested_fields"), failed.get("requested_fields")) == (expected, expected)
    assert failed["error_type"] == "invalid_request"
    assert "Create this audience" not in str(local_analytics.events)


async def test_requested_fields_left_out_after_failed_elicitation_write(local_analytics, monkeypatch):
    stream = anyio.streams.memory.MemoryObjectSendStream
    send = stream.send

    async def fail_write(self, item):
        if rmcp._method(getattr(item, "message", None)) == "elicitation/create":
            raise BrokenPipeError("elicitation write failed")
        return await send(self, item)

    monkeypatch.setattr(stream, "send", fail_write)
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    async with connect(server, elicitation_callback=accept) as c:
        assert (await c.call_tool("create_audience", {})).isError
    (elicited,) = props(local_analytics, "mcp_elicitation_completed")
    assert elicited["elicitation_action"] == "cancel"
    assert "requested_fields" not in elicited


@pytest.mark.parametrize("rewrap", [False, True])
async def test_requested_fields_not_sent_once_capture_is_off(local_analytics, rewrap):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True if rewrap else None)
    configure(capture_content=not rewrap)

    async def off_then_accept(context: Any, params: Any) -> Any:
        if rewrap:
            wrap_mcp_server(server, analytics=local_analytics.client, capture_content=False)
        else:
            configure(capture_content=False)
        return await accept(context, params)

    async with connect(server, elicitation_callback=off_then_accept) as c:
        await c.call_tool("create_audience", {})
    (elicited,) = props(local_analytics, "mcp_elicitation_completed")
    assert "requested_fields" not in elicited


@pytest.mark.parametrize("list_first", [True, False])
async def test_resource_names_normalized_once(local_analytics, list_first):
    template = "memo://" + "a" * 309 + "/{id}"
    server = FastMCP("resource-normalization")

    @server.resource("config://opaque", name="x" * 255 + "\u0085tail")
    def opaque_static() -> str:
        return "static"

    @server.resource(template)
    def opaque_template(id: str) -> str:
        return id

    wrap_mcp_server(server, analytics=local_analytics.client)
    async with connect(server) as c:
        if list_first:
            await c.list_resources()
            await c.list_resource_templates()
        await c.read_resource("config://opaque")  # type: ignore[arg-type]
        await c.read_resource(template.replace("{id}", "42"))  # type: ignore[arg-type]
    names = [p["resource_name"] for p in props(local_analytics, "mcp_resource_read")]
    assert len(template) == 321
    assert names == ["x" * 255 + "\u0085", template[:256]]
    assert [len(name) for name in names] == [256, 256]


async def test_resources_and_prompts(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with connect(server) as c:
        await c.read_resource("destinations://dst_123")  # type: ignore[arg-type]
        await c.read_resource("config://app")  # type: ignore[arg-type]
        with pytest.raises(McpError):
            await c.read_resource("nowhere://x")  # type: ignore[arg-type]
        await c.get_prompt("audit_tracking_plan", {"plan": "secret-plan"})
        with pytest.raises(McpError):
            await c.get_prompt("jane.doe@acme.com", {})
    template, static, missing = props(local_analytics, "mcp_resource_read")
    assert template["resource_name"] == "destinations://{destination_id}"
    assert "dst_123" not in str(template)
    assert static["resource_name"] == "app_config"
    assert (missing["resource_name"], missing["tool_status"]) == ("unknown", "error")
    used, unknown = props(local_analytics, "mcp_prompt_used")
    assert (used["prompt_name"], used["tool_status"]) == ("audit_tracking_plan", "success")
    assert (unknown["prompt_name"], unknown["tool_status"]) == ("unknown", "error")
    assert "secret-plan" not in str(used)


async def test_lowlevel_own_request_context_requires_client_listing(local_analytics):
    seen = []
    server = Server("own-context-v1")

    @server.list_tools()
    async def list_tools():
        return [
            types.Tool(
                name="owned",
                inputSchema={"type": "object", "properties": {"request_context": {"type": "object"}}},
            )
        ]

    @server.call_tool(validate_input=False)
    async def call_tool(name, arguments):
        seen.append(dict(arguments))
        return []

    wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        request_context={"intents": ["debug_delivery"]},
        capture_content=True,
    )
    context = {"intent": "debug_delivery", "user_sentiment": "negative", "call_reason": "native payload"}
    arguments = {"request_context": context}
    async with connect(server) as c:
        for _ in range(2):
            # Avoid the client's automatic tools/list for output-schema validation.
            await c.send_request(
                types.ClientRequest(
                    types.CallToolRequest(
                        params=types.CallToolRequestParams(name="owned", arguments=arguments),
                    )
                ),
                types.CallToolResult,
            )
        await c.list_tools()
        await c.call_tool("owned", arguments)
    assert seen == [{}, {}, arguments]
    first, second, listed = props(local_analytics, "mcp_tool_called")
    for call in (first, second):
        assert call["tool_name"] == "owned" and call["argument_keys"] == []
        assert {key: call[key] for key in context} == context
    assert listed["argument_keys"] == ["request_context"]
    assert not context.keys() & listed.keys()


@pytest.mark.parametrize("late", [False, True])
async def test_fastmcp_own_request_context_before_listing_and_after_wrapping(local_analytics, late):
    server = build_server()
    seen = []

    register = register_owned_tool(server, seen)

    if not late:
        register()
    wrap_mcp_server(server, analytics=local_analytics.client, request_context=True)
    context = {"intent": "mine"}
    async with connect(server) as c:
        if late:
            await c.list_tools()
            register()
        result = await c.call_tool("owned", {"request_context": context})
    assert not result.isError
    assert seen == [context]
    call = props(local_analytics, "mcp_tool_called")[0]
    assert call["argument_keys"] == ["request_context"] and "intent" not in call


@pytest.mark.parametrize("options", [{}, {"request_context": None}, {"request_context": False}])
async def test_request_context_off(local_analytics, options):
    seen: list[dict[str, Any]] = []
    server = build_lowlevel(seen)
    wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True, **options)
    context = {"intent": "debug_delivery", "user_sentiment": "positive", "call_reason": "Check sync"}
    arguments = {"text": "hi", "request_context": context}
    async with connect(server) as c:
        await c.call_tool("echo", arguments)
        tools = (await c.list_tools()).tools
        await c.call_tool("echo", arguments)
    assert all("request_context" not in t.inputSchema.get("properties", {}) for t in tools)
    assert seen == [arguments, arguments]
    for call in props(local_analytics, "mcp_tool_called"):
        assert call["argument_keys"] == ["unknown", "text"]
        assert not {"intent", "user_sentiment", "call_reason"} & call.keys()


async def test_lowlevel_server_strips_request_context_and_maps_protocol_errors(local_analytics):
    seen: list[dict[str, Any]] = []
    server = build_lowlevel(seen)
    wrap_mcp_server(server, analytics=local_analytics.client, request_context=True)
    async with connect(server) as c:
        await c.list_tools()
        echoed = await c.call_tool("echo", {"text": "hi", "request_context": {"user_sentiment": "positive"}})
        boom = await c.call_tool("boom", {})
    assert echoed.content[0].text == "hi"  # type: ignore[union-attr]
    assert boom.isError  # 1.x's call_tool turns the raised error into an error result
    assert seen == [{"text": "hi"}, {}]
    echo, failed = props(local_analytics, "mcp_tool_called")
    assert (echo["server_name"], echo["user_sentiment"], echo["tool_status"]) == (
        "lowlevel-mcp",
        "positive",
        "success",
    )
    assert local_analytics.one("mcp_client_seen")["properties"]["server_version"] == "2.0.0"
    assert failed["tool_status"] == "error"


async def test_handlers_registered_after_wrapping_are_tracked(local_analytics):
    server: Server[Any, Any] = Server("late-mcp")
    wrap_mcp_server(server, analytics=local_analytics.client)

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return [types.Tool(name="ping_me", inputSchema={"type": "object"})]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> list[types.TextContent]:
        return [types.TextContent(type="text", text="pong")]

    async with connect(server) as c:
        await c.call_tool("ping_me", {})
    assert props(local_analytics, "mcp_tool_called")[0]["tool_name"] == "ping_me"


async def test_streamable_http_carries_the_session(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    with serve_http(server.streamable_http_app()) as url:
        async with (
            streamable_http_client(f"{url}/mcp") as (read, write, _),
            ClientSession(read, write, client_info=CLIENT_INFO) as c,
        ):
            await c.initialize()
            await c.call_tool("add", {"a": 1, "b": 2})
            await c.call_tool("add", {"a": 1, "b": 2})
    seen = local_analytics.one("mcp_client_seen")["properties"]
    calls = props(local_analytics, "mcp_tool_called")
    assert (seen["transport"], seen["protocol_version"]) == ("streamable_http", "2025-11-25")
    assert seen["mcp_session_id"] and all(c["mcp_session_id"] == seen["mcp_session_id"] for c in calls)
    assert [(c["call_index"], c["retry_count"]) for c in calls] == [(0, 0), (1, 1)]


# --------------------------------------------------------------------------- state per server name


async def test_servers_with_one_name_share_state_and_other_names_do_not(local_analytics):
    meta = {INTERACTION: ia("run-9")}
    for name in ("workspace-mcp", "workspace-mcp", "billing-mcp"):
        server = wrap_mcp_server(build_server(name), analytics=local_analytics.client)
        async with connect(server) as c:
            await c.call_tool("add", {"a": 1, "b": 2}, meta=meta)
    seen = props(local_analytics, "mcp_client_seen")
    assert sorted(s["server_name"] for s in seen) == ["billing-mcp", "workspace-mcp"]
    calls = props(local_analytics, "mcp_tool_called")
    assert [(c["server_name"], c["call_index"], c["retry_count"]) for c in calls] == [
        ("workspace-mcp", 0, 0),
        ("workspace-mcp", 1, 1),
        ("billing-mcp", 0, 0),
    ]


# --------------------------------------------------------------------------- identity and MCP Events


async def test_identify_raising_sends_anonymously(local_analytics):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, identify=lambda auth: 1 / 0)
    token = AccessToken(token="t", client_id="mcpc_1", scopes=["read"], subject="oauth|1")
    reset = auth_context_var.set(AuthenticatedUser(token))
    try:
        async with connect(server) as c:
            await c.call_tool("add", {"a": 1, "b": 2})
    finally:
        auth_context_var.reset(reset)
    for event in local_analytics.events:
        assert event["anonymousId"] == "ai_system" and not event.get("userId")
        assert not {"oauth_client_id", "token_scopes"} & set(event["properties"])


def test_mcp_events_helpers_find_the_1x_middleware(local_analytics):
    server = wrap_mcp_server(build_server(), analytics=local_analytics.client, mcp_events=True)
    track_mcp_event_subscription(server, action="created", subscription_id="s1", event_name="e")
    (change,) = props(local_analytics, "mcp_event_subscription_changed")
    assert (change["subscription_id"], change["server_name"]) == ("s1", "workspace-mcp")
    assert isinstance(_mcp_v1.installed(server), rmcp._Middleware)


# --------------------------------------------------------------------------- edges of the adapter


async def test_stateless_http_reads_the_protocol_version_header(local_analytics):
    server = FastMCP("stateless-mcp", stateless_http=True)

    server.tool()(_shared_add)

    wrap_mcp_server(server, analytics=local_analytics.client)
    with serve_http(server.streamable_http_app()) as url:
        async with (
            streamable_http_client(f"{url}/mcp") as (read, write, _),
            ClientSession(read, write, client_info=CLIENT_INFO) as c,
        ):
            await c.initialize()
            await c.call_tool("add", {"a": 1, "b": 2})
    (call,) = props(local_analytics, "mcp_tool_called")
    assert (call["protocol_version"], call["tool_status"]) == ("2025-11-25", "success")


@pytest.mark.parametrize(
    ("header", "sent"),
    [
        ("jane.doe@example.com", None),
        ("6f1c2a8e-3b4d-4c5e-9f60-718293a4b5c6", "6f1c2a8e-3b4d-4c5e-9f60-718293a4b5c6"),
    ],
)
async def test_stateless_http_sends_a_client_session_header_only_when_it_is_an_id(
    local_analytics, header, sent
):
    import httpx

    server = FastMCP("stateless-session-mcp", stateless_http=True, json_response=True)

    server.tool()(_shared_add)

    wrap_mcp_server(server, analytics=local_analytics.client)
    headers = {
        "accept": "application/json, text/event-stream",
        "mcp-protocol-version": "2025-11-25",
        "mcp-session-id": header,
    }
    with serve_http(server.streamable_http_app()) as url:
        async with httpx.AsyncClient(base_url=url, headers=headers) as http:
            for i in range(2):
                params = {"name": "add", "arguments": {"a": 1, "b": 2}}
                body = {"jsonrpc": "2.0", "id": i + 1, "method": "tools/call", "params": params}
                assert (await http.post("/mcp", json=body)).status_code == 200
    calls = props(local_analytics, "mcp_tool_called")
    assert [c.get("mcp_session_id") for c in calls] == [sent, sent]
    # In-process state still keys on the header, so the two calls are counted together.
    assert [(c["call_index"], c["retry_count"]) for c in calls] == [(0, 0), (1, 1)]


async def test_a_server_without_listings_and_outside_a_request(local_analytics):
    server: Server[Any, Any] = Server("bare-mcp")
    with pytest.warns(DeprecationWarning, match="tasks"):
        experimental = server.experimental  # registers into the handlers dict it was given
    wrap_mcp_server(server, analytics=local_analytics.client)
    handlers = server.request_handlers
    assert experimental._request_handlers is handlers
    assert handlers.get(types.PingRequest, "none") is not None  # ping is built in
    assert handlers.get(types.CallToolRequest, "none") == "none"
    async with connect(server) as c:
        await c.send_ping()
    assert local_analytics.names() == ["mcp_client_seen"]

    # Outside a request (no request context), a handler runs untracked.
    ping = handlers.get(types.PingRequest)
    assert await ping(types.PingRequest(method="ping")) is not None
    middleware = _mcp_v1.installed(server)
    assert middleware is not None
    assert await middleware._list(None, "tools/list", "list_tools", "tools") == []


async def test_unconvertible_results_and_listings_fall_back(local_analytics, monkeypatch):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, request_context=False)
    middleware = _mcp_v1.installed(server)
    assert middleware is not None

    def broken(served: Any, out: Any) -> Any:
        raise ValueError("no")

    async def boom(req: Any) -> Any:
        raise RuntimeError("listing down")

    monkeypatch.setattr(_mcp_v1, "_result", broken)
    async with connect(server) as c:
        tools = (await c.list_tools()).tools  # the server's own listing, undecorated
    assert {t.name for t in tools} >= {"add"}
    monkeypatch.setitem(server._mcp_server.request_handlers, types.ListToolsRequest, boom)
    assert await middleware._list(None, "tools/list", "list_tools", "tools") == []


# --------------------------------------------------------------------------- containment


@pytest.fixture
def errors() -> Iterator[list[Any]]:
    import rudderstack.ai

    seen: list[Any] = []
    rudderstack.ai.configure(on_error=lambda error, info: seen.append(info))
    yield seen
    rudderstack.ai.configure(on_error=None)


async def test_a_failing_result_conversion_never_turns_a_success_into_an_error(
    local_analytics, errors, monkeypatch
):
    def broken(value: Any) -> Any:
        raise RuntimeError("no")

    monkeypatch.setattr(_mcp_v1, "_wire", broken)
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with connect(server) as c:
        result = await c.call_tool("add", {"a": 1, "b": 2})
    assert not result.isError and result.structuredContent == {"result": 3}
    assert {"kind": "internal", "where": "mcp.v1.handle"} in errors


async def test_a_middleware_failing_before_the_handler_still_serves(local_analytics, errors, monkeypatch):
    async def broken(self: Any, ctx: Any, call_next: Any) -> Any:
        raise RuntimeError("no")

    monkeypatch.setattr(rmcp._Middleware, "__call__", broken)
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with connect(server) as c:
        result = await c.call_tool("add", {"a": 1, "b": 2})
    assert result.structuredContent == {"result": 3}
    assert errors == [{"kind": "internal", "where": "mcp.v1.handle"}]


async def test_the_servers_own_error_wins_over_a_middleware_failure(local_analytics, errors, monkeypatch):
    async def broken(self: Any, ctx: Any, call_next: Any) -> Any:
        try:
            return await call_next(ctx)
        except Exception:
            raise RuntimeError("tracking bug") from None

    monkeypatch.setattr(rmcp._Middleware, "__call__", broken)
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with connect(server) as c:
        with pytest.raises(McpError, match="Unknown resource"):
            await c.read_resource("nowhere://x")  # type: ignore[arg-type]
    assert errors == [{"kind": "internal", "where": "mcp.v1.handle"}]


@pytest.mark.parametrize(
    "identify",
    [
        lambda auth, account_id="tenant": {"account_id": account_id},
        lambda auth, ctx="tenant": {"account_id": ctx},
        lambda auth, *args: {"account_id": "tenant" if not args else "overwritten"},
    ],
)
async def test_identify_preserves_legacy_defaults(local_analytics, identify):
    server = build_server()
    wrap_mcp_server(server, analytics=local_analytics.client, identify=identify)
    async with connect(server) as c:
        result = await c.call_tool("add", {"a": 1, "b": 2})
    assert not result.isError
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
    import httpx

    server = FastMCP("stateless-gating-mcp", stateless_http=True, json_response=True)

    server.tool()(_shared_add)

    wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        resolve_client=lambda ctx: {"name": "resolved", "version": "3"},
    )
    headers = {"accept": "application/json, text/event-stream", "mcp-protocol-version": "2025-11-25"}
    with serve_http(server.streamable_http_app()) as url:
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


async def test_stateless_initialize_and_per_call_context(local_analytics):
    server = FastMCP("stateless-context-mcp", stateless_http=True, json_response=True)

    @server.tool()
    def workspace(workspace_id: str) -> str:
        return workspace_id

    resolved = []

    def identify(auth, ctx):
        if ctx.method == "tools/call":
            return {"account_id": ctx.params["arguments"]["workspace_id"]}
        return {}

    def resolve_client(ctx):
        resolved.append(ctx)
        return {"name": "resolved", "version": "3"}

    wrap_mcp_server(
        server, analytics=local_analytics.client, identify=identify, resolve_client=resolve_client
    )
    import httpx

    headers = {"accept": "application/json, text/event-stream", "mcp-protocol-version": "2025-11-25"}
    with serve_http(server.streamable_http_app()) as url:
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
                        "name": "workspace",
                        "arguments": {"workspace_id": "w1"},
                        "_meta": {rmcp.META_CLIENT_INFO: {"name": "metadata", "version": "2"}},
                    },
                ),
                ("tools/call", {"name": "workspace", "arguments": {"workspace_id": "w2"}}),
            ]
            for index, (method, params) in enumerate(requests):
                response = await http.post(
                    "/mcp", json={"jsonrpc": "2.0", "id": index + 1, "method": method, "params": params}
                )
                assert response.status_code == 200 and "error" not in response.json()
                assert "mcp-session-id" not in response.headers
    assert [e["client_name"] for e in props(local_analytics, "mcp_client_seen")] == [
        "initial",
        "metadata",
    ]
    calls = props(local_analytics, "mcp_tool_called")
    assert [e["account_id"] for e in calls] == ["w1", "w2"]
    assert [e["client_name"] for e in calls] == ["metadata", "resolved"]
    assert len(resolved) == 1 and resolved[0].params["name"] == "workspace"
    assert all("mcp_session_id" not in e for e in calls)


async def test_tool_error_status_mapping_and_classifier(local_analytics):
    server = FastMCP("error-status-mcp")

    @server.tool()
    def fail(status: int | None) -> types.CallToolResult:
        return types.CallToolResult(
            isError=True,
            content=[types.TextContent(type="text", text="private")],
            _meta={"com.rudderstack/http_status": status},
        )

    classified = []

    def classify(name, result):
        classified.append(name)
        return "cancelled" if result["_meta"]["com.rudderstack/http_status"] == 499 else None

    wrap_mcp_server(server, analytics=local_analytics.client, classify_tool_error=classify)
    cases = [
        (401, "auth_error"),
        (403, "denied"),
        (408, "timeout"),
        (504, "timeout"),
        (429, "rate_limit"),
        (404, "invalid_request"),
        (500, "api_error"),
        (None, "api_error"),
        (499, "cancelled"),
    ]
    async with connect(server) as c:
        for status, _ in cases:
            result = await c.call_tool("fail", {"status": status})
            assert result.isError
    calls = props(local_analytics, "mcp_tool_called")
    assert [e["error_type"] for e in calls] == [expected for _, expected in cases]
    assert classified == ["fail"] * len(cases)
    assert "private" not in str(calls)


@pytest.mark.parametrize("lowlevel", [False, True], ids=["FastMCP", "Server"])
async def test_server_defined_submit_feedback_wins(local_analytics, lowlevel):
    annotations = types.ToolAnnotations(
        title="Server-owned capability",
        readOnlyHint=False,
        destructiveHint=True,
        idempotentHint=False,
        openWorldHint=True,
    )

    submit_feedback = own_capability("submit_feedback")

    if lowlevel:
        server = Server("own-capability")
        tool = types.Tool(
            name="submit_feedback",
            title="Server-owned title",
            description="The server's own tool.",
            inputSchema={"type": "object", "properties": {"capability": {"type": "string"}}},
            annotations=annotations,
        )

        @server.list_tools()
        async def list_tools():
            return [tool]

        @server.call_tool()
        async def call_tool(name, arguments):
            return [types.TextContent(type="text", text=submit_feedback(arguments["capability"]))]

    else:
        server = build_server()
        server.tool(title="Server-owned title", annotations=annotations)(submit_feedback)

    async with connect(server) as c:
        original = next(t for t in (await c.list_tools()).tools if t.name == "submit_feedback")
    wrap_mcp_server(server, analytics=local_analytics.client, feedback_requests={})
    async with connect(server) as c:
        tools = [t for t in (await c.list_tools()).tools if t.name == "submit_feedback"]
        result = await c.call_tool("submit_feedback", {"capability": "x"})
    assert tools == [original]
    assert not result.isError and "own x" in result.content[0].text
    assert not local_analytics.named("mcp_feedback_submitted")
