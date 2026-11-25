"""SDK-6870: a server's own request_capability / submit_feedback, cancelled during the per-call listing.

The SDK-handled tools of the same name stay off: a native tool's cancelled first call is an ordinary
counted call, so its retry gets call_index 1 and retry_count 1, as in the Node.js SDK.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.metadata
from typing import Any

import anyio
import pytest

from join_ids import ia
from rudderstack.ai import mcp as rmcp

pytest.importorskip("mcp")
V1 = importlib.metadata.version("mcp").startswith("1.")
types = importlib.import_module("mcp.types" if V1 else "mcp_types")
Server = importlib.import_module("mcp.server.lowlevel").Server
INTERACTION = "com.rudderstack/interaction_id"
NATIVE = [rmcp.CAPABILITY_TOOL, rmcp.FEEDBACK_TOOL]


def _options(name: str) -> dict[str, Any]:
    if name == rmcp.CAPABILITY_TOOL:
        return {"capability_requests": {"capabilities": ["bulk_export"]}}
    return {"feedback_requests": {"capabilities": ["bulk_export"]}}


def _highlevel(name: str) -> Any:
    module = importlib.import_module("mcp.server.fastmcp" if V1 else "mcp.server.mcpserver")
    server = (module.FastMCP if V1 else module.MCPServer)("native-mcp")

    def native(topic: str = "") -> str:
        return "noted"

    server.tool(name=name)(native)
    return server


def _lowlevel(name: str) -> Any:
    tool = types.Tool(
        name=name, **({"inputSchema": {"type": "object"}} if V1 else {"input_schema": {"type": "object"}})
    )

    async def list_tools(*args):
        return types.ListToolsResult(tools=[tool])

    async def call_tool(*args):
        return types.CallToolResult(content=[types.TextContent(type="text", text="noted")])

    if not V1:
        return Server("native-mcp", on_list_tools=list_tools, on_call_tool=call_tool)
    server = Server("native-mcp")
    for request_type, handler in [(types.ListToolsRequest, list_tools), (types.CallToolRequest, call_tool)]:

        async def handle(request, handler=handler):
            return types.ServerResult(await handler(request))

        server.request_handlers[request_type] = handle
    return server


@contextlib.asynccontextmanager
async def _connect(server: Any):
    if V1:
        memory = importlib.import_module("mcp.shared.memory")
        async with memory.create_connected_server_and_client_session(server) as session:
            yield session
    else:
        from mcp import Client

        async with Client(server, mode="legacy") as client:
            yield client.session


async def _call(session: Any, name: str) -> None:
    meta = {INTERACTION: ia("native-cancel")}
    params = types.CallToolRequestParams(name=name, arguments={}, _meta=meta)
    await session.send_request(
        types.CallToolRequest(**({"method": "tools/call"} if V1 else {}), params=params), types.CallToolResult
    )


async def _cancel_first_call(server: Any, session: Any, name: str) -> None:
    """The first call's per-call listing never resolves: the client gives up on it."""
    middleware = rmcp._installed(server)
    real, started = middleware._list, anyio.Event()

    async def hanging(*args: Any, **kwargs: Any) -> Any:
        started.set()
        await anyio.sleep_forever()

    middleware._list = hanging
    request_id = getattr(session, "_request_id", None)  # mcp 1.x: the id the next request gets
    try:
        with anyio.move_on_after(0.3) as scope:
            await _call(session, name)
        assert scope.cancel_called and started.is_set()
        if V1:
            # The mcp 1.x client does not tell the server when it stops waiting; real clients do.
            await session.send_notification(
                types.ClientNotification(
                    types.CancelledNotification(
                        method="notifications/cancelled",
                        params=types.CancelledNotificationParams(
                            requestId=request_id, reason="client gave up"
                        ),
                    )
                )
            )
    finally:
        middleware._list = real


async def _wait_for(recorder: Any, count: int) -> list[dict[str, Any]]:
    with anyio.fail_after(5):
        while len(recorder.named("mcp_tool_called")) < count:  # noqa: ASYNC110
            await anyio.sleep(0.02)
    return [e["properties"] for e in recorder.named("mcp_tool_called")]


@pytest.mark.parametrize("name", NATIVE)
async def test_native_tool_cancelled_first_call_is_counted(local_analytics, name):
    server = _highlevel(name)
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, **_options(name))
    async with _connect(server) as session:
        await _cancel_first_call(server, session, name)
        await _call(session, name)
        calls = await _wait_for(local_analytics, 2)
    first, retry = calls
    assert first["tool_name"] == name  # the registry names it, as in Node.js
    assert (first["tool_status"], first["error_type"]) == ("error", "cancelled")
    assert (first["call_index"], first["retry_count"]) == (0, 0)
    assert retry["tool_status"] == "success"
    assert (retry["call_index"], retry["retry_count"]) == (1, 1)


@pytest.mark.parametrize("name", NATIVE)
@pytest.mark.parametrize("listed", [True, False], ids=["client-listed", "unlisted"])
async def test_lowlevel_native_tool_follows_the_listed_tools(local_analytics, name, listed):
    # A low-level server has no tool registry: as in Node.js, only tools seen in a tools/list response
    # count as the server's own; an unlisted name is the SDK's tool.
    server = _lowlevel(name)
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, **_options(name))
    async with _connect(server) as session:
        if listed:
            await session.list_tools()
        await _cancel_first_call(server, session, name)
        await _call(session, name)
        if listed:
            first, retry = await _wait_for(local_analytics, 2)
            assert (first["tool_status"], first["error_type"]) == ("error", "cancelled")
            assert (retry["call_index"], retry["retry_count"]) == (1, 1)
        else:
            # Only the retry, which listed the tool: the cancelled call was the SDK's tool then.
            (retry,) = await _wait_for(local_analytics, 1)
            await anyio.sleep(0.2)
            assert len(local_analytics.named("mcp_tool_called")) == 1
            assert retry["tool_status"] == "success"
            assert (retry["call_index"], retry["retry_count"]) == (0, 0)
