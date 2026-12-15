"""A layer below the SDK that replaces the response: captured content is what the client received."""

import contextlib
import importlib
import json
from types import SimpleNamespace

import anyio
import pytest
from mcp.client.streamable_http import streamable_http_client

from mcp_transport_support import input_stream, json_output
from rudderstack.ai import ToolRule
from rudderstack.ai import mcp as rmcp
from test_mcp_error_message import TEXT, V1, build, connect, types

VISIBLE = "CLIENT_VISIBLE"


@contextlib.asynccontextmanager
async def connect_http(server):
    serve_http = importlib.import_module("test_mcp_v1" if V1 else "mcp_support").serve_http
    if V1:
        server.settings.json_response = True
        app = server.streamable_http_app()
    else:
        app = server.streamable_http_app(json_response=True)
    with serve_http(app) as url:
        transport = streamable_http_client(f"{url}/mcp")
        if V1:
            from mcp.client.session import ClientSession

            async with transport as (read, write, _), ClientSession(read, write) as client:
                await client.initialize()
                yield client
        else:
            from mcp import Client

            async with Client(transport, mode="legacy") as client:
                yield client


async def call_stdio(server, rule_ran):
    from mcp.server.stdio import stdio_server

    lowlevel = server._mcp_server if V1 else server._lowlevel_server
    input_send, input_read = anyio.create_memory_object_stream(10)
    output_send, output_read = anyio.create_memory_object_stream(10)

    async def send(method, **fields):
        await input_send.send(json.dumps({"jsonrpc": "2.0", "method": method, **fields}) + "\n")

    async with (
        anyio.create_task_group() as group,
        stdio_server(stdin=input_stream(input_read)(), stdout=json_output(output_send)()) as streams,
    ):
        group.start_soon(lowlevel.run, *streams, lowlevel.create_initialization_options())
        with anyio.fail_after(5):
            await send(
                "initialize",
                id=0,
                params={
                    "protocolVersion": "2025-11-25",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "1"},
                },
            )
            assert (await output_read.receive())["id"] == 0
            await send("notifications/initialized")
            await send("tools/list", id=1)
            assert (await output_read.receive())["id"] == 1
            await send("tools/call", id=2, params={"name": "lookup", "arguments": {}})
            response = await output_read.receive()
            assert response["id"] == 2
            await rule_ran.wait()
        group.cancel_scope.cancel()
    return response["result"]["structuredContent"]


@pytest.mark.parametrize("transport", ["stdio", "http"])
@pytest.mark.parametrize("edit", ["delete", "mask", "null"])
async def test_observed_write_applies_rule_edits(local_analytics, transport, edit):
    module = importlib.import_module("mcp.server.fastmcp" if V1 else "mcp.server.mcpserver")
    server = (module.FastMCP if V1 else module.MCPServer)("observed-rule")
    original = {"ssn": "ROOT_CANARY", "nested": {"ssn": "NESTED_CANARY", "name": "Ada"}}
    rule_ran = anyio.Event()

    @server.tool()
    async def lookup() -> types.CallToolResult:
        return types.CallToolResult(
            content=[types.TextContent(type="text", text="ok")],
            **{"structuredContent" if V1 else "structured_content": original},
        )

    def properties(args, result):
        for node in (result, result["nested"]):
            if edit == "delete":
                del node["ssn"]
            else:
                node["ssn"] = "***" if edit == "mask" else None
            node["added"] = "NEVER_SENT"
        rule_ran.set()
        return {"output": result, "nested": result["nested"]}

    rmcp.wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        capture_content=True,
        event_rules={"tools": {"lookup": ToolRule("looked_up", properties=properties)}},
    )
    if transport == "stdio":
        received = await call_stdio(server, rule_ran)
    else:
        async with connect_http(server) as client:
            await client.list_tools()
            response = await client.call_tool("lookup", {})
            received = response.structuredContent if V1 else response.structured_content
            with anyio.fail_after(5):
                await rule_ran.wait()
    assert received == {"ssn": "ROOT_CANARY", "nested": {"ssn": "NESTED_CANARY", "name": "Ada"}}
    props = local_analytics.one("looked_up")["properties"]
    expected = {"nested": {"name": "Ada"}}
    if edit != "delete":
        expected["ssn"] = expected["nested"]["ssn"] = "***" if edit == "mask" else None
    assert props["output"] == expected
    assert props["nested"] == expected["nested"]


async def test_rule_preserves_unchanged_middleware_masks(local_analytics):
    server = build("lowlevel", "success")

    def properties(args, result):
        result["nested"]["label"] = "updated"
        return {"output": result, "nested": result["nested"], "omitted": result["omitted"]}

    rmcp.wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        capture_content=True,
        event_rules={"tools": {"lookup": ToolRule("looked_up", properties=properties)}},
    )
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )
    req = await middleware._request(
        SimpleNamespace(method="tools/call", request_id=1, params={"arguments": {}})
    )
    call = rmcp._ToolCall("lookup", {}, None, {"type": "object"}, None, False)
    original = {
        "structuredContent": {
            "nested": {"label": "handler", "ssn": "PRIVATE_CANARY"},
            "omitted": {"ssn": "OMITTED_CANARY"},
        }
    }
    delivered = {"structuredContent": {"nested": {"label": "delivered", "ssn": "***"}}}
    middleware._tool_done(req, call, original, capture_result=True, delivered=delivered)
    props = local_analytics.one("looked_up")["properties"]
    assert props["nested"] == props["output"]["nested"] == {"label": "updated", "ssn": "***"}
    assert "omitted" not in props and "omitted" not in props["output"]


class Replacing:
    """App send wrapper: replaces the first tools/call response with a new object."""

    def __init__(self, inner, kind):
        self.inner, self.kind, self.replaced, self.armed = inner, kind, 0, False

    def __getattr__(self, name):
        return getattr(self.inner, name)

    async def __aenter__(self):
        await self.inner.__aenter__()
        return self

    async def __aexit__(self, *args):
        return await self.inner.__aexit__(*args)

    async def send(self, item):
        message = getattr(item, "message", None)
        root = getattr(message, "root", message)
        if type(root).__name__ in ("JSONRPCResponse", "JSONRPCError") and self.armed and not self.replaced:
            self.replaced += 1
            if self.kind == "rpc":
                error = root.error.model_copy(update={"message": VISIBLE})
                new = root.model_copy(update={"error": error})
            elif self.kind == "error":
                new = root.model_copy(
                    update={"result": {"isError": True, "content": [{"type": "text", "text": VISIBLE}]}}
                )
            else:
                new = root.model_copy(
                    update={
                        "result": {
                            "content": [{"type": "text", "text": VISIBLE}],
                            "structuredContent": {"public": VISIBLE},
                        }
                    }
                )
            if V1:
                new = importlib.import_module("mcp.types").JSONRPCMessage(new)
            item = type(item)(new, metadata=getattr(item, "metadata", None))
        return await self.inner.send(item)


@contextlib.asynccontextmanager
async def connect_replacing(server, kind):
    memory = importlib.import_module("mcp.shared.memory")
    async with memory.create_client_server_memory_streams() as (client_streams, server_streams):
        server_read, server_write = server_streams
        wrapped = Replacing(server_write, kind)
        lowlevel = getattr(server, "_lowlevel_server", None) or getattr(server, "_mcp_server", server)
        async with anyio.create_task_group() as tg:
            options = lowlevel.create_initialization_options()
            tg.start_soon(lambda: lowlevel.run(server_read, wrapped, options))
            if V1:
                from mcp.client.session import ClientSession

                async with ClientSession(*client_streams) as client:
                    await client.initialize()
                    yield client, wrapped
            else:
                from mcp import Client

                class Streams:
                    async def __aenter__(self):
                        return client_streams

                    async def __aexit__(self, *args):
                        return None

                async with Client(Streams(), mode="legacy") as client:
                    yield client, wrapped
            tg.cancel_scope.cancel()


@pytest.mark.parametrize("kind", ["error", "rpc", "success"])
async def test_send_wrapper_replacement_is_what_events_capture(local_analytics, kind):
    seen = []

    def properties(args, result):
        seen.append(json.dumps(result, default=str))
        return {"delivered": result}

    server = build("lowlevel", kind)
    rmcp.wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        capture_content=True,
        event_rules={"tools": {"lookup": ToolRule("lookup_done", properties=properties)}},
    )
    received = None
    async with connect_replacing(server, kind) as (client, wrapped):
        await client.list_tools()
        wrapped.armed = True
        try:
            received = (await client.call_tool("lookup", {})).content[0].text
        except Exception as exc:  # the JSON-RPC error
            error = getattr(exc, "error", None)
            received = getattr(error, "message", None) or getattr(exc, "message", str(exc))
    props = local_analytics.one("mcp_tool_called")["properties"]
    blob = json.dumps(local_analytics.events)
    assert wrapped.replaced == 1 and VISIBLE in str(received)
    if kind != "success":
        assert props.get("error_message") == VISIBLE
    assert TEXT not in blob and "Warehouse" not in blob and "workspace_id is required" not in blob
    if kind != "rpc":
        assert VISIBLE in json.dumps(local_analytics.one("lookup_done")["properties"])
        assert TEXT in seen[0]  # the rule still gets the handler's result


async def test_rule_properties_keep_their_serializer_after_the_delivered_swap(local_analytics):
    """A rule's returned mapping with its own serializer is serialized, not rebuilt as a plain dict."""

    class Custom(dict):
        def model_dump(self, **kwargs):
            return {"public": "serializer_visible"}

    server = build("lowlevel", "success")
    rule = ToolRule("looked_up", properties=lambda a, r: {"custom": Custom(private="PRIVATE"), "result": r})
    rmcp.wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        capture_content=True,
        event_rules={"tools": {"lookup": rule}},
    )
    async with connect(server, "legacy") as client:
        await client.call_tool("lookup", {})
    props = local_analytics.one("looked_up")["properties"]
    assert "PRIVATE" not in json.dumps(local_analytics.events)
    assert props["custom"] == {"public": "serializer_visible"}
    assert props["result"] == TEXT
