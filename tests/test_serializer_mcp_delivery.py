"""A layer below the SDK that replaces the response: captured content is what the client received."""

import contextlib
import importlib
import json
from types import SimpleNamespace

import anyio
import pytest

from rudderstack.ai import ToolRule
from rudderstack.ai import mcp as rmcp
from test_mcp_error_message import TEXT, V1, build, connect, types

VISIBLE = "CLIENT_VISIBLE"


async def test_unchanged_observed_write_keeps_delivered_rule_result(local_analytics):
    """SDK-7692: a rule deletion does not change the copy captured from the response."""

    async def tool(*args):
        return types.CallToolResult(
            content=[types.TextContent(type="text", text="ok")],
            **{"structuredContent" if V1 else "structured_content": {"name": "before", "remove": "canary"}},
        )

    def properties(args, result):
        del result["remove"]
        return {"output": result}

    server = build("lowlevel", "success")
    if V1:

        async def handle(request):
            return types.ServerResult(await tool(request))

        server.request_handlers[types.CallToolRequest] = handle
    else:
        server.add_request_handler("tools/call", types.CallToolRequestParams, tool)
    rmcp.wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        capture_content=True,
        event_rules={"tools": {"lookup": ToolRule("looked_up", properties=properties)}},
    )
    async with connect(server, "legacy") as client:
        await client.list_tools()
        received = await client.call_tool("lookup", {})
    assert received.content[0].text == "ok"
    assert local_analytics.one("looked_up")["properties"]["output"] == {"name": "before", "remove": "canary"}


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


@pytest.mark.parametrize("delivery", ["suppressed", "unobserved", "replaced"])
async def test_rule_capture_after_when(local_analytics, delivery):
    reads = []

    class Counted:
        def model_dump(self):
            reads.append("dump")
            return {"label": "PUBLIC"}

    def when(args, result):
        reads.append("when")
        return delivery != "suppressed"

    def properties(args, result):
        del result["nested"]["ssn"]
        result["nested"]["label"] = "after"
        result["new"] = "not reported"
        return {"output": result}

    server = build("lowlevel", "success")
    rmcp.wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        capture_content=True,
        event_rules={"tools": {"lookup": ToolRule("looked_up", properties=properties, when=when)}},
    )
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )
    req = await middleware._request(
        SimpleNamespace(method="tools/call", request_id=1, params={"arguments": {}})
    )
    call = rmcp._ToolCall("lookup", {}, None, {"type": "object"}, None, False)
    result = {
        "structuredContent": {
            "nested": {"ssn": "PRIVATE_CANARY", "label": "before"},
            "obj": Counted(),
        }
    }
    delivered = {"structuredContent": {"nested": {"label": "DELIVERED"}}} if delivery == "replaced" else None
    middleware._tool_done(req, call, result, capture_result=True, delivered=delivered)
    if delivery == "suppressed":
        assert reads == ["dump", "when"]
        assert not any(event["event"] == "looked_up" for event in local_analytics.events)
    elif delivery == "replaced":
        assert reads == ["when"]
        assert local_analytics.one("looked_up")["properties"]["output"] == {"nested": {"label": "DELIVERED"}}
    else:
        assert reads == ["dump", "when", "dump"]
        assert local_analytics.one("looked_up")["properties"]["output"] == {
            "nested": {"label": "after"},
            "obj": {"label": "PUBLIC"},
        }
