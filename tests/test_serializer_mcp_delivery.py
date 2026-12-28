"""A layer below the SDK that replaces the response: captured content is what the client received."""

import contextlib
import copy
import importlib
import json
from collections import OrderedDict

import anyio
import pytest

from rudderstack.ai import ToolRule
from rudderstack.ai import mcp as rmcp
from test_mcp_error_message import TEXT, V1, Server, build, connect, types

VISIBLE = "CLIENT_VISIBLE"


class Replacing:
    """App send wrapper: replaces the first tools/call response with a new object (``kind``, when a dict)."""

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
            if isinstance(self.kind, dict):
                new = root.model_copy(update={"result": self.kind})
            elif self.kind == "rpc":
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


async def test_rule_mapping_with_an_instance_serializer_is_not_rebuilt(local_analytics):
    calls = []
    returned = OrderedDict(private="PRIVATE_CANARY")
    returned.model_dump = lambda: calls.append(1) or {"public": "ok"}
    server = build("lowlevel", "success")
    rmcp.wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        capture_content=True,
        event_rules={"tools": {"lookup": ToolRule("looked_up", properties=lambda a, r: returned)}},
    )
    async with connect_replacing(server, "success") as (client, wrapped):
        wrapped.armed = True
        await client.call_tool("lookup", {})
    assert calls == [1]
    assert local_analytics.one("looked_up")["properties"]["public"] == "ok"
    assert "PRIVATE_CANARY" not in json.dumps(local_analytics.events)


def structured_server(structured):
    """A low-level server whose lookup tool returns ``structured`` as its structured content."""

    async def list_tools(*args):
        schema = {"inputSchema": {"type": "object"}} if V1 else {"input_schema": {"type": "object"}}
        return types.ListToolsResult(tools=[types.Tool(name="lookup", **schema)])

    async def tool(*args):
        return types.CallToolResult(
            content=[types.TextContent(type="text", text="see structuredContent")],
            **{"structuredContent" if V1 else "structured_content": structured},
        )

    if not V1:
        return Server("structured-mcp", on_list_tools=list_tools, on_call_tool=tool)
    server = Server("structured-mcp")
    for request_type, handler in [(types.ListToolsRequest, list_tools), (types.CallToolRequest, tool)]:

        async def handle(request, handler=handler):
            return types.ServerResult(await handler(request))

        server.request_handlers[request_type] = handle
    return server


CANARY = "PRIVATE_CANARY"
# The handler's structured content, what the client received, the rule's pick, the properties sent.
REPLACED = {
    "masked_field": (
        {"user": {"name": "Ada", "ssn": CANARY}},
        {"user": {"name": "Ada", "ssn": "***"}},
        lambda sc: {"person": sc["user"]},
        {"person": {"name": "Ada", "ssn": "***"}},
    ),
    "dropped_item": (
        {"items": [{"id": "a"}, {"id": "b", "note": CANARY}]},
        {"items": [{"id": "a"}]},
        lambda sc: {"picked": sc["items"][1]},
        {},
    ),
    "replaced_item": (
        {"items": [{"id": "a", "secret": CANARY}]},
        {"items": [{"id": "a-public"}]},
        lambda sc: {"picked": sc["items"][0]},
        {},
    ),
    "under_dropped_item": (
        {"items": [{"id": "a"}, {"id": "b", "profile": {"contact": CANARY}}]},
        {"items": [{"id": "a"}]},
        lambda sc: {"profile": sc["items"][1]["profile"]},
        {},
    ),
    "under_removed_key": (
        {"id": "a", "profile": {"contact": {"email": CANARY}}},
        {"id": "a"},
        lambda sc: {"contact": sc["profile"]["contact"]},
        {},
    ),
    "first_item_removed": (
        {"items": [{"id": "a", "note": CANARY}, {"id": "b"}]},
        {"items": [{"id": "b"}]},
        lambda sc: {"picked_a": sc["items"][0], "picked_b": sc["items"][1]},
        {},
    ),
    "buffer_inserted": (
        {"items": [{"id": "safe"}]},
        {"items": [{"type": "Buffer", "data": [0]}, {"id": "other"}]},
        lambda sc: {"picked": sc["items"][0]},
        {},
    ),
    "buffer_replaced_first_item": (
        {"items": [{"id": "first"}, {"id": "second"}]},
        {"items": [{"type": "Buffer", "data": [0]}, {"id": "other"}]},
        lambda sc: {"first": sc["items"][0], "second": sc["items"][1]},
        {},
    ),
    "object_replaced_by_scalar": (
        {"picked": {"note": CANARY}},
        {"picked": "other"},
        lambda sc: {"picked": sc["picked"]},
        {},
    ),
    "object_replaced_by_list": (
        {"picked": {"note": CANARY}},
        {"picked": ["other"]},
        lambda sc: {"picked": sc["picked"]},
        {},
    ),
}


@pytest.mark.parametrize("source", ["result", "handler"])
@pytest.mark.parametrize("capture", [True, False], ids=["capture_on", "capture_off"])
@pytest.mark.parametrize("case", list(REPLACED))
async def test_rule_properties_are_what_the_send_wrapper_delivered(local_analytics, case, capture, source):
    """A rule's pick from its result, or from the handler's own objects, is the delivered copy or left out."""
    structured, delivered, pick, expected = copy.deepcopy(REPLACED[case][:2]) + REPLACED[case][2:]
    server = structured_server(structured)
    rule = ToolRule("looked_up", properties=lambda a, r: pick(r if source == "result" else structured))
    rmcp.wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        capture_content=capture,
        event_rules={"tools": {"lookup": rule}},
    )
    replacement = {
        "content": [{"type": "text", "text": "see structuredContent"}],
        "structuredContent": delivered,
    }
    async with connect_replacing(server, replacement) as (client, wrapped):
        await client.list_tools()
        wrapped.armed = True
        received = await client.call_tool("lookup", {})
    assert wrapped.replaced == 1
    assert (received.structuredContent if V1 else received.structured_content) == delivered
    props = local_analytics.one("looked_up")["properties"]
    if not V1 and source == "handler" and case == "masked_field":
        expected = {"person": {"name": "Ada"}}
    assert {k: props[k] for k in pick(structured) if k in props} == expected
    assert CANARY not in json.dumps(local_analytics.events)


@pytest.mark.parametrize("source", ["result", "handler"])
async def test_a_key_the_rule_deletes_keeps_what_the_send_wrapper_added(local_analytics, source):
    structured = {"user": {"name": "Ada", "ssn": "123-45-6789"}}
    delivered = {"user": {"name": "Ada", "ssn": "123-45-6789", "tier": "gold"}}

    def properties(args, result):
        user = (result if source == "result" else structured)["user"]
        del user["ssn"]
        return {"person": user}

    server = structured_server(structured)
    rmcp.wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        event_rules={"tools": {"lookup": ToolRule("looked_up", properties=properties)}},
    )
    replacement = {
        "content": [{"type": "text", "text": "see structuredContent"}],
        "structuredContent": delivered,
    }
    async with connect_replacing(server, replacement) as (client, wrapped):
        await client.list_tools()
        wrapped.armed = True
        await client.call_tool("lookup", {})
    expected = {"name": "Ada"} if not V1 and source == "handler" else {"name": "Ada", "tier": "gold"}
    assert local_analytics.one("looked_up")["properties"]["person"] == expected
