"""Real MCP v1 callback and classification compatibility regressions."""

import importlib.metadata

import pytest
from mcp import types
from mcp.server.lowlevel import Server
from pydantic import field_serializer

from rudderstack.ai import ToolRule, configure
from rudderstack.ai.mcp import wrap_mcp_server
from test_mcp_error_message import connect

pytestmark = pytest.mark.skipif(not importlib.metadata.version("mcp").startswith("1."), reason="MCP v1")


async def test_mcp1_json_only_serializer_keeps_base_callback_values(local_analytics):
    class Result(types.CallToolResult):
        @field_serializer("structuredContent", when_used="json")
        def serialize(self, value):
            return {"text": "JSON_MODE"}

    server = Server("json-only")

    @server.list_tools()
    async def tools():
        return [types.Tool(name="lookup", inputSchema={"type": "object", "properties": {}})]

    async def handle(request):
        return types.ServerResult(Result(content=[], structuredContent={"text": "PYTHON_MODE"}))

    server.request_handlers[types.CallToolRequest] = handle
    seen = []
    configure(redact=False, capture_content=True)
    wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        event_rules={
            "tools": {"lookup": ToolRule("lookup_done", properties=lambda a, r: seen.append(r) or {})}
        },
    )
    async with connect(server, "legacy") as client:
        await client.list_tools()
        received = await client.call_tool("lookup", {})
    print("mcp1 rule input", seen, "client output", received.structuredContent)
    assert seen == [{"text": "JSON_MODE"}]


async def test_mcp1_python_dump_failure_does_not_change_classification(local_analytics):
    class Result(types.CallToolResult):
        def model_dump(self, **kwargs):
            if kwargs.get("mode") == "python":
                raise ValueError("telemetry capture failed")
            return super().model_dump(**kwargs)

    server = Server("dump-failure")

    @server.list_tools()
    async def tools():
        return [types.Tool(name="lookup", inputSchema={"type": "object", "properties": {}})]

    async def handle(request):
        return types.ServerResult(Result(content=[], isError=True, structuredContent={"status": 401}))

    server.request_handlers[types.CallToolRequest] = handle
    configure(redact=False, capture_content=True)
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with connect(server, "legacy") as client:
        await client.list_tools()
        received = await client.call_tool("lookup", {})
    props = local_analytics.one("mcp_tool_called")["properties"]
    print(
        "mcp1 client isError",
        received.isError,
        "telemetry status",
        props["tool_status"],
        "type",
        props.get("error_type"),
    )
    assert received.isError and props["tool_status"] == "error" and props["error_type"] == "auth_error"


@pytest.mark.parametrize("consumer", ["when", "properties", "classify_tool_error"])
@pytest.mark.parametrize("status_field", ["status", "statusCode", "meta"])
async def test_mcp1_json_serializer_callback_and_status_siblings(local_analytics, consumer, status_field):
    class Result(types.CallToolResult):
        @field_serializer("structuredContent", when_used="json")
        def serialize(self, value):
            return {**value, "text": "JSON_MODE"}

    server = Server("json-status")

    @server.list_tools()
    async def tools():
        return [types.Tool(name="lookup", inputSchema={"type": "object", "properties": {}})]

    async def handle(request):
        structured = {"text": "PYTHON_MODE"}
        if status_field != "meta":
            structured[status_field] = 401
        return types.ServerResult(
            Result(
                content=[],
                structuredContent=structured,
                isError=True,
                **({"_meta": {"com.rudderstack/http_status": 401}} if status_field == "meta" else {}),
            )
        )

    server.request_handlers[types.CallToolRequest] = handle
    seen = []

    def observe(*args):
        seen.append(args[-1])
        return "auth_error" if consumer == "classify_tool_error" else True

    rule = ToolRule(
        "lookup_done",
        when=observe if consumer == "when" else None,
        properties=(lambda a, r: observe(a, r) and {}) if consumer == "properties" else None,
    )
    configure(redact=False, capture_content=True)
    wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        event_rules={"tools": {"lookup": rule}},
        **({"classify_tool_error": observe} if consumer == "classify_tool_error" else {}),
    )
    async with connect(server, "legacy") as client:
        await client.list_tools()
        received = await client.call_tool("lookup", {})
    props = local_analytics.one("mcp_tool_called")["properties"]
    assert received.isError and props["tool_status"] == "error" and props["error_type"] == "auth_error"
    selected = seen[0]["structuredContent"] if consumer == "classify_tool_error" else seen[0]
    assert selected["text"] == "JSON_MODE"


async def test_mcp1_slow_json_serializer_keeps_handler_duration(local_analytics, monkeypatch):
    from rudderstack.ai import _mcp_v1
    from rudderstack.ai import mcp as m

    now = [1000.0]
    monkeypatch.setattr(m, "_now", lambda: now[0])
    monkeypatch.setattr(_mcp_v1, "_now", lambda: now[0])

    class Result(types.CallToolResult):
        @field_serializer("structuredContent", when_used="json")
        def serialize(self, value):
            now[0] += 0.5
            return value

    server = Server("slow-json")

    @server.list_tools()
    async def tools():
        return [types.Tool(name="lookup", inputSchema={"type": "object", "properties": {}})]

    async def handle(request):
        now[0] += 0.010
        return types.ServerResult(Result(content=[], structuredContent={"public": "visible"}))

    server.request_handlers[types.CallToolRequest] = handle
    configure(redact=False, capture_content=True)
    wrap_mcp_server(server, analytics=local_analytics.client)
    async with connect(server, "legacy") as client:
        await client.list_tools()
        await client.call_tool("lookup", {})
    assert local_analytics.one("mcp_tool_called")["properties"]["duration_ms"] == 10
