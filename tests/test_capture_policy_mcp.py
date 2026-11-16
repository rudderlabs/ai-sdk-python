"""capture_content per feature for wrap_mcp_server (SDK-6888); mirrors the Node.js SDK's tests."""

from __future__ import annotations

import importlib
import importlib.metadata
from typing import Any

import pytest

from rudderstack.ai import configure
from rudderstack.ai import mcp as rmcp
from test_capture_policy_sdk import NONE_VALUE_POLICIES

pytest.importorskip("mcp")
V1 = importlib.metadata.version("mcp").startswith("1.")


def _server() -> Any:
    types = importlib.import_module("mcp.types" if V1 else "mcp_types")
    Server = importlib.import_module("mcp.server.lowlevel").Server
    text = "Warehouse timed out for jane@example.com"

    async def list_tools(*args):
        schema = {"inputSchema" if V1 else "input_schema": {"type": "object"}}
        return types.ListToolsResult(tools=[types.Tool(name="lookup", **schema)])

    async def call_tool(*args):
        return types.CallToolResult(
            **({"isError": True} if V1 else {"is_error": True}),
            content=[types.TextContent(type="text", text=text)],
        )

    if not V1:
        return Server("policy-mcp", on_list_tools=list_tools, on_call_tool=call_tool)
    server = Server("policy-mcp")
    for request_type, handler in [(types.ListToolsRequest, list_tools), (types.CallToolRequest, call_tool)]:

        async def handle(request, handler=handler):
            return types.ServerResult(await handler(request))

        server.request_handlers[request_type] = handle
    return server


async def _session(server: Any, capture: Any):
    rmcp.wrap_mcp_server(server, capture_content=capture, request_context=True, feedback_requests={})
    if V1:
        memory = importlib.import_module("mcp.shared.memory")
        return memory.create_connected_server_and_client_session(server)
    from mcp import Client

    return Client(server, mode="legacy")


def _schema(tool: Any) -> dict[str, Any]:
    return dict(getattr(tool, "inputSchema", None) or getattr(tool, "input_schema", None) or {})


@pytest.mark.parametrize(
    ("capture", "on"),
    [
        (
            {"default": False, "call_reason": True},
            {"call_reason": True, "error_message": False, "feedback": False},
        ),
        (
            {"default": True, "error_message": False},
            {"call_reason": True, "error_message": False, "feedback": True},
        ),
        ({"feedback_text": True}, {"call_reason": False, "error_message": False, "feedback": True}),
    ],
    ids=["call_reason_only", "error_message_off", "feedback_text_only"],
)
async def test_mcp_flags(analytics, capture, on):
    async with await _session(_server(), capture) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        context = _schema(tools["lookup"])["properties"]["request_context"]["properties"]
        assert ("call_reason" in context) is on["call_reason"]
        assert ("feedback" in _schema(tools["submit_feedback"])["properties"]) is on["feedback"]
        await client.call_tool("lookup", {"request_context": {"call_reason": "Checking the refund"}})
    called = analytics.one("mcp_tool_called")["properties"]
    assert (called.get("call_reason") == "Checking the refund") is on["call_reason"]
    assert (called.get("error_message") == "Warehouse timed out for [email]") is on["error_message"]


async def test_mcp_policy_key_falls_through_to_configure(analytics):
    configure(capture_content={"error_message": True})
    async with await _session(_server(), {"call_reason": False}) as client:
        await client.call_tool("lookup", {"request_context": {"call_reason": "x"}})
    called = analytics.one("mcp_tool_called")["properties"]
    assert "call_reason" not in called
    assert called["error_message"] == "Warehouse timed out for [email]"


def test_mcp_rejects_invalid_policy(analytics):
    with pytest.raises(TypeError):
        rmcp.wrap_mcp_server(_server(), capture_content={"x": 1})


@pytest.mark.parametrize("value", NONE_VALUE_POLICIES)
def test_none_value_in_a_mapping_is_rejected(analytics, value):
    with pytest.raises(TypeError):
        rmcp.wrap_mcp_server(_server(), capture_content=value)
