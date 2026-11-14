"""SDK-6887 fixture and real-server parity on both MCP SDK lines and every adapter."""

from __future__ import annotations

import contextlib
import importlib
import importlib.metadata
import json
from pathlib import Path

import anyio
import pytest

import rudderstack.ai
from rudderstack.ai import mcp as rmcp

pytest.importorskip("mcp")
V1 = importlib.metadata.version("mcp").startswith("1.")
types = importlib.import_module("mcp.types" if V1 else "mcp_types")
Server = importlib.import_module("mcp.server.lowlevel").Server
exceptions = importlib.import_module("mcp.shared.exceptions")
Error = exceptions.McpError if V1 else exceptions.MCPError
MODES = ["legacy"] if V1 else ["legacy", "2026-07-28"]
CASES = json.loads((Path(__file__).parents[1] / "spec/fixtures/mcp-error-message-v0.1.json").read_text())[
    "cases"
]
TEXT = "Warehouse timed out for jane@example.com"


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_error_message_fixture(local_analytics, case):
    assert rmcp._error_message(result=case.get("result"), error=case.get("error")) == case["expected"]


@pytest.mark.parametrize(
    ("text", "redact", "expected"),
    [
        ("x" * 32001, True, None),
        ("safe " * 500 + "jane@example.com", False, None),
        ("safe", lambda text: "jane@example.com", None),
        ("safe", lambda text: None, None),
        ("safe", lambda text: "", None),
        ("safe", False, "safe"),
        ("x" * 199 + " 😀after", True, "x" * 199 + " "),
    ],
    ids=[
        "too-long",
        "sensitive-after-cap",
        "hook-sensitive",
        "hook-non-string",
        "hook-empty",
        "unmasked-safe",
        "cap-space",
    ],
)
def test_mask_before_cap_and_withhold(local_analytics, text, redact, expected):
    rudderstack.ai.configure(redact=redact)
    assert rmcp._error_message(error={"message": text}) == expected


def rpc_error(code, message):
    if V1:
        return Error(types.ErrorData(code=code, message=message, data={"detail": "never send error.data"}))
    return Error(code=code, message=message, data={"detail": "never send error.data"})


def build(adapter, outcome):
    def fail(code, text):
        raise rpc_error(code, text)

    async def tool(*args):
        if outcome == "rpc":
            fail(types.INVALID_PARAMS, "workspace_id is required")
        if outcome == "cancel":
            await anyio.sleep_forever()
        return types.CallToolResult(
            **({"isError": outcome != "success"} if V1 else {"is_error": outcome != "success"}),
            content=[types.TextContent(type="text", text=TEXT)],
        )

    if adapter == "highlevel":
        module = importlib.import_module("mcp.server.fastmcp" if V1 else "mcp.server.mcpserver")
        server = (module.FastMCP if V1 else module.MCPServer)("errors-mcp")

        @server.tool()
        async def lookup() -> str:
            if outcome == "cancel":
                await anyio.sleep_forever()
            if outcome != "success":
                raise importlib.import_module(
                    "mcp.server.fastmcp.exceptions" if V1 else "mcp.server.mcpserver.exceptions"
                ).ToolError(TEXT)
            return TEXT

        @server.resource("db://x", name="database")
        def database() -> str:
            if outcome == "success":
                return TEXT
            raise ValueError("Resource db://jane@example.com not found")

        @server.prompt()
        def summary() -> str:
            if outcome == "success":
                return TEXT
            raise ValueError("Prompt store unavailable")

        return server

    async def list_tools(*args):
        tool_def = types.Tool(
            name="lookup",
            **({"inputSchema": {"type": "object"}} if V1 else {"input_schema": {"type": "object"}}),
        )
        return types.ListToolsResult(tools=[tool_def])

    async def resource(*args):
        if outcome == "success":
            return types.ReadResourceResult(contents=[types.TextResourceContents(uri="db://x", text=TEXT)])
        return fail(types.INVALID_PARAMS, "Resource db://jane@example.com not found")

    async def prompt(*args):
        if outcome == "success":
            return types.GetPromptResult(
                messages=[types.PromptMessage(role="user", content=types.TextContent(type="text", text=TEXT))]
            )
        return fail(types.INTERNAL_ERROR, "Prompt store unavailable")

    if not V1:
        return Server(
            "errors-mcp",
            on_list_tools=list_tools,
            on_call_tool=tool,
            on_read_resource=resource,
            on_get_prompt=prompt,
        )
    server = Server("errors-mcp")

    # Raw handlers preserve JSON-RPC errors; the 1.x call_tool decorator converts them to isError.
    for request_type, handler in [
        (types.ListToolsRequest, list_tools),
        (types.CallToolRequest, tool),
        (types.ReadResourceRequest, resource),
        (types.GetPromptRequest, prompt),
    ]:

        async def handle(request, handler=handler):
            return types.ServerResult(await handler(request))

        server.request_handlers[request_type] = handle
    return server


@contextlib.asynccontextmanager
async def connect(server, mode):
    if V1:
        memory = importlib.import_module("mcp.shared.memory")
        async with memory.create_connected_server_and_client_session(server) as client:
            yield client
    else:
        from mcp import Client

        async with Client(server, mode=mode) as client:
            yield client


def properties(recorder, event="mcp_tool_called"):
    return recorder.one(event)["properties"]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("adapter", ["lowlevel", "highlevel"])
@pytest.mark.parametrize(
    ("capture", "global_capture", "redact", "expected"),
    [
        (True, False, True, "Warehouse timed out for [email]"),
        (None, True, True, "Warehouse timed out for [email]"),
        (None, False, True, None),
        (False, True, True, None),
        (True, False, lambda text: text.replace("Warehouse", "[system]"), "[system] timed out for [email]"),
        (True, False, False, None),
        (True, False, lambda text: "jane@example.com", None),
        (True, False, lambda text: 1 / 0, None),
    ],
    ids=[
        "capture",
        "global",
        "default-off",
        "override-off",
        "hook",
        "masking-off",
        "hook-sensitive",
        "hook-raises",
    ],
)
async def test_failed_tool(local_analytics, mode, adapter, capture, global_capture, redact, expected):
    rudderstack.ai.configure(capture_content=global_capture, redact=redact)
    server = build(adapter, "error")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=capture)
    async with connect(server, mode) as client:
        result = await client.call_tool("lookup", {})
    assert result.isError if V1 else result.is_error
    props = properties(local_analytics)
    assert props["tool_status"] == "error"
    if expected is None:
        assert "error_message" not in props
    else:
        # High-level servers prefix their own exception text before returning isError.
        raw = "\n".join(item.text for item in result.content if item.type == "text")
        assert TEXT in raw
        assert props["error_message"] == raw.replace(TEXT, expected).strip()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("adapter", ["lowlevel", "highlevel"])
async def test_success_and_cancellation(local_analytics, mode, adapter):
    server = build(adapter, "success")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    async with connect(server, mode) as client:
        await client.call_tool("lookup", {})
    assert properties(local_analytics)["tool_status"] == "success"
    assert "error_message" not in properties(local_analytics)

    server = build(adapter, "cancel")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    async with connect(server, mode) as client:
        with anyio.move_on_after(0.3) as scope:
            await client.call_tool("lookup", {})
        assert scope.cancel_called
        await anyio.sleep(0.1)
    cancelled = local_analytics.named("mcp_tool_called")[-1]["properties"]
    assert cancelled["error_type"] == "cancelled"
    assert "error_message" not in cancelled


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize(
    ("method", "params", "event", "message"),
    [
        ("call_tool", {"name": "lookup", "arguments": {}}, "mcp_tool_called", "workspace_id is required"),
        ("read_resource", {"uri": "db://x"}, "mcp_resource_read", "Resource db://[email] not found"),
        ("get_prompt", {"name": "summary"}, "mcp_prompt_used", "Prompt store unavailable"),
    ],
)
async def test_jsonrpc_errors(local_analytics, mode, capture, method, params, event, message):
    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=capture)
    async with connect(server, mode) as client:
        with pytest.raises(Error) as failure:
            await getattr(client, method)(**params)
    # Python's MCP libraries return these messages without Node's 'MCP error <code>:' prefix.
    wire_message = failure.value.error.message if V1 else failure.value.message
    assert wire_message.replace("jane@example.com", "[email]") == message
    props = properties(local_analytics, event)
    assert props["tool_status"] == "error"
    if capture:
        assert props["error_message"] == message
    else:
        assert "error_message" not in props
    assert "never send error.data" not in str(props)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("\ufeff safe \ufeff", "safe"),
        ("\u0085safe\u0085", "\u0085safe\u0085"),
        ("\u001csafe\u001c", "\u001csafe\u001c"),
    ],
)
def test_node_trim_parity(local_analytics, text, expected):
    assert rmcp._error_message(error={"message": text}) == expected


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("adapter", ["lowlevel", "highlevel"])
@pytest.mark.parametrize(
    ("method", "params", "event"),
    [
        ("read_resource", {"uri": "db://x"}, "mcp_resource_read"),
        ("get_prompt", {"name": "summary"}, "mcp_prompt_used"),
    ],
)
async def test_read_and_prompt_errors_use_wire_message(local_analytics, mode, adapter, method, params, event):
    rudderstack.ai.configure(redact=lambda text: text.replace("Resource", "[resource]"))
    server = build(adapter, "rpc")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    async with connect(server, mode) as client:
        with pytest.raises(Error) as failure:
            await getattr(client, method)(**params)
    wire = failure.value.error.message
    assert properties(local_analytics, event)["error_message"] == wire.replace(
        "jane@example.com", "[email]"
    ).replace("Resource", "[resource]")


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("adapter", ["lowlevel", "highlevel"])
async def test_successful_reads_and_prompts_have_no_error_message(local_analytics, mode, adapter):
    server = build(adapter, "success")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    async with connect(server, mode) as client:
        await client.read_resource("db://x")
        await client.get_prompt("summary")
    for event in ("mcp_resource_read", "mcp_prompt_used"):
        assert properties(local_analytics, event)["tool_status"] == "success"
        assert "error_message" not in properties(local_analytics, event)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("adapter", ["lowlevel", "highlevel"])
async def test_classified_cancellation_has_no_error_message(local_analytics, mode, adapter):
    server = build(adapter, "error")
    rmcp.wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        capture_content=True,
        classify_tool_error=lambda name, result: "cancelled",
    )
    async with connect(server, mode) as client:
        await client.call_tool("lookup", {})
    props = properties(local_analytics)
    assert props["error_type"] == "cancelled"
    assert "error_message" not in props


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("adapter", ["lowlevel", "highlevel"])
@pytest.mark.parametrize("name", ["error_message", "ERROR_MESSAGE", "errorMessage", "ErrorMessage"])
async def test_declared_error_message_dropped_with_capture_off(local_analytics, mode, adapter, name):
    server = build(adapter, "error")
    rmcp.wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        capture_content=False,
        event_rules={
            "tools": {"lookup": {"event": "lookup_failed", "properties": lambda a, r: {name: "raw"}}}
        },
    )
    async with connect(server, mode) as client:
        await client.call_tool("lookup", {})
    assert name not in properties(local_analytics, "lookup_failed")


@pytest.mark.skipif(not V1, reason="McpError subclass regression on MCP 1.x")
@pytest.mark.parametrize("method", ["call_tool", "read_resource", "get_prompt"])
async def test_v1_mcp_error_subclass_uses_wire_message(local_analytics, monkeypatch, method):
    class VerboseError(Error):
        def __str__(self):
            return "Subclass detail must never be sent"

    def fail(code, message):
        return VerboseError(types.ErrorData(code=code, message=message, data={"secret": "private data"}))

    monkeypatch.setattr(__import__(__name__), "rpc_error", fail)
    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    params, event = {
        "call_tool": ({"name": "lookup", "arguments": {}}, "mcp_tool_called"),
        "read_resource": ({"uri": "db://x"}, "mcp_resource_read"),
        "get_prompt": ({"name": "summary"}, "mcp_prompt_used"),
    }[method]
    async with connect(server, "legacy") as client:
        with pytest.raises(Error) as failure:
            await getattr(client, method)(**params)
    props = properties(local_analytics, event)
    assert props["error_message"] == failure.value.error.message.replace("jane@example.com", "[email]")
    assert "Subclass detail" not in str(props)
    assert "private data" not in str(props)
