"""SDK-6887 fixture and real-server parity on both MCP SDK lines and every adapter."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
import functools
import importlib
import importlib.metadata
import json
import logging
import threading
import warnings
import weakref
from pathlib import Path

import anyio
import httpx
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


def observed(mode):
    """In-process 2026-07-28 clients get no JSON-RPC response, so error_message stays out."""
    return V1 or mode == "legacy"


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
async def test_error_message_fixture(local_analytics, case):
    if not case.get("write"):
        assert rmcp._error_message(result=case.get("result"), error=case.get("error")) == case.get("expected")
        return
    rmcp.wrap_mcp_server(build("lowlevel", "rpc"), analytics=local_analytics.client)
    props, emitted = {}, []
    capture = rmcp._ResponseCapture(1, "tools/call", [lambda: emitted.append(props.copy())], props)

    class Stream:
        async def send(self, message):
            if case["write"] == "fails":
                raise anyio.BrokenResourceError

    response = (
        types.JSONRPCError(jsonrpc="2.0", id=1, error=types.ErrorData(**case["error"]))
        if "error" in case
        else types.JSONRPCResponse(jsonrpc="2.0", id=1, result=case["result"])
    )
    if V1:
        from rudderstack.ai import _mcp_v1

        server = build("lowlevel", "rpc")
        writer = _mcp_v1._InitializeWriter(Stream(), _mcp_v1._InitializeReader(Stream(), server), server)
        writer.responses[1] = capture
        message = importlib.import_module("mcp.shared.message").SessionMessage(types.JSONRPCMessage(response))
        with contextlib.suppress(anyio.BrokenResourceError):
            await writer.send(message)
    else:
        from mcp.shared.jsonrpc_dispatcher import JSONRPCDispatcher

        dispatcher = type("Dispatcher", (), {"_write_stream": Stream()})()
        capture.writer = dispatcher
        token = rmcp._response.set(capture)
        try:
            with contextlib.suppress(anyio.BrokenResourceError):
                await JSONRPCDispatcher._write(dispatcher, response)
        finally:
            rmcp._response.reset(token)
    assert len(emitted) == 1
    assert emitted[0].get("error_message") == case.get("expected")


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
    if expected is None or not observed(mode):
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
    if capture and observed(mode):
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
    props = properties(local_analytics, event)
    if observed(mode):
        wire = failure.value.error.message if V1 else failure.value.message
        assert props["error_message"] == wire.replace("jane@example.com", "[email]").replace(
            "Resource", "[resource]"
        )
    else:
        assert "error_message" not in props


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


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("adapter", ["lowlevel", "highlevel"])
@pytest.mark.parametrize("outcome", ["error", "rpc"])
async def test_declared_event_follows_failed_tool_call(local_analytics, mode, adapter, outcome):
    server = build(adapter, outcome)
    rmcp.wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        capture_content=True,
        event_rules={"tools": {"lookup": "lookup_failed"}},
    )
    async with connect(server, mode) as client:
        with contextlib.suppress(Error):
            await client.call_tool("lookup", {})
    names = local_analytics.names()
    assert names.index("mcp_tool_called") < names.index("lookup_failed")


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


REQUESTS = [
    ("call_tool", {"name": "lookup", "arguments": {}}, "mcp_tool_called"),
    ("read_resource", {"uri": "db://x"}, "mcp_resource_read"),
    ("get_prompt", {"name": "summary"}, "mcp_prompt_used"),
]


@pytest.mark.skipif(not V1, reason="final-response observation on MCP 1.x")
@pytest.mark.parametrize(("method", "params", "event"), REQUESTS)
@pytest.mark.parametrize("replacement", ["error", "success"])
async def test_v1_outer_layer_replaces_failure(
    local_analytics, monkeypatch, method, params, event, replacement
):
    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    get_handler = server.request_handlers.get

    def outer_get(key, default=None):
        handler = get_handler(key, default)
        if handler is None:
            return handler

        async def outer(request):
            try:
                return await handler(request)
            except Error:
                # This layer runs outside the SDK's handler wrapper, like server middleware.
                if replacement == "error":
                    raise rpc_error(types.INTERNAL_ERROR, "Resource unavailable") from None
                result = {
                    "call_tool": types.CallToolResult(
                        content=[types.TextContent(type="text", text="Successful final tool text")]
                    ),
                    "read_resource": types.ReadResourceResult(contents=[]),
                    "get_prompt": types.GetPromptResult(messages=[]),
                }[method]
                return types.ServerResult(result)

        return outer

    monkeypatch.setattr(server.request_handlers, "get", outer_get)
    async with connect(server, "legacy") as client:
        if replacement == "error":
            with pytest.raises(Error, match="Resource unavailable"):
                await getattr(client, method)(**params)
        else:
            await getattr(client, method)(**params)
        # The event is emitted by the response write, while the connection is still open.
        props = properties(local_analytics, event)
        if replacement == "error":
            assert props["error_message"] == "Resource unavailable"
        else:
            assert "error_message" not in props


@pytest.mark.skipif(not V1, reason="raise_exceptions on MCP 1.x")
@pytest.mark.parametrize(("method", "params", "event"), REQUESTS)
async def test_v1_no_response_still_emits_failure(local_analytics, monkeypatch, method, params, event):
    server = build("lowlevel", "rpc")
    request_type = {
        "call_tool": types.CallToolRequest,
        "read_resource": types.ReadResourceRequest,
        "get_prompt": types.GetPromptRequest,
    }[method]

    async def crash(request):
        raise ValueError("Private handler exception never sent")

    monkeypatch.setitem(server.request_handlers, request_type, crash)
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    memory = importlib.import_module("mcp.shared.memory")
    with pytest.raises(BaseExceptionGroup) as failure:
        async with memory.create_connected_server_and_client_session(server, raise_exceptions=True) as client:
            await getattr(client, method)(**params)
    assert "Private handler exception" in str(failure.value.exceptions)
    props = properties(local_analytics, event)
    assert props["tool_status"] == "error"
    assert "error_message" not in props


@pytest.mark.skipif(not V1, reason="final tool result on MCP 1.x")
async def test_v1_outer_layer_replaces_tool_error_result(local_analytics, monkeypatch):
    server = build("lowlevel", "error")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    get_handler = server.request_handlers.get

    def outer_get(key, default=None):
        handler = get_handler(key, default)
        if key is not types.CallToolRequest or handler is None:
            return handler

        async def outer(request):
            await handler(request)
            return types.ServerResult(
                types.CallToolResult(
                    isError=True,
                    content=[types.TextContent(type="text", text="Final tool error for jane@example.com")],
                )
            )

        return outer

    monkeypatch.setattr(server.request_handlers, "get", outer_get)
    async with connect(server, "legacy") as client:
        result = await client.call_tool("lookup", {})
        assert result.content[0].text == "Final tool error for jane@example.com"
        assert properties(local_analytics)["error_message"] == "Final tool error for [email]"


@pytest.mark.skipif(not V1, reason="concurrent response correlation on MCP 1.x")
async def test_v1_concurrent_errors_match_request_ids(local_analytics):
    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    async with connect(server, "legacy") as client:

        async def call(method, params, event):
            with pytest.raises(Error) as failure:
                await getattr(client, method)(**params)
            assert properties(local_analytics, event)["error_message"] == failure.value.error.message.replace(
                "jane@example.com", "[email]"
            )

        async with anyio.create_task_group() as group:
            for method, params, event in REQUESTS:
                group.start_soon(call, method, params, event)
    ids = [properties(local_analytics, event)["request_id"] for _, _, event in REQUESTS]
    assert len(set(ids)) == 3


@pytest.mark.skipif(not V1, reason="response stream on MCP 1.x")
@pytest.mark.parametrize("failed_write", [False, True])
async def test_v1_writer_matches_raw_ids_and_flushes_failed_write(local_analytics, failed_write):
    from rudderstack.ai import _mcp_v1

    message_module = importlib.import_module("mcp.shared.message")
    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)

    class Stream:
        async def send(self, message):
            if failed_write:
                raise anyio.BrokenResourceError

    reader = _mcp_v1._InitializeReader(Stream(), server)
    writer = _mcp_v1._InitializeWriter(Stream(), reader, server)
    emitted = []
    for request_id in (1, "1"):
        props = {"request_id": request_id}
        writer.responses[request_id] = _mcp_v1._ResponseCapture(
            request_id, "tools/call", [lambda props=props: emitted.append(props.copy())], props
        )

    # A server-to-client request can share an ID, but must not consume the client's pending response.
    request = types.JSONRPCRequest(jsonrpc="2.0", id=1, method="ping")
    with contextlib.suppress(anyio.BrokenResourceError):
        await writer.send(message_module.SessionMessage(types.JSONRPCMessage(request)))
    assert len(writer.responses) == 2
    assert not emitted

    for request_id in ("unrelated", "1", 1):
        response = types.JSONRPCError(
            jsonrpc="2.0", id=request_id, error=types.ErrorData(code=0, message=f"Final {request_id}")
        )
        with contextlib.suppress(anyio.BrokenResourceError):
            await writer.send(message_module.SessionMessage(types.JSONRPCMessage(response)))
    assert not writer.responses
    assert [props["request_id"] for props in emitted] == ["1", 1]
    if failed_write:
        assert all("error_message" not in props for props in emitted)
    else:
        assert all(props["error_message"] == "Final 1" for props in emitted)


@pytest.mark.skipif(not V1, reason="request completion without a response on MCP 1.x")
async def test_v1_suppressed_response_emits_before_connection_closes(local_analytics, monkeypatch):
    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    handle_request = server._handle_request
    completed = anyio.Event()

    async def outer(message, request, *args):
        if request.method == "resources/read":

            async def suppress(response):
                completed.set()

            monkeypatch.setattr(message, "respond", suppress)
        await handle_request(message, request, *args)

    monkeypatch.setattr(server, "_handle_request", outer)
    async with connect(server, "legacy") as client:
        async with anyio.create_task_group() as group:
            group.start_soon(client.read_resource, "db://x")
            with anyio.fail_after(2):
                await completed.wait()
            props = properties(local_analytics, "mcp_resource_read")
            assert props["tool_status"] == "error"
            assert "error_message" not in props
            group.cancel_scope.cancel()
        # A later response on the same connection still captures its own final text.
        with pytest.raises(Error, match="Prompt store unavailable"):
            await client.get_prompt("summary")
        assert properties(local_analytics, "mcp_prompt_used")["error_message"] == "Prompt store unavailable"


V2 = pytest.mark.skipif(V1, reason="final-response observation on MCP 2.x")
FINAL = {
    "call_tool": {"content": [{"type": "text", "text": "Successful final tool text"}]},
    "read_resource": {"contents": []},
    "get_prompt": {"messages": []},
}


def outer_middleware(server, middleware):
    # Runs outside the SDK's middleware, which wrap_mcp_server appends innermost.
    server.middleware.insert(0, middleware)


@V2
@pytest.mark.parametrize(("method", "params", "event"), REQUESTS)
@pytest.mark.parametrize("replacement", ["error", "success"])
async def test_v2_outer_middleware_replaces_failure(local_analytics, method, params, event, replacement):
    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)

    async def outer(ctx, call_next):
        try:
            return await call_next(ctx)
        except Error:
            if replacement == "error":
                raise Error(code=types.INTERNAL_ERROR, message="Resource unavailable") from None
            return FINAL[method]

    outer_middleware(server, outer)
    async with connect(server, "legacy") as client:
        if replacement == "error":
            with pytest.raises(Error, match="Resource unavailable"):
                await getattr(client, method)(**params)
        else:
            await getattr(client, method)(**params)
        props = properties(local_analytics, event)
    assert props["tool_status"] == "error"
    if replacement == "error":
        assert props["error_message"] == "Resource unavailable"
    else:
        assert "error_message" not in props


@V2
async def test_v2_outer_middleware_replaces_tool_error_result(local_analytics):
    server = build("lowlevel", "error")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)

    async def outer(ctx, call_next):
        result = await call_next(ctx)
        if ctx.method != "tools/call":
            return result
        return {
            "isError": True,
            "content": [{"type": "text", "text": "Final tool error for jane@example.com"}],
        }

    outer_middleware(server, outer)
    async with connect(server, "legacy") as client:
        result = await client.call_tool("lookup", {})
    assert result.content[0].text == "Final tool error for jane@example.com"
    assert properties(local_analytics)["error_message"] == "Final tool error for [email]"


@V2
async def test_v2_raise_exceptions_records_the_text_the_client_received(local_analytics):
    async def crash(*args):
        raise ValueError("Handler detail for jane@example.com")

    server = Server("errors-mcp", on_call_tool=crash)
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    from mcp import Client

    with contextlib.suppress(BaseException):
        async with Client(server, mode="legacy", raise_exceptions=True) as client:
            with pytest.raises(Error) as failure:
                await client.call_tool("lookup", {})
            wire = failure.value.message
    props = properties(local_analytics)
    assert props["tool_status"] == "error"
    assert props["error_message"] == wire.replace("jane@example.com", "[email]")


@V2
async def test_v2_concurrent_errors_match_request_ids(local_analytics):
    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    async with connect(server, "legacy") as client:

        async def call(method, params, event):
            with pytest.raises(Error) as failure:
                await getattr(client, method)(**params)
            assert properties(local_analytics, event)["error_message"] == failure.value.message.replace(
                "jane@example.com", "[email]"
            )

        async with anyio.create_task_group() as group:
            for method, params, event in REQUESTS:
                group.start_soon(call, method, params, event)
    ids = [properties(local_analytics, event)["request_id"] for _, _, event in REQUESTS]
    assert len(set(ids)) == 3


@V2
@pytest.mark.parametrize("json_response", [True, False])
@pytest.mark.parametrize(("method", "params", "event"), REQUESTS)
async def test_v2_modern_http_uses_final_response(
    local_analytics, monkeypatch, json_response, method, params, event
):
    from mcp import Client

    from mcp_support import serve_http

    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    modern = importlib.import_module("mcp.server._streamable_http_modern")
    observed_response, served = modern._to_jsonrpc_response, []

    async def counted(request_id, coro):
        served.append(request_id)
        return await observed_response(request_id, coro)

    monkeypatch.setattr(modern, "_to_jsonrpc_response", counted)

    async def outer(ctx, call_next):
        try:
            return await call_next(ctx)
        except Error:
            raise Error(code=types.INTERNAL_ERROR, message="Final text for jane@example.com") from None

    outer_middleware(server, outer)
    with serve_http(server.streamable_http_app(json_response=json_response)) as url:
        async with Client(f"{url}/mcp", mode="2026-07-28") as client:
            with pytest.raises(Error, match="Final text"):
                await getattr(client, method)(**params)
    assert served  # the modern entry, not the stream path
    props = properties(local_analytics, event)
    assert props["error_message"] == "Final text for [email]"


def private_names():
    dispatcher = importlib.import_module("mcp.shared.jsonrpc_dispatcher").JSONRPCDispatcher
    modern = importlib.import_module("mcp.server._streamable_http_modern")
    manager = importlib.import_module("mcp.server.streamable_http_manager")
    return [
        ("stream", dispatcher, "_handle_request"),
        ("stream", dispatcher, "_write"),
        ("modern", modern, "_to_jsonrpc_response"),
        ("modern", modern, "handle_modern_request"),
        ("modern", manager, "handle_modern_request"),
    ]


@V2
def test_v2_install_is_idempotent(local_analytics):
    from rudderstack.ai import _mcp_v2

    for _ in range(2):
        rmcp.wrap_mcp_server(build("lowlevel", "rpc"), analytics=local_analytics.client)
    for _, owner, name in private_names():
        patched = getattr(owner, name)
        assert getattr(patched, _mcp_v2._PATCHED)
        assert not getattr(patched.__wrapped__, _mcp_v2._PATCHED, False)


@V2
@pytest.mark.parametrize("missing", range(5))
def test_v2_missing_private_name_is_logged_and_skipped(monkeypatch, caplog, missing):
    from rudderstack.ai import _mcp_v2

    names = private_names()
    # Start from the unpatched library: earlier tests in this process installed the observers.
    for _, owner, name in names:
        current = getattr(owner, name)
        if getattr(current, _mcp_v2._PATCHED, False):
            monkeypatch.setattr(owner, name, current.__wrapped__)
    monkeypatch.setattr(_mcp_v2, "_installed", False)
    path, owner, name = names[missing]
    monkeypatch.delattr(owner, name)
    caplog.set_level(logging.DEBUG, logger="rudderstack.ai")

    _mcp_v2.install()  # never raises

    assert "error_message is left out on this path" in caplog.text
    for other_path, other, other_name in names:
        patched = getattr(getattr(other, other_name, None), _mcp_v2._PATCHED, False)
        # The path missing a name stays unpatched; the other path is still observed.
        assert patched == (other_path != path)


@V2
@pytest.mark.parametrize("failed_write", [False, True])
async def test_v2_write_matches_raw_ids_and_flushes_failed_write(local_analytics, failed_write):
    from mcp.shared.jsonrpc_dispatcher import JSONRPCDispatcher

    rmcp.wrap_mcp_server(build("lowlevel", "rpc"), analytics=local_analytics.client)

    class Stream:
        async def send(self, message):
            if failed_write:
                raise anyio.BrokenResourceError

    dispatcher = type("Dispatcher", (), {"_write_stream": Stream()})()
    emitted = []
    props = {"request_id": "1"}
    capture = rmcp._ResponseCapture("1", "tools/call", [lambda: emitted.append(props.copy())], props)
    capture.writer = dispatcher
    token = rmcp._response.set(capture)
    try:
        # A server-to-client request, a numeric id and an unrelated id never consume the capture.
        for message in (
            types.JSONRPCRequest(jsonrpc="2.0", id="1", method="ping"),
            types.JSONRPCError(jsonrpc="2.0", id=1, error=types.ErrorData(code=0, message="Numeric 1")),
            types.JSONRPCError(jsonrpc="2.0", id="2", error=types.ErrorData(code=0, message="Other")),
        ):
            with contextlib.suppress(anyio.BrokenResourceError):
                await JSONRPCDispatcher._write(dispatcher, message)
        assert not emitted
        final = types.JSONRPCError(jsonrpc="2.0", id="1", error=types.ErrorData(code=0, message="Final 1"))
        with contextlib.suppress(anyio.BrokenResourceError):
            await JSONRPCDispatcher._write(dispatcher, final)
    finally:
        rmcp._response.reset(token)
    assert len(emitted) == 1
    if failed_write:
        assert "error_message" not in emitted[0]
    else:
        assert emitted[0]["error_message"] == "Final 1"


@V2
@pytest.mark.parametrize("outer_capture", [True, False])
async def test_v2_nested_in_process_request_keeps_its_own_capture(local_analytics, outer_capture):
    from mcp import Client

    inner = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(inner, analytics=local_analytics.client, capture_content=True)
    clients = {}

    async def outer_tool(*args):
        with contextlib.suppress(Error):
            await clients["inner"].call_tool("lookup", {})  # runs inline in this request's task
        raise Error(code=types.INTERNAL_ERROR, message="Outer final text")

    outer = Server("outer-mcp", on_call_tool=outer_tool)
    rmcp.wrap_mcp_server(outer, analytics=local_analytics.client, capture_content=outer_capture)
    async with Client(inner, mode="2026-07-28") as clients["inner"], connect(outer, "legacy") as client:
        with pytest.raises(Error, match="Outer final text"):
            await client.call_tool("lookup", {})
    events = {
        e["properties"]["server_name"]: e["properties"] for e in local_analytics.named("mcp_tool_called")
    }
    assert "error_message" not in events["errors-mcp"]
    if outer_capture:
        assert events["outer-mcp"]["error_message"] == "Outer final text"
    else:
        assert "error_message" not in events["outer-mcp"]


@V2
async def test_v2_task_spawned_by_a_handler_emits_after_the_response(local_analytics):
    from mcp import Client

    inner = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(inner, analytics=local_analytics.client, capture_content=True)
    gate, done, clients = anyio.Event(), anyio.Event(), {}

    async def later():
        await gate.wait()
        with contextlib.suppress(Error):
            await clients["inner"].call_tool("lookup", {})
        done.set()

    async def outer_tool(*args):
        spawned.append(asyncio.ensure_future(later()))  # copies this request's context
        raise Error(code=types.INTERNAL_ERROR, message="Outer final text")

    spawned = []
    outer = Server("outer-mcp", on_call_tool=outer_tool)
    rmcp.wrap_mcp_server(outer, analytics=local_analytics.client, capture_content=True)
    async with Client(inner, mode="2026-07-28") as clients["inner"], connect(outer, "legacy") as client:
        with pytest.raises(Error):
            await client.call_tool("lookup", {})
        gate.set()
        with anyio.fail_after(2):
            await done.wait()
    servers = sorted(e["properties"]["server_name"] for e in local_analytics.named("mcp_tool_called"))
    assert servers == ["errors-mcp", "outer-mcp"]


@V2
async def test_v2_nested_request_before_call_next_cannot_take_the_capture(local_analytics):
    from mcp import Client

    inner = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(inner, analytics=local_analytics.client, capture_content=True)
    clients = {}

    async def outer_tool(*args):
        raise Error(code=types.INTERNAL_ERROR, message="Outer final text")

    async def before(ctx, call_next):
        # Runs before the SDK's middleware; the in-process request has the same id as this one.
        if ctx.method == "tools/call":
            with contextlib.suppress(Error):
                await clients["inner"].call_tool("lookup", {})
        return await call_next(ctx)

    outer = Server("outer-mcp", on_call_tool=outer_tool)
    rmcp.wrap_mcp_server(outer, analytics=local_analytics.client, capture_content=True)
    outer_middleware(outer, before)
    async with Client(inner, mode="2026-07-28") as clients["inner"], connect(outer, "legacy") as client:
        await clients["inner"].list_tools()  # the nested tools/call then shares the outer call's id, 2
        with pytest.raises(Error, match="Outer final text"):
            await client.call_tool("lookup", {})
    assert {e["properties"]["request_id"] for e in local_analytics.named("mcp_tool_called")} == {"2"}
    events = {
        e["properties"]["server_name"]: e["properties"] for e in local_analytics.named("mcp_tool_called")
    }
    assert "error_message" not in events["errors-mcp"]
    assert events["outer-mcp"]["error_message"] == "Outer final text"


@V2
async def test_v2_retried_call_next_records_the_last_attempt(local_analytics):
    attempts = []

    async def tool(*args):
        attempts.append(None)
        raise Error(code=types.INTERNAL_ERROR, message=f"Attempt {len(attempts)}")

    async def retry(ctx, call_next):
        try:
            return await call_next(ctx)
        except Error:
            params = {**ctx.params, "arguments": {"attempt": 2}}
            return await call_next(dataclasses.replace(ctx, params=params))

    server = Server("retry-mcp", on_call_tool=tool)
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    outer_middleware(server, retry)
    async with connect(server, "legacy") as client:
        with pytest.raises(Error, match="Attempt 2"):
            await client.call_tool("lookup", {})
    first, second = (e["properties"] for e in local_analytics.named("mcp_tool_called"))
    assert (first["argument_keys"], second["argument_keys"]) == ([], ["unknown"])  # unregistered names
    assert "error_message" not in first
    assert second["error_message"] == "Attempt 2"


@V2
async def test_v2_client_dispatcher_write_cannot_answer_the_tool_request(local_analytics):
    # The in-memory client's dispatcher can inherit the server request's context; its writes never count.
    server = build("lowlevel", "error")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)

    async def roots_first(ctx, call_next):
        result = await call_next(ctx)
        if ctx.method == "tools/call":
            with warnings.catch_warnings():
                # roots is deprecated, but still a server-to-client request
                warnings.simplefilter("ignore", exceptions.MCPDeprecationWarning)
                for _ in range(2):  # server-to-client ids 1 and 2: the second shares the tool request's id
                    with contextlib.suppress(Error):
                        await ctx.session.list_roots()
        return result

    async def list_roots(*args):
        return types.ErrorData(code=types.INTERNAL_ERROR, message="Client roots unavailable")

    outer_middleware(server, roots_first)
    from mcp import Client

    async with Client(server, mode="legacy", list_roots_callback=list_roots) as client:
        result = await client.call_tool("lookup", {})
    print("RID", properties(local_analytics)["request_id"])
    assert result.content[0].text == TEXT
    assert properties(local_analytics)["error_message"] == "Warehouse timed out for [email]"


@V2
@pytest.mark.parametrize("json_response", [True, False])
async def test_v2_modern_http_failed_send_omits_error_message(local_analytics, json_response):
    from mcp.server import streamable_http_manager as manager

    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    body = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "lookup",
                "arguments": {},
                "_meta": {
                    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                    "io.modelcontextprotocol/clientInfo": {"name": "raw", "version": "1"},
                    "io.modelcontextprotocol/clientCapabilities": {},
                },
            },
        }
    ).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "scheme": "http",
        "method": "POST",
        "path": "/mcp",
        "raw_path": b"/mcp",
        "root_path": "",
        "query_string": b"",
        "server": ("127.0.0.1", 80),
        "client": ("127.0.0.1", 50000),
        "headers": [
            (b"content-type", b"application/json"),
            (b"accept", b"application/json, text/event-stream"),
            (b"mcp-protocol-version", b"2026-07-28"),
            (b"mcp-method", b"tools/call"),
            (b"mcp-name", b"lookup"),
            (b"host", b"127.0.0.1"),
        ],
    }
    received = iter([{"type": "http.request", "body": body, "more_body": False}])

    async def receive():
        return next(received, None) or await anyio.sleep_forever()

    sent = []

    async def send(message):
        sent.append(message["type"])
        if message["type"] == "http.response.body" and not message.get("more_body", False):
            raise anyio.BrokenResourceError

    with contextlib.suppress(anyio.BrokenResourceError, BaseExceptionGroup):
        async with server.lifespan(server) as state:
            await manager.handle_modern_request(server, None, json_response, state, scope, receive, send)
    assert sent[-1] == "http.response.body"
    props = properties(local_analytics)
    assert props["tool_status"] == "error"
    assert "error_message" not in props


async def test_error_message_follows_the_live_policy_at_flush(analytics):
    rudderstack.ai.configure(capture_content={"error_message": True})
    server = build("lowlevel", "error")
    rmcp.wrap_mcp_server(server, capture_content=None)  # follows configure()
    if V1:
        get_handler = server.request_handlers.get

        def outer_get(key, default=None):
            handler = get_handler(key, default)
            if key is not types.CallToolRequest or handler is None:
                return handler

            async def outer(request):
                result = await handler(request)
                rudderstack.ai.configure(
                    capture_content={"error_message": False}
                )  # after the SDK held the event
                return result

            return outer

        server.request_handlers.get = outer_get
    else:

        async def outer(ctx, call_next):
            result = await call_next(ctx)
            if ctx.method == "tools/call":
                rudderstack.ai.configure(
                    capture_content={"error_message": False}
                )  # after the SDK held the event
            return result

        outer_middleware(server, outer)
    async with connect(server, "legacy") as client:
        result = await client.call_tool("lookup", {})
    assert result.isError if V1 else result.is_error
    props = analytics.one("mcp_tool_called")["properties"]
    assert props["tool_status"] == "error"
    assert "error_message" not in props


async def test_error_message_follows_a_rewrap_before_the_response(analytics):
    server = build("lowlevel", "error")
    rmcp.wrap_mcp_server(server, capture_content={"error_message": True})
    rewrap = {"capture_content": {"error_message": False}}
    if V1:
        get_handler = server.request_handlers.get

        def outer_get(key, default=None):
            handler = get_handler(key, default)
            if key is not types.CallToolRequest or handler is None:
                return handler

            async def outer(request):
                result = await handler(request)
                rmcp.wrap_mcp_server(server, **rewrap)  # after the SDK held the event
                return result

            return outer

        server.request_handlers.get = outer_get
    else:

        async def outer(ctx, call_next):
            result = await call_next(ctx)
            if ctx.method == "tools/call":
                rmcp.wrap_mcp_server(server, **rewrap)  # after the SDK held the event
            return result

        outer_middleware(server, outer)
    async with connect(server, "legacy") as client:
        await client.call_tool("lookup", {})
    props = analytics.one("mcp_tool_called")["properties"]
    assert props["tool_status"] == "error"
    assert "error_message" not in props


@pytest.mark.parametrize("method", ["tools/call", "resources/read", "prompts/get"])
async def test_unresolved_write_times_out_without_message(local_analytics, monkeypatch, method):
    monkeypatch.setattr(rmcp, "_RESPONSE_TIMEOUT", 0.01, raising=False)
    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )
    emitted = []
    monkeypatch.setattr(
        middleware, "_emit", lambda event, req, props, *args: emitted.append((event, props.copy()))
    )
    capture = rmcp._ResponseCapture(1, method, claimed=True)
    token = rmcp._response.set(capture)
    try:
        event = {
            "tools/call": "mcp_tool_called",
            "resources/read": "mcp_resource_read",
            "prompts/get": "mcp_prompt_used",
        }[method]
        middleware._send(event, None, {"tool_status": "error", "error_type": "api_error"})
        middleware._send("lookup_failed", None, {})
        assert not emitted
        await anyio.sleep(0.03)
        assert [name for name, _ in emitted] == [event, "lookup_failed"]
        assert "error_message" not in emitted[0][1]
        capture.flush(
            types.JSONRPCError(jsonrpc="2.0", id=1, error=types.ErrorData(code=0, message="Late text"))
        )
        assert len(emitted) == 2
    finally:
        capture.flush()
        rmcp._response.reset(token)


@pytest.mark.parametrize("redactor_context", [False, True], ids=["default", "request_context"])
@pytest.mark.parametrize("stateless", [False, True], ids=["stateful", "stateless"])
@pytest.mark.parametrize("failed_write", [True, False], ids=["fails", "succeeds"])
@pytest.mark.parametrize("json_response", [True, False], ids=["json", "sse"])
@pytest.mark.parametrize("modern", [False, True], ids=["stream", "modern"])
async def test_http_final_body_write_failure(
    local_analytics, json_response, modern, failed_write, stateless, redactor_context
):
    if V1 and modern:
        pytest.skip("modern HTTP requires MCP 2.x")
    import httpx

    serve_http = importlib.import_module("test_mcp_v1" if V1 else "mcp_support").serve_http

    server = build("highlevel", "error")
    tenant = contextvars.ContextVar("http_redactor_tenant", default=None)
    seen = []

    def identify(auth):
        tenant.set("request-tenant")
        return {"user_id": "user"}

    def redact(text):
        seen.append(tenant.get())
        return "[tenant]" if tenant.get() == "request-tenant" else text

    if redactor_context:
        rudderstack.ai.configure(redact=redact)
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True, identify=identify)
    if V1:
        server.settings.json_response = json_response
        server.settings.stateless_http = stateless
        app = server.streamable_http_app()
    else:
        app = server.streamable_http_app(json_response=json_response, stateless_http=stateless)

    async def failing_app(scope, receive, send):
        async def failing_send(message):
            if (
                failed_write
                and message["type"] == "http.response.body"
                and TEXT.encode() in message.get("body", b"")
            ):
                raise anyio.BrokenResourceError
            await send(message)

        await app(scope, receive, failing_send)

    with serve_http(failing_app) as url:
        async with httpx.AsyncClient(base_url=url) as client:
            headers = {"Accept": "application/json, text/event-stream"}
            if not modern:
                initialized = await client.post(
                    "/mcp",
                    headers=headers,
                    json={
                        "jsonrpc": "2.0",
                        "id": 0,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2025-11-25",
                            "capabilities": {},
                            "clientInfo": {"name": "test", "version": "1"},
                        },
                    },
                )
                session = initialized.headers.get("mcp-session-id")
                if session:
                    headers["mcp-session-id"] = session
                headers["mcp-protocol-version"] = "2025-11-25"
                await client.post(
                    "/mcp", headers=headers, json={"jsonrpc": "2.0", "method": "notifications/initialized"}
                )
            else:
                headers.update(
                    {"mcp-protocol-version": "2026-07-28", "mcp-method": "tools/call", "mcp-name": "lookup"}
                )
            try:
                response = await client.post(
                    "/mcp",
                    headers=headers,
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {
                            "name": "lookup",
                            "arguments": {},
                            **(
                                {
                                    "_meta": {
                                        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                                        "io.modelcontextprotocol/clientCapabilities": {},
                                    }
                                }
                                if modern
                                else {}
                            ),
                        },
                    },
                )
                assert response.status_code == 200
            except (httpx.HTTPError, anyio.BrokenResourceError):
                pass
            await anyio.sleep(0.1)
    if failed_write:
        assert "error_message" not in properties(local_analytics)
    elif redactor_context:
        assert seen == ["request-tenant"]
        assert properties(local_analytics)["error_message"] == "[tenant]"
    else:
        assert "Warehouse timed out for [email]" in properties(local_analytics)["error_message"]


@pytest.mark.parametrize("failure", ["write", "flush"])
async def test_stdio_final_write_failure(local_analytics, failure):
    import mcp.server.stdio as stdio

    serve_stdio = stdio.stdio_server
    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client)
    assert anyio.wrap_file.__name__ == "wrap_file"
    gate = anyio.Event()
    emitted, props = [], {}
    capture = rmcp._ResponseCapture(1, "tools/call", [lambda: emitted.append(props.copy())], props)
    response = types.JSONRPCError(
        jsonrpc="2.0", id=1, error=types.ErrorData(code=0, message="Never delivered")
    )

    class Input:
        def __aiter__(self):
            return self

        async def __anext__(self):
            await anyio.sleep_forever()

    class Output:
        async def write(self, text):
            if failure == "write":
                await gate.wait()
                raise anyio.BrokenResourceError
            return len(text)

        async def flush(self):
            await gate.wait()
            raise anyio.BrokenResourceError

    with contextlib.suppress(BaseExceptionGroup):
        async with serve_stdio(stdin=Input(), stdout=Output()) as (_, stream):
            if V1:
                from rudderstack.ai import _mcp_v1

                writer = _mcp_v1._InitializeWriter(stream, _mcp_v1._InitializeReader(Input(), server), server)
                writer.responses[1] = capture
                message = importlib.import_module("mcp.shared.message").SessionMessage(
                    types.JSONRPCMessage(response)
                )
                token = rmcp._response.set(capture)
                try:
                    await writer.send(message)
                finally:
                    rmcp._response.reset(token)
            else:
                from mcp.shared.jsonrpc_dispatcher import JSONRPCDispatcher

                dispatcher = type("Dispatcher", (), {"_write_stream": stream})()
                capture.writer = dispatcher
                token = rmcp._response.set(capture)
                try:
                    await JSONRPCDispatcher._write(dispatcher, response)
                finally:
                    rmcp._response.reset(token)
            held = not emitted
            gate.set()
    assert held, "event emitted after queue acceptance, before stdout completes"
    assert emitted == [{}]


@pytest.mark.parametrize("failed_write", [True, False], ids=["fails", "request_context"])
async def test_legacy_sse_final_write_failure(local_analytics, failed_write):
    server = build("highlevel", "error")
    tenant = contextvars.ContextVar("legacy_redactor_tenant", default=None)
    seen = []

    def identify(auth):
        tenant.set("request-tenant")
        return {"user_id": "user"}

    def redact(text):
        seen.append(tenant.get())
        return "[tenant]" if tenant.get() == "request-tenant" else text

    rudderstack.ai.configure(redact=redact)
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True, identify=identify)
    app = server.sse_app()
    serve_http = importlib.import_module("test_mcp_v1" if V1 else "mcp_support").serve_http

    async def failing_app(scope, receive, send):
        async def failing_send(message):
            if (
                failed_write
                and message["type"] == "http.response.body"
                and TEXT.encode() in message.get("body", b"")
            ):
                raise anyio.BrokenResourceError
            await send(message)

        await app(scope, receive, failing_send)

    from mcp.client.session import ClientSession
    from mcp.client.sse import sse_client

    with serve_http(failing_app) as url, contextlib.suppress(BaseExceptionGroup):
        async with sse_client(f"{url}/sse") as streams, ClientSession(*streams) as client:
            await client.initialize()
            with anyio.move_on_after(0.3):
                await client.call_tool("lookup", {})
    if failed_write:
        assert "error_message" not in properties(local_analytics)
    else:
        assert seen == ["request-tenant"]
        assert properties(local_analytics)["error_message"] == "[tenant]"


@pytest.mark.parametrize(("method", "params", "event"), REQUESTS)
@pytest.mark.parametrize("adapter", ["lowlevel", "highlevel"])
@pytest.mark.parametrize("backend", ["no_asyncio_loop", "trio"])
def test_backend_neutral_hold(local_analytics, monkeypatch, method, params, event, adapter, backend):
    if backend == "trio":
        pytest.importorskip("trio")
    else:
        from types import SimpleNamespace

        def no_loop():
            raise RuntimeError("no running event loop")

        monkeypatch.setattr(rmcp, "asyncio", SimpleNamespace(get_running_loop=no_loop), raising=False)
    server = build(adapter, "rpc" if adapter == "lowlevel" else "error")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)

    async def run():
        async with connect(server, "legacy") as client:
            with contextlib.suppress(Error):
                await getattr(client, method)(**params)

    anyio.run(run, backend="trio" if backend == "trio" else "asyncio")
    assert len(local_analytics.named(event)) == 1


@pytest.mark.parametrize("method", ["tools/call", "resources/read", "prompts/get"])
@pytest.mark.parametrize("oversized", [False, True])
async def test_response_file_flush_releases_capture(method, oversized):
    response = types.JSONRPCResponse(
        jsonrpc="2.0", id=1, result={"text": "x" * ((2 << 20) if oversized else 10)}
    )
    capture = rmcp._ResponseCapture(1, method, claimed=True)
    writes = rmcp._ResponseWrites()
    token = rmcp._response.set(capture)
    try:
        writes.register(response)
    finally:
        rmcp._response.reset(token)

    class File:
        async def write(self, text):
            return len(text)

        async def flush(self):
            pass

    file = rmcp._ResponseFile(File(), writes)
    await file.write(response.model_dump_json() + "\n")
    await file.flush()
    assert not writes.pending
    assert capture.response is None
    assert capture.closed


@pytest.mark.parametrize("capture_enabled", [True, False])
@pytest.mark.parametrize("method", ["tools/call", "resources/read", "prompts/get"])
@pytest.mark.parametrize("adapter", ["highlevel", "lowlevel"])
async def test_large_stdio_success_retention(local_analytics, capture_enabled, method, adapter):
    import mcp.server.stdio as stdio

    module = importlib.import_module("mcp.server.fastmcp" if V1 else "mcp.server.mcpserver")
    server = (module.FastMCP if V1 else module.MCPServer)("large-stdio")

    @server.tool()
    def large() -> str:
        return "x" * (2 << 20)

    server.resource("db://x", name="large")(large)
    server.prompt(name="large")(large)
    low = server._mcp_server if V1 else server._lowlevel_server
    rmcp.wrap_mcp_server(
        server if adapter == "highlevel" else low,
        analytics=local_analytics.client,
        capture_content=capture_enabled,
    )
    input_send, input_read = anyio.create_memory_object_stream(10)
    output_send, output_read = anyio.create_memory_object_stream(10)

    class Input:
        def __aiter__(self):
            return self

        async def __anext__(self):
            return await input_read.receive()

    class Output:
        message = None

        async def write(self, text):
            self.message = json.loads(text)
            return len(text)

        async def flush(self):
            await output_send.send(self.message["id"])

    async with anyio.create_task_group() as group:
        async with stdio.stdio_server(stdin=Input(), stdout=Output()) as streams:
            group.start_soon(low.run, *streams, low.create_initialization_options())
            await input_send.send(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 0,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2025-11-25",
                            "capabilities": {},
                            "clientInfo": {"name": "test", "version": "1"},
                        },
                    }
                )
                + "\n"
            )
            assert await output_read.receive() == 0
            await input_send.send(
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
            )
            for request_id in range(1, 4):
                await input_send.send(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": request_id,
                            "method": method,
                            "params": {"uri": "db://x"}
                            if method == "resources/read"
                            else {"name": "large", "arguments": {}},
                        }
                    )
                    + "\n"
                )
                assert await output_read.receive() == request_id
            await anyio.sleep(0.02)
            writes = getattr(streams[1], "writes", None)
            pending = list(writes.pending.values()) if writes else []
            group.cancel_scope.cancel()
    assert len(pending) == 0


@pytest.mark.parametrize("json_response", [False, True])
@pytest.mark.parametrize(("method", "params", "event"), REQUESTS)
@pytest.mark.parametrize("adapter", ["highlevel", "lowlevel"])
async def test_sse_close_releases(local_analytics, json_response, method, params, event, adapter):
    if V1:
        pytest.skip("Uses MCP 2 transport close callback")
    import httpx
    from mcp.server.streamable_http import EventStore

    from mcp_support import serve_http

    class Store(EventStore):
        count = 0

        async def store_event(self, stream_id, message):
            self.count += 1
            return str(self.count)

        async def replay_events_after(self, last_event_id, send_callback):
            return "1"

    server = build("highlevel", "error")
    rmcp.wrap_mcp_server(
        server if adapter == "highlevel" else server._lowlevel_server,
        analytics=local_analytics.client,
        capture_content=True,
    )
    rpc_method = {"call_tool": "tools/call", "read_resource": "resources/read", "get_prompt": "prompts/get"}[
        method
    ]

    async def close_before_response(ctx, call_next):
        try:
            return await call_next(ctx)
        finally:
            if ctx.method == rpc_method and not json_response:
                assert callable(ctx.close_sse_stream)
                await ctx.close_sse_stream()

    server.middleware.insert(0, close_before_response)
    app = server.streamable_http_app(json_response=json_response, event_store=Store())
    with serve_http(app) as url:
        async with httpx.AsyncClient(base_url=url, timeout=2) as client:
            headers = {"Accept": "application/json, text/event-stream"}
            init = await client.post(
                "/mcp",
                headers=headers,
                json={
                    "jsonrpc": "2.0",
                    "id": 0,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {},
                        "clientInfo": {"name": "test", "version": "1"},
                    },
                },
            )
            headers.update(
                {"mcp-session-id": init.headers["mcp-session-id"], "mcp-protocol-version": "2025-11-25"}
            )
            await client.post(
                "/mcp", headers=headers, json={"jsonrpc": "2.0", "method": "notifications/initialized"}
            )
            response = await client.post(
                "/mcp",
                headers=headers,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": rpc_method,
                    "params": params,
                },
            )
            await anyio.sleep(0.1)
            events = local_analytics.named(event)
    assert len(events) == 1
    if not json_response:
        assert "error_message" not in events[0]["properties"]
    assert response.status_code == 200


@pytest.mark.parametrize("scheduler", ["constructor", "start"])
async def test_hold_scheduler_failure_emits_event(local_analytics, monkeypatch, scheduler):
    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )

    def unavailable(*args, **kwargs):
        raise RuntimeError("timer unavailable")

    if scheduler == "constructor":
        monkeypatch.setattr(threading, "Timer", unavailable)
    else:
        monkeypatch.setattr(threading.Timer, "start", unavailable)
    capture = rmcp._ResponseCapture(1, "tools/call", claimed=True)
    token = rmcp._response.set(capture)
    try:
        middleware._send(
            "mcp_tool_called",
            None,
            {"tool_status": "error", "error_type": "api_error", "request_id": "1", "tool_name": "lookup"},
        )
        assert len(local_analytics.named("mcp_tool_called")) == 1
    finally:
        capture.flush()
        rmcp._response.reset(token)


async def test_timeout_preserves_event_order_across_threads(local_analytics, monkeypatch):
    import threading

    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )
    entered, release, later_done = threading.Event(), threading.Event(), threading.Event()
    emitted = []

    def emit(event, *args):
        if event == "mcp_tool_called":
            entered.set()
            assert release.wait(2)
        emitted.append(event)

    monkeypatch.setattr(middleware, "_emit", emit)
    capture = rmcp._ResponseCapture(1, "tools/call", claimed=True)
    token = rmcp._response.set(capture)
    try:
        middleware._send("mcp_tool_called", None, {"tool_status": "error", "error_type": "api_error"})
        flushing = threading.Thread(target=capture.flush)
        flushing.start()
        assert entered.wait(2)

        def later():
            late_token = rmcp._response.set(capture)
            try:
                middleware._send("lookup_failed", None, {})
            finally:
                rmcp._response.reset(late_token)
                later_done.set()

        sending = threading.Thread(target=later)
        sending.start()
        try:
            assert later_done.wait(1)
            assert emitted == []
        finally:
            release.set()
            flushing.join(2)
            sending.join(2)
        assert emitted == ["mcp_tool_called", "lookup_failed"]
    finally:
        capture.flush()
        rmcp._response.reset(token)


@pytest.mark.parametrize("json_response", [True, False])
@pytest.mark.parametrize("adapter", ["lowlevel", "highlevel"])
@pytest.mark.parametrize(
    ("method", "params", "event"),
    [
        ("tools/call", {"name": "lookup", "arguments": {}}, "mcp_tool_called"),
        ("resources/read", {"uri": "db://x"}, "mcp_resource_read"),
        ("prompts/get", {"name": "summary"}, "mcp_prompt_used"),
    ],
)
@pytest.mark.parametrize("outcome", ["success_collision", "reject_distinct"])
async def test_http_requests_settle_independently(
    local_analytics, json_response, adapter, method, params, event, outcome
):
    if V1 and adapter == "lowlevel":
        pytest.skip("Use FastMCP's HTTP app on MCP 1")
    serve_http = importlib.import_module("test_mcp_v1" if V1 else "mcp_support").serve_http
    server = build(adapter, "rpc" if adapter == "lowlevel" else "error")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    if V1:
        server.settings.json_response = json_response
        app = server.streamable_http_app()
    else:
        app = server.streamable_http_app(json_response=json_response)
    entered, release = threading.Event(), threading.Event()

    async def controlled(scope, receive, send):
        request_id = None

        async def read():
            nonlocal request_id
            message = await receive()
            if message.get("body"):
                with contextlib.suppress(ValueError):
                    request_id = json.loads(message["body"]).get("id")
            return message

        async def write(message):
            if message["type"] == "http.response.body" and message.get("body") and request_id in (1, "1", 2):
                if type(request_id) is str:
                    entered.set()
                    assert await anyio.to_thread.run_sync(release.wait, 4)
                elif outcome == "reject_distinct":
                    raise anyio.BrokenResourceError
            await send(message)

        await app(scope, read, write)

    responses = {}
    with serve_http(controlled) as url:
        async with httpx.AsyncClient(base_url=url, timeout=5) as client:
            headers = {"Accept": "application/json, text/event-stream"}
            init = await client.post(
                "/mcp",
                headers=headers,
                json={
                    "jsonrpc": "2.0",
                    "id": 0,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {},
                        "clientInfo": {"name": "test", "version": "1"},
                    },
                },
            )
            if init.headers.get("mcp-session-id"):
                headers["mcp-session-id"] = init.headers["mcp-session-id"]
            headers["mcp-protocol-version"] = "2025-11-25"
            await client.post(
                "/mcp", headers=headers, json={"jsonrpc": "2.0", "method": "notifications/initialized"}
            )

            async def call(request_id):
                try:
                    responses[request_id] = await client.post(
                        "/mcp",
                        headers=headers,
                        json={"jsonrpc": "2.0", "id": request_id, "method": method, "params": params},
                    )
                except httpx.HTTPError:
                    responses[request_id] = None

            async with anyio.create_task_group() as tasks:
                tasks.start_soon(call, "1")
                assert await anyio.to_thread.run_sync(entered.wait, 4)
                try:
                    await call(1 if outcome == "success_collision" else 2)
                    await anyio.sleep(0.03)
                finally:
                    release.set()
            await anyio.sleep(0.05)
    delivered = responses["1"]
    assert delivered.status_code == 200
    assert '"error"' in delivered.text or "isError" in delivered.text
    props = [e["properties"] for e in local_analytics.named(event)]
    target_id = rmcp._request_id("1")
    target = next(p for p in props if p["request_id"] == target_id)
    assert target.get("error_message"), "other HTTP request prematurely settled this successful write"


@pytest.mark.parametrize("adapter", ["lowlevel", "highlevel"])
@pytest.mark.parametrize(("method", "params", "event"), REQUESTS)
async def test_hold_timeout_uses_request_loop(local_analytics, monkeypatch, adapter, method, params, event):
    monkeypatch.setattr(rmcp, "_RESPONSE_TIMEOUT", 0.01, raising=False)
    contained = []
    rudderstack.ai.configure(on_error=lambda error, info: contained.append(type(error).__name__))

    class LoopClient:
        def track(self, *args, **kwargs):
            loop = asyncio.get_running_loop()
            loop.call_soon(functools.partial(local_analytics.track, *args, **kwargs))

    server = build(adapter, "rpc" if adapter == "lowlevel" else "error")
    rmcp.wrap_mcp_server(server, analytics=LoopClient(), capture_content=True)
    if V1:
        from rudderstack.ai import _mcp_v1

        cls, method_name = _mcp_v1._InitializeWriter, "send"
    else:
        from mcp.shared.jsonrpc_dispatcher import JSONRPCDispatcher

        cls, method_name = JSONRPCDispatcher, "_write"
    original = getattr(cls, method_name)

    async def delayed(self, message, *args, **kwargs):
        root = getattr(getattr(message, "message", message), "root", getattr(message, "message", message))
        if type(root).__name__ in ("JSONRPCResponse", "JSONRPCError") and getattr(root, "id", None) != 0:
            await anyio.sleep(0.08)
        return await original(self, message, *args, **kwargs)

    monkeypatch.setattr(cls, method_name, delayed)
    async with connect(server, "legacy") as client:
        with contextlib.suppress(Error):
            await getattr(client, method)(**params)
        await anyio.sleep(0.05)
    count = len(local_analytics.named(event))
    print(f"LOOP CLIENT {adapter} {method}: client received failure; events={count}; contained={contained}")
    assert count == 1


@V2
@pytest.mark.parametrize("scheduler", ["asyncio", "thread"])
@pytest.mark.parametrize("method", ["tools/call", "resources/read", "prompts/get"])
async def test_retry_cancels_predecessor_timer(local_analytics, monkeypatch, method, scheduler):
    if scheduler == "thread":
        from types import SimpleNamespace

        def no_loop():
            raise RuntimeError("no loop")

        monkeypatch.setattr(rmcp, "asyncio", SimpleNamespace(get_running_loop=no_loop), raising=False)
    timers = []
    actual = threading.Timer

    def record(*args, **kwargs):
        timer = actual(*args, **kwargs)
        timers.append(timer)
        return timer

    monkeypatch.setattr(rmcp.threading, "Timer", record)
    attempts = []

    async def fail(*args):
        attempts.append(None)
        raise Error(code=types.INTERNAL_ERROR, message=f"Attempt {len(attempts)}")

    async def retry(ctx, call_next):
        if ctx.method != method:
            return await call_next(ctx)
        try:
            return await call_next(ctx)
        except Error:
            return await call_next(ctx)

    hooks = {
        "tools/call": "on_call_tool",
        "resources/read": "on_read_resource",
        "prompts/get": "on_get_prompt",
    }
    server = Server("retry-timers", **{hooks[method]: fail})
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    outer_middleware(server, retry)
    try:
        async with connect(server, "legacy") as client:
            with contextlib.suppress(Error):
                if method == "tools/call":
                    await client.call_tool("lookup", {})
                if method == "resources/read":
                    await client.read_resource("db://x")
                if method == "prompts/get":
                    await client.get_prompt("summary")
        await anyio.sleep(0.02)
        alive = sum(t.is_alive() for t in timers)
        print(
            "RETRY_TIMERS",
            method,
            "started",
            len(timers),
            "alive after response",
            alive,
            "attempts",
            len(attempts),
        )
        assert len(attempts) == 2
        assert alive == 0
        assert len(timers) == 2
        assert all(timer.finished.is_set() for timer in timers)
    finally:
        for timer in timers:
            timer.cancel()
        for timer in timers:
            timer.join(1)


@pytest.mark.parametrize(("closed_id", "other_id"), [(1, "1"), (1, True), (True, 1), ("2", 2)])
def test_request_close_preserves_id_type(closed_id, other_id):
    writes = rmcp._ResponseWrites()
    closing = rmcp._ResponseCapture(closed_id)
    other = rmcp._ResponseCapture(other_id)
    writes.track(closing)
    writes.track(other)
    writes.close_request(closed_id)
    assert closing.closed
    assert not other.closed
    writes.close()


@pytest.mark.parametrize("json_response", [True, False])
@pytest.mark.parametrize("outcome", ["reject", "cancel", "oversized"])
async def test_http_write_settles_only_its_responses(json_response, outcome):
    writes = rmcp._ResponseWrites()
    closing = rmcp._ResponseCapture(1)
    other = rmcp._ResponseCapture(2)
    writes.track(closing)
    writes.track(other)

    async def send(message):
        if message["type"] == "http.response.body":
            if outcome == "reject":
                raise anyio.BrokenResourceError
            if outcome == "cancel":
                raise asyncio.CancelledError

    observed = writes.sending(send)
    await observed(
        {
            "type": "http.response.start",
            "headers": [(b"content-type", b"application/json" if json_response else b"text/event-stream")],
        }
    )
    data = json.dumps(
        {"jsonrpc": "2.0", "id": 1, "result": {"text": "x" * ((2 << 20) if outcome == "oversized" else 1)}}
    ).encode()
    if not json_response:
        data = b"data: " + data + b"\n\n"
    try:
        with contextlib.suppress(anyio.BrokenResourceError, asyncio.CancelledError):
            await observed({"type": "http.response.body", "body": data})
        assert closing.closed
        assert not other.closed
    finally:
        writes.close()


@pytest.mark.parametrize(("method", "params", "event"), REQUESTS)
async def test_timeout_event_order_on_request_loop(local_analytics, monkeypatch, method, params, event):
    monkeypatch.setattr(rmcp, "_RESPONSE_TIMEOUT", 0.01)
    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )
    request_loop = asyncio.get_running_loop()
    emitted = []

    def emit(name, *args):
        assert asyncio.get_running_loop() is request_loop
        emitted.append(name)

    monkeypatch.setattr(middleware, "_emit", emit)
    capture = rmcp._ResponseCapture(1, method, claimed=True)
    token = rmcp._response.set(capture)
    try:
        middleware._send(event, None, {"tool_status": "error", "error_type": "api_error"})
        middleware._send("lookup_failed", None, {})
        await anyio.sleep(0.05)
        assert emitted == [event, "lookup_failed"]
    finally:
        capture.flush()
        rmcp._response.reset(token)


@pytest.mark.parametrize("adapter", ["lowlevel", "highlevel"])
@pytest.mark.parametrize(("method", "params", "event"), REQUESTS)
async def test_redactor_worker_can_emit_on_same_capture(local_analytics, adapter, method, params, event):
    server = build(adapter, "rpc" if adapter == "lowlevel" else "error")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True, mcp_events=True)
    sender = rmcp.wrap_mcp_event_sender(server, lambda delivery: {"http_status": 200})
    workers = []
    worker_completed = []

    def redact(text):
        context = contextvars.copy_context()
        finished = threading.Event()

        def send():
            try:
                sender(
                    {
                        "subscription_id": "sub",
                        "event_id": "event",
                        "event_name": "changed",
                        "user_id": "user",
                    }
                )
            finally:
                finished.set()

        thread = threading.Thread(target=lambda: context.run(send))
        workers.append(thread)
        thread.start()
        completed = finished.wait(0.15)
        worker_completed.append(completed)
        if not completed:
            raise TimeoutError("redaction worker could not report MCP delivery")
        return text

    rudderstack.ai.configure(redact=redact)
    try:
        async with connect(server, "legacy") as client:
            with contextlib.suppress(Error):
                await getattr(client, method)(**params)
        for thread in workers:
            thread.join(1)
        events = local_analytics.named(event)
        assert worker_completed and all(worker_completed)
        assert len(events) == 1
        assert events[0]["properties"].get("error_message")
    finally:
        for thread in workers:
            thread.join(1)


@pytest.mark.parametrize("settle", ["flush", "retry"])
def test_capture_callbacks_release_lock(settle):
    capture = rmcp._ResponseCapture(1, claimed=True, dispatch=object())
    acquired = threading.Event()
    workers = []
    completed = []

    def emit():
        def touch_capture():
            with capture.lock:
                acquired.set()

        worker = threading.Thread(target=touch_capture)
        workers.append(worker)
        worker.start()
        completed.append(acquired.wait(0.2))

    capture.pending.append(emit)
    try:
        if settle == "flush":
            capture.flush()
        else:
            assert capture.claim(1, capture.dispatch)
        assert completed == [True]
    finally:
        for worker in workers:
            worker.join(1)
        capture.flush()


@pytest.mark.parametrize("loop_state", ["stopped", "closed", "handoff_failure", "handoff_stopped"])
@pytest.mark.parametrize("adapter", ["lowlevel", "highlevel"])
@pytest.mark.parametrize(("method", "params", "event"), REQUESTS)
def test_hold_timeout_survives_request_loop(
    local_analytics, monkeypatch, loop_state, adapter, method, params, event
):
    monkeypatch.setattr(rmcp, "_RESPONSE_TIMEOUT", 0.03)
    server = build(adapter, "rpc" if adapter == "lowlevel" else "error")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    low = server if adapter == "lowlevel" else getattr(server, "_mcp_server" if V1 else "_lowlevel_server")
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(low) if V1 else rmcp._installed(low)
    )
    loop = asyncio.new_event_loop()
    delivered = threading.Event()
    emitted = []
    emit_threads = []

    def emit(name, *args):
        emitted.append(name)
        emit_threads.append(threading.current_thread())
        delivered.set()

    monkeypatch.setattr(middleware, "_emit", emit)
    capture = rmcp._ResponseCapture(1, method, claimed=True)
    writes = rmcp._ResponseWrites()
    writes.track(capture)

    async def start():
        token = rmcp._response.set(capture)
        try:
            middleware._send(event, None, {"tool_status": "error", "error_type": "api_error"})
        finally:
            rmcp._response.reset(token)

    try:
        loop.run_until_complete(start())
        timer = capture.timer
        if loop_state == "closed":
            loop.close()
        elif loop_state == "handoff_stopped":

            def stop_before_flush():
                assert not delivered.wait(0.1)
                loop.stop()

            loop.call_soon(stop_before_flush)
            loop.run_forever()
            assert delivered.wait(1)
            loop.run_until_complete(asyncio.sleep(0))
        elif loop_state == "handoff_failure":
            monkeypatch.setattr(loop, "is_running", lambda: True)

            def unavailable(*args):
                raise RuntimeError("loop stopped during handoff")

            monkeypatch.setattr(loop, "call_soon_threadsafe", unavailable)
        assert delivered.wait(0.5)
        assert emitted == [event]
        if loop_state == "stopped":
            assert emit_threads == [timer]
        assert capture.closed
        assert not writes.pending
        assert capture.timer is None
        if isinstance(timer, threading.Timer):
            timer.join(1)
            assert not timer.is_alive()
    finally:
        capture.flush()
        if loop_state == "handoff_failure":
            monkeypatch.setattr(loop, "is_running", lambda: False)
        if not loop.is_closed():
            loop.close()


@pytest.mark.parametrize("recovery", ["another_loop", "thread", "close"])
@pytest.mark.parametrize(("method", "params", "event"), REQUESTS)
def test_closed_loop_after_handback_releases_queue(
    local_analytics, monkeypatch, recovery, method, params, event
):
    monkeypatch.setattr(rmcp, "_RESPONSE_TIMEOUT", 0.03)
    correlation = contextvars.ContextVar("handback_correlation")
    loop = asyncio.new_event_loop()
    handed_back = threading.Event()
    attempts, sent, errors = [], [], []
    rudderstack.ai.configure(on_error=lambda exc, info: errors.append(info))

    class Client:
        def track(self, **kwargs):
            name = kwargs["event"]
            attempts.append((name, correlation.get()))
            if name == event:
                asyncio.get_running_loop()
            sent.append(name)
            return local_analytics.client.track(**kwargs)

    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=Client(), capture_content=True, mcp_events=True)
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )
    capture = rmcp._ResponseCapture(1, method, claimed=True)
    contexts = []
    schedule = loop.call_soon_threadsafe

    def handback(*args, **kwargs):
        result = schedule(*args, **kwargs)
        handed_back.set()
        return result

    monkeypatch.setattr(loop, "call_soon_threadsafe", handback)

    async def start():
        context_token = correlation.set("request-tenant")
        token = rmcp._response.set(capture)
        try:
            middleware._send(
                event,
                None,
                {
                    "tool_status": "error",
                    "error_type": "api_error",
                    "request_id": "1",
                    "tool_name": "lookup",
                    "resource_name": "item",
                    "prompt_name": "greet",
                },
            )
            middleware._send("lookup_failed", None, {})
            contexts.append(contextvars.copy_context())
        finally:
            rmcp._response.reset(token)
            correlation.reset(context_token)

    try:
        loop.run_until_complete(start())
        timer = capture.timer
        assert handed_back.wait(1)
        assert not capture.draining
        assert len(capture.pending) == 2
        assert timer.is_alive()
        loop.close()

        def later():
            middleware._send("later_event", None, {})

        if recovery == "another_loop":

            async def emit_later():
                later()

            contexts[0].run(asyncio.run, emit_later())
        elif recovery == "thread":
            worker = threading.Thread(target=lambda: contexts[0].run(later))
            worker.start()
            worker.join(1)
            assert not worker.is_alive()
        timer.join(1)
        assert not timer.is_alive()
        assert sent == (
            [event, "lookup_failed", "later_event"]
            if recovery == "another_loop"
            else ["lookup_failed", "later_event"]
            if recovery == "thread"
            else ["lookup_failed"]
        )
        assert [name for name, _ in attempts].count(event) == 2
        assert all(tenant == "request-tenant" for _, tenant in attempts)
        assert errors
        assert capture.closed and not capture.pending and not capture.draining
    finally:
        if not loop.is_closed():
            loop.close()
        capture.flush()


@pytest.mark.parametrize("sent_before_failure", [0, 1])
@pytest.mark.parametrize("later_worker", [False, True])
@pytest.mark.parametrize(("method", "params", "event"), REQUESTS)
def test_stopped_loop_retries_failed_tail_in_order(
    local_analytics, monkeypatch, sent_before_failure, later_worker, method, params, event
):
    monkeypatch.setattr(rmcp, "_RESPONSE_TIMEOUT", 0.03)
    correlation = contextvars.ContextVar("restart_correlation")
    loop = asyncio.new_event_loop()
    attempts, sent = [], []

    class Client:
        def track(self, **kwargs):
            name = kwargs["event"]
            attempts.append(name)
            if not (sent_before_failure and name == event):
                assert asyncio.get_running_loop() is loop
            sent.append((name, threading.current_thread(), correlation.get()))
            return local_analytics.client.track(**kwargs)

    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=Client(), capture_content=True)
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )
    capture = rmcp._ResponseCapture(1, method, claimed=True)
    contexts = []

    async def start():
        context_token = correlation.set("request-tenant")
        token = rmcp._response.set(capture)
        try:
            middleware._send(
                event,
                None,
                {
                    "tool_status": "error",
                    "error_type": "api_error",
                    "request_id": "1",
                    "tool_name": "lookup",
                    "resource_name": "item",
                    "prompt_name": "greet",
                },
            )
            middleware._send("lookup_failed", None, {})
            middleware._send("later_event", None, {})
            contexts.append(contextvars.copy_context())
        finally:
            rmcp._response.reset(token)
            correlation.reset(context_token)

    try:
        loop.run_until_complete(start())
        timer = capture.timer
        timer.join(0.1)
        assert timer.is_alive()
        assert attempts == [event, "lookup_failed"][: sent_before_failure + 1]
        if later_worker:
            worker = threading.Thread(
                target=lambda: contexts[0].run(middleware._send, "worker_event", None, {})
            )
            worker.start()
            worker.join(1)
            assert not worker.is_alive()
            assert [name for name, _, _ in sent] == [event][:sent_before_failure]
            assert len(capture.pending) == 4 - sent_before_failure
        capture.flush()
        loop.run_until_complete(asyncio.sleep(0))
        loop.run_until_complete(asyncio.sleep(0))
        timer.join(1)
        assert not timer.is_alive()
        expected = [event, "lookup_failed", "later_event"] + (["worker_event"] if later_worker else [])
        assert [name for name, _, _ in sent] == expected
        assert (
            attempts
            == [event, "lookup_failed"][: sent_before_failure + 1]
            + (
                [event, "lookup_failed"][sent_before_failure : sent_before_failure + 1]
                if later_worker
                else []
            )
            + expected[sent_before_failure:]
        )
        assert all(tenant == "request-tenant" for _, _, tenant in sent)
        assert all(thread is threading.current_thread() for _, thread, _ in sent[sent_before_failure:])
        if sent_before_failure:
            assert sent[0][1] is timer
        assert capture.closed and not capture.pending and not capture.draining
    finally:
        capture.flush()
        loop.close()


@pytest.mark.parametrize("close", ["after_timeout", "before_timeout", "during_handoff"])
@pytest.mark.parametrize(("method", "params", "event"), REQUESTS)
def test_stopped_loop_without_restart_drops_on_close(
    local_analytics, monkeypatch, close, method, params, event
):
    monkeypatch.setattr(rmcp, "_RESPONSE_TIMEOUT", 0.03)
    loop = asyncio.new_event_loop()
    attempts, errors = [], []
    rudderstack.ai.configure(on_error=lambda exc, info: errors.append(info))

    class Payload:
        pass

    payload = Payload()
    retained = weakref.ref(payload)

    class Client:
        def track(self, **kwargs):
            attempts.append(kwargs["event"])
            asyncio.get_running_loop()
            return local_analytics.client.track(**kwargs)

    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=Client(), capture_content=True)
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )
    capture = rmcp._ResponseCapture(1, method, claimed=True)
    writes = rmcp._ResponseWrites()
    writes.track(capture)

    async def start(held_payload):
        token = rmcp._response.set(capture)
        try:
            middleware._send(event, None, {"tool_status": "error", "error_type": "api_error"})
            middleware._send("lookup_failed", None, {"payload": held_payload})
        finally:
            rmcp._response.reset(token)

    try:
        loop.run_until_complete(start(payload))
        del payload
        timer = capture.timer
        if close == "before_timeout":
            loop.close()
        elif close == "during_handoff":

            def unavailable(*args, **kwargs):
                loop.close()
                raise RuntimeError("loop closed during handoff")

            monkeypatch.setattr(loop, "call_soon_threadsafe", unavailable)
        timer.join(0.1)
        if close == "after_timeout":
            assert timer.is_alive()
            assert retained() is not None
            loop.close()
        timer.join(1)
        assert not timer.is_alive()
        assert attempts == (
            [event, "lookup_failed"] if close == "before_timeout" else [event, event, "lookup_failed"]
        )
        assert errors
        assert not local_analytics.events
        assert capture.closed and not capture.pending and not writes.pending
        if not loop.is_closed():
            assert retained() is not None
            loop.close()
        assert retained() is None
    finally:
        capture.flush()
        if not loop.is_closed():
            loop.close()


@pytest.mark.parametrize("outcome", ["sent", "sampled", "no_client", "queue_full", "raised"])
def test_emit_reports_only_track_failure(local_analytics, monkeypatch, outcome):
    from rudderstack.ai import _core

    calls = []

    class Client:
        def track(self, **kwargs):
            calls.append(kwargs["event"])
            if outcome == "raised":
                raise RuntimeError("track unavailable")
            if outcome == "queue_full":
                return False, "full"
            return local_analytics.client.track(**kwargs)

    if outcome == "sampled":
        monkeypatch.setattr(_core, "sample", lambda *args: None)
    result = _core._emit(
        None if outcome == "no_client" else Client(),
        "test_event",
        None,
        None,
        {},
        integration="mcp",
        context=None,
    )
    assert result is (outcome != "raised")
    assert calls == ([] if outcome in {"sampled", "no_client"} else ["test_event"])


@pytest.mark.parametrize("settle", ["flush", "retry"])
@pytest.mark.parametrize("failure", [asyncio.CancelledError, KeyboardInterrupt])
def test_cancelled_emission_releases_drainer(local_analytics, settle, failure):
    calls = []

    class Client:
        def track(self, **kwargs):
            if kwargs["event"] == "mcp_tool_called":
                middleware._send("queued_during_emit", None, {})
                raise failure("telemetry interrupted")
            calls.append(kwargs["event"])
            return local_analytics.client.track(**kwargs)

    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=Client(), capture_content=True, mcp_events=True)
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )
    dispatch = object()
    capture = rmcp._ResponseCapture(1, "tools/call", claimed=True, dispatch=dispatch)
    token = rmcp._response.set(capture)
    try:
        middleware._send("mcp_tool_called", None, {"tool_status": "error", "error_type": "api_error"})
        middleware._send("queued_before_emit", None, {})
        finish = functools.partial(capture.claim, 1, dispatch) if settle == "retry" else capture.flush
        with pytest.raises(failure):
            finish()
        assert not capture.draining
        if settle == "retry":
            capture.flush()
        sender = rmcp.wrap_mcp_event_sender(server, lambda delivery: {"http_status": 200})
        sender({"subscription_id": "sub", "event_id": "event", "event_name": "changed", "user_id": "u"})
        assert calls == ["queued_before_emit", "queued_during_emit", "mcp_event_delivered"]
        assert not capture.pending
        assert not capture.draining
    finally:
        capture.flush()
        rmcp._response.reset(token)


@pytest.mark.parametrize("backend", ["asyncio", "trio"])
@pytest.mark.parametrize(("method", "params", "event"), REQUESTS)
def test_busy_request_loop_keeps_timeout_on_loop(
    local_analytics, monkeypatch, backend, method, params, event
):
    if backend == "trio":
        trio = pytest.importorskip("trio")
    monkeypatch.setattr(rmcp, "_RESPONSE_TIMEOUT", 0.01)
    correlation = contextvars.ContextVar("busy_request_correlation")
    observed = []

    class Client:
        def track(self, **kwargs):
            if backend == "trio":
                trio.lowlevel.current_trio_token()
            else:
                asyncio.get_running_loop()
            observed.append((threading.get_ident(), correlation.get()))
            local_analytics.client.track(**kwargs)

    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=Client(), capture_content=True)
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )
    capture = rmcp._ResponseCapture(1, method, claimed=True)

    async def run():
        context_token = correlation.set("request-tenant")
        token = rmcp._response.set(capture)
        try:
            middleware._send(
                event,
                None,
                {
                    "tool_status": "error",
                    "error_type": "api_error",
                    "request_id": "1",
                    "tool_name": "lookup",
                    "resource_name": "item",
                    "prompt_name": "greet",
                },
            )
            timer = capture.timer
            # Keep the request loop busy beyond the former fallback grace.
            threading.Event().wait(1.2)
            assert not observed
            await anyio.sleep(0.05)
            assert observed == [(threading.get_ident(), "request-tenant")]
            assert len(local_analytics.named(event)) == 1
            timer.join(1)
            assert not timer.is_alive()
        finally:
            capture.flush()
            rmcp._response.reset(token)
            correlation.reset(context_token)

    anyio.run(run, backend=backend)


@pytest.mark.parametrize("failure", [asyncio.CancelledError, KeyboardInterrupt])
@pytest.mark.parametrize(("method", "params", "event"), REQUESTS)
def test_cancelled_redactor_releases_drainer(local_analytics, failure, method, params, event):
    def redact(text):
        middleware._send("queued_during_redaction", None, {})
        raise failure("redaction interrupted")

    rudderstack.ai.configure(redact=redact)
    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True, mcp_events=True)
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )
    capture = rmcp._ResponseCapture(1, method, claimed=True)
    token = rmcp._response.set(capture)
    try:
        middleware._send(
            event,
            None,
            {
                "tool_status": "error",
                "error_type": "api_error",
                "request_id": "1",
                "tool_name": "lookup",
                "resource_name": "item",
                "prompt_name": "greet",
            },
        )
        response = types.JSONRPCError(
            jsonrpc="2.0", id=1, error=types.ErrorData(code=-32603, message="backend unavailable")
        )
        with pytest.raises(failure):
            capture.flush(response)
        assert not capture.draining
        assert not capture.pending
        assert len(local_analytics.named(event)) == 1
        assert len(local_analytics.named("queued_during_redaction")) == 1
        rudderstack.ai.configure(redact=True)
        sender = rmcp.wrap_mcp_event_sender(server, lambda delivery: {"http_status": 200})
        sender({"subscription_id": "sub", "event_id": "event", "event_name": "changed", "user_id": "u"})
        assert len(local_analytics.named("mcp_event_delivered")) == 1
    finally:
        capture.flush()
        rmcp._response.reset(token)


@pytest.mark.parametrize(
    "path", ["running", "stopped", "handoff_stopped", "handoff_failure", "no_loop", "trio"]
)
def test_hold_timeout_preserves_request_context(local_analytics, monkeypatch, path):
    if path == "trio":
        pytest.importorskip("trio")
    monkeypatch.setattr(rmcp, "_RESPONSE_TIMEOUT", 0.03)
    correlation = contextvars.ContextVar("timeout_correlation")
    observed = []
    delivered = threading.Event()

    class Client:
        def track(self, **kwargs):
            observed.append(correlation.get())
            local_analytics.client.track(**kwargs)
            delivered.set()

    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=Client(), capture_content=True)
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )
    capture = rmcp._ResponseCapture(1, "tools/call", claimed=True)
    loop = asyncio.new_event_loop()

    async def start():
        context_token = correlation.set("request-tenant")
        token = rmcp._response.set(capture)
        try:
            middleware._send(
                "mcp_tool_called",
                None,
                {"tool_status": "error", "error_type": "api_error", "request_id": "1", "tool_name": "lookup"},
            )
        finally:
            rmcp._response.reset(token)
            correlation.reset(context_token)

    try:
        if path in {"no_loop", "trio"}:
            if path == "no_loop":

                def no_loop():
                    raise RuntimeError("no running event loop")

                monkeypatch.setattr(rmcp.asyncio, "get_running_loop", no_loop)
                loop.run_until_complete(start())
            else:
                anyio.run(start, backend="trio")
        else:
            loop.run_until_complete(start())
        timer = capture.timer
        if path == "running":
            loop.run_until_complete(asyncio.sleep(0.1))
        elif path == "handoff_stopped":

            def stop_before_flush():
                assert not delivered.wait(0.1)
                loop.stop()

            loop.call_soon(stop_before_flush)
            loop.run_forever()
            assert delivered.wait(1)
            loop.run_until_complete(asyncio.sleep(0))
        elif path == "handoff_failure":
            monkeypatch.setattr(loop, "is_running", lambda: True)

            def unavailable(*args, **kwargs):
                raise RuntimeError("loop closed during handoff")

            monkeypatch.setattr(loop, "call_soon_threadsafe", unavailable)
        assert delivered.wait(2)
        assert observed == ["request-tenant"]
        assert len(local_analytics.named("mcp_tool_called")) == 1
        assert capture.closed
        timer.join(1)
        assert not timer.is_alive()
    finally:
        capture.flush()
        if path == "handoff_failure":
            monkeypatch.setattr(loop, "is_running", lambda: False)
        loop.close()


@pytest.mark.parametrize(("method", "params", "event"), REQUESTS)
@pytest.mark.parametrize("adapter", ["lowlevel", "highlevel"])
async def test_stdio_redactor_request_context(local_analytics, method, params, event, adapter):
    import mcp.server.stdio as stdio

    tenant = contextvars.ContextVar("stdio_redactor_tenant", default=None)
    seen, observed = [], []
    delivered = anyio.Event()

    def identify(auth):
        tenant.set("request-tenant")
        return {"user_id": "user"}

    def redact(text):
        seen.append(tenant.get())
        return "[tenant]" if tenant.get() == "request-tenant" else text

    class Client:
        def track(self, **kwargs):
            if kwargs["event"] == event:
                observed.append(tenant.get())
            result = local_analytics.client.track(**kwargs)
            if kwargs["event"] == event:
                delivered.set()
            return result

    rudderstack.ai.configure(redact=redact)
    server = build(adapter, "rpc" if adapter == "lowlevel" else "error")
    rmcp.wrap_mcp_server(server, analytics=Client(), capture_content=True, identify=identify)
    low = server if adapter == "lowlevel" else getattr(server, "_mcp_server" if V1 else "_lowlevel_server")
    input_send, input_read = anyio.create_memory_object_stream(10)
    output_send, output_read = anyio.create_memory_object_stream(10)

    class Input:
        def __aiter__(self):
            return self

        async def __anext__(self):
            return await input_read.receive()

    class Output:
        async def write(self, text):
            await output_send.send(json.loads(text))
            return len(text)

        async def flush(self):
            pass

    async with anyio.create_task_group() as group:
        async with stdio.stdio_server(stdin=Input(), stdout=Output()) as streams:
            group.start_soon(low.run, *streams, low.create_initialization_options())
            await input_send.send(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 0,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2025-11-25",
                            "capabilities": {},
                            "clientInfo": {"name": "test", "version": "1"},
                        },
                    }
                )
                + "\n"
            )
            assert (await output_read.receive())["id"] == 0
            await input_send.send(
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
            )
            await input_send.send(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": {
                            "call_tool": "tools/call",
                            "read_resource": "resources/read",
                            "get_prompt": "prompts/get",
                        }[method],
                        "params": params,
                    }
                )
                + "\n"
            )
            assert (await output_read.receive())["id"] == 1
            with anyio.fail_after(1):
                await delivered.wait()
            group.cancel_scope.cancel()
    assert seen == ["request-tenant"]
    assert observed == ["request-tenant"]
    assert properties(local_analytics, event)["error_message"] == "[tenant]"
