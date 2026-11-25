"""SDK-6938 hold design, exercised through wrapped requests.
1. Failed captured requests await final write or 10 s on their asyncio/Trio loop;
   cancellation emits E1, then queued E2/E3, without error_message.
2. Flush drains closed/no-loop holds; shutdown/exit drain all remaining holds;
   without a loop, only write settlement or registry drain emits.
3. One idempotent settlement detaches under a short lock; app code runs outside it
   in the captured request context, preserving order and BaseException propagation.
4. A cleared holder allows immediate collection even with a suspended task.
5. Typed ids, per-write settlement, real writes, stream close, and capture-off stay unchanged.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import gc
import importlib
import json
import threading
import time
import weakref
from types import SimpleNamespace

import anyio
import pytest

import rudderstack.ai
from rudderstack.ai import mcp as rmcp
from test_mcp_error_message import REQUESTS, V1, Error, build, connect, types

STATES = [
    "write",
    "worker_write",
    "running_flush",
    "running_aflush",
    "running_worker_flush",
    "failed_write",
    "deadline",
    "deadline_transient",
    "busy",
    "cancel",
    "asyncio_run_end",
    "stop_restart",
    "stopped_flush",
    "stopped_aflush",
    "stopped_write_flush",
    "stopped_shutdown",
    "stopped_exit",
    "closed_drain",
    "closed_aflush",
    "no_loop_write",
    "no_loop_drain",
    "trio_write",
    "trio_deadline",
    "trio_end",
]


@pytest.mark.parametrize("method", ["resources/read", "prompts/get"])
@pytest.mark.parametrize("held", [False, True])
async def test_non_tool_is_error_omits_error_message(local_analytics, method, held):
    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )
    capture = rmcp._ResponseCapture(1, method, claimed=True)
    token = rmcp._response.set(capture)
    event = "mcp_resource_read" if method == "resources/read" else "mcp_prompt_used"
    result = {"isError": True, "content": [{"type": "text", "text": "delivered failure"}]}
    try:
        req = await middleware._request(SimpleNamespace(method=method, request_id=1, params={}))
        if held:
            middleware._read_or_used(req, method == "resources/read", "lookup", None, "api_error")
        middleware._read_or_used(req, method == "resources/read", "lookup", result, None)
        if held:
            assert not local_analytics.named(event)
        capture.snapshot(types.JSONRPCResponse(jsonrpc="2.0", id=1, result=result))
        capture.flush(True)
        events = local_analytics.named(event)
        assert len(events) == (2 if held else 1)
        assert all("error_message" not in e["properties"] for e in events)
        props = events[-1]["properties"]
        assert props["tool_status"] == "success"
        assert props["result_size_bytes"] == len(json.dumps(result, separators=(",", ":")).encode())
    finally:
        capture.flush()
        rmcp._response.reset(token)


@pytest.mark.parametrize("outcome", ["rpc", "isError"])
def test_response_snapshot_ignores_exotic_values(local_analytics, outcome):
    class Exotic:
        def __copy__(self):
            raise RuntimeError("copy")

        def __deepcopy__(self, memo):
            raise RuntimeError("deepcopy")

        def __str__(self):
            raise RuntimeError("str")

        def __repr__(self):
            raise RuntimeError("repr")

    response = (
        types.JSONRPCError(
            jsonrpc="2.0",
            id=1,
            error=types.ErrorData(code=-32603, message="delivered failure", data=Exotic()),
        )
        if outcome == "rpc"
        else types.JSONRPCResponse(
            jsonrpc="2.0",
            id=1,
            result={
                "isError": True,
                "content": [
                    {"type": "text", "text": "delivered failure"},
                    {"type": "image", "data": Exotic()},
                ],
            },
        )
    )
    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )
    capture = rmcp._ResponseCapture(1, "tools/call", claimed=True)
    token = rmcp._response.set(capture)
    try:
        middleware._send(
            "mcp_tool_called",
            None,
            {
                "tool_status": "error",
                "error_type": "api_error",
                "request_id": "1",
                "tool_name": "lookup",
            },
        )
        capture.snapshot(response)
        assert not local_analytics.named("mcp_tool_called")
        capture.flush(True)
        assert len(local_analytics.named("mcp_tool_called")) == 1
        assert (
            local_analytics.named("mcp_tool_called")[0]["properties"]["error_message"] == "delivered failure"
        )
    finally:
        capture.flush()
        rmcp._response.reset(token)


def test_response_snapshot_failure_failed_write(local_analytics, monkeypatch):
    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )
    capture = rmcp._ResponseCapture(1, "tools/call", claimed=True)
    token = rmcp._response.set(capture)
    try:
        middleware._send(
            "mcp_tool_called",
            None,
            {"tool_status": "error", "error_type": "api_error", "request_id": "1", "tool_name": "lookup"},
        )
        response = types.JSONRPCError(
            jsonrpc="2.0", id=1, error=types.ErrorData(code=-32603, message="delivered failure")
        )
        capture.snapshot(response)

        def fail_snapshot(**kwargs):
            raise RuntimeError("snapshot failed")

        monkeypatch.setattr(rmcp, "_error_text", fail_snapshot)
        capture.snapshot(response)
        assert capture.text == "delivered failure"
        assert not local_analytics.named("mcp_tool_called")
        capture.flush(False)
        events = local_analytics.named("mcp_tool_called")
        assert len(events) == 1
        assert "error_message" not in events[0]["properties"]
    finally:
        capture.flush()
        rmcp._response.reset(token)


@pytest.mark.parametrize("backend", ["asyncio", "trio"])
@pytest.mark.parametrize(
    "transport",
    ["stream", "stdio_write", "stdio_flush", "handshake_json", "handshake_sse", "legacy_sse"]
    + ([] if V1 else ["modern_json", "modern_sse"]),
)
@pytest.mark.parametrize(("request_index", "outcome"), [(0, "rpc"), (1, "rpc"), (2, "rpc"), (0, "isError")])
def test_response_reuse_snapshot(local_analytics, monkeypatch, backend, transport, request_index, outcome):
    method, _, event = REQUESTS[request_index]
    wire_method = {"call_tool": "tools/call", "read_resource": "resources/read", "get_prompt": "prompts/get"}[
        method
    ]
    correlation = contextvars.ContextVar("reuse_context")
    redacted, written = [], []
    server = build("lowlevel", "rpc")
    classified = []

    def classify(name, result):
        kind = result["structuredContent"]["errorType"]
        classified.append((name, kind))
        return kind

    rmcp.wrap_mcp_server(
        server, analytics=local_analytics.client, capture_content=True, classify_tool_error=classify
    )
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )

    def redact(text):
        redacted.append((correlation.get(), text))
        return f"{correlation.get()}: {text}"

    rudderstack.ai.configure(redact=redact)
    response = (
        types.JSONRPCError(jsonrpc="2.0", id=1, error=types.ErrorData(code=0, message="first error"))
        if outcome == "rpc"
        else types.JSONRPCResponse(
            jsonrpc="2.0",
            id=1,
            result={
                "isError": True,
                "structuredContent": {"errorType": "cancelled"},
                "content": [{"type": "text", "text": "first error"}],
            },
        )
    )

    async def queue(capture):
        capture.claimed, capture.method = True, wire_method
        if outcome == "isError":
            req = await middleware._request(
                SimpleNamespace(method=wire_method, request_id=response.id, params={"arguments": {}})
            )
            call = rmcp._ToolCall("lookup", {}, None, {"type": "object"}, None, False)
            middleware._tool_done(req, call, response.result)
            return
        middleware._send(
            event,
            None,
            {
                "tool_status": "error",
                "error_type": "api_error",
                "request_id": str(response.id),
                {"call_tool": "tool_name", "read_resource": "resource_name", "get_prompt": "prompt_name"}[
                    method
                ]: "lookup",
            },
        )

    async def run():
        entered, gate = anyio.Event(), anyio.Event()
        writes = rmcp._ResponseWrites()

        async def hold(body):
            message = json.loads(body)
            if message["id"] == 1:
                entered.set()
                await gate.wait()
            written.append(message)

        async def asgi_send(message):
            if message["type"] == "http.response.body":
                body = message["body"]
                await hold(body[6:-2] if "sse" in transport else body)

        class File:
            async def write(self, text):
                if transport == "stdio_write":
                    await hold(text)
                self.text = text
                return len(text)

            async def flush(self):
                if transport == "stdio_flush":
                    await hold(self.text)

        async def send_body(body, sender):
            sse = "sse" in transport
            await sender(
                {
                    "type": "http.response.start",
                    "headers": [(b"content-type", b"text/event-stream" if sse else b"application/json")],
                }
            )
            await sender({"type": "http.response.body", "body": b"data: " + body + b"\n\n" if sse else body})

        class Stream:
            async def send(self, message):
                root = getattr(message, "message", message)
                root = getattr(root, "root", root)
                body = root.model_dump_json(by_alias=True).encode()
                if transport.startswith("stdio"):
                    file = rmcp._ResponseFile(File(), writes)
                    await file.write(body.decode() + "\n")
                    await file.flush()
                elif transport == "stream":
                    await hold(body)
                else:
                    await send_body(body, writes.sending(asgi_send))

        stream = Stream() if transport == "stream" else rmcp._ResponseStream(Stream(), writes)
        if V1:
            from rudderstack.ai import _mcp_v1

            writer = _mcp_v1._InitializeWriter(stream, _mcp_v1._InitializeReader(stream, server), server)
        else:
            from mcp.shared.jsonrpc_dispatcher import JSONRPCDispatcher

            writer = type("Dispatcher", (), {"_write_stream": stream})()

        if transport.startswith("modern"):
            from rudderstack.ai import _mcp_v2

            modern = importlib.import_module("mcp.server._streamable_http_modern")
            manager = importlib.import_module("mcp.server.streamable_http_manager")

            async def respond(request_id, coro):
                await coro
                return response

            async def serve(request_id, send):
                await queue(rmcp._response.get())
                message = await modern._to_jsonrpc_response(request_id, anyio.lowlevel.checkpoint())
                await send_body(message.model_dump_json(by_alias=True).encode(), send)

            monkeypatch.setattr(modern, "_to_jsonrpc_response", respond)
            monkeypatch.setattr(modern, "handle_modern_request", serve)
            monkeypatch.setattr(manager, "handle_modern_request", serve)
            _mcp_v2._install_modern()

        async def request(request_id):
            correlation.set(f"request {request_id}")
            if transport.startswith("modern"):
                await manager.handle_modern_request(request_id, asgi_send)
                return
            capture = rmcp._ResponseCapture(request_id, wire_method, writer=writer)
            token = rmcp._response.set(capture)
            try:
                await queue(capture)
                if V1:
                    writer.responses[request_id] = capture
                    message = importlib.import_module("mcp.shared.message").SessionMessage(
                        types.JSONRPCMessage(response)
                    )
                    await writer.send(message)
                else:
                    await JSONRPCDispatcher._write(writer, response)
            finally:
                rmcp._response.reset(token)

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(request, 1)
            with anyio.fail_after(5):
                await entered.wait()
                assert len(local_analytics.named(event)) == (1 if outcome == "isError" else 0)
                assert not redacted
                if outcome == "isError":
                    assert classified == [("lookup", "cancelled")]
                response.id = 2
                if outcome == "rpc":
                    response.error.message = "second error"
                else:
                    response.result["content"][0]["text"] = "second error"
                    response.result["structuredContent"]["errorType"] = "api_error"
                await request(2)
                assert len(local_analytics.named(event)) == (2 if outcome == "isError" else 1)
                gate.set()
        props = {row["properties"]["request_id"]: row["properties"] for row in local_analytics.named(event)}
        if outcome == "isError":
            assert props["1"]["error_type"] == "cancelled"
            assert "error_message" not in props["1"]
            assert props["2"]["error_type"] == "api_error"
            assert classified == [("lookup", "cancelled"), ("lookup", "api_error")]
        else:
            assert props["1"]["error_message"] == "request 1: first error"
        assert props["2"]["error_message"] == "request 2: second error"
        assert redacted == (
            [("request 2", "second error")]
            if outcome == "isError"
            else [("request 2", "second error"), ("request 1", "first error")]
        )
        assert [message["id"] for message in written] == [2, 1]

    anyio.run(run, backend=backend)


@pytest.mark.parametrize(
    "separator", ["\u2028", "\u2029", "\u0085", "\n"], ids=["ls", "ps", "nel", "escaped_lf"]
)
@pytest.mark.parametrize("ending", ["\n", "\r\n"], ids=["lf", "crlf"])
@pytest.mark.parametrize(("request_index", "outcome"), [(0, "rpc"), (1, "rpc"), (2, "rpc"), (0, "isError")])
async def test_stdio_error_text_framing(local_analytics, separator, ending, outcome, request_index):
    method, _, event = REQUESTS[request_index]
    wire_method = {"call_tool": "tools/call", "read_resource": "resources/read", "get_prompt": "prompts/get"}[
        method
    ]
    text = f"first line{separator}second line"
    response = (
        types.JSONRPCError(jsonrpc="2.0", id=1, error=types.ErrorData(code=-32603, message=text))
        if outcome == "rpc"
        else types.JSONRPCResponse(
            jsonrpc="2.0", id=1, result={"isError": True, "content": [{"type": "text", "text": text}]}
        )
    )
    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )
    writes, written = rmcp._ResponseWrites(), []

    class File:
        async def write(self, body):
            assert not local_analytics.named(event)
            written.append(json.loads(body))
            return len(body)

        async def flush(self):
            assert not local_analytics.named(event)

    class Stream:
        async def send(self, message):
            root = getattr(message, "message", message)
            root = getattr(root, "root", root)
            file = rmcp._ResponseFile(File(), writes)
            await file.write(root.model_dump_json(by_alias=True) + ending)
            await file.flush()

    stream = rmcp._ResponseStream(Stream(), writes)
    if V1:
        from rudderstack.ai import _mcp_v1

        writer = _mcp_v1._InitializeWriter(stream, _mcp_v1._InitializeReader(stream, server), server)
    else:
        from mcp.shared.jsonrpc_dispatcher import JSONRPCDispatcher

        writer = type("Dispatcher", (), {"_write_stream": stream})()
    capture = rmcp._ResponseCapture(1, wire_method, writer=writer, claimed=True)
    token = rmcp._response.set(capture)
    try:
        middleware._send(
            event,
            None,
            {
                "tool_status": "error",
                "error_type": "api_error",
                "request_id": "1",
                {"call_tool": "tool_name", "read_resource": "resource_name", "get_prompt": "prompt_name"}[
                    method
                ]: "lookup",
            },
        )
        if V1:
            writer.responses[1] = capture
            await writer.send(
                importlib.import_module("mcp.shared.message").SessionMessage(types.JSONRPCMessage(response))
            )
        else:
            await JSONRPCDispatcher._write(writer, response)
        assert written == [json.loads(response.model_dump_json(by_alias=True))]
        assert local_analytics.one(event)["properties"]["error_message"] == text
    finally:
        rmcp._response.reset(token)
        writes.close()


@pytest.mark.parametrize("operation", ["flush", "aflush", "worker_flush"])
@pytest.mark.parametrize("adapter", ["lowlevel", "highlevel"])
@pytest.mark.parametrize(("method", "params", "event"), REQUESTS)
def test_trio_running_write_flush(analytics, operation, adapter, method, params, event):
    from mcp.server.stdio import stdio_server

    server = build(adapter, "rpc" if adapter == "lowlevel" else "error")
    rmcp.wrap_mcp_server(server, capture_content=True)
    low = server if adapter == "lowlevel" else getattr(server, "_mcp_server" if V1 else "_lowlevel_server")
    input_send, input_read = anyio.create_memory_object_stream(10)
    output_send, output_read = anyio.create_memory_object_stream(10)
    entered, gate = anyio.Event(), anyio.Event()
    written = []

    class Input:
        def __aiter__(self):
            return self

        async def __anext__(self):
            return await input_read.receive()

    class Output:
        async def write(self, text):
            message = json.loads(text)
            if message.get("id") == 1:
                entered.set()
                await gate.wait()
                written.append(message)
            await output_send.send(message)
            return len(text)

        async def flush(self):
            pass

    async def serve():
        async with stdio_server(stdin=Input(), stdout=Output()) as streams:
            await low.run(*streams, low.create_initialization_options())

    async def run():
        async with anyio.create_task_group() as group:
            group.start_soon(serve)
            with anyio.fail_after(5):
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
                await output_read.receive()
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
                await entered.wait()
                assert not analytics.named(event)
                if operation == "aflush":
                    await rudderstack.ai.aflush()
                elif operation == "worker_flush":
                    await anyio.to_thread.run_sync(rudderstack.ai.flush)
                else:
                    rudderstack.ai.flush()
                assert not written and not analytics.named(event)
                gate.set()
                await output_read.receive()
                await anyio.sleep(0.02)
                assert len(written) == 1
                assert len(analytics.named(event)) == 1
                assert analytics.one(event)["properties"]["error_message"]
                rudderstack.ai.flush()
                assert len(analytics.named(event)) == 1
            group.cancel_scope.cancel()

    anyio.run(run, backend="trio")


@pytest.mark.parametrize(("method", "params", "event"), REQUESTS)
def test_trio_finished_run_flush(analytics, monkeypatch, method, params, event):
    trio = importlib.import_module("trio")
    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, capture_content=True)
    captures = []

    def abandoned_wait(async_fn, *args, **kwargs):
        captures.append(async_fn.__self__.capture)  # Leave a hold after its run finishes.

    monkeypatch.setattr(trio.lowlevel, "spawn_system_task", abandoned_wait)
    monkeypatch.setattr(rmcp._ResponseCapture, "flush", lambda *args, **kwargs: None)

    async def run():
        async with connect(server, "legacy") as client:
            with contextlib.suppress(Error):
                await getattr(client, method)(**params)
        assert len(captures) == 1 and not analytics.named(event)

    anyio.run(run, backend="trio")
    assert captures[0].pending
    rudderstack.ai.flush()
    assert captures[0].closed and not captures[0].pending
    assert len(analytics.named(event)) == 1
    assert "error_message" not in analytics.one(event)["properties"]
    rudderstack.ai.flush()
    assert len(analytics.named(event)) == 1


def worker(call, own_loop=False):
    errors = []

    async def invoke():
        call()

    def run():
        try:
            asyncio.run(invoke()) if own_loop else call()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join(3)
    assert not thread.is_alive()
    assert not errors, errors


@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("request_index", range(3), ids=[r[0] for r in REQUESTS])
@pytest.mark.parametrize("bound", [False, True], ids=["plain_client", "loop_client"])
@pytest.mark.parametrize("redact_context", [False, True], ids=["default", "request_redaction"])
@pytest.mark.parametrize("later_thread", [False, True], ids=["E3_loop", "E3_worker"])
def test_hold_matrix(local_analytics, monkeypatch, state, request_index, bound, redact_context, later_thread):
    trio = importlib.import_module("trio") if state.startswith("trio") else None
    method, params, event = REQUESTS[request_index]
    correlation = contextvars.ContextVar("hold_context", default="outside")
    captures, responses, sent, attempts, errors, redacted = [], {}, [], [], [], []
    armed = False
    loop = asyncio.new_event_loop()
    request_thread = threading.current_thread()
    monkeypatch.setattr(rmcp, "_RESPONSE_TIMEOUT", 0.03)
    original_wait = rmcp._ResponseHolder.wait
    # running_* assert the capture is still held after a flush; a slow runner must not hit the deadline.
    hold = 10 if state.startswith("running_") else 0.03

    async def wait(holder, deadline):
        try:
            while not armed:
                await anyio.lowlevel.checkpoint()
            await original_wait(holder, time.monotonic() + hold)
        finally:
            holder.settle()

    monkeypatch.setattr(rmcp._ResponseHolder, "wait", wait)
    original_flush = rmcp._ResponseCapture.flush

    def delayed_write(capture, successful=False):
        if not armed:
            if successful:
                responses[id(capture)] = successful
            return
        original_flush(capture, successful)

    monkeypatch.setattr(rmcp._ResponseCapture, "flush", delayed_write)
    rudderstack.ai.configure(on_error=lambda exc, info: errors.append(type(exc)))

    class Client:
        def track(self, **kwargs):
            name = kwargs["event"]
            if name in (event, "lookup_failed", "later_event"):
                attempts.append((name, correlation.get()))
                if state == "deadline_transient" and name == event:
                    raise RuntimeError("transient")
                if bound:
                    if trio is not None:
                        trio.lowlevel.current_trio_token()
                    else:
                        asyncio.get_running_loop()
                sent.append((name, correlation.get(), threading.current_thread(), kwargs["properties"]))
            return local_analytics.client.track(**kwargs)

    def redact(text):
        redacted.append(correlation.get())
        return "request text" if redact_context else text

    rudderstack.ai.configure(redact=redact)
    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(
        server, analytics=Client(), capture_content=True, event_rules={"tools": {"lookup": "lookup_failed"}}
    )
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )
    original_send = middleware._send

    def send(name, *args, **kwargs):
        token = correlation.set(name)
        try:
            if name == event:
                captures.append(rmcp._response.get())
            if state.startswith("no_loop"):
                ctx = contextvars.copy_context()
                worker(lambda: ctx.run(original_send, name, *args, **kwargs))
            else:
                original_send(name, *args, **kwargs)
        finally:
            correlation.reset(token)

    monkeypatch.setattr(middleware, "_send", send)

    def later():
        token = rmcp._response.set(captures[0])
        try:
            middleware._send("later_event", None, {})
        finally:
            rmcp._response.reset(token)

    async def start():
        nonlocal armed
        async with connect(server, "legacy") as client:
            with contextlib.suppress(Error):
                await getattr(client, method)(**params)
        assert len(captures) == 1 and not sent
        if later_thread:
            worker(later)
        else:
            later()
        armed = True
        if state in ("write", "trio_write", "failed_write"):
            captures[0].flush(False if state == "failed_write" else responses[id(captures[0])])
        elif state.startswith("running_"):
            if state == "running_aflush":
                await rudderstack.ai.aflush()
            elif state == "running_worker_flush":
                await asyncio.to_thread(rudderstack.ai.flush)
            else:
                rudderstack.ai.flush()
            assert not sent and captures[0].pending
            worker(lambda: captures[0].flush(responses[id(captures[0])]))
            await anyio.sleep(0.01)
        elif state == "worker_write":
            worker(lambda: captures[0].flush(responses[id(captures[0])]))
            await anyio.sleep(0.01)
        elif state in ("deadline", "deadline_transient", "busy", "trio_deadline"):
            if state == "busy":
                time.sleep(0.08)  # noqa: ASYNC251 - exercise a busy request loop
                assert not sent
            await anyio.sleep(0.08)
        elif state == "cancel":
            for task in list(rmcp._hold_tasks):
                if task.get_loop() is loop:
                    task.cancel()
            await anyio.lowlevel.checkpoint()

    async def cancel_tasks():
        tasks = [task for task in asyncio.all_tasks(loop) if task is not asyncio.current_task()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    ref = None
    try:
        if trio is not None:
            anyio.run(start, backend="trio")
        elif state == "asyncio_run_end":
            asyncio.run(start())
        else:
            loop.run_until_complete(start())
        capture = captures[0]
        ref = weakref.ref(capture)
        if state.startswith(("stop", "closed")):
            time.sleep(0.06)
            assert not sent and capture.pending
            if state == "stop_restart":
                loop.run_until_complete(asyncio.sleep(0.03))
            else:
                if state.startswith("closed"):
                    loop.close()
                if state == "stopped_write_flush":
                    worker(lambda: capture.flush(responses[id(capture)]))
                if state in ("stopped_flush", "stopped_write_flush"):
                    rudderstack.ai.flush()
                elif state in ("stopped_aflush", "closed_aflush"):
                    asyncio.run(rudderstack.ai.aflush())
                elif state == "closed_drain":
                    rudderstack.ai.flush()
                elif state == "stopped_shutdown":
                    rudderstack.ai.shutdown()
                else:
                    rmcp._drain_held_captures()
                if state in ("stopped_flush", "stopped_aflush", "stopped_write_flush"):
                    assert not sent and capture.pending and not capture.closed
                    loop.run_until_complete(asyncio.sleep(0.06))
                if state.startswith("closed"):
                    assert not any(task.get_loop() is loop for task in rmcp._hold_tasks)
        elif state.startswith("no_loop"):
            assert not sent
            if state == "no_loop_write":
                worker(lambda: capture.flush(responses[id(capture)]), own_loop=bound)
            else:
                rmcp._drain_held_captures()
        dropped = bound and state in (
            "stopped_shutdown",
            "stopped_exit",
            "closed_drain",
            "no_loop_drain",
        )
        expected = [event] + (["lookup_failed"] if request_index == 0 else []) + ["later_event"]
        assert [row[0] for row in attempts] == expected
        assert all(name == ctx for name, ctx in attempts)
        assert [row[0] for row in sent] == (
            [] if dropped else expected[1:] if state == "deadline_transient" else expected
        )
        assert bool(errors) == (dropped or state == "deadline_transient")
        if sent:
            written = state.startswith("running_") or state in (
                "write",
                "worker_write",
                "trio_write",
                "no_loop_write",
                "stopped_write_flush",
            )
            assert ("error_message" in sent[0][3]) == written
            if written:
                assert redacted == [event]
                if redact_context:
                    assert sent[0][3]["error_message"] == "request text"
            if not state.startswith("no_loop"):
                assert all(row[2] is request_thread for row in sent)
        before = list(attempts)
        capture.flush(responses.get(id(capture), False))
        rmcp._drain_held_captures()
        assert attempts == before
        assert capture.closed and not capture.pending and not capture.emitting
        assert capture.holder is capture.context is capture.props is capture.writer is capture.text is None
        captures.clear()
        responses.clear()
        capture = None
        gc.collect()
        assert ref() is None  # Includes settlement while the loop remains stopped.
    finally:
        armed = True
        rmcp._drain_held_captures()
        if not loop.is_closed():
            loop.run_until_complete(cancel_tasks())
            loop.close()


@pytest.mark.parametrize("request_index", range(3), ids=[r[0] for r in REQUESTS])
@pytest.mark.parametrize("source", ["analytics", "redactor", "redactor_then_analytics"])
@pytest.mark.parametrize("failure", [asyncio.CancelledError, KeyboardInterrupt])
@pytest.mark.parametrize("later_failure", [False, True], ids=["tail_sent", "tail_dropped"])
def test_baseexception_in_settle(local_analytics, request_index, source, failure, later_failure):
    method, _, event = REQUESTS[request_index]
    correlation = contextvars.ContextVar("base_context", default=None)
    sent, attempts = [], []
    first = failure("first")

    class Client:
        def track(self, **kwargs):
            assert correlation.get() == "request"
            name = kwargs["event"]
            attempts.append(name)
            if name == event and source != "redactor":
                raise first if source == "analytics" else failure("second")
            if name == "later_event" and later_failure:
                raise RuntimeError("transient")
            sent.append(name)
            return local_analytics.client.track(**kwargs)

    def redact(text):
        assert correlation.get() == "request"
        raise first

    rudderstack.ai.configure(redact=redact if source.startswith("redactor") else True)
    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=Client(), capture_content=True)
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )
    capture = rmcp._ResponseCapture(1, method, claimed=True)
    token = rmcp._response.set(capture)
    context_token = correlation.set("request")
    try:
        middleware._send(
            event,
            None,
            {
                "tool_status": "error",
                "error_type": "api_error",
                "request_id": "1",
                {
                    "mcp_tool_called": "tool_name",
                    "mcp_resource_read": "resource_name",
                    "mcp_prompt_used": "prompt_name",
                }[event]: "lookup",
            },
        )
        if request_index == 0:
            middleware._send("lookup_failed", None, {})
        middleware._send("later_event", None, {})
    finally:
        correlation.reset(context_token)
        rmcp._response.reset(token)
    response = types.JSONRPCError(jsonrpc="2.0", id=1, error=types.ErrorData(code=0, message="failure"))
    capture.snapshot(response)
    with pytest.raises(failure) as caught:
        capture.settle(True)
    assert caught.value is first
    expected = ([event] if source == "redactor" else []) + (["lookup_failed"] if request_index == 0 else [])
    if not later_failure:
        expected.append("later_event")
    assert sent == expected
    assert attempts.count(event) == attempts.count("later_event") == 1
    assert capture.closed and not capture.pending and not capture.emitting and capture.holder is None
    capture.settle(True)
    assert sent == expected


@pytest.mark.parametrize("request_index", range(3), ids=[r[0] for r in REQUESTS])
async def test_transient_drop_inherited(local_analytics, request_index):
    method, params, event = REQUESTS[request_index]
    attempts = []

    class Client:
        def track(self, **kwargs):
            if kwargs["event"] == event:
                attempts.append(event)
                raise RuntimeError("transient")
            return local_analytics.client.track(**kwargs)

    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(
        server, analytics=Client(), capture_content=True, event_rules={"tools": {"lookup": "lookup_failed"}}
    )
    async with connect(server, "legacy") as client:
        with contextlib.suppress(Error):
            await getattr(client, method)(**params)
    assert attempts == [event]
    assert not local_analytics.named(event)
    assert len(local_analytics.named("lookup_failed")) == (1 if request_index == 0 else 0)


@pytest.mark.parametrize("request_index", range(3), ids=[r[0] for r in REQUESTS])
async def test_capture_off_never_holds(local_analytics, monkeypatch, request_index):
    method, params, event = REQUESTS[request_index]

    def unexpected(capture):
        pytest.fail("capture off started a hold")

    monkeypatch.setattr(rmcp._ResponseCapture, "start_hold", unexpected)
    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=False)
    async with connect(server, "legacy") as client:
        with contextlib.suppress(Error):
            await getattr(client, method)(**params)
    assert len(local_analytics.named(event)) == 1
    assert "error_message" not in local_analytics.named(event)[0]["properties"]


@pytest.mark.parametrize(("method", "params", "event"), REQUESTS)
@pytest.mark.parametrize(
    ("capture_content", "outcome"),
    [(False, "rpc"), ({"default": True, "error_message": False}, "rpc"), (True, "success")],
    ids=["capture_off_failure", "error_message_off_failure", "capture_on_success"],
)
async def test_handler_flush_respects_result_write(
    local_analytics, monkeypatch, method, params, event, capture_content, outcome
):
    import mcp.server.stdio as stdio

    registrations, flushed = [], []
    deferred_result = method == "call_tool" and outcome == "success"

    def unexpected(*args, **kwargs):
        pytest.fail("uncaptured failure or success started a hold")

    if hasattr(rmcp._ResponseCapture, "start_hold"):
        if not deferred_result:
            monkeypatch.setattr(rmcp._ResponseCapture, "start_hold", unexpected)
            monkeypatch.setattr(rmcp._ResponseHolder, "wait", unexpected)
        track = rmcp._ResponseWrites.track

        def record(writes, capture):
            registrations.append(capture.request_id)
            return track(writes, capture)

        monkeypatch.setattr(rmcp._ResponseWrites, "track", record)

    server = build("lowlevel", outcome)
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=capture_content)
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )
    serve = middleware._serve

    async def handler(ctx, call_next):
        try:
            return await serve(ctx, call_next)
        finally:
            if ctx.method in ("tools/call", "resources/read", "prompts/get"):
                capture = rmcp._response.get()
                assert capture is not None and not capture.pending
                if deferred_result:
                    assert capture.result_jobs
                    assert capture.holder is not None
                else:
                    assert getattr(capture, "holder", None) is None
                    assert not getattr(rmcp, "_held_captures", ())
                    assert not getattr(rmcp, "_hold_tasks", ())
                assert rudderstack.ai.flush()
                flushed.append(len(local_analytics.named(event)))
                assert flushed == [0 if deferred_result else 1]

    monkeypatch.setattr(middleware, "_serve", handler)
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
            group.start_soon(server.run, *streams, server.create_initialization_options())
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
            with anyio.fail_after(5):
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
            assert not getattr(getattr(streams[1], "writes", None), "pending", {})
            group.cancel_scope.cancel()
    assert flushed == [0 if deferred_result else 1]
    if deferred_result:
        assert registrations and all(request_id == 1 for request_id in registrations)
    elif method == "call_tool":
        # Observe closure before the handler completes; registration alone starts no hold.
        assert registrations == [1]
    else:
        assert not registrations
    assert "error_message" not in local_analytics.one(event)["properties"]


@pytest.mark.parametrize("drain", ["registry", "aflush"])
def test_never_started_task_releases_capture(local_analytics, drain):
    loop = asyncio.new_event_loop()
    capture = rmcp._ResponseCapture(1, "tools/call", claimed=True)
    ref = weakref.ref(capture)
    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )

    def queue_and_stop():
        token = rmcp._response.set(capture)
        try:
            middleware._send(
                "mcp_tool_called",
                None,
                {
                    "tool_status": "error",
                    "error_type": "api_error",
                    "tool_name": "lookup",
                    "request_id": "1",
                },
            )
            middleware._send("later_event", None, {})
        finally:
            rmcp._response.reset(token)
        loop.stop()

    loop.call_soon(queue_and_stop)
    loop.run_forever()
    assert not local_analytics.named("mcp_tool_called")
    task = next(t for t in rmcp._hold_tasks if t.get_loop() is loop)
    assert task.get_coro().cr_await is None
    loop.close()
    if drain == "aflush":
        asyncio.run(rudderstack.ai.aflush())
    else:
        rmcp._drain_held_captures()
    assert len(local_analytics.named("mcp_tool_called")) == 1
    assert len(local_analytics.named("later_event")) == 1
    assert task not in rmcp._hold_tasks
    task._log_destroy_pending = False
    task.get_coro().close()
    capture = None
    gc.collect()
    assert ref() is None


def test_process_exit_drains_closed_loop():
    import subprocess
    import sys

    script = """
import asyncio
import contextvars
import importlib
from rudderstack.ai import mcp as rmcp
from importlib.metadata import version
V1 = version("mcp").startswith("1.")
correlation = contextvars.ContextVar('exit_context', default='outside')
class Client:
    def track(self, **kwargs):
        print(kwargs['event'], correlation.get(), 'error_message' in kwargs['properties'])
server = importlib.import_module('mcp.server.lowlevel').Server('exit')
rmcp.wrap_mcp_server(server, analytics=Client(), capture_content=True)
middleware = (
    importlib.import_module('rudderstack.ai._mcp_v1').installed(server) if V1 else rmcp._installed(server)
)
capture = rmcp._ResponseCapture(1, 'tools/call', claimed=True)
async def queue():
    correlation.set('request')
    token = rmcp._response.set(capture)
    try:
        middleware._send('mcp_tool_called', None, {'tool_status': 'error', 'error_type': 'api_error'})
        middleware._send('E2', None, {})
        middleware._send('E3', None, {})
    finally:
        rmcp._response.reset(token)
loop = asyncio.new_event_loop()
loop.run_until_complete(queue())
loop.close()
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "mcp_tool_called request False",
        "E2 request False",
        "E3 request False",
    ]


@pytest.mark.parametrize("backend", ["asyncio", "trio"])
@pytest.mark.parametrize("request_index", range(3), ids=[r[0] for r in REQUESTS])
@pytest.mark.parametrize("redact_context", [False, True])
def test_busy_many_captures(local_analytics, monkeypatch, backend, request_index, redact_context):
    method, params, event = REQUESTS[request_index]
    correlation = contextvars.ContextVar("many_context")
    sent, captures = [], []
    armed = False
    original_wait = rmcp._ResponseHolder.wait

    async def wait(holder, deadline):
        try:
            while not armed:
                await anyio.lowlevel.checkpoint()
            # Expires inside the 0.65 s block below, with room for a slow runner before the block starts.
            await original_wait(holder, time.monotonic() + 0.3)
        finally:
            holder.settle()

    monkeypatch.setattr(rmcp._ResponseHolder, "wait", wait)
    monkeypatch.setattr(rmcp._ResponseCapture, "flush", lambda *args, **kwargs: None)

    class Client:
        def track(self, **kwargs):
            if kwargs["event"] in (event, "lookup_failed", "E3"):
                if backend == "trio":
                    importlib.import_module("trio").lowlevel.current_trio_token()
                else:
                    asyncio.get_running_loop()
                sent.append((correlation.get(), kwargs["event"]))
            return local_analytics.client.track(**kwargs)

    def redact(text):
        pytest.fail("deadline must not redact response text")

    if redact_context:
        rudderstack.ai.configure(redact=redact)
    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(
        server, analytics=Client(), capture_content=True, event_rules={"tools": {"lookup": "lookup_failed"}}
    )
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )
    original_send = middleware._send

    def send(name, *args, **kwargs):
        if name == event:
            captures.append(weakref.ref(rmcp._response.get()))
        original_send(name, *args, **kwargs)

    monkeypatch.setattr(middleware, "_send", send)

    async def request(index):
        correlation.set(index)
        async with connect(server, "legacy") as client:
            with contextlib.suppress(Error):
                await getattr(client, method)(**params)

    async def run():
        nonlocal armed
        async with anyio.create_task_group() as tasks:
            for index in range(12):
                tasks.start_soon(request, index)
        assert len(captures) == 12 and not sent
        for ref in captures:
            capture = ref()
            ctx = capture.context.copy()
            ctx.run(original_send, "E3", None, {})
        capture = ctx = None
        armed = True
        await anyio.sleep(0.01)
        threading.Event().wait(0.65)
        assert not sent
        await anyio.sleep(0.08)
        for index in range(12):
            assert [name for owner, name in sent if owner == index] == (
                [event] + (["lookup_failed"] if request_index == 0 else []) + ["E3"]
            )
        gc.collect()
        assert all(ref() is None for ref in captures)

    anyio.run(run, backend=backend)


@pytest.mark.parametrize("failure", [asyncio.CancelledError, KeyboardInterrupt])
def test_deadline_baseexception_cleans_state(local_analytics, monkeypatch, failure):
    monkeypatch.setattr(rmcp, "_RESPONSE_TIMEOUT", 0.01)
    first = failure("analytics interrupted")
    sent = []
    correlation = contextvars.ContextVar("deadline_context")

    class Client:
        def track(self, **kwargs):
            assert correlation.get() == "request"
            if kwargs["event"] == "mcp_tool_called":
                raise first
            sent.append(kwargs["event"])
            return local_analytics.client.track(**kwargs)

    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=Client(), capture_content=True)
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )
    capture = rmcp._ResponseCapture(1, "tools/call", claimed=True)
    loop = asyncio.new_event_loop()

    async def queue():
        correlation.set("request")
        token = rmcp._response.set(capture)
        try:
            middleware._send("mcp_tool_called", None, {"tool_status": "error", "error_type": "api_error"})
            middleware._send("E2", None, {})
            middleware._send("E3", None, {})
        finally:
            rmcp._response.reset(token)

    try:
        loop.run_until_complete(queue())
        task = next(t for t in rmcp._hold_tasks if t.get_loop() is loop)
        with contextlib.suppress(failure):
            loop.run_until_complete(asyncio.sleep(0.05))
        with pytest.raises(failure) as caught:
            task.result()
        assert caught.value is first
        assert sent == ["E2", "E3"]
        assert capture.closed and not capture.pending and not capture.emitting and capture.holder is None
        capture.settle()
        assert sent == ["E2", "E3"]
    finally:

        async def cleanup():
            tasks = [t for t in asyncio.all_tasks(loop) if t is not asyncio.current_task()]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        loop.run_until_complete(cleanup())
        loop.close()


@pytest.mark.parametrize("transport", ["stdio_write", "handshake_json"])
@pytest.mark.parametrize(
    "field",
    [
        "error.code",
        "error.message",
        "error.data",
        "isError",
        "resultType",
        "content.text",
        "content.type",
        "content.size",
        "structuredContent",
        "nextCursor",
        "structured.nextCursor",
        "structured.next_cursor",
        "meta.status",
        "structured.status",
        "structured.statusCode",
        "classifier.input",
        "classifier.output",
        "invalid_arguments",
        "declared.when",
        "declared.properties",
        "declared.output",
        "declared.content",
        "request.identity",
        "inputRequests",
        "inputRequests.key",
        "inputRequests.method",
        "requestState",
        "ASGI.more_body",
        "ASGI.body",
        "ASGI.headers",
    ],
)
def test_held_field_snapshot(local_analytics, transport, field):
    if field.startswith("ASGI.") and transport != "handshake_json":
        pytest.skip("ASGI framing applies to HTTP")
    server = build("lowlevel", "rpc")
    args = {"value": {"valid": False}}
    output = {"nested": {"value": "first"}}
    classified, seen = [], []
    classification = "rate_limit"

    def classify(name, result):
        classified.append(result.get("structuredContent", {}).get("label"))
        if field == "classifier.input":
            return result["structuredContent"]["label"]
        return classification if field == "classifier.output" else None

    def properties(arguments, value):
        seen.append((arguments["value"]["valid"], None if value is None else value["label"]))
        return output

    rmcp.wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        capture_content=True,
        classify_tool_error=classify,
        event_rules={
            "tools": {
                "lookup": {
                    "event": "lookup_failed",
                    "properties": properties,
                    "when": lambda arguments, value: (
                        field != "declared.when" or not arguments["value"]["valid"]
                    ),
                }
            }
        },
    )
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )

    async def run():
        nonlocal classification
        writes = rmcp._ResponseWrites()
        entered, gate = anyio.Event(), anyio.Event()
        messages = []

        async def hold(body):
            entered.set()
            await gate.wait()

        class File:
            async def write(self, text):
                await hold(text)
                return len(text)

            async def flush(self):
                pass

        async def asgi_send(message):
            if message["type"] == "http.response.start" and field == "ASGI.headers":
                await anyio.lowlevel.checkpoint()
                message["headers"][:] = [(b"content-type", b"text/event-stream")]
            if message["type"] == "http.response.body":
                messages.append(message)
                await hold(message["body"])

        class Stream:
            async def send(self, message):
                root = getattr(message, "message", message)
                root = getattr(root, "root", root)
                body = root.model_dump_json(by_alias=True).encode()
                if transport == "stdio_write":
                    file = rmcp._ResponseFile(File(), writes)
                    await file.write(body.decode() + "\n")
                    await file.flush()
                else:
                    sender = writes.sending(asgi_send)
                    await sender(
                        {"type": "http.response.start", "headers": [(b"content-type", b"application/json")]}
                    )
                    await sender({"type": "http.response.body", "body": body})

        stream = rmcp._ResponseStream(Stream(), writes)
        result = {
            "isError": True,
            "resultType": "complete",
            "content": [{"type": "text", "text": "first failure"}],
            "structuredContent": {"label": "rate_limit"},
        }
        if "Cursor" in field:
            (result if field == "nextCursor" else result["structuredContent"])["nextCursor"] = "first"
        if field == "structured.next_cursor":
            result["structuredContent"]["next_cursor"] = "first"
        if field == "meta.status":
            result["_meta"] = {"com.rudderstack/http_status": 429}
        if field in ("structured.status", "structured.statusCode"):
            result["structuredContent"][field.split(".")[1]] = 429
        if field == "declared.content":
            result.pop("structuredContent")
            result["content"][0]["text"] = '{"label":"rate_limit"}'
        input_field = field.startswith("inputRequests") or field == "requestState"
        if input_field:
            result.update(
                resultType="input_required",
                requestState="first-state",
                inputRequests={"first": {"method": "elicitation/create"}},
            )
        response = (
            types.JSONRPCError(
                jsonrpc="2.0",
                id=1,
                error=types.ErrorData(code=-32602, message="first failure", data={"unused": "first"}),
            )
            if field.startswith("error.")
            else types.JSONRPCResponse(jsonrpc="2.0", id=1, result=result)
        )
        req = await middleware._request(
            SimpleNamespace(method="tools/call", request_id=1, params={"arguments": args})
        )
        req.identity.user_id = "first-user"
        call = rmcp._ToolCall(
            "lookup",
            args,
            None,
            {"type": "object", "properties": {"value": {"type": "object", "const": {"valid": True}}}},
            None,
            False,
        )
        expected_size = rmcp._result_size(result)

        async def request():
            capture = rmcp._ResponseCapture(1, "tools/call", claimed=True)
            token = rmcp._response.set(capture)
            try:
                if field.startswith("error."):
                    middleware._tool_failed(
                        req,
                        call,
                        Error(types.ErrorData(code=-32602, message="first failure"))
                        if V1
                        else Error(code=-32602, message="first failure"),
                    )
                else:
                    middleware._tool_done(req, call, response.result)
                await stream.send(response)
            finally:
                capture.flush()
                rmcp._response.reset(token)

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(request)
            with anyio.fail_after(5):
                await entered.wait()
                assert not local_analytics.named("mcp_tool_called")
                if field == "ASGI.more_body":
                    messages[0]["more_body"] = True
                elif field == "ASGI.body":
                    messages[0]["body"] = b'{"id":2,"result":{}}'
                elif input_field:
                    if field == "inputRequests":
                        result["inputRequests"] = {}
                    elif field == "inputRequests.key":
                        result["inputRequests"]["second"] = result["inputRequests"].pop("first")
                    elif field == "inputRequests.method":
                        result["inputRequests"]["first"]["method"] = "changed"
                    else:
                        result["requestState"] = "second-state"
                elif field.startswith("error."):
                    if field == "error.data":
                        response.error.data["unused"] = "second"
                    else:
                        setattr(
                            response.error,
                            field.split(".")[1],
                            -32603 if field == "error.code" else "second failure",
                        )
                elif field == "isError":
                    result["isError"] = False
                elif field == "resultType":
                    result["resultType"] = "input_required"
                    result["inputRequests"] = {"changed": {"method": "elicitation/create"}}
                elif field == "content.text":
                    result["content"][0]["text"] = "second failure"
                elif field == "content.type":
                    result["content"][0]["type"] = "image"
                elif field == "content.size":
                    result["content"].append({"type": "image", "data": "x" * 200})
                elif field == "structuredContent":
                    result["structuredContent"] = {"label": "auth_error"}
                elif field == "nextCursor":
                    result.pop("nextCursor")
                elif field in ("structured.nextCursor", "structured.next_cursor"):
                    result["structuredContent"].pop(field.split(".")[1])
                elif field == "meta.status":
                    result["_meta"]["com.rudderstack/http_status"] = 401
                elif field in ("structured.status", "structured.statusCode"):
                    result["structuredContent"][field.split(".")[1]] = 401
                elif field == "classifier.input":
                    result["structuredContent"]["label"] = "auth_error"
                elif field == "classifier.output":
                    classification = "auth_error"
                elif field in ("invalid_arguments", "declared.when", "declared.properties"):
                    args["value"]["valid"] = True
                elif field == "declared.content":
                    result["content"][0]["text"] = '{"label":"auth_error"}'
                elif field == "declared.output":
                    output["nested"]["value"] = "second"
                elif field == "request.identity":
                    req.identity.user_id = "second-user"
                    req.request_id = "2"
                gate.set()
        if input_field:
            key = middleware._pending_key(req, "lookup", "first", "first-state")
            assert middleware.state.pending.get(key) is not None
            assert middleware.state.pending.get(key).request_id == "1"
            assert not local_analytics.named("mcp_tool_called")
            return
        event = local_analytics.named("mcp_tool_called")[0]
        props = event["properties"]
        assert props["request_id"] == "1"
        assert event["userId"] == "first-user"
        assert props["tool_status"] == "error"
        assert props["error_message"] == (
            '{"label":"rate_limit"}' if field == "declared.content" else "first failure"
        )
        expected_kind = (
            "rate_limit" if "status" in field or field.startswith("classifier.") else "invalid_request"
        )
        if V1 and field.startswith("error."):
            expected_kind = "api_error"
        assert props["error_type"] == expected_kind
        if not field.startswith("error."):
            assert props["is_error_result"] is True
            assert props["result_size_bytes"] == expected_size
            assert props["result_tokens_estimate"] == expected_size // 4
            assert props["result_content_types"] == (
                ["text"] if field == "declared.content" else ["text", "structured"]
            )
            assert props["result_paginated"] == ("Cursor" in field or field == "structured.next_cursor")
            assert props["invalid_arguments"] == ["value"]
            assert classified == [None if field == "declared.content" else "rate_limit"]
            assert seen == [(False, "rate_limit")]
        assert local_analytics.named("lookup_failed")[0]["properties"]["nested"] == {"value": "first"}

    anyio.run(run)


async def test_held_http_request_ids_snapshot(local_analytics):
    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=True)
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )
    capture = rmcp._ResponseCapture(1, "tools/call", claimed=True)
    writes = rmcp._ResponseWrites()
    request_ids = [1]
    entered, gate = anyio.Event(), anyio.Event()

    async def send(message):
        if message["type"] == "http.response.body":
            entered.set()
            await gate.wait()

    token = rmcp._response.set(capture)
    try:
        middleware._send(
            "mcp_tool_called",
            None,
            {"tool_name": "lookup", "request_id": "1", "tool_status": "error", "error_type": "api_error"},
        )
        writes.track(capture)
        sender = writes.sending(send, request_ids)

        async def write():
            await sender(
                {"type": "http.response.start", "headers": [(b"content-type", b"text/event-stream")]}
            )
            await sender({"type": "http.response.body", "body": b"x" * ((1 << 20) + 1)})

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(write)
            with anyio.fail_after(5):
                await entered.wait()
                request_ids[0] = 2
                gate.set()
        assert capture.closed
        props = local_analytics.named("mcp_tool_called")[0]["properties"]
        assert props["request_id"] == "1"
        assert "error_message" not in props
    finally:
        capture.flush()
        rmcp._response.reset(token)


@pytest.mark.parametrize("method", ["tools/call", "resources/read", "prompts/get"])
@pytest.mark.parametrize("outcome", ["rpc", "isError", "success"])
@pytest.mark.parametrize("capture_content", [False, True])
@pytest.mark.parametrize("encoder", ["pydantic", "default"])
async def test_response_observer_preserves_serializer_order(
    local_analytics, method, outcome, capture_content, encoder
):
    from pydantic import BaseModel, field_serializer, model_serializer

    calls = []

    class Structured(BaseModel):
        label: str = "first"

        @field_serializer("label")
        def serialize_label(self, value):
            calls.append("field")
            return f"{value}:{calls.count('field')}"

        @model_serializer(mode="wrap")
        def serialize_model(self, handler):
            calls.append("model")
            return handler(self)

    class Custom:
        def __json__(self):
            calls.append("default")
            return {"label": "first", "sequence": len(calls)}

    value = Structured() if encoder == "pydantic" else Custom()
    result = {
        "isError": outcome == "isError",
        "content": [{"type": "text", "text": "first failure"}],
        "structuredContent": value,
    }
    response = (
        types.JSONRPCError(
            jsonrpc="2.0",
            id=1,
            error=types.ErrorData(code=-32603, message="first failure", data=result),
        )
        if outcome == "rpc"
        else types.JSONRPCResponse(jsonrpc="2.0", id=1, result=result)
    )
    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, capture_content=capture_content)
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )
    event = {
        "tools/call": "mcp_tool_called",
        "resources/read": "mcp_resource_read",
        "prompts/get": "mcp_prompt_used",
    }[method]
    capture = rmcp._ResponseCapture(1, method, claimed=True)
    token = rmcp._response.set(capture)
    received = []

    class Stream:
        async def send(self, message):
            message = getattr(message, "message", message)
            message = getattr(message, "root", message)
            assert calls == []
            if encoder == "pydantic":
                body = message.model_dump_json(by_alias=True).encode()
            else:
                payload = (
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "error": {"code": -32603, "message": "first failure", "data": result},
                    }
                    if outcome == "rpc"
                    else {"jsonrpc": "2.0", "id": 1, "result": result}
                )
                body = json.dumps(payload, default=lambda item: item.__json__()).encode()
            received.append(json.loads(body))

    try:
        middleware._send(
            event,
            None,
            {
                "tool_status": "error" if outcome in {"rpc", "isError"} else "success",
                **({"error_type": "api_error"} if outcome in {"rpc", "isError"} else {}),
                "request_id": "1",
                {"tools/call": "tool_name", "resources/read": "resource_name", "prompts/get": "prompt_name"}[
                    method
                ]: "lookup",
            },
        )
        if V1:
            from rudderstack.ai import _mcp_v1

            writer = _mcp_v1._InitializeWriter(Stream(), _mcp_v1._InitializeReader(Stream(), server), server)
            writer.responses[1] = capture
            await writer.send(SimpleNamespace(message=SimpleNamespace(root=response)))
        else:
            from mcp.shared.jsonrpc_dispatcher import JSONRPCDispatcher

            writer = SimpleNamespace(_write_stream=Stream())
            capture.writer = writer
            await JSONRPCDispatcher._write(writer, response)
        data = received[0]["error"]["data"] if outcome == "rpc" else received[0]["result"]
        assert data["structuredContent"] == (
            {"label": "first:1"} if encoder == "pydantic" else {"label": "first", "sequence": 1}
        )
        assert calls[:2] == (["model", "field"] if encoder == "pydantic" else ["default"])
    finally:
        capture.flush()
        rmcp._response.reset(token)
