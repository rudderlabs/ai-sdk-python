"""Response writer failures must not block subsequent MCP writes."""

import asyncio
from types import SimpleNamespace

import pytest

from rudderstack.ai import mcp as m


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["write", "flush"])
async def test_mcp_writer_exception_allows_later_response(operation):
    class Writer:
        failed = False

        async def write(self, text):
            if operation == "write" and not self.failed:
                self.failed = True
                raise RuntimeError("write failed")
            return len(text)

        async def flush(self):
            if operation == "flush" and not self.failed:
                self.failed = True
                raise RuntimeError("flush failed")

    writes = m._ResponseWrites()
    file = m._ResponseFile(Writer(), writes)
    capture = m._ResponseCapture(1)
    calls = []
    capture.result_jobs.append(calls.append)
    writes.track(capture)
    if operation == "flush":
        await file.write('{"id":1,"result":{}}\n')
    with pytest.raises(RuntimeError):
        await (file.write('{"id":1,"result":{}}\n') if operation == "write" else file.flush())
    assert capture.closed and calls == [False]
    await asyncio.wait_for(file.write('{"id":2,"result":{}}\n'), timeout=1)
    await asyncio.wait_for(file.flush(), timeout=1)
    assert not writes.pending


@pytest.mark.asyncio
async def test_rejected_mcp_response_send_settles_without_capture():
    class Stream:
        async def send(self, message):
            raise RuntimeError("rejected")

    writes = m._ResponseWrites()
    capture = m._ResponseCapture(1)
    calls = []
    capture.result_jobs.append(calls.append)
    token = m._response.set(capture)
    try:
        response = type("JSONRPCResponse", (), {})()
        response.id, response.result = 1, {}
        with pytest.raises(RuntimeError):
            await m._ResponseStream(Stream(), writes).send(SimpleNamespace(message=response))
        assert capture.closed and calls == [False]
        assert not writes.pending
    finally:
        capture.flush()
        m._response.reset(token)


def test_closed_request_does_not_reject_reused_request_id():
    writes = m._ResponseWrites()
    first = m._ResponseCapture(1)
    writes.track(first)
    writes.close_request(1)
    assert first.closed and not first.successful
    second = m._ResponseCapture(1)
    calls = []
    second.result_jobs.append(calls.append)
    writes.track(second)
    writes.deliver(b'{"id":1,"result":{}}')
    assert second.closed and calls == [True]
    assert not writes.pending


@pytest.mark.parametrize("outcome", ["result", "error"])
async def test_mcp_events_capture_what_a_later_layer_delivered(analytics, outcome):
    types = pytest.importorskip("mcp_types", reason="needs mcp 2.x")
    from mcp.server.lowlevel import Server

    from rudderstack.ai import ToolRule, configure
    from test_mcp_error_message import connect

    def make(text):
        if outcome == "error":
            return types.CallToolResult(is_error=True, content=[types.TextContent(type="text", text=text)])
        return types.CallToolResult(content=[], structured_content={"value": text})

    async def tools(*args):
        return types.ListToolsResult(tools=[types.Tool(name="lookup", input_schema={"type": "object"})])

    async def call(*args):
        return make("INTERNAL_PRIVATE")

    server = Server("delivered", on_list_tools=tools, on_call_tool=call)
    configure(redact=False, capture_content=True)
    rule = ToolRule("looked_up", properties=lambda args, result: {"value": result})
    m.wrap_mcp_server(server, event_rules={"tools": {"lookup": rule}})

    async def replace(ctx, call_next):
        result = await call_next(ctx)
        return make("CLIENT_VISIBLE") if getattr(ctx, "method", None) == "tools/call" else result

    server.middleware.insert(
        0, replace
    )  # outside the SDK: it serves the handler's result, the client gets this
    async with connect(server, "legacy") as client:
        delivered = await client.call_tool("lookup", {})
    shown = delivered.content[0].text if outcome == "error" else delivered.structured_content["value"]
    assert shown == "CLIENT_VISIBLE"
    assert "INTERNAL_PRIVATE" not in str(analytics.events)
    captured = analytics.one("looked_up")["properties"]["value"]
    assert (captured if outcome == "error" else captured["value"]) == "CLIENT_VISIBLE"


@pytest.mark.parametrize("adapter", ["python_mcp_v1", "python_mcp_v2"])
async def test_mcp_event_timestamps_stay_at_handler_completion(analytics, monkeypatch, adapter):
    import serializer_capture_mcp as harness
    from rudderstack.ai import configure

    configure(redact=False, capture_content=True)
    setup = {
        "scenario": "mcp_handler_duration",
        "adapter": adapter,
        "outcome": "success",
        "clock": {
            "start_ms": 10000,
            "handler_ms": 10,
            "write_ms": 500,
            "serializer_ms": 0,
            "following_wait_ms": 100,
        },
    }
    observed = await harness.exercise(setup, {}, analytics, monkeypatch)
    assert observed["timestamp_ms"] == observed["declared_timestamp_ms"] == 10010
    assert observed["duration_ms"] == 10
