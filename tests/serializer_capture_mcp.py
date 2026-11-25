"""Real MCP adapter exercises for the shared serializer fixture's round-1 scenarios.

mcp 2.x is the installed line, so the 1.x adapter runs its real request handler (``_handle``) and response
writer (``_InitializeWriter``) against a 2.x server; the v2 adapter runs the real dispatcher write.
"""

import importlib
from datetime import datetime
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, field_serializer

from join_ids import ia
from rudderstack.ai import ToolRule, _mcp_v1
from rudderstack.ai import mcp as m


def _wire_result(outcome, value):
    if outcome == "error":
        return {"isError": True, "content": [{"type": "text", "text": value}]}
    return {"isError": False, "content": [], "structuredContent": {"value": value}}


class _Clock:
    def __init__(self, monkeypatch, start_ms):
        self.ms = start_ms
        monkeypatch.setattr(m, "_now", lambda: self.ms / 1000)
        monkeypatch.setattr(_mcp_v1, "_now", lambda: self.ms / 1000)
        monkeypatch.setattr(m, "_wall", lambda: self.ms / 1000)


def _middleware(monkeypatch, v1, rule):
    from test_mcp_error_message import build

    server = build("lowlevel", "success")
    m.wrap_mcp_server(server, event_rules={"tools": {"lookup": rule}})
    middleware = m._installed(server)
    if v1:
        middleware.handshake_seen = False
        context = SimpleNamespace(request_id=None, session=None, request=None)
        # mcp 2.x has no request_ctx; the 1.x adapter reads the request's context from it.
        lowlevel = SimpleNamespace(request_ctx=SimpleNamespace(get=lambda: context))
        monkeypatch.setattr(
            _mcp_v1,
            "_v1",
            lambda name: lowlevel if name == "mcp.server.lowlevel.server" else importlib.import_module(name),
        )
        middleware.v1_context = context
    return middleware


class _Params:
    def model_dump(self, **kwargs):
        return {
            "name": "lookup",
            "arguments": {},
            "_meta": {"com.rudderstack/interaction_id": ia("fixture-scope")},
        }


async def serve(middleware, v1, request_id, handler, wire, advance_write):
    """One tools/call: the handler, then the response write; returns the handler's served result."""
    # The module the adapter checks; the v2 adapter needs mcp 2.x installed.
    types = (
        importlib.import_module("mcp.types")
        if v1
        else pytest.importorskip("mcp_types", reason="needs mcp 2.x")
    )

    capture = m._ResponseCapture(request_id, "tools/call", claimed=not v1)  # 1.x claims in __call__
    token = m._response.set(capture)
    message = types.JSONRPCResponse(jsonrpc="2.0", id=request_id, result=wire)
    try:
        if v1:
            from rudderstack.ai._mcp_v1 import _InitializeWriter

            middleware.v1_context.request_id = request_id
            served = await _mcp_v1._handle(
                middleware, handler, SimpleNamespace(method="tools/call", params=_Params())
            )

            class Stream:
                async def send(self, _message):
                    advance_write()

            writer = _InitializeWriter(Stream(), SimpleNamespace(pending={}), None)
            writer.responses[request_id] = capture
            await writer.send(SimpleNamespace(message=SimpleNamespace(root=message)))
        else:
            from mcp.shared.jsonrpc_dispatcher import JSONRPCDispatcher

            class Stream:
                async def send(self, _message):
                    advance_write()

            writer = SimpleNamespace(_write_stream=Stream())
            capture.writer = writer
            req = await middleware._request(
                SimpleNamespace(
                    method="tools/call",
                    request_id=request_id,
                    params=_Params().model_dump(),
                    session=None,
                    request=None,
                    protocol_version="2025-11-25",
                )
            )

            async def next_call(ctx):
                return await handler(None)

            served = await middleware._tools_call(None, next_call, req)
            await JSONRPCDispatcher._write(writer, message)
        return served
    finally:
        capture.flush()
        m._response.reset(token)


def _timestamp_ms(event):
    stamp = event["timestamp"]
    return round(datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp() * 1000)


async def exercise(setup, expected, analytics, monkeypatch):
    scenario = setup["scenario"]
    v1 = setup["adapter"] == "python_mcp_v1"
    if scenario == "python_mcp_v1_callback_conversion":
        return await _callback_conversion(setup, expected, analytics, monkeypatch)
    clock = _Clock(monkeypatch, setup.get("clock", {}).get("start_ms", 0))
    rule = ToolRule("looked_up", properties=lambda args, result: {"value": result})
    middleware = _middleware(monkeypatch, v1, rule)
    outcome = setup["outcome"]
    if scenario == "mcp_delivered":
        # The handler serves the original; a layer after the SDK delivers the replacement.
        original = _wire_result(outcome, setup["original"])

        async def handler(request):
            return _served(v1, original)

        await serve(middleware, v1, 1, handler, _wire_result(outcome, setup["replacement"]), lambda: None)
        delivered = _wire_result(outcome, setup["replacement"])
        event = analytics.one("mcp_tool_called")["properties"]
        captured = analytics.one("looked_up")["properties"]["value"]
        return {
            "delivered": delivered["content"][0]["text"]
            if outcome == "error"
            else delivered["structuredContent"]["value"],
            "captured": event.get("error_message") if outcome == "error" else captured["value"],
        }
    times = setup["clock"]
    result = _wire_result("error" if outcome == "error" else "success", "visible")
    slow = outcome == "slow_serializer"

    def handler_for():
        async def handler(request):
            clock.ms += times["handler_ms"]
            return _served(v1, result, tick=(clock, times["serializer_ms"]) if slow and v1 else None)

        return handler

    def write():
        clock.ms += times["write_ms"] + (times["serializer_ms"] if slow and not v1 else 0)

    await serve(middleware, v1, 1, handler_for(), result, write)
    clock.ms += times["following_wait_ms"]
    await serve(middleware, v1, 2, handler_for(), {"content": [], "isError": False}, lambda: None)
    events = analytics.named("mcp_tool_called")
    declared = analytics.named("looked_up")
    assert len(events) == len(declared) == 2
    return {
        "duration_ms": events[0]["properties"]["duration_ms"],
        "timestamp_ms": _timestamp_ms(events[0]),
        "declared_timestamp_ms": _timestamp_ms(declared[0]),
        "ms_since_previous_call": events[1]["properties"]["ms_since_previous_call"],
    }


def _served(v1, result, tick=None):
    """What a handler returns: a v1 pydantic result (JSON conversion may be slow), else the wire dict."""
    if not v1:
        return result

    class Result(BaseModel):
        content: list = []
        isError: bool = False
        structuredContent: dict | None = None

        @field_serializer("structuredContent", when_used="json")
        def serialize(self, value):
            if tick is not None:
                clock, serializer_ms = tick
                clock.ms += serializer_ms
            return value

    return Result(**result)


async def _callback_conversion(setup, expected, analytics, monkeypatch):
    dumps = []

    class Result(BaseModel):
        content: list = []
        isError: bool = True
        structuredContent: dict
        meta: dict | None = None

        @field_serializer("structuredContent", when_used="json")
        def serialize(self, value):
            return {**value, "text": setup["json_only_value"]}

        def model_dump(self, **kwargs):
            dumps.append(kwargs.get("mode"))
            data = super().model_dump(**kwargs)
            if data.get("meta") is not None:
                data["_meta"] = data.pop("meta")
            return data

    consumer, signal = setup["consumer"], setup["signal"]
    seen = []

    def observe(*args):
        seen.append(args[-1])
        return "auth_error" if consumer == "classify_tool_error" else True

    rule = ToolRule(
        "looked_up",
        when=observe if consumer == "when" else None,
        properties=(lambda a, r: observe(a, r) and {"value": r})
        if consumer == "properties"
        else (lambda a, r: {"value": r}),
    )
    middleware = _middleware(monkeypatch, True, rule)
    if consumer == "classify_tool_error":
        middleware.classify_tool_error = observe
    structured = {"text": setup["python_mode_value"]}
    fields = {}
    if signal == "meta":
        fields["meta"] = {"com.rudderstack/http_status": setup["status"]}
    else:
        structured[signal] = setup["status"]
    original = Result(structuredContent=structured, **fields)

    async def handler(request):
        return original

    wire = {
        "isError": True,
        "content": [],
        "structuredContent": {**structured, "text": setup["json_only_value"]},
        **({"_meta": fields["meta"]} if fields else {}),
    }
    base = expected["base_serializer_calls"]
    at_write = []
    await serve(middleware, True, 1, handler, wire, lambda: at_write.append(len(dumps)))
    # The conversion runs before the write; everything after it is telemetry and must not serialize again.
    assert at_write == [base["before_write"]]
    assert len(dumps) == base["after_write"]
    assert dumps == expected["model_dump_modes"] * len(dumps)
    props = analytics.one("mcp_tool_called")["properties"]
    selected = seen[0]["structuredContent"] if consumer == "classify_tool_error" else seen[0]
    return {
        "decoded": {
            "callback_value": selected["text"],
            "captured_value": analytics.one("looked_up")["properties"]["value"]["text"],
        },
        "error_type": props["error_type"],
        "tool_status": props["tool_status"],
    }


async def json_mode_rules(setup, expected, analytics, monkeypatch):
    """Rules see the JSON-mode values the handler release converted before the response write."""
    dumps = []

    class Result(BaseModel):
        content: list = []
        isError: bool = False
        structuredContent: dict

        def model_dump(self, **kwargs):
            dumps.append(kwargs.get("mode"))
            return super().model_dump(**kwargs)

    seen = []
    rule = ToolRule("looked_up", properties=lambda a, r: seen.append(r) or {"value": r})
    middleware = _middleware(monkeypatch, True, rule)
    original = Result(
        structuredContent={
            "datetime": datetime.fromisoformat(setup["datetime"]),
            "bytes": bytes(setup["bytes"]),
        }
    )
    wire = BaseModel.model_dump(original, by_alias=True, mode="json", exclude_none=True)

    async def handler(request):
        return original

    at_write = []
    await serve(middleware, True, 1, handler, wire, lambda: at_write.append(len(dumps)))
    base = expected["base_serializer_calls"]
    assert at_write == [base["before_write"]]
    assert len(dumps) == base["after_write"]
    assert dumps == expected["model_dump_modes"] * len(dumps)
    assert len(seen) == 1
    return {"rule_values": seen[0], "captured": analytics.one("looked_up")["properties"]["value"]}
