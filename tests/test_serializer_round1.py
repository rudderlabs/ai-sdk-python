"""Regressions reconstructed from the first serializer review evidence."""

import asyncio
import copy
import gc
import json
import weakref
from types import SimpleNamespace

import pytest

from rudderstack.ai import ToolRule, configure, start_interaction


class BrokenProperties(dict):
    def __init__(self, mode):
        super().__init__(private="hidden")
        self.mode = mode

    def model_dump(self, **kwargs):
        if self.mode == "throw":
            raise ValueError("broken")
        return {"null": None, "scalar": 1, "list": []}[self.mode]


@pytest.mark.parametrize("spans", [False, True])
async def test_agents_request_snapshot_before_forwarded_hook(analytics, spans):
    from rudderstack.ai.openai_agents import RudderStackRunHooks

    configure(capture_content=True, emit_llm_calls=True, emit_spans=spans, redact=False)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    items = [{"role": "user", "content": "BEFORE"}]
    context, agent = SimpleNamespace(), SimpleNamespace(name="a", model="gpt-4o")

    class Hooks:
        async def on_llm_start(self, context, agent, system, inputs):
            await asyncio.sleep(0)
            inputs[0]["content"] = "AFTER"

    hooks = RudderStackRunHooks(interaction, hooks=Hooks())
    await hooks.on_llm_start(context, agent, None, items)
    await hooks.on_llm_end(context, agent, SimpleNamespace(output=[], usage=None))
    interaction.end()
    actual = analytics.one("ai_llm_response_received")["properties"]["input_messages"]
    print("agents request", actual)
    assert actual[0]["parts"][0]["content"] == "BEFORE"


async def test_agents_start_does_not_retain_app_model(analytics):
    from rudderstack.ai.openai_agents import RudderStackRunHooks

    configure(capture_content=True, emit_llm_calls=True, redact=False)

    class Item:
        role = "user"
        content = "BEFORE"

        def model_dump(self, **kwargs):
            return {"role": self.role, "content": self.content}

    interaction = start_interaction(user_id="u", emit_prompt=False)
    hooks = RudderStackRunHooks(interaction)
    context, agent = SimpleNamespace(), SimpleNamespace(name="a", model="m")
    item = Item()
    ref = weakref.ref(item)
    await hooks.on_llm_start(context, agent, None, [item])
    del item
    gc.collect()
    print("agents retained before response", ref() is not None)
    assert ref() is None


@pytest.mark.parametrize("spans", [False, True])
@pytest.mark.parametrize("stream", [False, True])
async def test_google_request_snapshot_before_await(analytics, spans, stream):
    import httpx
    from google import genai
    from google.genai import types

    from rudderstack.ai.google_genai import wrap_google_genai

    configure(capture_content=True, emit_llm_calls=True, emit_spans=spans, redact=False)
    entered, release = asyncio.Event(), asyncio.Event()
    sent = []

    async def respond(request):
        sent.append(json.loads(request.content))
        entered.set()
        await release.wait()
        response = httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"role": "model", "parts": [{"text": "answer"}]}, "finishReason": "STOP"}
                ],
                "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2},
                "modelVersion": "gemini-2.5-flash",
                "responseId": "r",
            },
        )

        if stream:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text="data: " + json.dumps(response.json()) + "\n\n",
            )
        return response

    raw = genai.Client(
        api_key="test",
        http_options=types.HttpOptions(
            httpx_async_client=httpx.AsyncClient(transport=httpx.MockTransport(respond))
        ),
    )
    client = wrap_google_genai(raw)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    request = [{"role": "user", "parts": [{"text": "BEFORE"}]}]
    try:
        with interaction.activate():

            async def invoke():
                if stream:
                    output = await client.aio.models.generate_content_stream(
                        model="gemini-2.5-flash", contents=request
                    )
                    return [chunk async for chunk in output]
                return await client.aio.models.generate_content(model="gemini-2.5-flash", contents=request)

            task = asyncio.create_task(invoke())
        await entered.wait()
        request[0]["parts"][0]["text"] = "AFTER"
        release.set()
        await task
        interaction.end()
        actual = analytics.one("ai_llm_response_received")["properties"]["input_messages"]
        print("google wire", sent[0]["contents"], "captured", actual)
        assert actual[0]["parts"][0]["content"] == "BEFORE"
        assert sent[0]["contents"][0]["parts"][0]["text"] == "BEFORE"
    finally:
        await raw.aio.aclose()
        raw.close()


@pytest.mark.parametrize("site", ["arguments", "result", "custom_properties"])
def test_hostile_serializer_getter_does_not_break_record_tool_call(analytics, site):
    class Value:
        @property
        def model_dump(self):
            raise ValueError("private getter")

    configure(
        capture_content=True,
        event_rules={
            "tools": {
                "lookup": ToolRule(
                    "lookup_done",
                    properties=lambda a, r: {
                        "input": a,
                        "output": r,
                        "custom": Value() if site == "custom_properties" else "ok",
                    },
                )
            }
        },
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(
        tool_call_ids=["t"], tool_names=["lookup"], tool_args=[Value() if site == "arguments" else {}]
    )
    interaction.record_tool_result("t", result=Value() if site == "result" else "ok", error=False)
    interaction.end()
    print("tool events", analytics.names())
    assert len(analytics.named("lookup_done")) == 1


@pytest.mark.parametrize("spans", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_google_code_execution_content(analytics, spans, mixed):
    from rudderstack.ai.google_genai import wrap_google_genai
    from test_google_genai import as_json, client, reply

    configure(capture_content=True, emit_llm_calls=True, emit_spans=spans, tool_breakdown=True, redact=False)
    analytics.server.script(
        "google.generate",
        as_json(
            reply(
                [
                    {"executableCode": {"language": "PYTHON", "code": "print(1)"}},
                    *([{"functionCall": {"name": "lookup", "args": {}}}] if mixed else []),
                ],
                {"promptTokenCount": 3, "candidatesTokenCount": 2},
            )
        ),
    )
    raw = client(analytics.server)
    wrapped = wrap_google_genai(raw)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    try:
        with interaction.activate():
            wrapped.models.generate_content(model="gemini-2.5-flash", contents="hi")
        interaction.end()
        props = analytics.one("ai_llm_response_received")["properties"]
        print(
            "code execution content",
            props.get("output_tool_calls"),
            "tool count",
            analytics.one("ai_response_received")["properties"]["tool_call_count"],
        )
        assert props.get("output_tool_calls") == [
            {"name": "code_execution"},
            *([{"name": "lookup", "arguments": {}}] if mixed else []),
        ]
        if spans:
            from test_emit_spans import attrs

            output = attrs(analytics.one("ai_otel_span"))["gen_ai.output.messages"]
            names = [p["name"] for m in output for p in m["parts"] if p["type"] == "tool_call"]
            assert names == ["code_execution", *(["lookup"] if mixed else [])]
    finally:
        raw.close()


@pytest.mark.parametrize("spans", [False, True])
def test_call_slot_does_not_retain_original_response(analytics, spans):
    from rudderstack.ai.openai import _record_chat_completion

    configure(capture_content=True, emit_llm_calls=True, emit_spans=spans, redact=False)

    class Message:
        content = "visible"

        def model_dump(self, **kwargs):
            return {"content": "visible"}

    interaction = start_interaction(user_id="u", emit_prompt=False)
    message = Message()
    ref = weakref.ref(message)
    response = SimpleNamespace(id="r", model="m", choices=[SimpleNamespace(message=message)], usage=None)
    _record_chat_completion("openai")(interaction, response, "m")
    del message, response
    gc.collect()
    print(
        "call response retained",
        ref() is not None,
        "slot answer type",
        type(interaction._calls[0].answer_text).__name__,
    )
    assert ref() is None


def test_json_restore_fixture_actually_roundtrips_snapshot(analytics, monkeypatch):
    import copy

    from test_serializer_capture import FIXTURE, exercise_fixture

    case = copy.deepcopy(next(c for c in FIXTURE["cases"] if c["id"] == "L3-pause-json-restore"))
    case["expect"]["decoded"]["after_resume"] = None
    original_dumps = json.dumps
    snapshots_dumped = []

    def dumps(value, *args, **kwargs):
        if isinstance(value, dict) and "paused_at" in value:
            snapshots_dumped.append(value)
        return original_dumps(value, *args, **kwargs)

    monkeypatch.setattr(json, "dumps", dumps)
    exercise_fixture(case, analytics, monkeypatch)
    print("JSON restore fixture serialized snapshots", len(snapshots_dumped))
    assert snapshots_dumped


@pytest.mark.parametrize("site", ["arguments", "result"])
def test_dspy_callbacks_do_not_expose_serializer_hidden_leaves(analytics, site):
    from pydantic import BaseModel

    from rudderstack.ai.dspy import _Tools

    class Value(BaseModel):
        secret: str = "DSPY_HIDDEN_CANARY"

        def model_dump(self, **kwargs):
            return {"public": "visible"}

    seen = []

    def properties(a, r):
        value = a if site == "arguments" else r
        seen.append(value)
        return {"copied": value.get("secret")}

    configure(
        capture_content=True,
        redact=False,
        event_rules={"tools": {"lookup": ToolRule("lookup_done", properties=properties)}},
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    tools = _Tools()
    with interaction.activate():
        tools.start("t", SimpleNamespace(name="lookup"), {"kwargs": Value() if site == "arguments" else {}})
        tools.end("t", Value() if site == "result" else {}, None)
    interaction.end()
    print("DSPy callback", seen, "event copied", analytics.one("lookup_done")["properties"].get("copied"))
    assert "DSPY_HIDDEN_CANARY" not in json.dumps(analytics.events)


@pytest.mark.parametrize("mode", ["throw", "null", "scalar", "list"])
def test_failed_custom_property_root_keeps_tool_event(analytics, mode):
    configure(
        capture_content=True,
        event_rules={
            "tools": {"lookup": ToolRule("lookup_done", properties=lambda a, r: BrokenProperties(mode))}
        },
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[{}])
    interaction.record_tool_result("t", result="ok", error=False)
    interaction.end()
    print("custom root", mode, "tool events", len(analytics.named("lookup_done")))
    assert len(analytics.named("lookup_done")) == 1


@pytest.mark.parametrize("mode", ["throw", "null", "scalar", "list"])
async def test_failed_custom_property_root_keeps_mcp_event(local_analytics, mode):
    from rudderstack.ai.mcp import wrap_mcp_server
    from test_mcp_error_message import build, connect

    configure(capture_content=True, redact=False)
    server = build("lowlevel", "success")
    wrap_mcp_server(
        server,
        analytics=local_analytics.client,
        event_rules={
            "tools": {"lookup": ToolRule("lookup_done", properties=lambda a, r: BrokenProperties(mode))}
        },
    )
    async with connect(server, "legacy") as client:
        received = await client.call_tool("lookup", {})
    print(
        "custom root",
        mode,
        "MCP events",
        len(local_analytics.named("lookup_done")),
        "client text",
        received.content[0].text,
    )
    assert len(local_analytics.named("lookup_done")) == 1


@pytest.mark.parametrize("field", ["input_messages", "output_text", "output_tool_calls"])
def test_root_serializer_failure_emits_schema_valid_call(analytics, field):
    from conftest import conformance_errors

    class Value:
        def model_dump(self, **kwargs):
            raise ValueError("serializer failed")

    configure(capture_content=True, emit_llm_calls=True)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_call(provider="openai", model="m", **{field: Value()})
    interaction.end()
    event = analytics.one("ai_llm_response_received")
    errors = conformance_errors(event)
    # Keep this assertion as the single failure, instead of duplicating it in fixture teardown.
    analytics.invalid = list
    print(
        "schema field",
        field,
        "present",
        field in event["properties"],
        "value",
        event["properties"].get(field),
        "errors",
        errors,
    )
    assert not errors


async def test_mcp_write_backpressure_does_not_inflate_tool_duration(local_analytics, monkeypatch):
    pytest.importorskip("mcp.shared.jsonrpc_dispatcher", reason="needs mcp 2.x")
    from mcp.shared.jsonrpc_dispatcher import JSONRPCDispatcher
    from mcp_types import JSONRPCResponse

    from rudderstack.ai import mcp as m
    from test_mcp_error_message import build

    now = [1000.0]
    monkeypatch.setattr(m, "_now", lambda: now[0])
    configure(capture_content=True, redact=False)
    server = build("lowlevel", "success")
    m.wrap_mcp_server(server, analytics=local_analytics.client)
    mw = m._installed(server)
    req = await mw._request(
        SimpleNamespace(
            method="tools/call",
            request_id=1,
            params={"name": "lookup", "arguments": {}},
            session=None,
            request=None,
            protocol_version="2025-11-25",
        )
    )
    req.interaction_key = "timing-scope"

    class Stream:
        async def send(self, message):
            await asyncio.sleep(0)
            now[0] += 0.5

    writer = SimpleNamespace(_write_stream=Stream())
    capture = m._ResponseCapture(1, "tools/call", writer=writer, claimed=True)
    token = m._response.set(capture)
    try:

        async def next_call(ctx):
            now[0] += 0.010
            return {"content": [{"type": "text", "text": "visible"}]}

        result = await mw._tools_call(None, next_call, req)
        await JSONRPCDispatcher._write(writer, JSONRPCResponse(jsonrpc="2.0", id=1, result=result))
    finally:
        capture.flush()
        m._response.reset(token)
    duration = local_analytics.one("mcp_tool_called")["properties"]["duration_ms"]
    now[0] += 0.1
    req2 = await mw._request(
        SimpleNamespace(
            method="tools/call",
            request_id=2,
            params={"name": "lookup", "arguments": {}},
            session=None,
            request=None,
            protocol_version="2025-11-25",
        )
    )
    req2.identity = req.identity
    req2.interaction_key = req.interaction_key
    gap = mw._position(req2, "lookup", {}).ms_since_previous_call
    print("MCP duration with 10ms handler and 500ms write", duration, "next-call gap after 100ms", gap)
    assert duration == 10
    assert gap == 600


def test_async_stream_fixture_really_uses_async_lifecycle(analytics, monkeypatch):
    import copy

    from rudderstack.ai import openai as adapter
    from test_serializer_capture import FIXTURE, exercise_fixture

    case = copy.deepcopy(
        next(c for c in FIXTURE["cases"] if c["id"] == "P1-request-message-spans-false-async-stream")
    )
    original = adapter._record_chat_completion
    loops = []

    def factory(*args, **kwargs):
        recorder = original(*args, **kwargs)

        def record(*args, **kwargs):
            try:
                asyncio.get_running_loop()
                loops.append(True)
            except RuntimeError:
                loops.append(False)
            return recorder(*args, **kwargs)

        return record

    monkeypatch.setattr(adapter, "_record_chat_completion", factory)
    exercise_fixture(case, analytics, monkeypatch)
    print("async stream fixture recorder ran in async loop", loops)
    assert loops == [True]


@pytest.mark.parametrize(
    "case_id", ["L1-late-openai-chat-dict-tool-choice-async", "M2-mutate-between-reports-spans-true"]
)
@pytest.mark.parametrize("expectation", ["decoded", "event_counts"])
def test_fixture_rejects_wrong_expectations(analytics, monkeypatch, case_id, expectation):
    from test_serializer_capture import FIXTURE, exercise_fixture

    case = copy.deepcopy(next(c for c in FIXTURE["cases"] if c["id"] == case_id))
    if expectation == "decoded":
        case["expect"]["decoded"] = dict.fromkeys(case["expect"]["decoded"], "IMPOSSIBLE_EXPECTATION")
    else:
        case["expect"]["event_counts"] = {"ai_llm_response_received": 999, "ai_otel_span": 999}
    with pytest.raises(AssertionError):
        exercise_fixture(case, analytics, monkeypatch)


@pytest.mark.parametrize(
    "adapter",
    ["openai_chat", "openai_responses", "anthropic", "bedrock", "google", "litellm", "langchain", "agents"],
)
@pytest.mark.parametrize("store", [False, True])
def test_projected_answer_siblings_release_response(analytics, adapter, store):
    from rudderstack.ai._call_content import Projection

    configure(capture_content=True, emit_llm_calls=store, emit_spans=False, redact=False)

    class Response:
        def model_dump(self, **kw):
            return {"text": "visible"}

    value = Response()
    ref = weakref.ref(value)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_call(provider=adapter, model="m", output_text=Projection(value, lambda v: v["text"]))
    assert interaction._calls[0].answer_text == "visible"
    del value
    gc.collect()
    assert ref() is None
    interaction.end()


@pytest.mark.parametrize("site", ["arguments", "result", "custom_properties"])
@pytest.mark.parametrize("accessor", ["model_dump", "__fields__", "dict", "slot"])
def test_accessor_siblings_isolate_null(analytics, site, accessor):
    from rudderstack.ai._call_content import capture_value

    class Meta(type):
        @property
        def __fields__(cls):
            if accessor == "__fields__":
                raise ValueError("legacy lookup")
            return {} if accessor == "dict" else None

    class Value(metaclass=Meta):
        __slots__ = ("private",)

        def __init__(self):
            self.private = "hidden"

        def __getattribute__(self, name):
            if name == accessor or (accessor == "slot" and name == "private"):
                raise ValueError("lookup failed")
            return object.__getattribute__(self, name)

    value = Value()
    assert capture_value({"broken": value, "public": "ok"}) == {"broken": None, "public": "ok"}
    configure(
        capture_content=True,
        redact=False,
        event_rules={
            "tools": {
                "lookup": ToolRule(
                    "lookup_done",
                    properties=lambda a, r: {
                        "input": a,
                        "output": r,
                        "custom": value if site == "custom_properties" else "ok",
                    },
                )
            }
        },
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(
        tool_call_ids=["t"], tool_names=["lookup"], tool_args=[value if site == "arguments" else {}]
    )
    interaction.record_tool_result("t", result=value if site == "result" else "ok", error=False)
    interaction.end()
    props = analytics.one("lookup_done")["properties"]
    key = {"arguments": "input", "result": "output", "custom_properties": "custom"}[site]
    assert props[key] is None
    assert analytics.one("ai_response_received")["properties"]["tool_call_count"] == 1


@pytest.mark.parametrize("site", ["arguments", "result"])
def test_dspy_nested_public_callback_fields(analytics, site):
    from pydantic import BaseModel, Field

    from rudderstack.ai.dspy import _Tools

    class Child(BaseModel):
        secret: str = Field(default="DSPY_HIDDEN_CANARY", exclude=True)
        public: str = "visible"

    class Parent(BaseModel):
        child: Child

    value = Parent(child=Child())
    seen = []

    def properties(a, r):
        selected = a if site == "arguments" else r
        seen.append(selected)
        return {"copied": selected["child"].get("secret")}

    configure(
        capture_content=True,
        redact=False,
        event_rules={"tools": {"lookup": ToolRule("lookup_done", properties=properties)}},
    )
    tools = _Tools()
    interaction = start_interaction(user_id="u", emit_prompt=False)
    with interaction.activate():
        tools.start("t", SimpleNamespace(name="lookup"), {"kwargs": value if site == "arguments" else {}})
        tools.end("t", value if site == "result" else {}, None)
    interaction.end()
    assert seen == [{"child": {"public": "visible"}}]
    assert "DSPY_HIDDEN_CANARY" not in json.dumps(analytics.events)


@pytest.mark.parametrize("spans", [False, True])
@pytest.mark.parametrize("field", ["input_messages", "output_text", "output_tool_calls"])
def test_span_derived_failure_emits_valid_schema(analytics, spans, field):
    from conftest import conformance_errors

    configure(capture_content=True, emit_llm_calls=True, emit_spans=spans)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_span_call(
        provider="openai", model="m", started_ns=1, ended_ns=2, **{field: BrokenProperties("throw")}
    )
    interaction.end()
    event = analytics.one("ai_llm_response_received")
    analytics.invalid = list
    assert field not in event["properties"]
    assert not conformance_errors(event)


@pytest.mark.parametrize("site", ["system", "history", "parts"])
@pytest.mark.parametrize("stream", [False, True])
def test_google_request_siblings_detach_at_handoff(analytics, site, stream):
    from rudderstack.ai._core import call_details
    from rudderstack.ai.google_genai import _note_input

    configure(capture_content=True, emit_llm_calls=True, redact=False)

    class Part:
        def model_dump(self, **kw):
            return {"text": "BEFORE"}

    value = Part()
    ref = weakref.ref(value)
    kwargs = {"contents": [{"text": "new"}], "stream": stream}
    chat = None
    if site == "system":
        kwargs["config"] = {"system_instruction": value}
    elif site == "history":
        chat = SimpleNamespace(get_history=lambda _value=value, **kw: [{"role": "user", "parts": [_value]}])
    else:
        kwargs["contents"] = [value]
    interaction = start_interaction(user_id="u", emit_prompt=False)
    details = {}
    with call_details(details):
        _note_input(interaction, kwargs, chat)
    del value, chat, kwargs
    gc.collect()
    assert ref() is None
    assert "BEFORE" in json.dumps(details["input_messages"])


@pytest.mark.parametrize("adapter", ["openai_chat", "openai_responses", "anthropic", "bedrock", "litellm"])
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("stream", [False, True])
def test_request_adapter_siblings_snapshot_before_provider(analytics, adapter, mode, stream):
    from rudderstack.ai import anthropic, bedrock, openai
    from rudderstack.ai._intercept import request_input
    from test_serializer_capture import invoke_provider_fixture

    configure(capture_content=True, emit_llm_calls=True, redact=False)
    if adapter == "openai_responses":
        build = openai._responses_input_messages
        request = {"instructions": "SYSTEM_BEFORE", "input": [{"role": "user", "content": "BEFORE"}]}
    elif adapter == "anthropic":
        build = anthropic._input_messages
        request = {"system": "SYSTEM_BEFORE", "messages": [{"role": "user", "content": "BEFORE"}]}
    elif adapter == "bedrock":
        build = bedrock._input_messages
        request = {
            "system": [{"text": "SYSTEM_BEFORE"}],
            "messages": [{"role": "user", "content": [{"text": "BEFORE"}]}],
        }
    else:
        build = openai._chat_input_messages
        request = {"messages": [{"role": "user", "content": "BEFORE"}]}
    interaction = start_interaction(user_id="u", emit_prompt=False)

    def record(i, r, m, started, kwargs):
        # Provider's request objects were changed after the handoff.
        for value in request.values():
            if isinstance(value, list):
                value.clear()
        i.record_call(provider="openai", model="m", input_messages=request_input(i, build, kwargs))

    invoke_provider_fixture(interaction, record, {}, request, {"mode": mode, "stream": stream}, build)
    interaction.end()
    sent = analytics.one("ai_llm_response_received")["properties"]["input_messages"]
    texts = [part.get("content") for message in sent for part in message["parts"]]
    assert "BEFORE" in texts


@pytest.mark.parametrize("adapter", ["python_mcp_v1", "python_mcp_v2", "http"])
@pytest.mark.parametrize("slow_serializer", [False, True])
def test_mcp_timing_siblings_freeze_completion(analytics, monkeypatch, adapter, slow_serializer):
    from rudderstack.ai import mcp as m
    from test_serializer_capture import exercise_mcp

    now = [1000.0]
    monkeypatch.setattr(m, "_now", lambda: now[0])
    captured = []
    original = m._Middleware._capture_tool_done

    def done(self, req, call, result, **kw):
        captured.append(kw.get("completed", m._now()))
        return original(self, req, call, result, **kw)

    monkeypatch.setattr(m._Middleware, "_capture_tool_done", done)

    class Result:
        def model_dump(self, **kw):
            if slow_serializer:
                now[0] += 0.5
            return {"public": "visible"}

    def before_write():
        now[0] += 0.5

    asyncio.run(exercise_mcp(Result(), analytics, monkeypatch, before_write=before_write, adapter=adapter))
    assert captured == [1000.0]


@pytest.mark.parametrize("pause_on_error", [False, True])
def test_folded_projected_span_publishes_detached_answer(analytics, pause_on_error):
    from rudderstack.ai._call_content import Projection

    configure(capture_content=True, limits={"max_calls_per_interaction": 1}, redact=False)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    if pause_on_error:
        configure(on_error=lambda error, info: interaction.pause())
    interaction.record_span_call(provider="openai", model="m", started_ns=1, ended_ns=2, output_text="one")

    class Response:
        def model_dump(self, **kw):
            return {"text": "two"}

    value = Response()
    ref = weakref.ref(value)
    interaction.record_span_call(
        provider="openai",
        model="m",
        started_ns=3,
        ended_ns=4,
        output_text=Projection(value, lambda response: response["text"]),
    )
    del value
    gc.collect()
    assert ref() is None
    if not pause_on_error:
        interaction.end()
    assert analytics.one("ai_response_received")["properties"]["response_text"] == "two"


@pytest.mark.parametrize(
    "adapter",
    ["openai_chat", "openai_responses", "anthropic", "bedrock", "google", "litellm", "langchain", "agents"],
)
def test_actual_projected_answer_adapter_releases_response(analytics, adapter):
    from rudderstack.ai import anthropic, bedrock, google_genai, langchain, litellm, openai, openai_agents

    configure(capture_content=True, emit_llm_calls=True, redact=False)
    interaction = start_interaction(user_id="u", emit_prompt=False)

    class Response:
        def __init__(self, **fields):
            self.__dict__.update(fields)

        def model_dump(self, **kw):
            return dict(vars(self))

    value = Response(content="visible")
    response = SimpleNamespace(model="m", choices=[SimpleNamespace(message=value)], usage=None)
    if adapter == "openai_chat":
        openai._record_chat_completion("openai")(interaction, response, "m")
    elif adapter == "litellm":
        litellm._record(interaction, response, "m", 1)
    elif adapter in {"openai_responses", "agents"}:
        value = Response(
            model="m", output=[{"type": "message", "content": [{"type": "output_text", "text": "visible"}]}]
        )
        response = value
        if adapter == "openai_responses":
            openai._record_response("openai")(interaction, response, "m")
        else:
            openai_agents.RudderStackRunHooks(interaction)._record_response(
                SimpleNamespace(name="a", model="m"), response
            )
    elif adapter == "anthropic":
        value = Response(model="m", content=[{"type": "text", "text": "visible"}])
        response = value
        anthropic._record_message("anthropic")(interaction, response, "m")
    elif adapter == "bedrock":
        value = Response(text="visible")
        response = {"output": {"message": {"content": [value]}}}
        bedrock._record_response(interaction, response, "m", 1)
    elif adapter == "google":
        value = Response(
            model_version="m", candidates=[{"content": {"role": "model", "parts": [{"text": "visible"}]}}]
        )
        response = value
        google_genai._record_response("gcp.gemini")(interaction, response, "m", 1)
    else:
        value = Response(text="visible", message=SimpleNamespace())
        response = SimpleNamespace(generations=[[value]], llm_output={})
        info = SimpleNamespace(
            interaction=interaction,
            provider="openai",
            model="m",
            agent_name=None,
            started_ns=1,
            first_token_ns=None,
            content=SimpleNamespace(input=None),
        )
        langchain.RudderStackCallbackHandler._record_llm_result(None, info, response)
    ref = weakref.ref(value)
    assert interaction._calls[0].answer_text == "visible"
    del value, response
    gc.collect()
    assert ref() is None
    interaction.end()
