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

    async def wait(holder, deadline):
        try:
            while not armed:
                await anyio.lowlevel.checkpoint()
            await original_wait(holder, time.monotonic() + 0.03)
        finally:
            holder.settle()

    monkeypatch.setattr(rmcp._ResponseHolder, "wait", wait)
    original_flush = rmcp._ResponseCapture.flush

    def delayed_write(capture, response=None):
        if not armed:
            if response is not None:
                responses[id(capture)] = response
            return
        original_flush(capture, response)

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
            captures[0].flush(None if state == "failed_write" else responses[id(captures[0])])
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
        capture.flush(responses.get(id(capture)))
        rmcp._drain_held_captures()
        assert attempts == before
        assert capture.closed and not capture.pending and not capture.emitting
        assert (
            capture.holder is capture.context is capture.props is capture.writer is capture.response is None
        )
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
    with pytest.raises(failure) as caught:
        capture.settle(response)
    assert caught.value is first
    expected = ([event] if source == "redactor" else []) + (["lookup_failed"] if request_index == 0 else [])
    if not later_failure:
        expected.append("later_event")
    assert sent == expected
    assert attempts.count(event) == attempts.count("later_event") == 1
    assert capture.closed and not capture.pending and not capture.emitting and capture.holder is None
    capture.settle(response)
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
async def test_handler_flush_without_hold(
    local_analytics, monkeypatch, method, params, event, capture_content, outcome
):
    import mcp.server.stdio as stdio

    registrations, flushed = [], []

    def unexpected(*args, **kwargs):
        pytest.fail("uncaptured failure or success started a hold")

    if hasattr(rmcp._ResponseCapture, "start_hold"):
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
                assert getattr(capture, "holder", None) is None
                assert not getattr(rmcp, "_held_captures", ())
                assert not getattr(rmcp, "_hold_tasks", ())
                assert rudderstack.ai.flush()
                flushed.append(len(local_analytics.named(event)))
                assert flushed == [1]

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
    assert flushed == [1]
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
            await original_wait(holder, time.monotonic() + 0.03)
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
