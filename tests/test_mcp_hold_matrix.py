"""SDK-6938 hand-back state table (handback-state-table.md), using real wrapped requests.
R1: send E1/E2/E3 exactly once in order, including late settlement. R2: report failed
sends without app exceptions. R3: retain the failed head and its tail while the owning
loop is open, retrying on restart or another drain. R4: drop failed sends only after
close or without an owning loop. R5: the deadline prefers the live request loop/token,
otherwise the timer drains. R6: release timers, captures and queues after drain/close.
Each queued event retains its own context; BaseException escapes only its drainer.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import gc
import importlib
import threading
import weakref
from dataclasses import dataclass

import anyio
import pytest

import rudderstack.ai
from rudderstack.ai import mcp as rmcp
from test_mcp_error_message import REQUESTS, V1, Error, build, connect


@dataclass(frozen=True)
class Case:
    state: str
    emitter: str
    client: str
    timing: str
    after: str
    request: int = 0
    transition: str = "normal"

    @property
    def id(self):
        return (
            f"{self.state}-{self.emitter}-{self.client}-{self.timing}"
            f"-{REQUESTS[self.request][0]}-{self.transition}"
        )


# Explicit outcome rows: expand only meaningful emitter/timing combinations.
# 'held' is observable until close; 'drop' requires reported failed attempts.
# W emits E3 after the deadline when L is unavailable, exercising a second drainer.
# A worker with its own loop can send E3 even when E1/E2 were dropped at close.
ROWS = [
    ("running", "pre", ("loop",), "loop", "loop"),
    ("running", "at", ("loop", "timer", "worker", "worker_loop"), "loop", "loop"),
    ("running", "post", ("loop", "timer", "worker", "worker_loop"), "loop", "loop"),
    ("stopped_never_restarted", "at", ("timer", "worker", "worker_loop"), "timer", "held"),
    ("stopped_then_restarted", "at", ("loop", "timer", "worker", "worker_loop"), "timer", "loop"),
    ("stopped_then_closed", "at", ("timer", "worker", "worker_loop"), "timer", "drop"),
    ("closed_before_deadline", "at", ("timer", "worker", "worker_loop"), "timer", "drop"),
    ("no_loop", "pre", ("worker", "worker_loop"), "caller", "drop"),
    ("no_loop", "at", ("timer", "worker", "worker_loop"), "timer", "drop"),
    ("no_loop", "post", ("timer", "worker", "worker_loop"), "timer", "drop"),
    ("trio", "pre", ("loop",), "loop", "loop"),
    ("trio", "at", ("loop", "timer", "worker", "worker_loop"), "loop", "loop"),
    ("trio", "post", ("loop", "timer", "worker", "worker_loop"), "loop", "loop"),
    ("trio_closed", "at", ("timer", "worker", "worker_loop"), "timer", "drop"),
]
CASES = []
for state, timing, emitters, default, bound in ROWS:
    for emitter in emitters:
        for client in ("D", "B"):
            outcome = default if client == "D" else bound
            if state.startswith("stopped") and emitter == "worker_loop" and client == "B":
                outcome = "worker_loop"
            if state == "no_loop" and timing == "pre" and emitter == "worker_loop":
                outcome = "caller"
            if (
                state in ("closed_before_deadline", "trio_closed", "no_loop")
                and timing != "pre"
                and emitter == "worker_loop"
                and client == "B"
            ):
                outcome = "tail_worker_loop"
            CASES.append(Case(state, emitter, client, timing, outcome))
# Cheap parity cells use real resource/prompt handlers, with no fictitious E2.
for request in (1, 2):
    for state, timing, emitter, client, outcome in [
        ("running", "pre", "loop", "D", "loop"),
        ("running", "at", "timer", "B", "loop"),
        ("stopped_then_restarted", "at", "worker", "B", "loop"),
        ("closed_before_deadline", "at", "timer", "B", "drop"),
        ("no_loop", "pre", "worker", "D", "caller"),
        ("trio", "at", "timer", "B", "loop"),
    ]:
        CASES.append(Case(state, emitter, client, timing, outcome, request))
# Transition rows belong to the same parametrized test, not separate smoke tests.
for transition in ("handoff_close", "handoff_worker_restart", "busy_many", "analytics_base", "redactor_base"):
    CASES.append(Case("running", "loop", "B", "at", "loop", transition=transition))

CASES.append(Case("trio", "loop", "B", "at", "loop", transition="busy_many"))


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_hold_matrix(local_analytics, monkeypatch, case):
    trio = pytest.importorskip("trio") if case.state.startswith("trio") else None
    method, params, event = REQUESTS[case.request]
    correlation = contextvars.ContextVar("matrix_event_context", default="outside")
    sent, attempts, errors, captures, contexts, timers = [], [], [], [], [], []
    gate, timeout_done, handed_back = threading.Event(), threading.Event(), threading.Event()
    retry_queued = threading.Event()
    capture_order = []
    armed = False
    original_flush = rmcp._ResponseCapture.flush
    original_timer = threading.Timer
    responses = {}
    loop = asyncio.new_event_loop()
    main_thread = threading.current_thread()
    workers = []
    settled = False

    rudderstack.ai.configure(on_error=lambda exc, info: errors.append(type(exc)))
    monkeypatch.setattr(rmcp, "_RESPONSE_TIMEOUT", 0.01)

    class Deadline(original_timer):
        def __init__(self, interval, function, args=(), kwargs=None):
            def fire():
                assert gate.wait(2)
                if not self.finished.is_set():
                    try:
                        function(*args, **(kwargs or {}))
                    finally:
                        timeout_done.set()

            super().__init__(interval, fire)
            timers.append(self)

    monkeypatch.setattr(threading, "Timer", Deadline)

    def flush(capture, response=None, **kwargs):
        # Delay only the transport's settlement, not request execution or the timer.
        if not armed:
            if response is not None:
                responses[id(capture)] = response
            return None
        return original_flush(capture, response, **kwargs)

    monkeypatch.setattr(rmcp._ResponseCapture, "flush", flush)

    class Client:
        def track(self, **kwargs):
            name = kwargs["event"]
            if name not in (event, "lookup_failed", "later_event"):
                return local_analytics.client.track(**kwargs)
            attempts.append((name, threading.current_thread(), correlation.get()))
            if case.client == "B":
                if trio is not None and threading.current_thread() is main_thread:
                    trio.lowlevel.current_trio_token()
                else:
                    asyncio.get_running_loop()
            if case.transition == "analytics_base" and name == event:
                raise KeyboardInterrupt("analytics interrupted")
            capture_order.append(id(rmcp._response.get()))
            sent.append(
                (
                    name,
                    threading.current_thread(),
                    correlation.get(),
                    settled,
                    kwargs["properties"].get("error_message"),
                )
            )
            return local_analytics.client.track(**kwargs)

    server = build("lowlevel", "rpc")
    rmcp.wrap_mcp_server(
        server, analytics=Client(), capture_content=True, event_rules={"tools": {"lookup": "lookup_failed"}}
    )
    middleware = (
        importlib.import_module("rudderstack.ai._mcp_v1").installed(server) if V1 else rmcp._installed(server)
    )
    original_send = middleware._send

    def worker(function, own_loop=False):
        ctx = contextvars.copy_context()
        failures = []

        async def run():
            function()

        def invoke():
            try:
                ctx.run(asyncio.run, run()) if own_loop else ctx.run(function)
            except BaseException as exc:
                failures.append(exc)

        thread = threading.Thread(target=invoke, name="matrix-worker-loop" if own_loop else "matrix-worker")
        workers.append(thread)
        thread.start()
        thread.join(2)
        assert not thread.is_alive()
        assert not failures, failures  # R2: nothing escapes into the worker app.
        return thread

    def send(name, *args, **kwargs):
        token = correlation.set(name)
        try:
            if name == event:
                capture = rmcp._response.get()
                assert capture is not None
                captures.append(capture)
                contexts.append(contextvars.copy_context())
            if case.state == "no_loop" and not armed:
                worker(lambda: original_send(name, *args, **kwargs))
            else:
                original_send(name, *args, **kwargs)
        finally:
            correlation.reset(token)

    monkeypatch.setattr(middleware, "_send", send)

    def later():
        token = rmcp._response.set(captures[-1])
        try:
            middleware._send("later_event", None, {})
        finally:
            rmcp._response.reset(token)

    def emit_later():
        if case.emitter.startswith("worker"):
            worker(later, case.emitter == "worker_loop")
        else:
            later()

    async def request():
        async with connect(server, "legacy") as client:
            with contextlib.suppress(Error):
                await getattr(client, method)(**params)

    async def start():
        nonlocal armed, settled
        count = 12 if case.transition == "busy_many" else 1
        async with anyio.create_task_group() as tasks:
            for _ in range(count):
                tasks.start_soon(request)
        assert len(captures) == count
        assert not sent
        late_worker = (
            case.state.startswith("stopped")
            or (case.state in ("closed_before_deadline", "trio_closed", "no_loop") and case.timing != "pre")
        ) and case.emitter.startswith("worker")
        if not late_worker:
            emit_later()
        armed = True
        if case.timing == "pre" or case.transition.endswith("_base"):
            settled = True
            if case.transition == "redactor_base":

                def redact(text):
                    later()
                    raise KeyboardInterrupt("redactor interrupted")

                rudderstack.ai.configure(redact=redact)

            def settle():
                captures[0].flush(responses[id(captures[0])])

            if case.transition.endswith("_base"):
                with pytest.raises(KeyboardInterrupt):
                    settle()
                assert not captures[0].pending and not captures[0].draining
                rudderstack.ai.configure(redact=True)
            elif case.state == "no_loop":
                worker(settle, case.emitter == "worker_loop")
            else:
                settle()
            gate.set()
        elif case.state in ("running", "trio") and case.transition not in (
            "handoff_close",
            "handoff_worker_restart",
        ):
            gate.set()
            if case.transition == "busy_many":
                # Beyond the fallback polling interval: R5 must still wait for L.
                threading.Event().wait(0.65)
                assert not sent
                assert all(timer.is_alive() for timer in timers)
            await anyio.sleep(0.04)
            assert len(sent) == count * (2 if case.request == 0 else 1) + 1
            if case.timing == "post":
                before = list(sent)
                settled = True
                captures[0].flush(responses[id(captures[0])])
                assert sent == before

    schedule = loop.call_soon_threadsafe

    def handback(*args, **kwargs):
        result = schedule(*args, **kwargs)
        handed_back.set()
        if captures and captures[0].closed:
            retry_queued.set()
        return result

    monkeypatch.setattr(loop, "call_soon_threadsafe", handback)
    capture_refs = []
    try:
        if trio is not None:
            anyio.run(start, backend="trio")
        else:
            loop.run_until_complete(start())
        capture = captures[0]
        capture_refs = [weakref.ref(held) for held in captures]
        if not gate.is_set():
            if case.state == "closed_before_deadline":
                loop.close()
            if case.transition.startswith("handoff_"):

                def block():
                    gate.set()
                    assert handed_back.wait(1)
                    loop.stop()

                loop.call_soon(block)
                loop.run_forever()
            else:
                gate.set()
            if case.client == "B" and (
                case.state.startswith("stopped") or case.transition.startswith("handoff_")
            ):
                assert handed_back.wait(1)
                if case.transition.startswith("handoff_"):
                    assert retry_queued.wait(1)
                assert not sent
                assert len(capture.pending) == (2 if case.request == 0 else 1) + (
                    0 if case.emitter.startswith("worker") else 1
                )
                assert not capture.draining
            else:
                assert timeout_done.wait(1)
            if (
                case.state.startswith("stopped")
                or case.state in ("closed_before_deadline", "trio_closed", "no_loop")
            ) and case.emitter.startswith("worker"):
                emit_later()
                if case.state.startswith("stopped") and case.client == "B" and case.emitter == "worker":
                    assert not sent  # R3: W may not drop the failed head or overtake it.
                    assert len(capture.pending) == (3 if case.request == 0 else 2)
            if case.state == "stopped_then_restarted" or case.transition == "handoff_worker_restart":
                if case.transition == "handoff_worker_restart":
                    worker(capture._drain_queued)
                    assert not sent and len(capture.pending) == 3
                loop.run_until_complete(asyncio.sleep(0.01))
            if (
                case.state in ("stopped_then_closed", "stopped_never_restarted")
                or case.transition == "handoff_close"
            ):
                if case.state == "stopped_never_restarted" and case.after == "held":
                    assert capture.pending and timers[0].is_alive()
                loop.close()
            for timer in timers:
                timer.join(1)
                assert not timer.is_alive()
        if case.timing == "post":
            before = list(sent)
            settled = True
            capture.flush(responses[id(capture)])
            assert sent == before
        expected = [event] + (["lookup_failed"] if case.request == 0 else []) + ["later_event"]
        if case.after == "tail_worker_loop":
            expected = ["later_event"]
        elif case.transition == "analytics_base":
            expected.remove(event)
        elif case.transition == "redactor_base":
            expected.append("later_event")
        elif case.transition == "handoff_close" or case.after in ("held", "drop"):
            expected = []
        if case.transition == "busy_many":
            for held in captures:
                names = [
                    entry[0] for entry, owner in zip(sent, capture_order, strict=True) if owner == id(held)
                ]
                assert names == [event, "lookup_failed"] + (["later_event"] if held is captures[-1] else [])
        else:
            assert [item[0] for item in sent] == expected  # R1
        assert all(name == ctx for name, _, ctx, _, _ in sent)
        assert all(name == ctx for name, _, ctx in attempts)
        if not expected and case.transition != "busy_many":
            assert [name for name, _, _ in attempts][
                -len([event] + (["lookup_failed"] if case.request == 0 else []) + ["later_event"]) :
            ] == [event] + (["lookup_failed"] if case.request == 0 else []) + ["later_event"]
        if expected and not case.transition.endswith("_base"):
            if case.after == "loop":
                assert all(thread is main_thread for _, thread, *_ in sent)
            elif case.after == "timer":
                prefix = (
                    (2 if case.request == 0 else 1)
                    if case.emitter.startswith("worker") and case.state not in ("running", "trio")
                    else len(sent)
                )
                assert all(thread in timers for _, thread, *_ in sent[:prefix])
                if prefix < len(sent):
                    assert sent[-1][1] in workers
            elif case.after in ("worker_loop", "tail_worker_loop"):
                assert all(thread.name == "matrix-worker-loop" for _, thread, *_ in sent)
            elif case.after == "caller":
                assert all(thread in workers for _, thread, *_ in sent)
            assert all(was_settled == (case.timing == "pre") for _, _, _, was_settled, _ in sent)
            assert bool(sent[0][4]) == (case.timing == "pre")
        if case.client == "B" and (
            case.after in ("held", "drop", "worker_loop", "tail_worker_loop")
            or case.state.startswith("stopped")
        ):
            assert errors
        for timer in timers:
            timer.join(1)
            assert not timer.is_alive()
        for item in captures:
            assert item.closed and not item.pending and not item.draining
            assert (
                item.timer is item.release is item.props is item.response is item.writer is None
                and getattr(item, "retry", None) is None
            )
    finally:
        armed = True
        gate.set()
        if not loop.is_closed():
            loop.close()
        for item in captures:
            original_flush(item)
        for timer in timers:
            timer.join(1)
        contexts.clear()
        captures.clear()
        responses.clear()
    capture = item = held = None
    timers.clear()
    sent.clear()
    attempts.clear()
    before = timer = None
    gc.collect()
    assert all(
        ref() is None for ref in capture_refs
    )  # R6: callbacks/contexts/timers must not retain the capture.
