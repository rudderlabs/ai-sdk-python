"""flush(), shutdown(), the exit flush and ai_task's bounded auto-flush."""

from __future__ import annotations

import asyncio
import logging
import queue
import subprocess
import sys
import textwrap
import threading
import time
import uuid
from typing import Any

import pytest
from rudderstack.analytics.client import Client

import rudderstack.ai
from callback_support import late_flush as late_flush
from conftest import error_records as _error_records
from rudderstack.ai import ErrorInfo, _core, ai_interaction, ai_task, configure, start_interaction


@pytest.fixture
def errors() -> Any:
    seen: list[ErrorInfo] = []
    configure(on_error=lambda error, info: seen.append(info))
    yield seen
    configure(on_error=None)


@pytest.fixture
def background(server: Any) -> Any:
    """A real client with background uploads, as apps use it."""
    write_key = f"wk_{uuid.uuid4().hex[:8]}"
    client = Client(write_key, host=server.url, upload_interval=0.05, max_retries=0)
    _core._clients.clear()
    configure(analytics=client)
    yield client, lambda: [e for e in server.events if e.get("_write_key") == write_key]
    client.join()
    configure(analytics=None)


received = _error_records


class Hung:
    """A client whose flush() never returns, like rudder-sdk-python against a hung data plane."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.flushes = 0

    def track(self, *args: Any, **kwargs: Any) -> None:
        pass

    def flush(self) -> None:
        self.flushes += 1
        self.release.wait()


class OneBatch:
    """A client that sends one event per flush(), as older clients do: flush() must loop."""

    def __init__(self) -> None:
        self.queue: queue.Queue[Any] = queue.Queue()
        self.sent: list[Any] = []

    def track(self, *args: Any, **kwargs: Any) -> tuple[bool, Any]:
        self.queue.put(kwargs["event"])
        return True, kwargs

    def flush(self) -> None:
        if not self.queue.empty():
            self.sent.append(self.queue.get())
            self.queue.task_done()


# --------------------------------------------------------------------------- flush


def test_flush_drains_the_client_queue(background):
    client, events = background
    for _ in range(25):
        with ai_interaction(user_id="u"):
            pass
    assert rudderstack.ai.flush()
    assert len([e for e in events() if e["event"] == "ai_response_received"]) == 25
    assert client.queue.empty()


def test_flush_calls_a_client_again_until_its_queue_is_empty(analytics):
    client = OneBatch()
    for _ in range(5):
        with ai_interaction(user_id="u", analytics=client, emit_prompt=False):
            pass
    assert rudderstack.ai.flush(5)
    assert len(client.sent) == 5


def test_flush_has_one_deadline_and_reports_flush_timeout(analytics, errors):
    client = Hung()
    try:
        _core.note_client(client)
        started = time.monotonic()
        assert rudderstack.ai.flush(timeout=0.2) is False
        assert time.monotonic() - started < 1
    finally:
        client.release.set()
    assert errors == [{"kind": "flush_timeout", "where": "flush"}]


async def test_aflush_has_one_deadline(analytics, errors):
    client = Hung()
    try:
        _core.note_client(client)
        started = time.monotonic()
        assert await rudderstack.ai.aflush(timeout=0.2) is False
        assert time.monotonic() - started < 1
    finally:
        client.release.set()


def test_flush_never_waits_on_a_client_whose_upload_thread_died(analytics, errors):
    """After a fork the child has the parent's queue but not its consumer threads."""
    client = Client("wk", host="http://127.0.0.1:9", upload_interval=0.01, max_retries=0)
    client.join()  # the consumers are gone
    client.queue.put({"event": "queued"})  # and an event stays
    _core.note_client(client)
    started = time.monotonic()
    assert rudderstack.ai.flush(timeout=5) is False
    assert time.monotonic() - started < 1
    assert errors == [{"kind": "flush_timeout", "where": "flush"}]


def test_flush_default_deadline_is_ten_seconds():
    assert _core.CLIENT_FLUSH_TIMEOUT == 10.0


# --------------------------------------------------------------------------- shutdown


def test_shutdown_ends_open_interactions_then_flushes(background):
    client, events = background
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_call(provider="openai", model="gpt-4o-mini", input_tokens=3)
    assert rudderstack.ai.shutdown()
    sent = [e["properties"] for e in events() if e["event"] == "ai_response_received"]
    assert len(sent) == 1
    assert sent[0]["response_status"] == "incomplete"
    assert sent[0]["end_reason"] == "shutdown"
    assert sent[0]["total_input_tokens"] == 3
    assert "error_type" not in sent[0]
    assert interaction.end() is None  # its own end sends nothing more
    assert rudderstack.ai.shutdown()  # safe to call again
    assert all(c.is_alive() for c in client.consumers)  # never closes the client


@pytest.mark.parametrize("use_async", [False, True], ids=["shutdown", "ashutdown"])
async def test_shutdown_stops_new_classifications_and_evaluations(analytics, use_async):
    calls: list[str] = []
    configure(
        classifier={"classify": lambda turn: calls.append("classify") or {"intent": "a", "outcome": "a"}},
        evaluator=lambda turn: calls.append("evaluate") or [],
    )
    assert await rudderstack.ai.ashutdown() if use_async else rudderstack.ai.shutdown()
    with ai_interaction(user_id="u", prompt_text="q") as interaction:
        interaction.end(response_text="a")
    assert interaction._classification is None and interaction._evaluation is None
    assert rudderstack.ai.flush(5)
    assert calls == []
    assert analytics.names() == ["ai_user_prompt_created", "ai_response_received"]  # tracking goes on


async def test_ashutdown_inside_an_interaction(analytics):
    async with ai_interaction(user_id="u") as interaction:
        assert await rudderstack.ai.ashutdown()
    props = analytics.one("ai_response_received")["properties"]
    assert props["interaction_id"] == interaction.id
    assert props["end_reason"] == "shutdown"


# --------------------------------------------------------------------------- the exit flush


EXIT_SCRIPT = """
import atexit
import threading

import rudderstack.ai
import rudderstack.analytics.consumer as consumer
from rudderstack.analytics.client import Client

post = consumer.post
exiting = threading.Event()


def held_post(*args, **kwargs):
    exiting.wait()  # no batch goes out before exit, however fast the server answers
    return post(*args, **kwargs)


consumer.post = held_post
client = Client("{key}", host="{host}", upload_size=10, upload_interval=0.5, max_retries=0)
rudderstack.ai.configure(analytics=client, flush_on_exit={on})
for _ in range(200):
    with rudderstack.ai.ai_interaction(user_id="u", emit_prompt=False):
        pass
atexit.register(exiting.set)  # registered last, so it runs before the exit flush and the client's join
"""


@pytest.mark.parametrize("on", [True, False])
def test_the_exit_flush_delivers_what_the_clients_join_would_drop(server, on):
    key = f"wk_{uuid.uuid4().hex[:8]}"
    script = textwrap.dedent(EXIT_SCRIPT).format(key=key, host=server.url, on=on)
    subprocess.run([sys.executable, "-c", script], check=True, timeout=30)
    delivered = len([e for e in server.events if e.get("_write_key") == key])
    assert (delivered == 200) is on


def test_the_exit_flush_runs_only_after_events_were_sent(analytics, monkeypatch):
    flushes: list[float] = []
    monkeypatch.setattr(_core, "flush", lambda timeout=None: flushes.append(timeout) or True)
    _core._unflushed = False
    _core._exit_flush()
    assert flushes == []
    with ai_interaction(user_id="u"):
        pass
    _core._exit_flush()
    assert flushes == [_core.EXIT_FLUSH_TIMEOUT]
    configure(flush_on_exit=False)
    with ai_interaction(user_id="u"):
        pass
    _core._exit_flush()
    assert flushes == [_core.EXIT_FLUSH_TIMEOUT]
    configure(flush_on_exit=True)


def test_a_failing_exit_flush_is_contained(analytics, errors, monkeypatch):
    def broken(timeout: float | None = None) -> bool:
        raise RuntimeError("down")

    monkeypatch.setattr(_core, "flush", broken)
    _core._unflushed = True
    _core._exit_flush()
    assert errors == [{"kind": "internal", "where": "flush_on_exit"}]


class Failing:
    """A client whose flush() raises its own delivery error, as a wrapped app client may."""

    def __init__(self) -> None:
        self.error = ConnectionError("data plane rejected the batch")

    def track(self, *args: Any, **kwargs: Any) -> None:
        pass

    def flush(self) -> None:
        raise self.error


@pytest.mark.parametrize("call", ["flush", "shutdown"])
def test_a_client_flush_error_reaches_on_error_unchanged(analytics, received, call):
    _core._clients.clear()
    client = Failing()
    _core.note_client(client)
    assert getattr(rudderstack.ai, call)(timeout=1) is False
    assert received == [(client.error, {"kind": "flush_failed", "where": "flush"})]


@pytest.mark.parametrize("call", ["aflush", "ashutdown"])
async def test_a_client_flush_error_reaches_on_error_unchanged_async(analytics, received, call):
    _core._clients.clear()
    client = Failing()
    _core.note_client(client)
    assert await getattr(rudderstack.ai, call)(timeout=1) is False
    assert received == [(client.error, {"kind": "flush_failed", "where": "flush"})]


def test_a_client_flush_error_warns_without_on_error(analytics, caplog):
    caplog.set_level(logging.WARNING, logger="rudderstack.ai")
    configure(on_error=None)
    _core._clients.clear()
    client = Failing()  # held: the SDK remembers clients by weak reference
    _core.note_client(client)
    assert rudderstack.ai.flush(timeout=1) is False
    assert any("flush_failed" in r.getMessage() for r in caplog.records)


def test_a_client_flush_error_is_reported_alongside_a_timeout(analytics, received):
    _core._clients.clear()
    failing, hung = Failing(), Hung()
    _core.note_client(failing)
    _core.note_client(hung)
    try:
        assert rudderstack.ai.flush(timeout=0.2) is False
    finally:
        hung.release.set()
    assert [info for _, info in received] == [
        {"kind": "flush_timeout", "where": "flush"},
        {"kind": "flush_failed", "where": "flush"},
    ]


async def test_a_sync_ai_task_inside_an_event_loop_passes_a_client_flush_error_on(analytics, received):
    client = Failing()
    with ai_task("t", analytics=client):
        pass
    for _ in range(100):  # the drain runs on a background thread, so the task exit never blocks the loop
        if received:
            break
        await asyncio.sleep(0.01)
    assert received == [(client.error, {"kind": "flush_failed", "where": "ai_task"})]


def test_a_client_flush_error_raised_after_the_deadline_still_reaches_on_error(analytics, received):
    _core._clients.clear()
    release = threading.Event()

    class Late:
        error = ConnectionError("rejected after the deadline")

        def track(self, *args: Any, **kwargs: Any) -> None:
            pass

        flush = late_flush(release)

    client = Late()
    _core.note_client(client)
    assert rudderstack.ai.flush(timeout=0.1) is False
    assert [info for _, info in received] == [{"kind": "flush_timeout", "where": "flush"}]
    release.set()
    for _ in range(100):
        if len(received) == 2:
            break
        time.sleep(0.01)
    assert received[1] == (client.error, {"kind": "flush_failed", "where": "flush"})


async def test_a_cancelled_aflush_still_passes_a_later_client_flush_error_on(analytics, received):
    _core._clients.clear()
    release = threading.Event()

    class Late:
        error = ConnectionError("rejected after cancellation")

        def track(self, *args: Any, **kwargs: Any) -> None:
            pass

        flush = late_flush(release)

    client = Late()
    _core.note_client(client)
    task = asyncio.ensure_future(rudderstack.ai.aflush(timeout=5))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    release.set()
    for _ in range(100):
        if received:
            break
        await asyncio.sleep(0.01)
    assert received == [(client.error, {"kind": "flush_failed", "where": "flush"})]


@pytest.mark.parametrize("error", [ConnectionError("rejected"), TimeoutError("the client's own timeout")])
async def test_async_ai_task_passes_an_async_client_flush_error_on(analytics, received, error):
    class AsyncFailing:
        def track(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def flush(self) -> None:
            raise error

    async with ai_task("t", analytics=AsyncFailing()):
        pass
    assert received == [(error, {"kind": "flush_failed", "where": "ai_task"})]


def test_ai_task_passes_a_client_flush_error_on(analytics, received):
    client = Failing()
    with ai_task("t", analytics=client):
        pass
    assert received == [(client.error, {"kind": "flush_failed", "where": "ai_task"})]


async def test_async_ai_task_passes_a_client_flush_error_on(analytics, received):
    client = Failing()
    async with ai_task("t", analytics=client):
        pass
    assert received == [(client.error, {"kind": "flush_failed", "where": "ai_task"})]


# --------------------------------------------------------------------------- ai_task


def test_ai_task_waits_at_most_two_seconds_by_default():
    assert _core.TASK_FLUSH_TIMEOUT == 2.0


def test_ai_task_flush_is_bounded(analytics, errors, monkeypatch):
    monkeypatch.setattr(_core, "TASK_FLUSH_TIMEOUT", 0.1)
    client = Hung()
    try:
        started = time.monotonic()
        with ai_task("t", analytics=client):
            pass
        assert time.monotonic() - started < 1
    finally:
        client.release.set()
    assert errors == [{"kind": "flush_timeout", "where": "ai_task"}]


def test_ai_task_flush_timeout_is_overridable(analytics, monkeypatch):
    client = Hung()
    try:
        started = time.monotonic()
        with ai_task("t", analytics=client, flush={"timeout": 0.1}):
            pass
        assert time.monotonic() - started < 1
    finally:
        client.release.set()
    assert client.flushes == 1


def test_ai_task_flush_option_is_validated():
    with pytest.raises(TypeError):
        ai_task("t", flush={"timeout_ms": 5})  # type: ignore[arg-type]


async def test_ai_task_classification_and_flush_share_the_deadline(analytics, monkeypatch):
    release = threading.Event()

    def slow(turn: Any) -> dict[str, str]:
        release.wait(5)
        return {"intent": "a", "outcome": "resolved"}

    configure(classifier={"classify": slow, "intents": ["a"]})
    client = Hung()
    try:
        started = time.monotonic()
        async with ai_task("t", analytics=client, classify=True, flush={"timeout": 0.2}) as task:
            task.record_call(provider="openai", model="m", output_text="the answer")
        assert task._classification is not None
        assert time.monotonic() - started < 1
    finally:
        release.set()
        client.release.set()


async def test_a_sync_ai_task_inside_an_event_loop_never_blocks_it(analytics):
    client = Hung()
    try:
        started = time.monotonic()
        with ai_task("t", analytics=client):
            pass
        assert time.monotonic() - started < 0.1
        await asyncio.sleep(0.05)
        assert client.flushes == 1  # flushing on a thread, not awaited on the loop
    finally:
        client.release.set()


# --------------------------------------------------------------------------- tracing


def test_the_tracing_exporter_flush_honours_its_timeout(analytics):
    pytest.importorskip("opentelemetry.sdk")
    from rudderstack.ai.tracing import create_span_processor

    client = Hung()
    processor = create_span_processor(analytics=client)
    try:
        started = time.monotonic()
        assert processor.force_flush(timeout_millis=100) is False
        assert time.monotonic() - started < 1
    finally:
        client.release.set()
        processor.shutdown()
