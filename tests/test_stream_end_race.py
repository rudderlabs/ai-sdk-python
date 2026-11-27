"""end() and pause() wait for a stream's cancelled finish that another thread has in flight [SDK-7244]."""

import asyncio
import threading

import pytest

import rudderstack.ai
from rudderstack.ai import _core, configure, register_price, start_interaction
from rudderstack.ai._proxy import AsyncStreamProxy, SyncStreamProxy
from rudderstack.ai._span import begin_wrapper

CALL = {"provider": "openai", "model": "gpt-4o", "started_ns": 100_000_000, "ended_ns": 110_000_000}


def held_stream(interaction, reporting, release, proxy=SyncStreamProxy, spans=False):
    class Observer:
        def __init__(self):
            self.details = {}
            if spans:
                started = CALL["started_ns"]
                self.details["wrapper_span"] = begin_wrapper(
                    interaction, started, provider="openai", model="gpt-4o"
                )

        def finish(self, status, exc):
            reporting.set()
            release.wait(10)
            interaction.record_call(**CALL, error_type=status)

    return proxy(iter([]), Observer(), interaction)


def closer(stream):
    if isinstance(stream, AsyncStreamProxy):
        return lambda: asyncio.run(stream.close())
    return stream.close


def with_twin(spans=False):
    configure(emit_llm_calls=True, emit_spans=spans)
    register_price("gpt-4o", input_per_mtok=1_000_000, output_per_mtok=0)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_span_call(**CALL, input_tokens=10)  # the priced tracing twin
    return interaction


def conclude(interaction, lifecycle):
    if lifecycle == "pause":
        interaction.pause()
        interaction.resume()
    interaction.end()


def assert_unbilled(analytics, lifecycle):
    segments = [e["properties"] for e in analytics.named("ai_response_received")]
    call = analytics.one("ai_llm_response_received")["properties"]
    assert call["error_type"] == "cancelled" and "cost_usd" not in call
    assert segments[0]["llm_call_count"] == 1
    assert not any("total_cost_usd" in p for p in segments)
    if lifecycle == "end":
        assert segments[0]["error_type"] == "cancelled"


@pytest.mark.parametrize("lifecycle", ["end", "pause"])
def test_a_cancelled_finish_before_end_or_pause_keeps_the_twin_unbilled(analytics, lifecycle):
    interaction = with_twin()
    release = threading.Event()
    release.set()
    held_stream(interaction, threading.Event(), release).close()
    conclude(interaction, lifecycle)
    assert_unbilled(analytics, lifecycle)


@pytest.mark.parametrize("spans", [False, True])
@pytest.mark.parametrize("lifecycle", ["end", "pause"])
@pytest.mark.parametrize("proxy", [SyncStreamProxy, AsyncStreamProxy])
def test_end_or_pause_waits_for_another_threads_cancelled_finish(
    analytics, monkeypatch, proxy, lifecycle, spans
):
    interaction = with_twin(spans)
    reporting, release, progressed = threading.Event(), threading.Event(), threading.Event()
    stream = held_stream(interaction, reporting, release, proxy, spans)
    finalize = stream.finish_cancelled

    def reached():
        finalize()
        progressed.set()  # the lifecycle call has seen the in-flight stream

    monkeypatch.setattr(stream, "finish_cancelled", reached)
    finisher = threading.Thread(target=closer(stream))
    finisher.start()
    assert reporting.wait(10)

    def conclude_first():
        getattr(interaction, lifecycle)()
        progressed.set()  # it returned without seeing the stream

    other = threading.Thread(target=conclude_first)
    other.start()
    assert progressed.wait(10)
    release.set()
    finisher.join(10)
    other.join(10)
    assert not finisher.is_alive() and not other.is_alive()
    if lifecycle == "pause":
        interaction.resume()
        interaction.end()
    assert_unbilled(analytics, lifecycle)


@pytest.mark.parametrize("reentry", ["end", "close"])
def test_a_report_reentering_end_or_close_does_not_wait_on_itself(analytics, monkeypatch, reentry):
    monkeypatch.setattr(_core, "_STREAM_FINISH_WAIT_S", 60.0)
    interaction = with_twin()

    class Observer:
        def __init__(self):
            self.details = {}

        def finish(self, status, exc):
            interaction.record_call(**CALL, error_type=status)
            interaction.end() if reentry == "end" else stream.close()

    stream = SyncStreamProxy(iter([]), Observer(), interaction)
    finisher = threading.Thread(target=stream.close)
    finisher.start()
    finisher.join(2)
    assert not finisher.is_alive()
    interaction.end()
    assert_unbilled(analytics, "end")


@pytest.mark.parametrize("lifecycle", ["end", "pause"])
def test_end_or_pause_stops_waiting_for_a_stuck_finish_after_the_cap(analytics, monkeypatch, lifecycle):
    monkeypatch.setattr(_core, "_STREAM_FINISH_WAIT_S", 0.05)
    interaction = with_twin()
    reporting, release = threading.Event(), threading.Event()
    stream = held_stream(interaction, reporting, release)
    finisher = threading.Thread(target=stream.close)
    finisher.start()
    assert reporting.wait(10)
    results = []
    other = threading.Thread(target=lambda: results.append(getattr(interaction, lifecycle)()))
    try:
        other.start()
        other.join(2)  # the report stays blocked for 10 s, so only the cap lets it return in time
        assert not other.is_alive() and finisher.is_alive()
        assert results[0] is not None
    finally:
        release.set()
        finisher.join(10)
        other.join(10)
    assert not finisher.is_alive()


def test_a_report_handing_end_to_another_thread_waits_out_the_cap(analytics, monkeypatch):
    assert _core._STREAM_FINISH_WAIT_S == 5.0  # Go's Close cap
    monkeypatch.setattr(_core, "_STREAM_FINISH_WAIT_S", 0.2)
    interaction = with_twin()

    class Observer:
        def __init__(self):
            self.details = {}

        def finish(self, status, exc):
            interaction.record_call(**CALL, error_type=status)
            ender = threading.Thread(target=interaction.end)
            ender.start()
            ender.join()  # end() waits on this report, which waits on end(): only the cap ends it

    stream = SyncStreamProxy(iter([]), Observer(), interaction)
    finisher = threading.Thread(target=stream.close, daemon=True)
    finisher.start()
    finisher.join(10)
    assert not finisher.is_alive()
    assert_unbilled(analytics, "end")


def test_end_waits_at_most_the_cap_in_total_for_several_streams(analytics, monkeypatch):
    monkeypatch.setattr(_core, "_STREAM_FINISH_WAIT_S", 0.2)
    interaction = with_twin()
    release, timeouts, finishers = threading.Event(), [], []
    for _ in range(2):
        reporting = threading.Event()
        stream = held_stream(interaction, reporting, release)
        wait_for_finish = stream.wait_for_finish
        monkeypatch.setattr(
            stream, "wait_for_finish", lambda t, w=wait_for_finish: (timeouts.append(t), w(t))
        )
        finishers.append(threading.Thread(target=stream.close))
        finishers[-1].start()
        assert reporting.wait(10)
    try:
        interaction.end()
    finally:
        release.set()
        for finisher in finishers:
            finisher.join(10)
    assert len(timeouts) == 2 and timeouts[1] < 0.1  # the first stuck report used up the shared deadline


@pytest.mark.parametrize("reason", ["shutdown", "ttl_expired"])
def test_sdk_ends_do_not_wait_for_another_threads_report(analytics, monkeypatch, reason):
    monkeypatch.setattr(_core, "_STREAM_FINISH_WAIT_S", 60.0)
    interaction = with_twin()
    interaction._started -= 10**6  # past any TTL
    reporting, release = threading.Event(), threading.Event()
    stream = held_stream(interaction, reporting, release)
    finisher = threading.Thread(target=stream.close)
    finisher.start()
    assert reporting.wait(10)
    sdk_end = (
        (lambda: rudderstack.ai.shutdown(1))
        if reason == "shutdown"
        else lambda: _core._sweep_open(force=True)
    )
    ender = threading.Thread(target=sdk_end)
    try:
        ender.start()
        ender.join(2)
        assert not ender.is_alive() and interaction.ended
    finally:
        release.set()
        finisher.join(10)
        ender.join(10)
