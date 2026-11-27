"""Flush waits for a stream completion reserved before observer callbacks."""

import asyncio
import threading
import time

import pytest

from rudderstack.ai import configure, flush, start_interaction
from rudderstack.ai._proxy import AsyncStreamProxy, StreamObserver, SyncStreamProxy, _StreamProxyBase
from rudderstack.ai._span import begin_wrapper
from test_paused_call_delivery import Recorder


@pytest.mark.parametrize("asynchronous", [False, True])
def test_flush_waits_for_successful_completion(monkeypatch, asynchronous):
    recorder = Recorder()
    configure(analytics=recorder, emit_spans=True, emit_llm_calls=True)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    started = time.time_ns()
    handle = begin_wrapper(interaction, started, provider="openai", model="gpt-4o")
    entered, release = threading.Event(), threading.Event()
    finish_once = _StreamProxyBase._finish_once

    def scheduled_finish(stream, *args):
        entered.set()
        assert release.wait(5)
        finish_once(stream, *args)

    monkeypatch.setattr(_StreamProxyBase, "_finish_once", scheduled_finish)

    class Observer(StreamObserver):
        def __init__(self):
            self.details = {"wrapper_span": handle}

        def finish(self, status, exc):
            assert status is None and exc is None
            interaction.record_call(
                provider="openai",
                model="gpt-4o",
                input_tokens=10,
                response_id="r",
                started_ns=started,
                ended_ns=time.time_ns(),
            )

    async def consume_async():
        async def source():
            for chunk in []:
                yield chunk

        async for _ in AsyncStreamProxy(source(), Observer(), interaction):
            pass

    def consume():
        if asynchronous:
            asyncio.run(consume_async())
        else:
            list(SyncStreamProxy(iter([]), Observer(), interaction))

    reporter = threading.Thread(target=consume)
    reporter.start()
    try:
        assert entered.wait(2)
        assert flush(0.05) is False
    finally:
        release.set()
        reporter.join(2)
        interaction.end()
    assert not reporter.is_alive()
    assert flush(1) is True
    assert len(recorder.named("ai_llm_response_received")) == 1
    spans = recorder.named("ai_otel_span")
    assert len(spans) == 1
    assert spans[0]["status_code"] == "ok"
    assert spans[0]["gen_ai"]["input_tokens"] == 10
