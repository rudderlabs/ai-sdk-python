"""end() and pause() wait for a LangChain model call that another thread is still reporting."""

import contextlib
import contextvars
import threading
import time
from uuid import uuid4

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, LLMResult

from rudderstack.ai import _core, _span, configure, register_price, start_interaction
from rudderstack.ai.langchain import RudderStackCallbackHandler


def started_call(handler, interaction, spans=False):
    """A model call in flight in ``interaction``, with a priced tracing twin of it already recorded."""
    configure(emit_llm_calls=True, emit_spans=spans)
    register_price("gpt-4o", input_per_mtok=1_000_000, output_per_mtok=0)
    run_id = uuid4()
    with interaction.activate():
        handler.on_chat_model_start(
            {}, [[]], run_id=run_id, metadata={"ls_provider": "openai"}, invocation_params={"model": "gpt-4o"}
        )
    info = handler._runs[run_id]
    interaction.record_span_call(
        provider="openai",
        model="gpt-4o",
        started_ns=info.started_ns,
        ended_ns=time.time_ns(),
        input_tokens=10,
    )
    return run_id


def report(handler, run_id, outcome):
    if outcome == "end":
        message = AIMessage(
            content="ok",
            usage_metadata={"input_tokens": 100, "output_tokens": 5, "total_tokens": 105},
            response_metadata={"model_name": "gpt-4o"},
        )
        handler.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]), run_id=run_id)
    else:
        handler.on_llm_error(TimeoutError("slow"), run_id=run_id)


def hold_reports(monkeypatch, interaction, reporting, release):
    """Block ``record_call`` on any thread but the test's own."""
    record_call, caller = interaction.record_call, threading.get_ident()

    def held(**call):
        if threading.get_ident() != caller:
            reporting.set()
            release.wait(10)
        return record_call(**call)

    monkeypatch.setattr(interaction, "record_call", held)


def hold_span_attributes(monkeypatch, handle, reporting, release):
    """Block the reporting thread once it has set the chat span's final attributes, before recording."""
    set_attributes, armed = handle.set_attributes, [True]

    def held(attributes):
        set_attributes(attributes)
        if armed:
            armed.clear()
            reporting.set()
            release.wait(10)

    monkeypatch.setattr(handle, "set_attributes", held)


def assert_reported(analytics, outcome):
    """The handler's own call counts once, with its usage, over the twin's."""
    call = analytics.one("ai_llm_response_received")["properties"]
    segments = [e["properties"] for e in analytics.named("ai_response_received")]
    if outcome == "end":
        assert call.get("error_type") is None and call["input_tokens"] == 100
    else:
        assert call["error_type"] == "timeout"
    assert segments[0]["llm_call_count"] == 1
    assert sum(p.get("total_input_tokens", 0) for p in segments) == (100 if outcome == "end" else 10)


@pytest.mark.parametrize("outcome", ["end", "error"])
def test_a_report_before_end_counts_the_handlers_call(analytics, outcome):
    handler = RudderStackCallbackHandler()
    interaction = start_interaction(user_id="u", emit_prompt=False)
    report(handler, started_call(handler, interaction), outcome)
    interaction.end()
    assert_reported(analytics, outcome)


@pytest.mark.parametrize("spans", [False, True])
@pytest.mark.parametrize("lifecycle", ["end", "pause"])
@pytest.mark.parametrize("outcome", ["end", "error"])
def test_end_or_pause_waits_for_another_threads_report(analytics, monkeypatch, outcome, lifecycle, spans):
    monkeypatch.setattr(_core, "_STREAM_FINISH_WAIT_S", 60.0)  # the report's end, not the cap, frees it
    handler = RudderStackCallbackHandler()
    interaction = start_interaction(user_id="u", emit_prompt=False)
    run_id = started_call(handler, interaction, spans)
    open_call = handler._runs[run_id].open_call
    reporting, release, progressed = threading.Event(), threading.Event(), threading.Event()
    if spans:
        hold_span_attributes(monkeypatch, handler._runs[run_id].span, reporting, release)
    else:
        hold_reports(monkeypatch, interaction, reporting, release)
    finish_cancelled = open_call.finish_cancelled

    def reached():
        finish_cancelled()
        progressed.set()  # the lifecycle call has seen the call in flight

    monkeypatch.setattr(open_call, "finish_cancelled", reached)
    reporter = threading.Thread(target=report, args=(handler, run_id, outcome))
    reporter.start()
    assert reporting.wait(10)

    def conclude():
        getattr(interaction, lifecycle)()
        progressed.set()  # it returned without seeing the call

    other = threading.Thread(target=conclude)
    other.start()
    assert progressed.wait(10)
    release.set()
    reporter.join(10)
    other.join(10)
    assert not reporter.is_alive() and not other.is_alive()
    if lifecycle == "pause":
        interaction.resume()
        interaction.end()
    assert_reported(analytics, outcome)
    assert handler._runs == {}


@pytest.mark.parametrize("lifecycle", ["end", "pause"])
def test_a_report_reentering_end_or_pause_does_not_wait_on_itself(analytics, monkeypatch, lifecycle):
    monkeypatch.setattr(_core, "_STREAM_FINISH_WAIT_S", 60.0)
    handler = RudderStackCallbackHandler()
    interaction = start_interaction(user_id="u", emit_prompt=False)
    run_id = started_call(handler, interaction)
    record_call = interaction.record_call

    def reentering(**call):
        record_call(**call)
        getattr(interaction, lifecycle)()  # e.g. from the analytics client the call event goes to

    monkeypatch.setattr(interaction, "record_call", reentering)
    reporter = threading.Thread(target=report, args=(handler, run_id, "end"))
    reporter.start()
    reporter.join(2)
    assert not reporter.is_alive()
    if lifecycle == "pause":
        interaction.resume()
        interaction.end()
    assert_reported(analytics, "end")


def test_end_stops_waiting_for_a_stuck_report_after_the_cap(analytics, monkeypatch):
    monkeypatch.setattr(_core, "_STREAM_FINISH_WAIT_S", 0.05)
    handler = RudderStackCallbackHandler()
    interaction = start_interaction(user_id="u", emit_prompt=False)
    run_id = started_call(handler, interaction)
    reporting, release = threading.Event(), threading.Event()
    hold_reports(monkeypatch, interaction, reporting, release)
    reporter = threading.Thread(target=report, args=(handler, run_id, "end"))
    reporter.start()
    assert reporting.wait(10)
    ender = threading.Thread(target=interaction.end)
    try:
        ender.start()
        ender.join(2)  # the report stays blocked for 10 s, so only the cap lets end() return in time
        assert not ender.is_alive() and reporter.is_alive()
    finally:
        release.set()
        reporter.join(10)
        ender.join(10)
    assert not reporter.is_alive()


@pytest.mark.parametrize("lifecycle", ["end", "pause"])
def test_end_or_pause_waits_without_the_handler_lock(analytics, monkeypatch, lifecycle):
    """User code under the handler's lock (a metadata value's ``__str__``) can wait for end() or pause()."""
    handler = RudderStackCallbackHandler()
    interaction = start_interaction(user_id="u", emit_prompt=False)
    run_id = started_call(handler, interaction)
    open_call = handler._runs[run_id].open_call
    reporting, release, progressed = threading.Event(), threading.Event(), threading.Event()
    hold_reports(monkeypatch, interaction, reporting, release)
    finish_cancelled = open_call.finish_cancelled

    def reached():
        finish_cancelled()
        progressed.set()

    monkeypatch.setattr(open_call, "finish_cancelled", reached)
    reporter = threading.Thread(target=report, args=(handler, run_id, "end"))
    reporter.start()
    assert reporting.wait(10)
    ender = threading.Thread(target=getattr(interaction, lifecycle))
    try:
        with handler._lock:
            ender.start()
            assert progressed.wait(2)
            release.set()
            ender.join(2)
            assert not ender.is_alive()
    finally:
        release.set()
        reporter.join(10)
        ender.join(10)
    if lifecycle == "pause":
        interaction.resume()
        interaction.end()
    assert_reported(analytics, "end")


def test_the_stale_sweep_waits_for_a_report_in_flight(analytics, monkeypatch):
    """The handler's sweep of idle interactions it opened ends each one as end() does."""
    import rudderstack.ai.langchain as integration

    now = [1000.0]
    monkeypatch.setattr(integration, "_clock", lambda: now[0])
    monkeypatch.setattr(_core, "_STREAM_FINISH_WAIT_S", 60.0)
    handler = RudderStackCallbackHandler()
    root, run_id = uuid4(), uuid4()
    handler.on_chain_start({}, {}, run_id=root, metadata={"user_id": "u"})  # owned, never ends
    handler.on_chat_model_start(
        {}, [[]], run_id=run_id, parent_run_id=root, metadata={"ls_provider": "openai"}, invocation_params={}
    )
    info = handler._runs[run_id]
    reporting, release, progressed = threading.Event(), threading.Event(), threading.Event()
    hold_reports(monkeypatch, info.interaction, reporting, release)
    finish_cancelled = info.open_call.finish_cancelled

    def reached():
        finish_cancelled()
        progressed.set()

    monkeypatch.setattr(info.open_call, "finish_cancelled", reached)
    reporter = threading.Thread(target=report, args=(handler, run_id, "end"))
    reporter.start()
    assert reporting.wait(10)
    now[0] += integration.STALE_S + integration.SWEEP_EVERY_S
    sweeper = threading.Thread(target=handler.on_chain_start, args=({}, {}), kwargs={"run_id": uuid4()})
    sweeper.start()
    assert progressed.wait(10)
    release.set()
    sweeper.join(10)
    reporter.join(10)
    assert not sweeper.is_alive() and not reporter.is_alive()
    p = analytics.one("ai_response_received")["properties"]
    assert (p["response_status"], p["llm_call_count"], p["total_input_tokens"]) == ("cancelled", 1, 100)


class Interrupting(Exception):
    @property
    def status_code(self):
        raise KeyboardInterrupt


@pytest.mark.parametrize("outcome", ["end", "error"])
def test_an_interrupted_report_does_not_hold_end(analytics, monkeypatch, outcome):
    monkeypatch.setattr(_core, "_STREAM_FINISH_WAIT_S", 60.0)
    handler = RudderStackCallbackHandler()
    interaction = start_interaction(user_id="u", emit_prompt=False)
    run_id = started_call(handler, interaction)
    if outcome == "end":
        monkeypatch.setattr(
            interaction, "record_call", lambda **call: (_ for _ in ()).throw(KeyboardInterrupt)
        )
        interrupted = lambda: report(handler, run_id, "end")  # noqa: E731
    else:
        interrupted = lambda: handler.on_llm_error(Interrupting("x"), run_id=run_id)  # noqa: E731
    with pytest.raises(KeyboardInterrupt):
        interrupted()
    ender = threading.Thread(target=interaction.end)
    ender.start()
    ender.join(2)  # the interrupted report settled, so end() has nothing to wait for
    assert not ender.is_alive()


def test_a_runs_limit_hook_can_end_the_interaction_during_a_report(analytics, monkeypatch):
    """The handler reports evicting its oldest run outside its lock, so the hook may end the interaction."""
    handler = RudderStackCallbackHandler()
    interaction = start_interaction(user_id="u", emit_prompt=False)
    run_id = started_call(handler, interaction)
    reporting, release, hooked = threading.Event(), threading.Event(), threading.Event()
    hold_reports(monkeypatch, interaction, reporting, release)
    reporter = threading.Thread(target=report, args=(handler, run_id, "end"))
    reporter.start()
    assert reporting.wait(10)

    def on_error(error, info):
        if info.get("where") == "langchain.runs":
            hooked.set()
            interaction.end()

    configure(on_error=on_error, limits={"max_map_entries": 2})

    def attach():
        with interaction.activate():
            for _ in range(3):
                handler.on_chain_start({}, {}, run_id=uuid4())

    attacher = threading.Thread(target=attach, daemon=True)  # daemon: a regression deadlocks it for good
    attacher.start()
    assert hooked.wait(10)
    release.set()
    attacher.join(2)
    assert not attacher.is_alive()
    reporter.join(10)
    assert_reported(analytics, "end")


@pytest.mark.parametrize("outcome", ["end", "error"])
def test_span_delivery_reentering_end_keeps_the_call(analytics, monkeypatch, outcome):
    """The chat span goes out once its call counts, so its delivery may end the interaction."""
    monkeypatch.setattr(_core, "_STREAM_FINISH_WAIT_S", 60.0)
    handler = RudderStackCallbackHandler()
    interaction = start_interaction(user_id="u", emit_prompt=False)
    run_id = started_call(handler, interaction, spans=True)
    finish = _span.finish_integration

    def delivered(handle, *args, **kwargs):
        finish(handle, *args, **kwargs)
        if handle is handler_span:
            interaction.end()  # e.g. from the analytics client the span goes to

    handler_span = handler._runs[run_id].span
    monkeypatch.setattr(_span, "finish_integration", delivered)
    reporter = threading.Thread(target=report, args=(handler, run_id, outcome))
    reporter.start()
    reporter.join(2)
    assert not reporter.is_alive()
    assert_reported(analytics, outcome)


@pytest.mark.parametrize("outcome", ["end", "error"])
def test_a_call_end_claims_first_still_restores_the_active_span(analytics, monkeypatch, outcome):
    """The span active before the model call is active again even when end() claimed the call."""

    def scenario():
        handler = RudderStackCallbackHandler()
        interaction = start_interaction(user_id="u", emit_prompt=False)
        run_id = started_call(handler, interaction, spans=True)
        assert _span._active.get() is handler._runs[run_id].span
        detach, armed = handler._detach, [True]

        def claimed_first(run_id):
            if armed:  # the callback has started; another thread's end() claims the call now
                armed.clear()
                ender = threading.Thread(target=interaction.end)
                ender.start()
                ender.join(10)
            return detach(run_id)

        monkeypatch.setattr(handler, "_detach", claimed_first)
        report(handler, run_id, outcome)
        return _span._active.get()

    assert contextvars.copy_context().run(scenario) is None


@pytest.mark.parametrize("outcome", ["end", "error"])
def test_the_span_ends_when_the_call_ends_not_after_its_record(analytics, monkeypatch, outcome):
    """Sent after the call is recorded, the chat span still ends when the callback came in."""
    handler = RudderStackCallbackHandler()
    interaction = start_interaction(user_id="u", emit_prompt=False)
    run_id = started_call(handler, interaction, spans=True)
    record_call = interaction.record_call

    def slow(**call):
        time.sleep(0.3)  # a slow analytics client or credits hook
        return record_call(**call)

    monkeypatch.setattr(interaction, "record_call", slow)
    report(handler, run_id, outcome)
    span = next(
        e["properties"]
        for e in analytics.named("ai_otel_span")
        if e["properties"]["span_name"].startswith("chat")
    )
    assert span["duration_ms"] < 300


@pytest.mark.parametrize("outcome", ["end", "error"])
def test_the_chat_span_is_inactive_while_its_call_is_recorded(analytics, monkeypatch, outcome):
    """Work the call event's delivery starts (a provider call, a chain) never runs inside the chat span."""

    def scenario():
        handler = RudderStackCallbackHandler()
        interaction = start_interaction(user_id="u", emit_prompt=False)
        run_id = started_call(handler, interaction, spans=True)
        record_call, active = interaction.record_call, []

        def recorded(**call):
            active.append(_span._active.get())
            return record_call(**call)

        monkeypatch.setattr(interaction, "record_call", recorded)
        report(handler, run_id, outcome)
        return active

    assert contextvars.copy_context().run(scenario) == [None]


def end_on_call_delivery(monkeypatch, interaction):
    """End the interaction once the call event is delivered, as an analytics client's track() might."""
    record_call = interaction.record_call

    def delivered(**call):
        record_call(**call)
        interaction.end()

    monkeypatch.setattr(interaction, "record_call", delivered)


def chat_span_sends(monkeypatch):
    """The error each chat span is sent with: None, its own error type, or "cancelled"."""
    send, sent = _span._send, []

    def spy(handle, error, *args):
        if handle.name.startswith("chat"):
            sent.append(error)
        return send(handle, error, *args)

    monkeypatch.setattr(_span, "_send", spy)
    return sent


def assert_chat_span(analytics, sent, outcome):
    """The chat span goes out once, as its model call finished."""
    (span,) = [
        e["properties"]
        for e in analytics.named("ai_otel_span")
        if e["properties"]["span_name"].startswith("chat")
    ]
    assert (span["status_code"], sent) == (("ok", [None]) if outcome == "end" else ("error", ["timeout"]))


@pytest.mark.parametrize("outcome", ["end", "error"])
def test_call_delivery_reentering_end_sends_the_chat_span_as_it_finished(analytics, monkeypatch, outcome):
    """The span's outcome is set before its call is recorded: an end() from that delivery keeps it."""
    handler = RudderStackCallbackHandler()
    interaction = start_interaction(user_id="u", emit_prompt=False)
    run_id = started_call(handler, interaction, spans=True)
    end_on_call_delivery(monkeypatch, interaction)
    sent = chat_span_sends(monkeypatch)
    report(handler, run_id, outcome)
    assert_reported(analytics, outcome)
    assert_chat_span(analytics, sent, outcome)


class Streamed(GenericFakeChatModel):
    fail: bool = False

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        usage = {"input_tokens": 100, "output_tokens": 5, "total_tokens": 105}
        chunk = ChatGenerationChunk(message=AIMessageChunk(content="ok", usage_metadata=usage))
        if run_manager:
            run_manager.on_llm_new_token("ok", chunk=chunk)
        yield chunk
        if self.fail:
            raise TimeoutError("slow")


@pytest.mark.parametrize("outcome", ["end", "error"])
def test_a_streamed_calls_delivery_reentering_end_sends_the_chat_span_as_it_finished(
    analytics, monkeypatch, outcome
):
    configure(emit_llm_calls=True, emit_spans=True)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    end_on_call_delivery(monkeypatch, interaction)
    sent = chat_span_sends(monkeypatch)
    model = Streamed(messages=iter([]), fail=outcome == "error")
    with interaction.activate(), contextlib.suppress(TimeoutError):
        for _ in model.stream("q", config={"callbacks": [RudderStackCallbackHandler()]}):
            pass
    call = analytics.one("ai_llm_response_received")["properties"]
    assert (call["input_tokens"], call.get("error_type")) == (100, None if outcome == "end" else "timeout")
    assert_chat_span(analytics, sent, outcome)


@pytest.mark.parametrize("outcome", ["end", "error"])
def test_a_finished_chat_span_takes_no_new_work_while_its_call_is_recorded(analytics, monkeypatch, outcome):
    """A context copied during the model call holds its span; work started there once done stays apart."""
    handler = RudderStackCallbackHandler()
    interaction = start_interaction(user_id="u", emit_prompt=False)
    run_id = started_call(handler, interaction, spans=True)
    chat = handler._runs[run_id].span
    copied = contextvars.copy_context()  # e.g. a worker started during the model call
    record_call, started = interaction.record_call, []

    def recorded(**call):
        started.append(
            copied.run(lambda: (_span.begin_wrapper(interaction, time.time_ns()), _span.active_parent()))
        )
        return record_call(**call)

    monkeypatch.setattr(interaction, "record_call", recorded)
    report(handler, run_id, outcome)
    ((provider_call, parent),) = started
    assert provider_call.integration_span is None and provider_call.span_id != chat.span_id
    assert parent is not chat
