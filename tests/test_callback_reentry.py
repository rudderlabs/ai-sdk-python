"""User code may re-enter from another thread across every SDK callback boundary."""

import threading
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from callback_support import callback_price as callback_price
from callback_support import callback_properties as callback_properties
from callback_support import callback_redactor as callback_redactor
from rudderstack.ai import configure, start_interaction
from rudderstack.ai._core import _Failures, note_client, remembered_clients
from rudderstack.ai._span import begin_wrapper, completion_scope, finish_pending_wrappers
from test_paused_call_delivery import Recorder


def reenter(action, progress):
    worker = threading.Thread(target=action, daemon=True)
    worker.start()
    worker.join(0.5)
    progress.append(not worker.is_alive())


def test_flush_error_callback_reentry():
    failures = _Failures("flush")
    progress = []
    configure(on_error=lambda *_: reenter(lambda: failures.add(RuntimeError("late")), progress))
    failures.add(RuntimeError("first"))
    assert failures.finish() is False
    assert progress == [True]


def test_client_eviction_callback_reentry():
    progress = []
    configure(on_error=lambda *_: reenter(remembered_clients, progress), limits={"max_map_entries": 1})
    clients = [Recorder(), Recorder()]
    for client in clients:
        note_client(client)
    assert progress == [True]


@pytest.mark.parametrize(
    "kind", ["credits", "redact", "capture_getter", "analytics", "on_error", "event_when", "event_properties"]
)
def test_wrapper_callbacks_release_completion_lock(kind):
    recorder = Recorder()
    progress = []
    armed = True

    def callback(*_):
        nonlocal armed
        if armed:
            armed = False
            reenter(
                lambda: (
                    finish_pending_wrappers(),
                    interaction.record_call(provider="openai", model="gpt-4o", input_tokens=7),
                ),
                progress,
            )
        return True

    redact = callback_redactor(callback)

    credits = callback_price(callback)

    properties = callback_properties(callback)

    def broken(_):
        raise RuntimeError("hook")

    configure(
        analytics=recorder,
        emit_llm_calls=True,
        emit_spans=True,
        capture_content=True,
        credits=credits if kind == "credits" else broken if kind == "on_error" else None,
        redact=redact if kind == "redact" else False,
        on_error=callback if kind == "on_error" else None,
        event_rules={
            "tools": {
                "lookup": {
                    "event": "looked_up",
                    "when": callback if kind == "event_when" else None,
                    "properties": properties if kind == "event_properties" else None,
                }
            }
        },
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    handle = begin_wrapper(interaction, 100_000_000, provider="openai", model="gpt-4o")
    if kind == "analytics":
        recorder.callback = lambda _: callback()

    class Content(dict):
        def items(self):
            callback()
            return super().items()

    with completion_scope(handle):
        if kind.startswith("event_"):
            interaction.record_tool_call(tool_names=["lookup"], tool_call_ids=["t"])
            interaction.record_tool_result("t", result="ok")
        else:
            interaction.record_call(
                provider="openai",
                model="gpt-4o",
                input_tokens=10,
                output_text="answer",
                input_messages=[Content(role="user", content="prompt")] if kind == "capture_getter" else None,
            )
    handle.end()
    interaction.end()
    assert progress == [True]


def test_span_transport_reentry():
    recorder = Recorder()
    progress = []
    configure(analytics=recorder, emit_spans=True)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    handle = begin_wrapper(interaction, 100_000_000, provider="openai", model="gpt-4o")
    recorder.callback = lambda _: reenter(handle.end, progress)
    handle.end()
    assert progress == [True]


def test_mcp_server_eviction_callback_reentry(monkeypatch):
    from rudderstack.ai import mcp

    progress = []
    monkeypatch.setattr(mcp, "_states", mcp._Lru("mcp.servers"))
    configure(
        limits={"max_map_entries": 1}, on_error=lambda *_: reenter(lambda: mcp._state_for("second"), progress)
    )
    mcp._state_for("first")
    mcp._state_for("second")
    assert progress == [True]


def test_classifier_queue_notice_callback_reentry(monkeypatch):
    from rudderstack.ai import _classify

    progress = []
    configure(on_error=lambda *_: reenter(lambda: _classify.wait(0), progress))
    monkeypatch.setattr(_classify, "MAX_IN_FLIGHT", 0)
    monkeypatch.setattr(_classify, "MAX_QUEUED", 0)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    _classify._submit(interaction, False, 1, lambda: None, lambda: None, lambda _: None, "evaluation")
    assert progress == [True]


@pytest.mark.parametrize(
    "kind", ["credits", "redact", "analytics", "event_when", "event_properties", "on_error"]
)
def test_crewai_event_callback_reentry(kind):
    from rudderstack.ai import crewai

    progress = []
    recorder = Recorder()
    armed = True

    def callback(*_):
        nonlocal armed
        if armed:
            armed = False

            def again():
                with interaction.activate():
                    crewai._handle_event(
                        source,
                        SimpleNamespace(
                            type="llm_call_started",
                            event_id="nested",
                            call_id="nested",
                            model="gpt-4o",
                            timestamp=now,
                        ),
                    )

            reenter(again, progress)
        return True

    price = callback_price(callback)

    redact = callback_redactor(callback)

    properties = callback_properties(callback)

    def broken(_):
        raise RuntimeError("hook")

    configure(
        analytics=recorder,
        emit_llm_calls=True,
        capture_content=True,
        credits=price if kind == "credits" else broken if kind == "on_error" else None,
        redact=redact if kind == "redact" else False,
        on_error=callback if kind == "on_error" else None,
        event_rules={
            "tools": {
                "lookup": {
                    "event": "looked_up",
                    "when": callback if kind == "event_when" else None,
                    "properties": properties if kind == "event_properties" else None,
                }
            }
        },
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    if kind == "analytics":
        recorder.callback = lambda _: callback()
    now = datetime.now(UTC)
    source = SimpleNamespace(model="gpt-4o", provider="openai")
    if kind.startswith("event_"):
        event = SimpleNamespace(
            type="tool_usage_finished",
            event_id="t",
            timestamp=now,
            tool_name="lookup",
            tool_args={},
            started_at=now,
            finished_at=now,
            failure=None,
            from_cache=False,
            output="ok",
        )
    else:
        event = SimpleNamespace(
            type="llm_call_completed",
            event_id="r",
            call_id="r",
            timestamp=now,
            model="gpt-4o",
            response="answer",
            usage={"input_tokens": 10},
        )
    with interaction.activate():
        crewai._handle_event(source, event)
    interaction.end()
    assert progress == [True]


@pytest.mark.parametrize("threaded", [False, True])
def test_stream_completion_callback_reentry(threaded):
    from rudderstack.ai._proxy import SyncStreamProxy

    recorder = Recorder()
    progress = []
    armed = True

    def credits(_):
        nonlocal armed
        if armed:
            armed = False
            if threaded:
                reenter(stream.finish_cancelled, progress)
            else:
                stream.finish_cancelled()
                progress.append(True)
        return 1

    configure(analytics=recorder, emit_llm_calls=True, credits=credits)
    interaction = start_interaction(user_id="u", emit_prompt=False)

    class Observer:
        def __init__(self):
            self.details = {}

        def finish(self, status, exc):
            interaction.record_call(provider="openai", model="gpt-4o", input_tokens=10)

    stream = SyncStreamProxy(iter([]), Observer(), interaction)
    stream._finish(None)
    interaction.end()
    assert progress == [True]
    assert recorder.named("ai_response_received")[-1]["llm_call_count"] == 1
