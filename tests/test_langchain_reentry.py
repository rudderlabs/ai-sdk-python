import gc
import signal
import subprocess
import sys
import threading
from concurrent.futures import Future
from pathlib import Path
from uuid import uuid4

import pytest

import rudderstack.ai.langchain as integration
from rudderstack.ai import Interaction, configure
from rudderstack.ai.langchain import RudderStackCallbackHandler


def open_call(handler):
    root, run_id = uuid4(), uuid4()
    handler.on_chain_start({}, {}, run_id=root, metadata={"user_id": "u"})
    handler.on_chat_model_start(
        {},
        [[]],
        run_id=run_id,
        parent_run_id=root,
        metadata={"ls_provider": "openai"},
        invocation_params={"model": "gpt-4o"},
    )
    return handler._runs[root].interaction, run_id


def run_without_hanging(action):
    result = Future()

    def run():
        try:
            action()
        except BaseException as error:
            result.set_exception(error)
        else:
            result.set_result(None)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(5)
    assert not thread.is_alive(), "re-entry hung on the handler's lock"
    result.result()


def test_a_finalizer_can_end_an_interaction_while_the_handler_lock_is_held(analytics):
    configure(emit_llm_calls=True)
    handler = RudderStackCallbackHandler()
    first, _ = open_call(handler)

    class Finalizer:
        def __del__(self):
            first.end()

    def reenter():
        with handler._lock:
            gc.disable()
            try:
                cycle = Finalizer()
                cycle.cycle = cycle
                del cycle
            finally:
                gc.enable()
            gc.collect()

    run_without_hanging(reenter)
    assert first.ended
    assert analytics.one("ai_llm_response_received")["properties"]["error_type"] == "cancelled"
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1


@pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="requires SIGUSR1")
def test_signal_handler_can_end_an_interaction_while_the_handler_lock_is_held():
    script = """
import runpy
import signal
import sys

from rudderstack.ai.langchain import RudderStackCallbackHandler

handler = RudderStackCallbackHandler()
first, run_id = runpy.run_path(sys.argv[1])["open_call"](handler)
previous = signal.signal(signal.SIGUSR1, lambda *_: first.end())
try:
    with handler._lock:
        signal.raise_signal(signal.SIGUSR1)
finally:
    signal.signal(signal.SIGUSR1, previous)
assert first.ended
assert run_id not in handler._runs
"""
    subprocess.run([sys.executable, "-c", script, str(Path(__file__).resolve())], check=True, timeout=20)


def test_sweep_tolerates_detaching_a_run_while_checking_for_ended_interactions(analytics, monkeypatch):
    now = 1000.0
    monkeypatch.setattr(integration, "_clock", lambda: now)
    handler = RudderStackCallbackHandler()
    first_id, other_id = uuid4(), uuid4()
    handler.on_chain_start({}, {}, run_id=first_id, metadata={"user_id": "u"})
    handler.on_chain_start({}, {}, run_id=other_id, metadata={"user_id": "u"})
    first = handler._runs[first_id].interaction
    first.end()
    ended = Interaction.ended
    detached = False

    def reenter(interaction):
        nonlocal detached
        if interaction is first and not detached:
            detached = True
            handler._detach(other_id)
        return ended.__get__(interaction)

    monkeypatch.setattr(Interaction, "ended", property(reenter))
    now += integration.SWEEP_EVERY_S
    run_without_hanging(handler._sweep)
    assert detached
    assert not handler._runs
