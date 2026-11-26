"""Queued delivery and invalidated credits must survive callbacks and handoff."""

import json
import threading

import pytest

from rudderstack.ai import configure, start_interaction


class Recorder:
    def __init__(self):
        self.events = []
        self.callback = None

    def track(self, *args, **kwargs):
        self.events.append(kwargs)
        if self.callback:
            self.callback(kwargs)

    def named(self, name):
        return [event["properties"] for event in self.events if event["event"] == name]


WINDOW = {"provider": "openai", "model": "gpt-4o", "started_ns": 100_000_000, "ended_ns": 110_000_000}
MODES = ["segment", "in-process", "json"]


def pending(recorder, mode, initial):
    interaction = start_interaction(user_id="u", emit_prompt=False)
    if mode == "segment":
        initial(interaction)
        return interaction

    def paused(event):
        if event["event"] == "ai_response_received" and event["properties"]["response_status"] == "paused":
            recorder.callback = None
            initial(interaction)

    recorder.callback = paused
    snapshot = interaction.pause()
    recorder.callback = None
    if mode == "json":
        return start_interaction(resume=json.loads(json.dumps(snapshot)))
    interaction.resume()
    return interaction


def invoke(callback, threaded, progress):
    if threaded:
        worker = threading.Thread(target=callback, daemon=True)
        worker.start()
        worker.join(1)
        progress.append(not worker.is_alive())
    else:
        callback()
        progress.append(True)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("threaded", [False, True])
@pytest.mark.parametrize("drain", ["pause", "ready"])
@pytest.mark.parametrize("overflow", [False, True])
def test_queued_calls_delivered_once(mode, threaded, drain, overflow):
    recorder = Recorder()
    configure(
        analytics=recorder,
        emit_llm_calls=True,
        credits=None,
        on_error=None,
        limits={"max_calls_per_interaction": 1} if overflow else {"max_calls_per_interaction": 500},
    )

    def initial(interaction):
        interaction.record_span_call(**WINDOW, response_id="barrier", input_tokens=10)
        interaction.record_call(provider="openai", model="gpt-4o", response_id="second", input_tokens=20)

    interaction = pending(recorder, mode, initial)
    progress = []

    def callback(event):
        if (
            event["event"] == "ai_llm_response_received"
            and event["properties"].get("response_id") == "barrier"
        ):
            recorder.callback = None
            invoke(
                lambda: interaction.record_call(
                    provider="openai", model="gpt-4o", response_id="third", input_tokens=30
                ),
                threaded,
                progress,
            )

    recorder.callback = callback
    if drain == "ready":
        interaction.record_call(**WINDOW, response_id="barrier", input_tokens=10)
    interaction.pause()
    interaction.resume()
    interaction.end()
    calls = recorder.named("ai_llm_response_received")
    responses = recorder.named("ai_response_received")
    assert progress == [True]
    if not overflow:
        assert [call.get("response_id") for call in calls] == ["barrier", "second", "third"]
    else:
        assert calls[0]["response_id"] == "barrier"
    assert (
        sum(call["input_tokens"] for call in calls)
        == sum(response["total_input_tokens"] for response in responses)
        == 60
    )
    assert sum(response["llm_call_count"] for response in responses) == 3


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("threaded", [False, True])
@pytest.mark.parametrize("field", ["agent_name", "call_purpose", "fallback_used", "byok", "usage"])
def test_throwing_retry_omits_invalidated_credits(mode, threaded, field):
    recorder = Recorder()
    armed = False
    attempts = []
    errors = []
    progress = []

    def hook(call):
        if not armed:
            return 1
        attempts.append(call)
        if len(attempts) == 1:

            def update():
                if field == "usage":
                    interaction.record_call(**WINDOW, response_id="retry", input_tokens=100)
                else:
                    value = True if field in ("fallback_used", "byok") else "answer"
                    interaction.record_span_call(
                        **WINDOW, response_id="retry", input_tokens=10, **{field: value}
                    )

            invoke(update, threaded, progress)
            return 10
        raise ValueError("retry failed")

    configure(
        analytics=recorder,
        emit_llm_calls=True,
        credits=hook,
        limits={"max_calls_per_interaction": 500},
        on_error=lambda exc, info: errors.append(info),
    )
    interaction = pending(
        recorder, mode, lambda i: i.record_span_call(**WINDOW, response_id="retry", input_tokens=10)
    )
    armed = True
    # Start repricing without pre-populating the field the first hook will change.
    seed = {"call_purpose": "seed"} if field == "agent_name" else {"agent_name": "seed"}
    interaction.record_span_call(**WINDOW, response_id="retry", input_tokens=10, **seed)
    interaction.end()
    assert progress == [True]
    assert len(attempts) == 2
    if field == "usage":
        assert [call.input_tokens for call in attempts] == [10, 100]
    else:
        assert getattr(attempts[0], field) != getattr(attempts[1], field)
    assert [(error["kind"], error["where"]) for error in errors] == [("user_callback", "credits")]
    assert "credits" not in recorder.named("ai_llm_response_received")[-1]
    assert "total_credits" not in recorder.named("ai_response_received")[-1]
    assert all("credits" not in row for row in recorder.named("ai_response_received")[-1]["usage_breakdown"])


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("path", ["repeat", "twin"])
@pytest.mark.parametrize("action", ["pause", "end", "record", "read"])
def test_unstable_notice_releases_lock(mode, path, action):
    recorder = Recorder()
    armed = False
    attempts = []
    errors = []
    progress = []
    workers = []

    def hook(call):
        if armed:
            attempts.append(call)
            interaction.record_span_call(
                **WINDOW, response_id="unstable", input_tokens=10, byok=not call.byok
            )
        return call.input_tokens

    def error(exc, info):
        nonlocal armed
        errors.append(info)
        if info["kind"] != "credits_unstable":
            return
        armed = False

        def work():
            if action == "pause":
                interaction.pause()
            elif action == "end":
                interaction.end()
            elif action == "record":
                interaction.record_call(
                    provider="openai", model="gpt-4o", response_id="worker", input_tokens=20
                )
            else:
                # Reading a snapshot also needs the interaction lock.
                with interaction._lock:
                    _ = interaction._call_count

        worker = threading.Thread(target=work, daemon=True)
        workers.append(worker)
        worker.start()
        worker.join(1)
        progress.append(not worker.is_alive())

    configure(
        analytics=recorder,
        emit_llm_calls=True,
        credits=hook,
        limits={"max_calls_per_interaction": 500},
        on_error=error,
    )
    interaction = pending(
        recorder, mode, lambda i: i.record_span_call(**WINDOW, response_id="unstable", input_tokens=10)
    )
    armed = True
    if path == "twin":
        interaction.record_call(**WINDOW, response_id="unstable", input_tokens=100)
    else:
        interaction.record_span_call(**WINDOW, response_id="unstable", input_tokens=10, agent_name="planner")
    for worker in workers:
        worker.join(1)
    interaction.end()
    assert len(attempts) == 3
    assert progress == [True], "error callback held the interaction lock while waiting for its worker"
    assert [(info["kind"], info["where"]) for info in errors] == [("credits_unstable", "credits")]
