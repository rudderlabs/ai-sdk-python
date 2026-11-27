"""What a JSON restore keeps of the message context and of a pending call's content (SDK-6945, SDK-7019).

The shared fixtures cover the portable cases; these cover what they cannot express.
"""

import json
from collections.abc import Mapping
from datetime import UTC, date, datetime
from decimal import Decimal
from enum import Enum
from typing import Any, ClassVar

import pytest

from conftest import has_tracing_extra, reset
from rudderstack.ai import (
    ai_context,
    ai_interaction,
    ai_task,
    configure,
    current_context,
    join_interaction,
    start_interaction,
    track_action,
    track_classification,
    track_limit_reached,
    track_score,
)
from rudderstack.ai._core import WRAPPER_NAME

COOKIES = {"rl_session": '{"id":1760342400123}'}
WINDOW = {"provider": "openai", "model": "gpt-4.1", "input_tokens": 10, "started_ns": 100_000_000}
MESSAGES = [{"role": "user", "parts": [{"type": "text", "content": "Reach me at jane@example.com"}]}]
CONTENT_KEYS = ("input_messages", "input_truncated", "output_text", "output_tool_calls")


class Color(Enum):
    RED = "red"


def on_paused_delivery(monkeypatch, interaction, record):
    """Run ``record`` while pause delivers the paused response, so the call lands after the pause."""
    send = interaction._send

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if event == "ai_response_received" and props.get("response_status") == "paused":
            record()

    monkeypatch.setattr(interaction, "_send", deliver)


def by_interaction(analytics, name, interaction_id):
    return [e for e in analytics.named(name) if e["properties"]["interaction_id"] == interaction_id]


def test_the_writer_leaves_out_only_the_library_key(analytics):
    interaction = start_interaction(
        user_id="u",
        emit_prompt=False,
        context={"app_key": "a", "library": {"name": "app"}, "wrapperLibrary": {"name": "outer"}},
    )
    snapshot = interaction.pause()
    assert snapshot is not None
    # An outer layer's wrapperLibrary is app data; the client sets `library` on every event.
    assert snapshot["context"] == {"app_key": "a", "wrapperLibrary": {"name": "outer"}}


@pytest.mark.parametrize(
    ("value", "written"),
    [
        # {"k":"…"} is 8 bytes around the value; the bound is 32,768 bytes of compact UTF-8 JSON.
        ("x" * 32_759, True),
        ("x" * 32_760, False),
        ("é" * 16_379 + "x", True),  # two bytes each in UTF-8, six as an ASCII escape
        ("é" * 16_380, False),
    ],
    ids=["ascii under", "ascii at", "utf8 under", "utf8 at"],
)
def test_a_context_no_event_can_carry_is_left_out(analytics, value, written):
    interaction = start_interaction(user_id="u", emit_prompt=False, context={"k": value})
    snapshot = interaction.pause()
    assert snapshot is not None
    assert ("context" in snapshot) is written
    if written:
        assert snapshot["context"] == {"k": value}


def test_an_outer_wrapper_library_stays_nested_and_an_old_library_never_reaches_events(analytics):
    interaction = start_interaction(user_id="u", emit_prompt=False)
    snapshot = json.loads(json.dumps(interaction.pause()))
    snapshot["context"] = {
        "app_key": "a",
        "library": {"name": "old-library", "version": "0.0.1"},
        "wrapperLibrary": {"name": "old-wrapper", "version": "0.0.1"},
    }
    restored = start_interaction(resume=snapshot)
    assert restored.id == snapshot["interaction_id"]
    restored.end()
    context = by_interaction(analytics, "ai_response_received", restored.id)[-1]["context"]
    assert context["app_key"] == "a"
    assert context["library"]["name"] == "analytics-python"
    assert context["wrapperLibrary"]["name"] == WRAPPER_NAME
    assert context["wrapperLibrary"]["wrapperLibrary"] == {"name": "old-wrapper", "version": "0.0.1"}
    assert "old-library" not in json.dumps(context)


def test_client_normalised_context_values_restore_as_sent_in_process(analytics):
    context = {
        "aware": datetime(2026, 11, 27, 12, 0, tzinfo=UTC),
        "naive": datetime(2026, 11, 27, 12, 0),
        "day": date(2026, 11, 27),
        "amount": Decimal("1.5"),
        "tags": {"x"},
        "pair": (1, 2),
        "color": Color.RED,
        "raw": b"bytes",
        1: "int key",
        "nested": {"amount": Decimal("2.5")},
        "unencodable": object(),
    }
    sent = []
    for json_restore in (False, True):
        interaction = start_interaction(user_id="u", emit_prompt=False, context=context, cookies=COOKIES)
        snapshot = interaction.pause()
        assert snapshot is not None
        if json_restore:
            interaction = start_interaction(resume=json.loads(json.dumps(snapshot)))
        else:
            interaction.resume()
        interaction.end()
        sent.append(by_interaction(analytics, "ai_response_received", interaction.id)[-1]["context"])
    in_process, restored = sent
    assert restored == in_process
    assert in_process["sessionId"] == 1760342400123
    assert in_process["amount"] == 1.5
    assert in_process["1"] == "int key"
    assert "unencodable" not in in_process


# The harness fixture imports OpenTelemetry, so skip before it is set up.
@pytest.mark.skipif(not has_tracing_extra(), reason="requires tracing extra")
def test_a_restored_run_tags_spans_with_the_cookie_session(make_harness):
    from tracing_support import GEN_AI_ATTRS

    attributes = {k: v for k, v in GEN_AI_ATTRS.items() if k != "gen_ai.conversation.id"}
    h = make_harness()
    paused = start_interaction(user_id="u", emit_prompt=False, cookies=COOKIES)
    snapshot = json.loads(json.dumps(paused.pause()))
    paused.resume()
    with paused.activate(), h.tracer.start_as_current_span("in process", attributes=attributes):
        pass
    paused.end()
    restored = start_interaction(resume=snapshot)
    assert restored.session_id == paused.session_id == 1760342400123
    with restored.activate(), h.tracer.start_as_current_span("restored", attributes=attributes):
        pass
    restored.end()
    sessions = {
        e["properties"]["span_name"]: e["properties"].get("session_id")
        for e in h.events()
        if "span_name" in e["properties"]
    }
    assert sessions == {"in process": "1760342400123", "restored": "1760342400123"}


def test_input_truncated_round_trips(analytics, monkeypatch):
    configure(emit_llm_calls=True, capture_content=True)
    long = [{"role": "user", "parts": [{"type": "text", "content": "x" * 32_001}]}]
    sent = []
    for json_restore in (False, True):
        interaction = start_interaction(user_id="u", emit_prompt=False)
        on_paused_delivery(
            monkeypatch,
            interaction,
            lambda i=interaction: i.record_span_call(**WINDOW, ended_ns=110_000_000, input_messages=long),
        )
        snapshot = json.loads(json.dumps(interaction.pause()))
        if json_restore:
            [pending] = snapshot["pending_calls"]
            assert pending["input_truncated"] is True
            interaction = start_interaction(resume=snapshot)
        else:
            interaction.resume()
        interaction.end()
        [event] = by_interaction(analytics, "ai_llm_response_received", interaction.id)
        sent.append({k: event["properties"].get(k) for k in CONTENT_KEYS})
    assert sent[0]["input_truncated"] is True
    assert sent[1] == sent[0]


def test_restored_content_is_sent_as_stored_without_masking_again(analytics, monkeypatch):
    masked = []

    def redact(text):
        masked.append(text)
        return text

    configure(emit_llm_calls=True, capture_content=True, redact=redact)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    on_paused_delivery(
        monkeypatch,
        interaction,
        lambda: interaction.record_span_call(
            **WINDOW, ended_ns=110_000_000, input_messages=MESSAGES, output_text="Sent to jane@example.com."
        ),
    )
    snapshot = json.loads(json.dumps(interaction.pause()))
    [pending] = snapshot["pending_calls"]
    masked.clear()
    restored = start_interaction(resume=snapshot)
    restored.end()
    [event] = by_interaction(analytics, "ai_llm_response_received", restored.id)
    assert event["properties"]["output_text"] == pending["output_text"] == "Sent to [email]."
    assert event["properties"]["input_messages"] == pending["input_messages"]
    assert masked == []


def test_no_content_is_written_for_a_call_whose_event_was_sent(analytics, monkeypatch):
    configure(emit_llm_calls=True, capture_content=True)
    interaction = start_interaction(user_id="u", emit_prompt=False)

    def record():
        # The wrapper's event goes out at once, without content; its span twin then brings content.
        interaction._record(**WINDOW, ended_ns=110_000_000)
        interaction.record_span_call(
            **WINDOW, ended_ns=110_000_000, input_messages=MESSAGES, output_text="span answer"
        )

    on_paused_delivery(monkeypatch, interaction, record)
    snapshot = json.loads(json.dumps(interaction.pause()))
    [pending] = snapshot["pending_calls"]
    assert pending["matched"] is True
    assert pending.get("call_event_pending") is not True
    assert not [k for k in CONTENT_KEYS if k in pending]
    assert "span answer" not in json.dumps(snapshot)


def test_no_content_is_written_from_span_only_capture(analytics, monkeypatch):
    configure(emit_llm_calls=True, emit_spans=True, capture_content={"llm_calls": False, "spans": True})
    interaction = start_interaction(user_id="u", emit_prompt=False)
    on_paused_delivery(
        monkeypatch,
        interaction,
        lambda: interaction._record(
            **WINDOW,
            ended_ns=110_000_000,
            usage_known=False,
            input_messages=MESSAGES,
            output_text="span answer",
        ),
    )
    snapshot = json.loads(json.dumps(interaction.pause()))
    [pending] = snapshot["pending_calls"]
    assert pending["call_event_pending"] is True
    assert not [k for k in CONTENT_KEYS if k in pending]
    assert "span answer" not in json.dumps(snapshot)


def test_a_snapshot_without_the_new_keys_restores_as_before(analytics, monkeypatch):
    configure(emit_llm_calls=True, capture_content=True)
    interaction = start_interaction(user_id="u", emit_prompt=False, context={"app_key": "a"}, cookies=COOKIES)
    on_paused_delivery(
        monkeypatch,
        interaction,
        lambda: interaction.record_span_call(**WINDOW, ended_ns=110_000_000, output_text="answer"),
    )
    snapshot: dict[str, Any] = json.loads(json.dumps(interaction.pause()))
    for key in ("context", "session_id"):
        snapshot.pop(key, None)
    for key in CONTENT_KEYS:
        snapshot["pending_calls"][0].pop(key, None)
    restored = start_interaction(resume=snapshot, context={"request_key": "r"})
    assert restored.session_id is None
    restored.end()
    for name in ("ai_response_received", "ai_llm_response_received"):
        event = by_interaction(analytics, name, restored.id)[-1]
        context = {k: v for k, v in event["context"].items() if k not in ("library", "wrapperLibrary")}
        assert context == {"request_key": "r"}
    [call] = by_interaction(analytics, "ai_llm_response_received", restored.id)
    assert not [k for k in CONTENT_KEYS if k in call["properties"]]


# ----------------------------------------------------------------------------- restore edge cases


class NullClient:
    def track(self, **_kw: Any) -> bool:
        return True

    def flush(self) -> None:
        pass


@pytest.fixture
def quiet():
    """A client that takes anything: the events of these tests carry values a strict server would reject."""
    reset()
    configure(analytics=NullClient())
    yield
    reset()


def app_context(event):
    return {k: v for k, v in event["context"].items() if k not in ("library", "wrapperLibrary")}


def send_helpers(interaction):
    track_action(
        "copied_response", interaction_id=interaction.id, conversation_id=interaction.conversation_id
    )
    track_limit_reached("rate_limit", interaction_id=interaction.id)
    track_score(
        interaction_id=interaction.id,
        conversation_id=interaction.conversation_id,
        evaluation_name="q",
        evaluator="custom",
        score_value=0.5,
    )
    track_classification(
        interaction_id=interaction.id,
        conversation_id=interaction.conversation_id,
        intent="other",
        outcome="resolved",
        classifier="custom",
    )
    with join_interaction(interaction.id):
        track_action("shared", interaction_id=interaction.id, conversation_id=interaction.conversation_id)


HELPER_EVENTS = ("ai_user_action", "ai_limit_reached", "ai_evaluation_score", "ai_classification")


def helper_contexts(analytics):
    sent = [e for e in analytics.events if e["event"] in HELPER_EVENTS]
    return [(e["event"], app_context(e)) for e in sent]


def test_helpers_in_a_json_restored_interaction_send_the_runs_context(analytics):
    with ai_interaction(user_id="u", emit_prompt=False, context={"app": "a"}, cookies=COOKIES) as run:
        snapshot = json.loads(json.dumps(run.pause()))
        run.resume()
        send_helpers(run)
    in_process = helper_contexts(analytics)
    seen = len(analytics.events)
    with ai_interaction(resume=snapshot) as restored:
        send_helpers(restored)
    restored_contexts = [
        (e["event"], app_context(e)) for e in analytics.events[seen:] if e["event"] in HELPER_EVENTS
    ]
    assert in_process
    assert {c["app"] for _, c in in_process} == {"a"}
    assert all(c["sessionId"] == 1760342400123 for _, c in in_process)
    assert restored_contexts == in_process


def test_helpers_in_a_json_restored_task_send_the_runs_context(analytics):
    with ai_context(context={"app": "t"}), ai_task("job") as run:
        snapshot = json.loads(json.dumps(run.pause()))
        run.resume()
        send_helpers(run)
    in_process = helper_contexts(analytics)
    seen = len(analytics.events)
    with ai_task("job", resume=snapshot) as restored:
        send_helpers(restored)
    restored_contexts = [
        (e["event"], app_context(e)) for e in analytics.events[seen:] if e["event"] in HELPER_EVENTS
    ]
    assert in_process
    assert {c.get("app") for _, c in in_process} == {"t"}
    assert restored_contexts == in_process


def test_a_snapshot_is_strict_json_with_non_finite_numbers_as_null(quiet, monkeypatch):
    configure(emit_llm_calls=True, capture_content=True)
    interaction = start_interaction(
        user_id="u", emit_prompt=False, context={"score": float("nan"), "n": {"x": [float("-inf")]}}
    )
    on_paused_delivery(
        monkeypatch,
        interaction,
        lambda: interaction.record_span_call(
            **WINDOW,
            ended_ns=110_000_000,
            input_messages=[
                {"role": "user", "parts": [{"type": "text", "content": "hi", "w": float("nan")}]}
            ],
            output_tool_calls=[{"name": "t", "arguments": {"x": float("inf")}}],
        ),
    )
    snapshot = interaction.pause()
    assert snapshot is not None
    strict = json.loads(json.dumps(snapshot, allow_nan=False))
    assert strict["context"] == {"score": None, "n": {"x": [None]}}
    [pending] = strict["pending_calls"]
    assert pending["output_tool_calls"] == [{"name": "t", "arguments": {"x": None}}]
    assert pending["input_messages"][0]["parts"][0]["w"] is None


def test_the_snapshot_shares_no_content_with_the_live_paused_call(analytics, monkeypatch):
    configure(emit_llm_calls=True, capture_content=True)
    interaction = start_interaction(user_id="u", emit_prompt=False, context={"nested": {"k": "v"}})
    on_paused_delivery(
        monkeypatch,
        interaction,
        lambda: interaction.record_span_call(
            **WINDOW,
            ended_ns=110_000_000,
            input_messages=MESSAGES,
            output_tool_calls=[{"name": "t", "arguments": {"a": 1}}],
        ),
    )
    snapshot = interaction.pause()
    assert snapshot is not None
    [pending] = snapshot["pending_calls"]
    pending["input_messages"][0]["role"] = "changed"
    pending["output_tool_calls"][0]["arguments"]["a"] = 2
    snapshot["context"]["nested"]["k"] = "changed"
    interaction.resume()
    interaction.end()
    [event] = by_interaction(analytics, "ai_llm_response_received", interaction.id)
    assert event["properties"]["input_messages"][0]["role"] == "user"
    assert event["properties"]["output_tool_calls"][0]["arguments"] == {"a": 1}
    assert by_interaction(analytics, "ai_response_received", interaction.id)[-1]["context"]["nested"] == {
        "k": "v"
    }


def test_a_restored_run_shares_no_content_with_the_snapshot_object(analytics, monkeypatch):
    configure(emit_llm_calls=True, capture_content=True)
    interaction = start_interaction(user_id="u", emit_prompt=False, context={"nested": {"k": "v"}})
    on_paused_delivery(
        monkeypatch,
        interaction,
        lambda: interaction.record_span_call(
            **WINDOW,
            ended_ns=110_000_000,
            input_messages=MESSAGES,
            output_tool_calls=[{"name": "t", "arguments": {"a": 1}}],
        ),
    )
    snapshot = json.loads(json.dumps(interaction.pause()))
    restored = start_interaction(resume=snapshot)
    [pending] = snapshot["pending_calls"]
    pending["input_messages"][0]["role"] = "changed"
    pending["output_tool_calls"][0]["arguments"]["a"] = 2
    snapshot["context"]["nested"]["k"] = "changed"
    restored.end()
    [event] = by_interaction(analytics, "ai_llm_response_received", restored.id)
    assert event["properties"]["input_messages"][0]["role"] == "user"
    assert event["properties"]["output_tool_calls"][0]["arguments"] == {"a": 1}
    assert by_interaction(analytics, "ai_response_received", restored.id)[-1]["context"]["nested"] == {
        "k": "v"
    }


class Reentrant(Decimal):
    """An app serializer that pauses the run it is serialized for."""

    state: ClassVar[dict[str, Any]] = {}

    def __float__(self):
        self.state["calls"] += 1
        run = self.state.get("run")
        if run is not None and self.state.get("arm"):
            self.state["arm"] = False
            self.state["nested"].append(run.pause() is not None)
        return 1.5


def test_the_snapshot_context_runs_in_a_callback_scope(analytics, monkeypatch):
    errors = []
    configure(on_error=lambda _e, info: errors.append((info["kind"], info.get("reason"))))
    state: dict[str, Any] = {"calls": 0, "nested": []}
    Reentrant.state = state
    run = start_interaction(user_id="u", emit_prompt=False, context={"amount": Reentrant("1.5")})
    state["run"] = run
    # The pause that pauses: a pause from the serializer is refused as an SDK callback's would be. Armed
    # once the paused response is out, so that it is the snapshot's own serializer run that re-enters.
    send = run._send

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if props.get("response_status") == "paused":
            state["arm"] = True

    monkeypatch.setattr(run, "_send", deliver)
    first = run.pause()
    assert first is not None
    assert first["context"] == {"amount": 1.5}
    assert state["nested"] == [False]
    assert ("pause_refused", "in_callback") in errors
    # Paused already: nothing is sent and no app serializer runs for the repeated snapshot.
    state["calls"] = 0
    again = run.pause()
    assert again is not None
    assert again["context"] == {"amount": 1.5}
    assert state["calls"] == 0


def test_a_repeated_pause_reuses_the_context_form_and_a_new_pause_takes_a_fresh_one(analytics):
    context = {"k": 1}
    run = start_interaction(user_id="u", emit_prompt=False, context=context)
    first = run.pause()
    context["k"] = 2
    again = run.pause()
    assert first is not None
    assert again is not None
    assert first["context"] == again["context"] == {"k": 1}
    run.resume()
    renewed = run.pause()
    assert renewed is not None
    assert renewed["context"] == {"k": 2}


def test_a_truncation_flag_without_messages_is_ignored_on_restore(analytics, monkeypatch):
    configure(emit_llm_calls=True, capture_content=True)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    on_paused_delivery(
        monkeypatch,
        interaction,
        lambda: interaction.record_span_call(**WINDOW, ended_ns=110_000_000, output_text="answer"),
    )
    snapshot = json.loads(json.dumps(interaction.pause()))
    snapshot["pending_calls"][0]["input_truncated"] = True
    restored = start_interaction(resume=snapshot)
    assert restored.id == snapshot["interaction_id"]
    restored.end()
    [event] = by_interaction(analytics, "ai_llm_response_received", restored.id)
    assert event["properties"]["output_text"] == "answer"
    assert "input_truncated" not in event["properties"]


def test_content_checks_apply_to_pending_calls_only(analytics):
    paused = start_interaction(user_id="u", emit_prompt=False)
    paused.record_tool_call(tool_call_ids=["c1"], tool_names=["search"])
    snapshot = json.loads(json.dumps(paused.pause()))
    [tool] = snapshot["pending_tools"]
    tool["output_text"] = 5
    tool["input_messages"] = [{"no": "role"}]
    restored = start_interaction(resume=snapshot)
    assert restored.id == snapshot["interaction_id"]
    restored.end()


def restoring_snapshot(context, monkeypatch=None):
    interaction = start_interaction(user_id="u", emit_prompt=False, context=context, cookies=COOKIES)
    return json.loads(json.dumps(interaction.pause()))


def test_the_restoring_contexts_live_object_wins_at_every_send(analytics):
    configure(emit_llm_calls=True)
    snapshot = restoring_snapshot({"snap_only": "s", "shared": "snap", "both": "snap"})
    live = {"live_only": "l", "both": "live"}
    restored = start_interaction(resume=snapshot, context=live)

    def call_context():
        restored.record_call(provider="openai", model="gpt-4.1", input_tokens=1)
        return app_context(analytics.named("ai_llm_response_received")[-1])

    assert call_context() == {
        "snap_only": "s",
        "shared": "snap",
        "both": "live",
        "live_only": "l",
        "sessionId": 1760342400123,
    }
    live["live_only"] = "changed"  # a changed key
    live["added"] = 1  # a new key
    live["shared"] = "live now"  # a key the snapshot also has
    expected = {
        "snap_only": "s",
        "shared": "live now",
        "both": "live",
        "live_only": "changed",
        "added": 1,
        "sessionId": 1760342400123,
    }
    assert call_context() == expected
    # The same view for the run's helpers, join's saved context and the end event.
    with ai_interaction(resume=snapshot, context=live) as other:
        live["late"] = True
        send_helpers(other)
        actions = [e for e in analytics.events if e["event"] == "ai_user_action"]
        assert app_context(actions[-2])["late"] is True  # the body's helpers read it at each send
        helper = actions[-1]  # through join: the run's live context
        assert app_context(helper)["late"] is True
        assert app_context(helper)["shared"] == "live now"
        assert app_context(helper)["snap_only"] == "s"
    end = by_interaction(analytics, "ai_response_received", other.id)[-1]
    assert app_context(end)["late"] is True
    live["after"] = 1
    restored.end()
    assert app_context(by_interaction(analytics, "ai_response_received", restored.id)[-1])["after"] == 1


def test_without_a_snapshot_context_the_restoring_context_is_the_object_as_before(analytics):
    snapshot = json.loads(json.dumps(start_interaction(user_id="u", emit_prompt=False).pause()))
    assert "context" not in snapshot
    live = {"k": "v"}
    restored = start_interaction(resume=snapshot, context=live)
    assert restored._track_context is live
    assert restored._message_context is live


def test_the_snapshot_context_is_what_events_send_for_a_client_normalised_object(analytics):
    class Amount(Decimal):
        def __float__(self):
            return 2.5

    class Moment(datetime):
        pass

    context = {
        "amount": Amount("1"),
        "moment": Moment(2026, 11, 27, 12, 0),
        "pair": ({"x"}, [Decimal("0.5")]),
        "nested": {"color": Color.RED, 2: b"b"},
    }
    sent = []
    for json_restore in (False, True):
        interaction = start_interaction(user_id="u", emit_prompt=False, context=context)
        snapshot = interaction.pause()
        assert snapshot is not None
        if json_restore:
            interaction = start_interaction(resume=json.loads(json.dumps(snapshot)))
        else:
            interaction.resume()
        interaction.end()
        sent.append(by_interaction(analytics, "ai_response_received", interaction.id)[-1]["context"])
    assert sent[1] == sent[0]
    assert sent[0]["amount"] == 2.5


def test_the_snapshot_holds_the_content_as_the_event_fits_it(analytics, monkeypatch):
    configure(emit_llm_calls=True, capture_content=True)
    big = [{"role": "user", "parts": [{"type": "text", "content": f"{i}" * 20_000}]} for i in range(30)]
    sent = []
    snapshot = None
    for json_restore in (False, True):
        interaction = start_interaction(user_id="u", emit_prompt=False)
        on_paused_delivery(
            monkeypatch,
            interaction,
            lambda i=interaction: i.record_span_call(
                **WINDOW, ended_ns=110_000_000, input_messages=big, output_text="answer"
            ),
        )
        paused = json.loads(json.dumps(interaction.pause()))
        if json_restore:
            snapshot = paused
            interaction = start_interaction(resume=paused)
        else:
            interaction.resume()
        interaction.end()
        [event] = by_interaction(analytics, "ai_llm_response_received", interaction.id)
        sent.append({k: event["properties"].get(k) for k in CONTENT_KEYS})
    assert snapshot is not None
    [pending] = snapshot["pending_calls"]
    assert len(json.dumps(pending["input_messages"])) < 30_000
    assert {k: pending.get(k) for k in CONTENT_KEYS} == sent[0]
    assert sent[1] == sent[0]
    assert sent[0]["input_truncated"] is True


def test_no_context_is_written_when_every_value_is_dropped(analytics):
    interaction = start_interaction(user_id="u", emit_prompt=False, context={"o": object()})
    snapshot = interaction.pause()
    assert snapshot is not None
    assert "context" not in snapshot


class CountingMapping(Mapping):
    def __init__(self, data):
        self.data = data
        self.reads = 0

    def __getitem__(self, key):
        self.reads += 1
        return self.data[key]

    def __iter__(self):
        return iter(self.data)

    def __len__(self):
        return len(self.data)


def test_the_live_merge_reads_linearly_per_send(analytics):
    configure(emit_llm_calls=True)
    snapshot = restoring_snapshot({f"s{i}": i for i in range(1000)})
    live = CountingMapping({f"l{i}": i for i in range(1000)})
    restored = start_interaction(resume=snapshot, context=live)
    live.reads = 0
    restored.record_call(provider="openai", model="gpt-4.1", input_tokens=1)
    assert live.reads <= len(live.data) + 5
    assert len(app_context(analytics.named("ai_llm_response_received")[-1])) >= 2000


def test_a_nested_task_in_a_restored_body_does_not_send_the_cookie_session(analytics):
    with ai_interaction(user_id="u", emit_prompt=False, context={"app": "a"}, cookies=COOKIES) as run:
        snapshot = json.loads(json.dumps(run.pause()))
        run.resume()
        with ai_task("child"):
            pass
        track_action("copied_response", interaction_id=run.id, conversation_id=run.conversation_id)
    in_process = {e["event"]: app_context(e) for e in analytics.events if e["event"] == "ai_user_action"}
    child_in_process = app_context(by_task(analytics)[-1])
    seen = len(analytics.events)
    with ai_interaction(resume=snapshot) as restored:
        assert type(current_context().context) is dict
        assert json.dumps(current_context().context) == '{"app": "a"}'
        current_context().context["k"] = 1
        with ai_task("child"):
            pass
        track_action("copied_response", interaction_id=restored.id, conversation_id=restored.conversation_id)
    new = analytics.events[seen:]
    child = app_context([e for e in new if e["properties"].get("task_name") == "child"][-1])
    action = app_context([e for e in new if e["event"] == "ai_user_action"][-1])
    assert child_in_process == {"app": "a"}
    assert child == {"app": "a", "k": 1}
    assert action == {**in_process["ai_user_action"], "k": 1}
    assert action["sessionId"] == 1760342400123


def by_task(analytics):
    return [e for e in analytics.events if e["properties"].get("task_name") == "child"]


def test_an_empty_live_context_is_read_at_every_send(analytics):
    configure(emit_llm_calls=True)
    snapshot = restoring_snapshot({"a": 1})
    live: dict = {}
    restored = start_interaction(resume=snapshot, context=live)
    live["b"] = 2
    restored.record_call(provider="openai", model="gpt-4.1", input_tokens=1)
    assert app_context(analytics.named("ai_llm_response_received")[-1])["b"] == 2


def test_an_unserializable_app_session_id_is_not_replaced_by_the_cookie_session(analytics):
    with ai_interaction(
        user_id="u", emit_prompt=False, context={"sessionId": object()}, cookies=COOKIES
    ) as run:
        snapshot = json.loads(json.dumps(run.pause()))
        run.resume()
    assert "sessionId" not in analytics.events[-1]["context"]
    assert "session_id" not in snapshot
    seen = len(analytics.events)
    with ai_interaction(resume=snapshot):
        pass
    assert all("sessionId" not in e["context"] for e in analytics.events[seen:])


OTHER_COOKIES = {"rl_session": '{"id":1760342499999}'}


def nested_action_context(analytics, open_parent, open_child):
    """The context a helper sends inside a fresh child run opened under the parent."""
    with open_parent():
        with open_child() as child:
            seen = len(analytics.events)
            track_action("copied_response", interaction_id=child.id, conversation_id=child.conversation_id)
    return app_context([e for e in analytics.events[seen:] if e["event"] == "ai_user_action"][-1])


def restored_parent(analytics):
    with ai_interaction(user_id="u", emit_prompt=False, context={"app": "a"}, cookies=COOKIES) as run:
        snapshot = json.loads(json.dumps(run.pause()))
        run.resume()
    return lambda: ai_interaction(resume=snapshot)


def live_parent():
    return lambda: ai_interaction(user_id="u", emit_prompt=False, context={"app": "a"}, cookies=COOKIES)


def test_a_fresh_nested_task_under_a_restored_run_sends_what_it_sends_under_a_live_one(analytics):
    def child():
        return ai_task("child")

    expected = nested_action_context(analytics, live_parent(), child)
    assert "sessionId" not in expected
    assert nested_action_context(analytics, restored_parent(analytics), child) == expected


def test_a_fresh_nested_interaction_under_a_restored_run_sends_its_own_cookie_session(analytics):
    def child():
        return ai_interaction(
            user_id="c", emit_prompt=False, cookies=OTHER_COOKIES, identity_from_cookies=True
        )

    expected = nested_action_context(analytics, live_parent(), child)
    assert expected["sessionId"] == 1760342499999
    assert nested_action_context(analytics, restored_parent(analytics), child) == expected


def test_a_fresh_nested_interaction_without_cookies_under_a_restored_run_sends_no_session(analytics):
    def child():
        return ai_interaction(user_id="c", emit_prompt=False)

    assert "sessionId" not in nested_action_context(analytics, restored_parent(analytics), child)


def test_helpers_in_a_restored_body_read_the_live_context_at_each_send(analytics):
    snapshot = restoring_snapshot({"snap": "s", "app": "snap"})
    live = {"app": "before"}
    with ai_interaction(resume=snapshot, context=live) as restored:
        live["app"] = "after"
        track_action("copied_response", interaction_id=restored.id, conversation_id=restored.conversation_id)
    with ai_context(context=live), ai_task("job", resume=snapshot) as task:
        live["app"] = "later"
        track_action("copied_response", interaction_id=task.id, conversation_id=task.conversation_id)
    sent = [app_context(e) for e in analytics.named("ai_user_action")]
    assert [(c["app"], c["snap"]) for c in sent] == [("after", "s"), ("later", "s")]


def test_a_restored_body_without_a_live_context_shares_the_runs_context(analytics):
    snapshot = restoring_snapshot({"app": "snap"})
    with ai_interaction(resume=snapshot) as restored:
        current_context().context["app"] = "changed"
        track_action("copied_response", interaction_id=restored.id, conversation_id=restored.conversation_id)
    assert app_context(analytics.named("ai_user_action")[-1])["app"] == "changed"
    assert app_context(by_interaction(analytics, "ai_response_received", restored.id)[-1])["app"] == "changed"
