"""What a JSON restore keeps of the message context and of a pending call's content (SDK-6945, SDK-7019).

The shared fixtures cover the portable cases; these cover what they cannot express.
"""

import json
from datetime import UTC, date, datetime
from decimal import Decimal
from enum import Enum
from typing import Any

import pytest

from rudderstack.ai import configure, start_interaction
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


def test_the_writer_leaves_out_sdk_context_keys(analytics):
    interaction = start_interaction(
        user_id="u",
        emit_prompt=False,
        context={"app_key": "a", "library": {"name": "app"}, "wrapperLibrary": {"name": "outer"}},
    )
    snapshot = interaction.pause()
    assert snapshot is not None
    assert snapshot["context"] == {"app_key": "a"}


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


def test_sdk_context_keys_in_a_snapshot_never_reach_events(analytics):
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
    assert "old-wrapper" not in json.dumps(context)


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


def test_a_restored_run_tags_spans_with_the_cookie_session(make_harness):
    pytest.importorskip("opentelemetry.sdk")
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
