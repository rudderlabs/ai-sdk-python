"""capture_content per feature through the public API (SDK-6888); mirrors the Node.js SDK's tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import rudderstack.ai
from rudderstack.ai import (
    ai_interaction,
    configure,
    start_interaction,
    track_action,
    track_classification,
    track_score,
)


@pytest.mark.parametrize(
    "value", [{"answer": True}, {"spans": {"urls": True}}, {"call_reason": "yes"}, {"spans": "all"}]
)
def test_configure_rejects_invalid_and_changes_nothing(analytics, value):
    configure(capture_content=True, emit_spans=False)
    with pytest.raises(TypeError):
        configure(capture_content=value, emit_spans=True)
    assert rudderstack.ai._core._config.capture_content is True
    assert rudderstack.ai._core._config.emit_spans is False


@pytest.mark.parametrize(("value", "on"), [("false", True), ("", False), (0, False), (1, True), ([], False)])
def test_non_mapping_is_read_with_bool_as_before(analytics, caplog, value, on):
    rudderstack.ai._capture._warned = False
    configure(capture_content=value)
    i = start_interaction(user_id="u", prompt_text="hi")
    i.end()
    assert (analytics.one("ai_user_prompt_created")["properties"].get("prompt_text") == "hi") is on
    assert start_interaction(user_id="u", capture_content=value).capture_content is on
    assert "capture_content" in caplog.text


def test_answer_text_gates_prompt_and_response_not_feedback(analytics):
    configure(capture_content={"default": False, "answer_text": True})
    i = start_interaction(user_id="u", prompt_text="refund for jane@example.com")
    i.end(response_text="done")
    track_action(
        action_type="feedback_given",
        interaction_id=i.id,
        conversation_id=i.conversation_id,
        user_id="u",
        action_details={"feedback_type": "thumbs", "feedback_value": 1, "feedback_text": "great"},
    )
    assert analytics.one("ai_user_prompt_created")["properties"]["prompt_text"] == "refund for [email]"
    assert analytics.one("ai_response_received")["properties"]["response_text"] == "done"
    assert "feedback_text" not in analytics.one("ai_user_action")["properties"]["action_details"]


def test_custom_properties_follow_their_own_flag(analytics):
    configure(capture_content={"call_reason": True})
    i = start_interaction(user_id="u")
    i.end(extra_properties={"call_reason": "kept", "response_text": "dropped", "errorMessage": "dropped"})
    p = analytics.one("ai_response_received")["properties"]
    assert p["call_reason"] == "kept"
    assert "response_text" not in p
    assert "errorMessage" not in p


@pytest.mark.parametrize(
    ("capture", "kept"),
    [
        (False, False),
        (True, True),
        ({"llm_calls": True}, True),
        ({"default": True, "llm_calls": False}, False),
    ],
)
def test_per_call_content_names_follow_llm_calls(analytics, capture, kept):
    configure(capture_content=capture)
    i = start_interaction(user_id="u")
    extra = {"input_messages": "x", "outputText": "x", "output_tool_calls": "x", "input_truncated": True}
    i.end(extra_properties=extra)
    p = analytics.one("ai_response_received")["properties"]
    assert all((name in p) is kept for name in ("input_messages", "outputText", "output_tool_calls"))
    assert p["input_truncated"] is True  # a boolean marker, not content


def test_score_explanation_uses_the_current_interaction(analytics):
    configure(capture_content=True)
    score = {"evaluation_name": "helpful", "score_value": 1, "evaluator": "code", "explanation": "because"}
    with ai_interaction(user_id="u", capture_content={"score_explanation": False}) as i:
        track_score(interaction_id=i.id, conversation_id=i.conversation_id, **score)
    track_score(interaction_id=i.id, conversation_id=i.conversation_id, **score)
    inside, outside = analytics.named("ai_interaction_scored")
    assert "explanation" not in inside["properties"]
    assert outside["properties"]["explanation"] == "because"


@pytest.mark.parametrize(
    ("capture", "sent"),
    [
        (False, True),
        ({"default": False}, True),
        ({"intent_summary": False}, False),
        ({"default": True, "intent_summary": False}, False),
    ],
)
def test_intent_summary_only_explicit_key_gates(analytics, capture, sent):
    configure(capture_content=capture)
    track_classification(
        interaction_id="11111111-1111-4111-8111-111111111111",
        conversation_id="c",
        intent="refund",
        outcome="resolved",
        intent_summary="Wants a refund.",
    )
    p = analytics.one("ai_interaction_classified")["properties"]
    assert (p.get("intent_summary") == "Wants a refund.") is sent
    assert ("intent_summary" in p) is sent


@pytest.mark.parametrize(
    ("capture", "calls", "answer"),
    [
        ({"default": True, "llm_calls": False}, False, True),
        ({"default": False, "llm_calls": True}, True, False),
    ],
)
def test_llm_calls_flag(analytics, capture, calls, answer):
    configure(emit_llm_calls=True, capture_content=capture)
    i = start_interaction(user_id="u")
    i.record_call(
        provider="openai",
        model="gpt-4o-mini",
        input_tokens=1,
        output_tokens=1,
        input_messages=[{"role": "user", "parts": [{"type": "text", "content": "hi"}]}],
        output_text="hello",
    )
    i.end(response_text="hello")
    call = analytics.one("ai_llm_response_received")["properties"]
    assert (call.get("output_text") == "hello") is calls
    assert ("input_messages" in call) is calls
    assert (analytics.one("ai_response_received")["properties"].get("response_text") == "hello") is answer


def test_interaction_resolves_its_policy_when_it_starts(analytics):
    configure(capture_content={"answer_text": True})
    i = start_interaction(user_id="u", capture_content={"default": False})
    configure(capture_content=True)
    assert i.capture_content is False
    assert start_interaction(user_id="u", capture_content={"llm_calls": False}).capture_content is True


NONE_VALUE_POLICIES = [
    {"default": True, "answer_text": None},
    {"default": None},
    {"spans": None},
    {"spans": {"messages": None}},
    {"default": True, "spans": {"default": True, "http": None}},
]


@pytest.mark.parametrize("value", NONE_VALUE_POLICIES)
def test_none_value_in_a_mapping_is_rejected_before_anything_applies(analytics, value):
    configure(capture_content=False, emit_spans=False)
    with pytest.raises(TypeError):
        configure(capture_content=value, emit_spans=True)
    assert rudderstack.ai._core._config.capture_content is False
    assert rudderstack.ai._core._config.emit_spans is False


INVALID_INTERACTION_POLICIES = [
    {"answer_text": "false"},
    {"spans": {"http": "x"}},
    {"default": True, "spans": None},
]


@pytest.mark.parametrize("value", INVALID_INTERACTION_POLICIES)
@pytest.mark.parametrize("entry", ["Interaction", "start_interaction", "ai_interaction", "ai_task"])
def test_invalid_policy_raises_at_every_interaction_entry_point(analytics, entry, value):
    def call() -> None:
        if entry == "Interaction":
            rudderstack.ai.Interaction(user_id="u", capture_content=value)
        elif entry == "start_interaction":
            start_interaction(user_id="u", capture_content=value)
        elif entry == "ai_interaction":
            with ai_interaction(user_id="u", capture_content=value):
                pytest.fail("the body must not run")
        else:
            with rudderstack.ai.ai_task("t", capture_content=value):
                pytest.fail("the body must not run")

    with pytest.raises(TypeError):
        call()
    assert not analytics.events, "no tracking starts"


@pytest.mark.parametrize("entry", ["start_interaction", "ai_interaction", "ai_task"])
def test_non_mapping_interaction_policy_keeps_bool_coercion(analytics, entry):
    if entry == "start_interaction":
        assert start_interaction(user_id="u", capture_content="yes").capture_content is True
    elif entry == "ai_interaction":
        with ai_interaction(user_id="u", capture_content="yes") as i:
            assert i.capture_content is True
    else:
        with rudderstack.ai.ai_task("t", capture_content=0) as i:
            assert i.capture_content is False


_FIXTURE = json.loads((Path(__file__).parents[1] / "spec/fixtures/capture-policy-v0.1.json").read_text())


_ENTRIES = {"interaction": ("start_interaction", "ai_interaction"), "task": ("ai_task",)}


@pytest.mark.parametrize(
    ("case", "entry"),
    [
        pytest.param(c, entry, id=f"{c['name']}-{entry}")
        for c in _FIXTURE["invalid_at_call_site"]
        if "python" not in (c.get("not_applicable") or {})
        for entry in _ENTRIES[c["level"]]
    ],
)
def test_fixture_invalid_at_call_site(analytics, case, entry):
    """capture-policy-v0.1.json invalid_at_call_site: TypeError from the call that opens it, nothing sent."""
    value = case["capture_content"]

    def call() -> None:
        if entry == "start_interaction":
            start_interaction(user_id="u", capture_content=value)
        elif entry == "ai_interaction":
            with ai_interaction(user_id="u", capture_content=value):
                pytest.fail("the body must not run")
        else:
            with rudderstack.ai.ai_task("t", capture_content=value):
                pytest.fail("the body must not run")

    with pytest.raises(TypeError):
        call()
    assert not analytics.events


def test_span_http_alone_counts_as_capture_on(analytics):
    configure(capture_content={"default": False, "spans": {"http": True}})
    assert start_interaction(user_id="u").capture_content is True
    assert rudderstack.ai._capture.resolve_capture([{"spans": {"http": True}}]).any is True
    assert rudderstack.ai._capture.resolve_capture([{"spans": {"http": False}}]).any is False


def test_mutating_the_callers_policy_after_configure_changes_nothing(analytics):
    policy: dict[str, Any] = {"default": False, "spans": {"messages": False}}
    configure(capture_content=policy)
    policy["answer_text"] = True
    policy["spans"]["messages"] = True
    policy["spans"]["http"] = "not validated"
    interaction = start_interaction(user_id="u")
    assert interaction.capture.answer_text is False
    assert interaction.capture.spans.messages is False
    assert interaction.capture.spans.http is False
