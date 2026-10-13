"""PII masking of opt-in text fields: built-in patterns, the ``redact`` hook and the shared fixture."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import pytest

import rudderstack.ai
from rudderstack.ai import ai_interaction, start_interaction, track_action
from rudderstack.ai._redact import has_sensitive, mask_builtin

FIXTURE = json.loads(
    (pathlib.Path(__file__).resolve().parents[1] / "spec" / "fixtures" / "redaction-v0.1.json").read_text()
)
CASES: list[dict[str, Any]] = FIXTURE["cases"]


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_shared_fixture(case):
    assert mask_builtin(case["input"]) == case["expected"]


def test_has_sensitive():
    assert has_sensitive("mail me at ana@example.com")
    assert not has_sensitive("order 1234 shipped")


PROMPT = "I'm ana@example.com, card 4111 1111 1111 1111"
MASKED = "I'm [email], card [card]"


def test_on_by_default_for_every_text_field(analytics):
    rudderstack.ai.configure(capture_content=True)
    with ai_interaction(prompt_text=PROMPT) as interaction:
        interaction.end(response_text="Reach me at +1 415 555 0100")
        track_action(
            "feedback_given",
            interaction_id=interaction.id,
            conversation_id=interaction.conversation_id,
            action_details={"feedback_type": "text", "feedback_text": "key sk-abcdefghijklmnop1234"},
        )
    assert analytics.one("ai_user_prompt_created")["properties"]["prompt_text"] == MASKED
    assert analytics.one("ai_response_received")["properties"]["response_text"] == "Reach me at [phone]"
    details = analytics.one("ai_user_action")["properties"]["action_details"]
    assert details["feedback_text"] == "key [secret]"


def test_hook_runs_after_the_builtins(analytics):
    seen: list[str] = []

    def redact(text: str) -> str:
        seen.append(text)
        return text.replace("Ana", "[name]")

    rudderstack.ai.configure(capture_content=True, redact=redact)
    interaction = start_interaction(prompt_text="Ana here: ana@example.com")
    interaction.end(response_text="Hi Ana")
    assert seen == ["Ana here: [email]", "Hi Ana"]
    assert analytics.one("ai_user_prompt_created")["properties"]["prompt_text"] == "[name] here: [email]"
    assert analytics.one("ai_response_received")["properties"]["response_text"] == "Hi [name]"


def test_a_failing_hook_drops_the_field(analytics):
    def redact(text: str) -> str:
        raise RuntimeError("ner down")

    rudderstack.ai.configure(capture_content=True, redact=redact)
    interaction = start_interaction(prompt_text=PROMPT)
    interaction.end(response_text="ok")
    assert "prompt_text" not in analytics.one("ai_user_prompt_created")["properties"]
    assert "response_text" not in analytics.one("ai_response_received")["properties"]


def test_a_hook_returning_a_non_string_drops_the_field(analytics):
    rudderstack.ai.configure(capture_content=True, redact=lambda text: None)
    interaction = start_interaction(prompt_text=PROMPT)
    interaction.end()
    assert "prompt_text" not in analytics.one("ai_user_prompt_created")["properties"]


def test_false_opts_out(analytics):
    rudderstack.ai.configure(capture_content=True, redact=False)
    interaction = start_interaction(prompt_text=PROMPT)
    interaction.end()
    assert analytics.one("ai_user_prompt_created")["properties"]["prompt_text"] == PROMPT


def test_none_restores_the_builtins(analytics):
    rudderstack.ai.configure(capture_content=True, redact=False)
    rudderstack.ai.configure(redact=None)
    interaction = start_interaction(prompt_text=PROMPT)
    interaction.end()
    assert analytics.one("ai_user_prompt_created")["properties"]["prompt_text"] == MASKED


def test_nothing_is_sent_without_content_capture(analytics):
    interaction = start_interaction(prompt_text=PROMPT)
    interaction.end(response_text="x")
    assert "prompt_text" not in analytics.one("ai_user_prompt_created")["properties"]


def test_invalid_redact_is_rejected():
    with pytest.raises(TypeError):
        rudderstack.ai.configure(redact="yes")  # type: ignore[arg-type]
