"""capture-policy-v0.1.json: resolution, invalid values and custom properties (SDK-6888)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rudderstack.ai._capture import capture_content_of, captures_field, resolve_capture

FIXTURE = json.loads((Path(__file__).parents[1] / "spec/fixtures/capture-policy-v0.1.json").read_text())


def _levels(case: dict[str, Any]) -> list[Any]:
    return [capture_content_of(level["capture_content"]) for level in case["levels"]]


@pytest.mark.parametrize("case", FIXTURE["resolution"], ids=lambda c: c["name"])
def test_resolution(case: dict[str, Any]) -> None:
    r = resolve_capture(_levels(case))
    assert {
        "answer_text": r.answer_text,
        "llm_calls": r.llm_calls,
        "feedback_text": r.feedback_text,
        "score_explanation": r.score_explanation,
        "call_reason": r.call_reason,
        "error_message": r.error_message,
        "intent_summary": r.intent_summary,
        "spans": {"messages": r.spans.messages, "tool_calls": r.spans.tool_calls, "http": r.spans.http},
    } == case["expected"]


@pytest.mark.parametrize("case", FIXTURE["invalid"], ids=lambda c: c["name"])
def test_invalid(case: dict[str, Any]) -> None:
    with pytest.raises(TypeError):
        capture_content_of(case["capture_content"])


@pytest.mark.parametrize("case", FIXTURE["custom_properties"], ids=lambda c: c["name"])
def test_custom_properties(case: dict[str, Any]) -> None:
    assert captures_field(resolve_capture(_levels(case)), case["property"]) is case["sent"]
