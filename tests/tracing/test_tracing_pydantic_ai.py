"""Pydantic AI's default instrumentation writes prompts and answers under its own span attributes."""

from __future__ import annotations

import json
from typing import Any

import pytest

pytest.importorskip("pydantic_ai")

from pydantic_ai import Agent
from pydantic_ai.capabilities import Instrumentation
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel

PROMPT = "Mail the receipt to jane@example.com"
ANSWER = "Sent to jane@example.com"
TOOL_RESULT = "order for jane@example.com shipped"
PYDANTIC_AI_CONTENT_KEYS = {
    "pydantic_ai.all_messages",
    "all_messages_events",
    "final_result",
    "tool_arguments",
    "tool_response",
    "model_request_parameters",
    "gen_ai.tool.definitions",
}


def _run(make_harness: Any, *, capture_content: bool, version: int) -> list[dict[str, Any]]:
    h = make_harness(capture_content=capture_content)
    settings = InstrumentationSettings(tracer_provider=h.provider, version=version)  # type: ignore[arg-type]
    assert settings.include_content  # Pydantic AI's default
    agent = Agent(
        TestModel(custom_output_text=ANSWER), capabilities=[Instrumentation(settings)], name="support"
    )

    @agent.tool_plain
    def lookup(order: str) -> str:
        return TOOL_RESULT

    agent.run_sync(PROMPT)
    events = h.events()
    assert events
    return events


def _span_keys(events: list[dict[str, Any]]) -> set[str]:
    keys: set[str] = set()
    for event in events:
        for resource_spans in event["properties"]["otlp"]["resourceSpans"]:
            for scope_spans in resource_spans["scopeSpans"]:
                for span in scope_spans["spans"]:
                    keys.update(kv["key"] for kv in span.get("attributes", []))
    return keys


# Version 2 (deprecated, still supported) names tool content tool_arguments / tool_response.
@pytest.mark.filterwarnings("ignore:Instrumentation format versions")
@pytest.mark.parametrize("version", [2, 5])
def test_default_content_is_removed_with_capture_off(make_harness: Any, version: int) -> None:
    events = _run(make_harness, capture_content=False, version=version)
    text = json.dumps(events)
    assert "jane@example.com" not in text
    assert not _span_keys(events) & PYDANTIC_AI_CONTENT_KEYS


@pytest.mark.filterwarnings("ignore:Instrumentation format versions")
@pytest.mark.parametrize("version", [2, 5])
def test_default_content_is_masked_with_capture_on(make_harness: Any, version: int) -> None:
    events = _run(make_harness, capture_content=True, version=version)
    text = json.dumps(events)
    assert "jane@example.com" not in text
    assert "[email]" in text
    assert {"pydantic_ai.all_messages", "final_result", "gen_ai.tool.definitions"} <= _span_keys(events)
