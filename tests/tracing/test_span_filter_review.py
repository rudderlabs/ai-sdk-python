"""Regressions for answer ownership and final capture filtering (Node 0782664)."""

from __future__ import annotations

import time
from typing import Any

import pytest

import rudderstack.ai
from conftest import Recorder
from rudderstack.ai import start_interaction
from rudderstack.ai._span_call_rules import SpanSource


@pytest.mark.parametrize(
    ("parent_response_id", "child_response_id", "count"),
    [
        ("parent-response", "child-response", 2),
        ("shared-response", "shared-response", 1),
        (None, "child-response", 1),
        ("parent-response", None, 2),
    ],
)
def test_nested_response_ids(
    analytics: Recorder, parent_response_id: str | None, child_response_id: str | None, count: int
) -> None:
    rudderstack.ai.configure(emit_llm_calls=True)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    now = time.time_ns()
    for name, response_id in [("child", child_response_id), ("parent", parent_response_id)]:
        source: SpanSource = {
            "traceId": "trace",
            "spanId": name,
            "start": (now - 20_000_000) / 1e6,
            "end": (now - 10_000_000) / 1e6,
            "requestModel": "model",
            "usage": True,
            "output": False,
            "error": False,
            "llm": True,
            "ancestors": ["parent"] if name == "child" else [],
        }
        if name == "child":
            source["parentSpanId"] = "parent"
        if response_id is not None:
            source["responseId"] = response_id
        interaction.record_span_call(
            provider="openai",
            model="model",
            response_id=response_id,
            input_tokens=10,
            output_tokens=2,
            started_ns=now - 20_000_000,
            ended_ns=now - 10_000_000,
            span_source=source,
        )
    interaction.end()
    props = analytics.one("ai_response_received")["properties"]
    assert (props["llm_call_count"], props["total_input_tokens"], props["total_output_tokens"]) == (
        count,
        count * 10,
        count * 2,
    )
    assert len(analytics.named("ai_llm_response_received")) == count


def record(interaction: Any, name: str, answer: str | None = None, parent: str | None = None) -> None:
    now = time.time_ns()
    source: SpanSource = {
        "traceId": "trace",
        "spanId": name,
        "start": (now - 20_000_000) / 1e6,
        "end": (now - 10_000_000) / 1e6,
        "requestModel": "model",
        "usage": name == "child",
        "output": answer is not None,
        "error": False,
        "llm": True,
        "ancestors": [parent] if parent else [],
    }
    if parent:
        source["parentSpanId"] = parent
    interaction.record_span_call(
        provider="openai",
        model="model",
        started_ns=now - 20_000_000,
        ended_ns=now - 10_000_000,
        output_text=answer,
        input_tokens=10 if name == "child" else 0,
        span_source=source,
    )


@pytest.mark.parametrize("source", ["folded span", "folded wrapper", "keep_answer", "other wrapper"])
def test_preserves_newer_answer(analytics: Recorder, source: str) -> None:
    answers = []
    rudderstack.ai.configure(
        capture_content=True,
        limits={"max_calls_per_interaction": 2 if source.startswith("folded") else 10},
        classifier={"classify": lambda turn: answers.append(turn.answer) or {}},
        evaluator=lambda turn: (
            answers.append(turn.answer)
            or {
                "evaluation_name": "quality",
                "evaluator": "code",
                "score_value": 1,
            }
        ),
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    record(interaction, "child", "child answer", "parent")
    record(interaction, "parent", "parent answer")
    if source == "keep_answer":
        interaction._note_answer("new answer")
    elif "wrapper" in source:
        interaction.record_call(provider="other", model="other", output_text="new answer")
    else:
        record(interaction, "new", "new answer")
    interaction.end()
    assert rudderstack.ai.flush(5)
    assert answers == ["new answer", "new answer"]
    assert analytics.one("ai_response_received")["properties"]["response_text"] == (
        "new answer" if source == "folded span" else "child answer"
    )


@pytest.mark.parametrize("ending", ["pause", "end"])
@pytest.mark.parametrize("callback", ["redactor", "tool"])
def test_filters_calls_added_during_capture(analytics: Recorder, ending: str, callback: str) -> None:
    added = False

    def add(*_args: Any) -> dict[str, Any]:
        nonlocal added
        if not added:
            added = True
            record(interaction, "child")
        return {}

    def redact(text: str) -> str:
        if text == "pause answer":
            if callback == "redactor":
                add()
            elif not added:
                interaction.record_tool_call(tool_names=["lookup"])
        return text

    rudderstack.ai.configure(
        capture_content=True,
        emit_llm_calls=True,
        redact=redact,
        event_rules={"tools": {"lookup": {"event": "lookup_done", "properties": add}}},
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    record(interaction, "prep")
    getattr(interaction, ending)(response_text="pause answer")
    props = analytics.one("ai_response_received")["properties"]
    assert (props["llm_call_count"], props["total_input_tokens"]) == (1, 10)
    assert analytics.one("ai_llm_response_received")["properties"]["call_index"] == 1
    interaction.end()


@pytest.mark.parametrize("ending", ["pause", "end"])
@pytest.mark.parametrize("capture", [True, {"answer_text": True}, {"llm_calls": True}, {"spans": True}])
def test_redacts_changed_inferred_answer(analytics: Recorder, ending: str, capture: Any) -> None:
    capturing = False
    added = False

    def redact(text: str) -> str:
        nonlocal added
        if capturing and not added and text == "parent answer":
            added = True
            record(interaction, "child", "child answer", "parent")
        return f"masked {text}"

    rudderstack.ai.configure(capture_content=capture, emit_llm_calls=True, redact=redact)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    record(interaction, "parent", "parent answer")
    capturing = True
    getattr(interaction, ending)()
    props = analytics.one("ai_response_received")["properties"]
    if capture is True or capture.get("answer_text"):
        assert props["response_text"] == "masked child answer"
        assert (props["llm_call_count"], props["total_input_tokens"]) == (1, 10)
    else:
        assert "response_text" not in props
        assert not added  # Other capture kinds must not invoke answer redaction.
        assert props["llm_call_count"] == 1
    assert len(analytics.named("ai_llm_response_received")) == 1
    interaction.end()


@pytest.mark.parametrize(
    "key",
    [
        "ai.response.object",
        "ai.response.files",
        "ai.response.tool_calls",
        "final_result",
        "traceloop.entity.output",
        "ai.response.reasoning",
        "ai.response.providerMetadata",
        "mirascope.trace.output",
        "gen_ai.tool.call.result",
        "tool_response",
        "ai.toolCall.result",
        "ai.value",
        "ai.values",
        "ai.embedding",
        "ai.embeddings",
        "ai.ranking",
        "reranker.output_documents.0.document.content",
    ],
)
def test_non_text_output_is_not_prep(analytics: Recorder, key: str) -> None:
    from test_span_call_rules import fixture_span

    from rudderstack.ai.tracing import create_span_processor

    rudderstack.ai.configure(emit_llm_calls=True)
    processor = create_span_processor(processor="simple", product_events=True)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    output = fixture_span(interaction.id, 1, prep=True)
    output._attributes[key] = "{}"
    processor.on_end(output)
    processor.on_end(fixture_span(interaction.id, 2))
    interaction.end()
    processor.shutdown()
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 2
    assert len(analytics.named("ai_llm_response_received")) == 2


@pytest.mark.parametrize("missing", ["unknown", "evicted"])
@pytest.mark.parametrize("rule", ["prep", "nested"])
def test_missing_bridge_preserves_calls(analytics: Recorder, missing: str, rule: str) -> None:
    rudderstack.ai.configure(emit_llm_calls=True, limits={"max_map_entries": 1})
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_span_ancestry("trace", "A")
    record(interaction, "A", "A answer" if rule == "nested" else None)
    if missing == "evicted":
        interaction.record_span_ancestry("trace", "bridge", "A")
    interaction.record_span_ancestry("trace", "child", "bridge")
    record(interaction, "child", parent="bridge")
    interaction.end()
    props = analytics.one("ai_response_received")["properties"]
    assert (props["llm_call_count"], props["total_input_tokens"]) == (2, 10)
    assert len(analytics.named("ai_llm_response_received")) == 2
