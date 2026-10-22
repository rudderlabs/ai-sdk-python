"""Streamed answer text is kept only when a classifier or evaluator will read it (SDK-5687)."""

from __future__ import annotations

from typing import Any

import pytest

from rudderstack.ai import configure, start_interaction
from rudderstack.ai.anthropic import _MessagesStreamObserver
from rudderstack.ai.bedrock import _ConverseStreamObserver
from rudderstack.ai.openai import _ChatStreamObserver

OBSERVERS: list[tuple[Any, dict[str, Any]]] = [
    (
        lambda i: _ChatStreamObserver(i, False, "m", "openai", False),
        {"choices": [{"index": 0, "delta": {"content": "hello"}}]},
    ),
    (
        lambda i: _MessagesStreamObserver(i, False, "m", "anthropic"),
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hello"}},
    ),
    (
        lambda i: _ConverseStreamObserver(i, False, "m"),
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "hello"}}},
    ),
]


def observe(make: Any, chunk: dict[str, Any]) -> list[str]:
    interaction = start_interaction(user_id="u", emit_prompt=False)
    observer = make(interaction)
    observer.on_chunk(chunk)
    parts = list(observer.text_parts)
    interaction.end()
    return parts


IDS = ["openai", "anthropic", "bedrock"]


@pytest.mark.parametrize(("make", "chunk"), OBSERVERS, ids=IDS)
def test_stream_text_is_dropped_without_a_classifier_or_evaluator(analytics, make, chunk):
    assert observe(make, chunk) == []


@pytest.mark.parametrize(("make", "chunk"), OBSERVERS, ids=IDS)
def test_stream_text_is_kept_for_an_evaluator(analytics, make, chunk):
    configure(evaluator=lambda turn: None)
    assert observe(make, chunk) == ["hello"]


def test_litellm_stream_text_is_gated(analytics):
    litellm = pytest.importorskip("rudderstack.ai.litellm")
    chunk = {"choices": [{"index": 0, "delta": {"content": "hello"}}]}

    def make(interaction: Any) -> Any:
        return litellm._StreamObserver(interaction, False, "m", 0, False)

    assert observe(make, chunk) == []
    configure(evaluator=lambda turn: None)
    assert observe(make, chunk) == ["hello"]
