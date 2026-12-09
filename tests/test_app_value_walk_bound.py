"""One walk of an app map reaches at most the capture node budget, so shared references stay cheap."""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

import pytest

import rudderstack.ai as ai
from conftest import reset
from rudderstack.ai import _json_safe
from rudderstack.ai._call_content import MAX_NODES
from rudderstack.ai._json_safe import app_map
from test_cyclic_app_values import MemoryClient, record_call

# Unbounded, this graph takes minutes; bounded, well under a second. Loose for loaded CI runners.
LIMIT_SECONDS = 5


@pytest.fixture
def memory_client() -> Iterator[MemoryClient]:
    reset()
    client = MemoryClient()
    ai.configure(analytics=client, emit_llm_calls=True)
    yield client
    reset()


def shared_graph(depth: int = 30) -> dict[str, Any]:
    """Each level references the next twice and the deepest is cyclic: 2**depth places to reach."""
    leaf: dict[str, Any] = {"x": 1}
    leaf["self"] = leaf
    level = leaf
    for _ in range(depth):
        level = {"a": level, "b": level}
    return {"keep": "x", "graph": level}


@pytest.mark.parametrize("target", ["context", "extra_properties"])
def test_shared_reference_graph_is_sent_in_bounded_time(memory_client: MemoryClient, target: str) -> None:
    values = shared_graph()
    started = time.perf_counter()
    run = ai.start_interaction(user_id="u", context=values if target == "context" else None)
    record_call(run)
    run.end(extra_properties=values if target == "extra_properties" else None)
    assert time.perf_counter() - started < LIMIT_SECONDS
    assert [event["event"] for event in memory_client.events] == [
        "ai_user_prompt_created",
        "ai_llm_response_received",
        "ai_response_received",
    ]


def test_walk_stops_once_the_bound_is_reached(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0
    bounded = _json_safe._bounded

    def counted(*args: Any) -> Any:
        nonlocal calls
        calls += 1
        return bounded(*args)

    monkeypatch.setattr(_json_safe, "_bounded", counted)
    values: dict[str, Any] = {}
    values["refs"] = [values] * 300_000
    values["more"] = [values] * 300_000
    assert app_map(values) == {"refs": []}
    assert calls <= MAX_NODES + 2
