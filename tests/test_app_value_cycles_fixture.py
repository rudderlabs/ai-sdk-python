"""Run the shared app-map cycle/depth contract through pause and portable restore."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import rudderstack.ai as ai
from conftest import reset
from test_cyclic_app_values import MemoryClient, record_call

FIXTURE = json.loads(
    (Path(__file__).resolve().parents[1] / "spec/fixtures/app-value-cycles-v0.1.json").read_text()
)


@pytest.fixture
def memory_client() -> Iterator[MemoryClient]:
    reset()
    client = MemoryClient()
    ai.configure(analytics=client, emit_llm_calls=True)
    yield client
    reset()


def build(description: Any) -> Any:
    """Resolve descriptors using a stack, including the 100,000-level input."""
    result: list[Any] = [None]
    shared: dict[str, Any] = {}
    pending: list[tuple[str, Any, Any, Any, tuple[Any, ...]]] = [("build", description, result, 0, ())]
    while pending:
        operation, value, parent, key, ancestors = pending.pop()
        if operation == "name":
            shared[value] = parent[key]
        elif operation == "nest":
            descriptor, slot = value
            nested = slot[0]
            for _ in range(descriptor["depth"]):
                nested = (
                    dict.fromkeys(descriptor["keys"], nested)
                    if "keys" in descriptor
                    else [nested] * descriptor["width"]
                )
            parent[key] = nested
        elif isinstance(value, dict) and "$up" in value:
            parent[key] = ancestors[-value["$up"]]
        elif isinstance(value, dict) and "$same" in value:
            name = value["$same"]
            if "value" in value:
                pending.append(("name", name, parent, key, ancestors))
                pending.append(("build", value["value"], parent, key, ancestors))
            else:
                parent[key] = shared[name]
        elif isinstance(value, dict) and "$nest" in value:
            slot = [None]
            pending.append(("nest", (value, slot), parent, key, ancestors))
            pending.append(("build", value["$nest"], slot, 0, ancestors))
        elif isinstance(value, dict | list):
            container: Any = {} if isinstance(value, dict) else [None] * len(value)
            parent[key] = container
            children = list(value.items()) if isinstance(value, dict) else list(enumerate(value))
            pending.extend(
                ("build", child, container, child_key, (*ancestors, container))
                for child_key, child in reversed(children)
            )
        else:
            parent[key] = value
    return result[0]


@pytest.mark.parametrize("target", FIXTURE["targets"])
@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["name"])
def test_app_value_cycles_fixture(memory_client: MemoryClient, target: str, case: dict[str, Any]) -> None:
    values = build(case["input"])
    expected = build(case["expected"])
    assert FIXTURE["max_depth"] == 64
    run = ai.start_interaction(user_id="u", context=values if target == "context" else None)
    record_call(run)
    snapshot = run.pause(extra_properties=values if target == "extra_properties" else None)
    assert snapshot is not None
    if target == "context":
        assert snapshot["context"] == expected
    restored = ai.start_interaction(resume=json.loads(json.dumps(snapshot)))
    assert restored.id == run.id
    restored.end(extra_properties=values if target == "extra_properties" else None)
    assert [event["event"] for event in memory_client.events] == [
        "ai_user_prompt_created",
        "ai_llm_response_received",
        "ai_response_received",
        "ai_response_received",
    ]
    if target == "context":
        for event in memory_client.events:
            assert {k: v for k, v in event["context"].items() if k != "wrapperLibrary"} == expected
    elif target == "extra_properties":
        responses = [e for e in memory_client.events if e["event"] == "ai_response_received"]
        assert len(responses) == 2
        for event in responses:
            assert {key: event["properties"][key] for key in expected} == expected
            assert set(event["properties"]).isdisjoint(set(values) - set(expected))
    else:
        raise AssertionError(f"unknown target: {target}")
