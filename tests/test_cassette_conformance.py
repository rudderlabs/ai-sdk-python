"""Every vector of spec/fixtures/cassette-conformance-v0.1.json (shared byte for byte with Node.js)."""

from __future__ import annotations

import copy
import json
import pathlib
from typing import Any

import pytest

from assert_events import assert_ai_events
from cassettes import CASSETTES, expected_interactions, provider_facts, read_cassette, scrub

VECTORS = json.loads(
    (
        pathlib.Path(__file__).resolve().parents[1] / "spec" / "fixtures" / "cassette-conformance-v0.1.json"
    ).read_text()
)

# The copied Node spec includes this recording before its shared facts vector.
# Keep spec/ byte-identical and cover the recording in the existing runner here.
VECTORS["facts"].append(
    {
        "name": "node_mastra",
        "cassette": "examples/node-mastra.json",
        "calls": [
            {
                "api": "anthropic.messages",
                "status": "success",
                "model": "claude-haiku-4-5-20251001",
                "finish_reason": "tool_use",
                "usage": {"input": 612, "output": 56, "cached": 0, "cache_write": 0, "reasoning": 0},
                "tools": ["lookup_order"],
            },
            {
                "api": "anthropic.messages",
                "status": "success",
                "model": "claude-haiku-4-5-20251001",
                "finish_reason": "end_turn",
                "usage": {"input": 699, "output": 50, "cached": 0, "cache_write": 0, "reasoning": 0},
                "tools": [],
            },
        ],
    }
)
VECTORS["facts"].append(
    {
        # Node's Google ADK recording; counts match each stream's final usageMetadata.
        "name": "node_google_adk",
        "cassette": "examples/node-google-adk.json",
        "calls": [
            {
                "api": "google.stream",
                "status": "success",
                "model": "gemini-3.5-flash-lite",
                "finish_reason": "STOP",
                "usage": {"input": 86, "output": 20, "cached": 0, "cache_write": 0, "reasoning": 0},
                "tools": ["lookup_order"],
            },
            {
                "api": "google.stream",
                "status": "success",
                "model": "gemini-3.5-flash-lite",
                "finish_reason": "STOP",
                "usage": {"input": 140, "output": 20, "cached": 0, "cache_write": 0, "reasoning": 0},
                "tools": [],
            },
        ],
    }
)
VECTORS["facts"].append(
    {
        # Node's ADK AgentTool recording: the caller's two streams around the child's two calls.
        "name": "node_google_adk_agent_tool",
        "cassette": "examples/node-google-adk-agent-tool.json",
        "calls": [
            {
                "api": "google.stream",
                "status": "success",
                "model": "gemini-3.5-flash-lite",
                "finish_reason": "STOP",
                "usage": {"input": 89, "output": 17, "cached": 0, "cache_write": 0, "reasoning": 0},
                "tools": ["orders"],
            },
            {
                "api": "google.generate",
                "status": "success",
                "model": "gemini-3.5-flash-lite",
                "finish_reason": "STOP",
                "usage": {"input": 98, "output": 20, "cached": 0, "cache_write": 0, "reasoning": 0},
                "tools": ["lookup_order"],
            },
            {
                "api": "google.generate",
                "status": "success",
                "model": "gemini-3.5-flash-lite",
                "finish_reason": "STOP",
                "usage": {"input": 152, "output": 20, "cached": 0, "cache_write": 0, "reasoning": 0},
                "tools": [],
            },
            {
                "api": "google.stream",
                "status": "success",
                "model": "gemini-3.5-flash-lite",
                "finish_reason": "STOP",
                "usage": {"input": 137, "output": 20, "cached": 0, "cache_write": 0, "reasoning": 0},
                "tools": [],
            },
        ],
    }
)

VECTORS["facts"].append(
    {
        # Node's Google ADK AgentTool recording: the support agent streams, the orders agent
        # runs through AgentTool without streaming.
        "name": "node_google_adk_agent_tool",
        "cassette": "examples/node-google-adk-agent-tool.json",
        "calls": [
            {
                "api": "google.stream",
                "status": "success",
                "model": "gemini-3.5-flash-lite",
                "finish_reason": "STOP",
                "usage": {"input": 89, "output": 17, "cached": 0, "cache_write": 0, "reasoning": 0},
                "tools": ["orders"],
            },
            {
                "api": "google.generate",
                "status": "success",
                "model": "gemini-3.5-flash-lite",
                "finish_reason": "STOP",
                "usage": {"input": 98, "output": 20, "cached": 0, "cache_write": 0, "reasoning": 0},
                "tools": ["lookup_order"],
            },
            {
                "api": "google.generate",
                "status": "success",
                "model": "gemini-3.5-flash-lite",
                "finish_reason": "STOP",
                "usage": {"input": 152, "output": 20, "cached": 0, "cache_write": 0, "reasoning": 0},
                "tools": [],
            },
            {
                "api": "google.stream",
                "status": "success",
                "model": "gemini-3.5-flash-lite",
                "finish_reason": "STOP",
                "usage": {"input": 137, "output": 20, "cached": 0, "cache_write": 0, "reasoning": 0},
                "tools": [],
            },
        ],
    }
)


def _cassette(value: str | dict[str, Any]) -> dict[str, Any]:
    return read_cassette(value) if isinstance(value, str) else value


def _ids(cases: list[dict[str, Any]]) -> list[str]:
    return [case["name"] for case in cases]


@pytest.mark.parametrize("case", VECTORS["scrub"], ids=_ids(VECTORS["scrub"]))
def test_scrub(case):
    assert scrub(case["input"], case["env"]) == case["output"]


@pytest.mark.parametrize("case", VECTORS["facts"], ids=_ids(VECTORS["facts"]))
def test_provider_facts(case):
    assert provider_facts(_cassette(case["cassette"])) == case["calls"]


def test_every_example_cassette_has_a_facts_vector():
    named = {case["cassette"] for case in VECTORS["facts"] if isinstance(case["cassette"], str)}
    examples = {name for name in named if name.startswith("examples/")}
    assert {f"examples/{p.name}" for p in (CASSETTES / "examples").glob("*.json")} == examples


@pytest.mark.parametrize("case", VECTORS["expected_interactions"], ids=_ids(VECTORS["expected_interactions"]))
def test_expected_interactions(case):
    calls = provider_facts(_cassette(case["cassette"]))
    responses = [
        {"event": "ai_response_received", "properties": {"llm_call_count": n}}
        for n in case["llm_call_counts"]
    ]
    if "error" in case:
        with pytest.raises(AssertionError) as raised:
            expected_interactions(calls, responses)
        assert str(raised.value).startswith(case["error"])
    else:
        assert expected_interactions(calls, responses) == case["expected"]


def _walk(events: list[Any], path: str) -> tuple[Any, str | int]:
    *parents, last = (int(p) if p.isdigit() else p for p in path.split("."))
    target: Any = events
    for part in parents:
        target = target[part]
    return target, last


@pytest.mark.parametrize("case", VECTORS["assert"]["cases"], ids=_ids(VECTORS["assert"]["cases"]))
def test_assert_ai_events(case):
    events = copy.deepcopy(VECTORS["assert"]["base_events"])
    if "expected_replace" in case:
        expected = copy.deepcopy(case["expected_replace"])
    else:
        expected = copy.deepcopy(VECTORS["assert"]["base_expected"]) | copy.deepcopy(case.get("expected", {}))
    for path, value in case.get("set", {}).items():
        target, key = _walk(events, path)
        target[key] = value
    for path in case.get("delete", []):
        target, key = _walk(events, path)
        del target[key]
    duplicates = [copy.deepcopy(events[i]) for i in case.get("duplicate", [])]
    events = [e for i, e in enumerate(events) if i not in case.get("remove", [])] + duplicates
    options = {"optional_fields": case.get("optional_fields", [])}
    if case["error"] is None:
        assert_ai_events(events, expected, **options)
    else:
        with pytest.raises(AssertionError) as raised:
            assert_ai_events(events, expected, **options)
        assert str(raised.value).startswith(case["error"]), str(raised.value)
