"""``assert_ai_events``: field-by-field checks of one interaction (spec/fixtures/CASSETTE-FORMAT.md)."""

from __future__ import annotations

import json
import pathlib
from collections.abc import Collection
from typing import Any

from cassettes import expected_interactions, provider_facts

SCHEMA = pathlib.Path(__file__).resolve().parents[1] / "spec" / "ai-events-v0.4.schema.json"
# The identity every example forwards.
IDENTITY = {"user_id": "user_42", "anonymous_id": "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c"}
# Recorded provider IDs stay raw; emitted event expectations use the canonical family name.
EXPECTED_MODELS = {"claude-haiku-4-5-20251001": "claude-haiku-4-5"}
# Usage totals checked only while the schema defines them, with their breakdown row and usage keys.
OPTIONAL_TOTALS = {
    "total_reasoning_tokens": ("reasoning_tokens", "reasoning"),
    "total_cache_write_tokens": ("cache_write_tokens", "cache_write"),
}


def schema_optional_fields() -> list[str]:
    properties = json.loads(SCHEMA.read_text())["$defs"]["ai_response_received"]["properties"]
    return [name for name in OPTIONAL_TOTALS if name in properties]


def _check(name: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise AssertionError(f"{name}: expected {expected!r}, got {actual!r}")


def _finish(value: Any) -> Any:
    return value.lower().replace("-", "_") if isinstance(value, str) else value


def assert_ai_events(
    events: list[dict[str, Any]], expected: dict[str, Any], optional_fields: Collection[str] | None = None
) -> None:
    """Check ``events`` of one interaction against ``expected``; an absent key skips its check."""
    optional = schema_optional_fields() if optional_fields is None else optional_fields
    responses = [e for e in events if e.get("event") == "ai_response_received"]
    if len(responses) != 1:
        raise AssertionError(f"ai_response_received: expected exactly one, got {len(responses)}")
    props = responses[0].get("properties") or {}

    identity = expected.get("identity") or {}
    for event in events:
        if event.get("event") == "ai_user_action":
            continue
        for key, field in (("user_id", "userId"), ("anonymous_id", "anonymousId")):
            if key not in identity:
                continue
            if identity[key] is None:
                if field in event:
                    raise AssertionError(
                        f"{field}: expected absent on {event.get('event')}, got {event[field]!r}"
                    )
            else:
                _check(field, event.get(field), identity[key])

    for field in ("interaction_id", "conversation_id"):
        value = props.get(field)
        if not isinstance(value, str) or not value:
            raise AssertionError(f"{field}: expected a non-empty value, got {value!r}")
        for event in events:
            _check(field, (event.get("properties") or {}).get(field), value)
    if "conversation_id" in expected:
        _check("conversation_id", props.get("conversation_id"), expected["conversation_id"])

    for key, field in (
        ("status", "response_status"),
        ("provider", "primary_provider"),
        ("model", "primary_model"),
    ):
        if key in expected:
            value = EXPECTED_MODELS.get(expected[key], expected[key]) if key == "model" else expected[key]
            _check(field, props.get(field), value)
    if "finish_reason" in expected:
        _check("finish_reason", _finish(props.get("finish_reason")), _finish(expected["finish_reason"]))
    if "llm_call_count" in expected:
        _check("llm_call_count", props.get("llm_call_count"), expected["llm_call_count"])

    usage = expected.get("usage")
    if usage is not None:
        _check("total_input_tokens", props.get("total_input_tokens"), usage["input"])
        _check("total_output_tokens", props.get("total_output_tokens"), usage["output"])
        _check("total_cached_input_tokens", props.get("total_cached_input_tokens"), usage["cached"])
        _check("total_tokens", props.get("total_tokens"), usage["input"] + usage["output"])
        for total, (_, key) in OPTIONAL_TOTALS.items():
            if total in optional:
                _check(total, props.get(total, 0), usage.get(key, 0))

    if "cost_usd" in expected:
        cost = props.get("total_cost_usd")
        if expected["cost_usd"] is None:
            if "total_cost_usd" in props:
                raise AssertionError(f"total_cost_usd: expected absent, got {cost!r}")
        elif not isinstance(cost, int | float) or abs(cost - expected["cost_usd"]) > 1e-9:
            raise AssertionError(f"total_cost_usd: expected {expected['cost_usd']!r}, got {cost!r}")

    calls = expected.get("llm_call_count")
    if isinstance(calls, int) and calls > 0:
        rows = props.get("usage_breakdown")
        if not isinstance(rows, list) or not rows:
            raise AssertionError(f"usage_breakdown: expected rows, got {rows!r}")
        _check("usage_breakdown call_count sum", sum(r.get("call_count", 0) for r in rows), calls)
        if usage is not None:
            sums = [("input_tokens", "input"), ("output_tokens", "output"), ("cached_input_tokens", "cached")]
            sums += [(row, key) for total, (row, key) in OPTIONAL_TOTALS.items() if total in optional]
            for row_key, key in sums:
                _check(
                    f"usage_breakdown {row_key} sum", sum(r.get(row_key, 0) for r in rows), usage.get(key, 0)
                )
        for row in rows:
            _check(
                "usage_breakdown total_tokens",
                row.get("total_tokens"),
                row.get("input_tokens", 0) + row.get("output_tokens", 0),
            )

    tools = expected.get("tools")
    if tools is not None:
        _check("tool_call_count", props.get("tool_call_count"), sum(tools.values()))
        if "tool_breakdown" in props:
            rows = props["tool_breakdown"]

            def name_of(row: dict[str, Any]) -> str:
                # An MCP call ``mcp__<server>__<tool>`` is reported as ``<tool>`` on server ``<server>``.
                mcp = f"mcp__{row.get('mcp_server')}__{row['tool_name']}"
                in_mcp = "mcp_server" in row and row["tool_name"] not in tools and mcp in tools
                return mcp if in_mcp else str(row["tool_name"])

            _check("tool_breakdown", {name_of(r): r["call_count"] for r in rows}, tools)
            _check("tool_breakdown rows", len(rows), len(tools))

    if "prompt" in expected:
        prompts = [e for e in events if e.get("event") == "ai_user_prompt_created"]
        if not prompts:
            raise AssertionError("prompt_text: no ai_user_prompt_created event")
        for event in prompts:
            _check("prompt_text", event["properties"].get("prompt_text"), expected["prompt"])
    if "response" in expected:
        _check("response_text", props.get("response_text"), expected["response"])


def assert_cassette_events(events: list[dict[str, Any]], cassette: dict[str, Any], provider: str) -> None:
    """Each interaction's events against the expected values derived from ``cassette``."""
    responses = [e for e in events if e.get("event") == "ai_response_received"]
    expected = expected_interactions(provider_facts(cassette), responses)
    for response, values in zip(responses, expected, strict=True):
        interaction_id = response["properties"]["interaction_id"]
        group = [e for e in events if (e.get("properties") or {}).get("interaction_id") == interaction_id]
        assert_ai_events(group, values | {"identity": IDENTITY, "provider": provider})


def assert_cassette_runs(
    runs: list[list[dict[str, Any]]],
    cassette: dict[str, Any],
    provider: str,
    overrides: list[dict[str, Any]] | None = None,
) -> None:
    """``assert_cassette_events`` for one answer spread over processes (a LangGraph run paused at
    ``interrupt()`` and resumed elsewhere): each run's events are checked on their own, the cassette's
    calls are split among all runs' responses in order, and ``overrides[i]`` replaces expected values
    of the i-th response (e.g. ``{"status": "paused"}``).
    """
    responses = [e for run in runs for e in run if e.get("event") == "ai_response_received"]
    expected = iter(expected_interactions(provider_facts(cassette), responses))
    extra = iter(overrides or [])
    for events in runs:
        for response in [e for e in events if e.get("event") == "ai_response_received"]:
            interaction_id = response["properties"]["interaction_id"]
            group = [e for e in events if (e.get("properties") or {}).get("interaction_id") == interaction_id]
            values = next(expected) | {"identity": IDENTITY, "provider": provider} | next(extra, {})
            assert_ai_events(group, values)
