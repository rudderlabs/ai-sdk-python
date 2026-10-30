"""Deterministic multi-agent attribution harness, with an opt-in live Deep Agents run.

Run the deterministic path from this example directory:
    uv run python main.py

Set DOGFOOD_LIVE=1 and ANTHROPIC_API_KEY to run the live Deep Agents path instead.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from rudderstack.ai import ai_interaction, configure

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = json.loads((ROOT / "spec" / "ai-events-v0.4.schema.json").read_text())
SPEC_EVENTS = {
    "ai_user_prompt_created",
    "ai_response_received",
    "ai_user_action",
    "ai_llm_response_received",
    "ai_interaction_classified",
}


class LiveSkipped(RuntimeError):
    """Live mode was requested but its provider credentials are not available."""


class Recorder:
    """Minimal analytics client that retains emitted events."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def track(self, *args: Any, **kwargs: Any) -> None:
        """Retain one track call."""
        self.events.append(dict(kwargs))


def schema_errors(event_name: str, properties: dict[str, Any]) -> list[str]:
    """Return JSON-schema validation errors for one product event properties object."""
    definition = {"$schema": SCHEMA["$schema"], "$defs": SCHEMA["$defs"], "$ref": f"#/$defs/{event_name}"}
    return sorted(error.message for error in Draft202012Validator(definition).iter_errors(properties))


def validate(events: list[dict[str, Any]]) -> None:
    """Validate every emitted spec event and ensure it has a RudderStack identity."""
    for event in events:
        name = event.get("event") or ""
        if name in SPEC_EVENTS:
            errors = schema_errors(name, event["properties"])
            assert not errors, (name, errors)
        has_identity = (
            event.get("userId")
            or event.get("anonymousId")
            or event.get("user_id")
            or event.get("anonymous_id")
        )
        assert has_identity, event


def deterministic() -> dict[str, Any]:
    """Exercise the spec v0.4 multi-agent fields without network access."""
    recorder = Recorder()
    configure(analytics=recorder, tool_breakdown=True)
    with ai_interaction(user_id="dogfood", feature="multi_agent") as interaction:
        interaction.record_call(
            provider="anthropic",
            model="claude-haiku-4-5",
            agent_name="support",
            input_tokens=100,
            output_tokens=20,
            cache_write_tokens=25,
        )
        interaction.record_call(
            provider="anthropic",
            model="claude-haiku-4-5",
            agent_name="researcher",
            call_count=2,
            error_count=1,
            input_tokens=80,
            output_tokens=10,
        )
        interaction.record_tool_call(
            tool_call_ids=["tool_1", "tool_2"],
            tool_names=["mcp__orders__lookup", "summarize"],
            agent_name="researcher",
            parent_tool="task",
        )
        interaction.record_tool_result("tool_1", error=True, error_type="timeout", duration_ms=12)
        interaction.record_tool_result("tool_2", error=False)
    validate(recorder.events)
    props = recorder.events[-1]["properties"]
    assert props["total_cache_write_tokens"] == 25
    assert sum(row["error_count"] for row in props["usage_breakdown"]) == 1
    tools = {row["tool_name"]: row for row in props["tool_breakdown"]}
    assert tools["lookup"] == {
        "tool_name": "lookup",
        "call_count": 1,
        "agent_name": "researcher",
        "mcp_server": "orders",
        "parent_tool": "task",
        "error_count": 1,
        "error_types": {"timeout": 1},
        "duration_ms": 12,
        "max_duration_ms": 12,
        "measured_count": 1,
    }
    return props


def live() -> dict[str, Any]:
    """Run a small real Deep Agents graph when explicitly requested."""
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise LiveSkipped("DOGFOOD_LIVE=1 requested, but ANTHROPIC_API_KEY is not set")

    from deepagents import create_deep_agent
    from langchain_anthropic import ChatAnthropic
    from langchain_core.tools import tool

    from rudderstack.ai.langchain import RudderStackCallbackHandler

    recorder = Recorder()
    configure(analytics=recorder, tool_breakdown=True)

    @tool
    def lookup_order(order_id: str) -> str:
        """Return a deterministic order status."""
        return f"Order {order_id} is ready."

    model = ChatAnthropic(model_name=os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5"), timeout=None)
    agent = create_deep_agent(
        model=model,
        tools=[lookup_order],
        system_prompt="Delegate order research, then answer briefly.",
        name="support",
        subagents=[
            {
                "name": "researcher",
                "description": "Looks up orders.",
                "system_prompt": "Use lookup_order and report the result.",
                "tools": [lookup_order],
            }
        ],
    )
    with ai_interaction(user_id="dogfood", feature="multi_agent"):
        agent.invoke(
            {"messages": [{"role": "user", "content": "Check order 7 using the researcher."}]},
            config={"callbacks": [RudderStackCallbackHandler()]},
        )
    validate(recorder.events)
    return recorder.events[-1]["properties"]


def main() -> int:
    """Run the requested dogfood mode and print the response properties."""
    try:
        properties = live() if os.getenv("DOGFOOD_LIVE") == "1" else deterministic()
    except LiveSkipped as exc:
        print(f"SKIP: {exc}", file=sys.stderr)
        return 0
    print(json.dumps(properties, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
