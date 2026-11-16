"""Claude Managed Agents quickstart: one session turn with a built-in and a custom tool, as one answer."""

import os
import sys
from pathlib import Path
from typing import Any

import anthropic
import rudderstack.analytics as rudder_analytics
from anthropic import Anthropic
from dotenv import load_dotenv

from rudderstack.ai import configure, register_price
from rudderstack.ai.claude_managed_agents import track_session_events

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
# Content capture is opt-in (off by default): review prompts and answers for PII before production use.
configure(analytics=rudder_analytics, capture_content=True, tool_breakdown=True)
MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")
# No prices ship with rudderstack-ai. Register yours (USD per 1M tokens) to get cost.
register_price(
    MODEL,
    input_per_mtok=0.1,
    output_per_mtok=0.5,
    cached_input_per_mtok=0.01,
    cache_write_per_mtok=0.125,
    provider="anthropic",
)

client = Anthropic()  # reads ANTHROPIC_API_KEY, and ANTHROPIC_BASE_URL when set
# Placeholder: forward the anonymousId the RudderStack JavaScript SDK set in the user's browser.
ANONYMOUS_ID = "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c"
PROMPT = (
    "Step 1: run `echo hi` with bash. Step 2: call get_weather for Paris. "
    "Step 3: reply with one word describing the weather."
)


def setup() -> tuple[str, str]:
    """Agents and environments are created once and reused; set the IDs to skip creating them."""
    environment_id = os.getenv("MANAGED_ENVIRONMENT_ID") or (
        client.beta.environments.create(
            name="rudderstack-ai-example",
            config={
                "type": "cloud",
                "networking": {
                    "type": "limited",
                    "allow_package_managers": False,
                    "allow_mcp_servers": False,
                },
            },
        ).id
    )
    tools: Any = [
        {
            "type": "agent_toolset_20260401",
            "default_config": {"enabled": False, "permission_policy": {"type": "always_allow"}},
            "configs": [{"name": "bash", "enabled": True}],
        },
        {
            "type": "custom",
            "name": "get_weather",
            "description": "Current weather for a city.",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    ]
    agent_id = os.getenv("MANAGED_AGENT_ID") or (
        client.beta.agents.create(
            name="rudderstack-ai-example",
            model=MODEL,
            system="Be brief. Follow the steps exactly.",
            tools=tools,
        ).id
    )
    return environment_id, agent_id


def main() -> int:
    environment_id, agent_id = setup()
    session = client.beta.sessions.create(
        agent=agent_id, environment_id=environment_id, title="rudderstack-ai example"
    )
    # Open the stream before sending, so no event is missed.
    stream = client.beta.sessions.events.stream(session.id)
    client.beta.sessions.events.send(
        session.id, events=[{"type": "user.message", "content": [{"type": "text", "text": PROMPT}]}]
    )
    code = 0
    settled = False
    for event in track_session_events(
        stream, session=session, anonymous_id=ANONYMOUS_ID, feature="managed_agents_example"
    ):
        if event.type == "agent.message":
            print("".join(block.text for block in event.content if block.type == "text"))
        elif event.type == "agent.custom_tool_use":
            client.beta.sessions.events.send(
                session.id,
                events=[
                    {
                        "type": "user.custom_tool_result",
                        "custom_tool_use_id": event.id,
                        "content": [{"type": "text", "text": "Sunny, 21 C"}],
                    }
                ],
            )
        elif event.type == "session.status_idle" and event.stop_reason.type != "requires_action":
            settled = True
            code = 0 if event.stop_reason.type == "end_turn" else 1
            break
        elif event.type == "session.status_terminated":
            settled = True
            code = 1
            break
    if not settled:
        print("The stream ended before the session went idle", file=sys.stderr)
        code = 1
    done = client.beta.sessions.retrieve(session.id)
    print(f"Session list cost: {done.usage.list_cost.amount if done.usage.list_cost else '0'} cents")
    return code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except anthropic.AnthropicError as exc:
        # Provider errors can contain credentials; the events carry the classified error_type.
        print(f"AI request failed: {type(exc).__name__}", file=sys.stderr)
        sys.exit(1)
    finally:
        rudder_analytics.flush()  # deliver queued events, including the error event, before exiting
