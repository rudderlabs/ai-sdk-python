"""Claude Agent SDK quickstart: tracked_query is a drop-in for query(); cost comes from the SDK."""

import asyncio
import os
import uuid
from pathlib import Path
from typing import Any

import rudderstack.analytics as rudder_analytics
from claude_agent_sdk import AssistantMessage, ClaudeAgentOptions, TextBlock, create_sdk_mcp_server, tool
from dotenv import load_dotenv

from rudderstack.ai import ai_context
from rudderstack.ai.claude_agent_sdk import tracked_query

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]


@tool("lookup_order", "Look up the status of an order by its ID.", {"order_id": str})
async def lookup_order(args: dict[str, Any]) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": f"Order {args['order_id']} was refunded on 2026-10-01."}]}


# The CLI the SDK runs reads ANTHROPIC_API_KEY, and ANTHROPIC_BASE_URL when set, from this environment.
options = ClaudeAgentOptions(
    model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5"),
    system_prompt="You are a concise support agent. Use lookup_order for order questions.",
    mcp_servers={"support": create_sdk_mcp_server("support", tools=[lookup_order])},
    tools=[],  # no built-in Claude Code tools, only ours
    allowed_tools=["mcp__support__lookup_order"],
    setting_sources=[],  # ignore local Claude Code settings
    max_turns=4,
)


async def main() -> None:
    with ai_context(user_id="user_42", conversation_id=f"conv_{uuid.uuid4().hex[:12]}"):
        async for message in tracked_query(
            prompt="Where is the refund for order 7?",
            options=options,
            analytics=rudder_analytics,
            feature="support_agent",
            intent="refund_status",
        ):
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, TextBlock):
                        print(block.text)
    rudder_analytics.flush()


if __name__ == "__main__":
    asyncio.run(main())
