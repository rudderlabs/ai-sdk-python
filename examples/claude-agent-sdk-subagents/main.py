"""Claude Agent SDK subagents: the main agent delegates to a declared subagent through the Agent tool.

The ``researcher`` subagent calls a custom ``lookup_order`` tool. Its messages carry ``parent_tool_use_id``,
so ``usage_breakdown`` and ``tool_breakdown`` name the subagent and the tool call that launched it.
"""

import asyncio
import os
import sys
import uuid
from pathlib import Path
from typing import Any

import rudderstack.analytics as rudder_analytics
from claude_agent_sdk import (
    AgentDefinition,
    ClaudeAgentOptions,
    ClaudeSDKError,
    ResultMessage,
    create_sdk_mcp_server,
    tool,
)
from dotenv import load_dotenv

from rudderstack.ai import ai_context, configure
from rudderstack.ai.claude_agent_sdk import tracked_query

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
# Content capture is opt-in; tool_breakdown adds per-tool rows with agent_name and parent_tool.
configure(analytics=rudder_analytics, capture_content=True, tool_breakdown=True)

# Placeholder: forward the anonymousId the RudderStack JavaScript SDK set in the user's browser.
ANONYMOUS_ID = "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c"
USER_ID = "user_42"


@tool("lookup_order", "Look up the status of an order by its number", {"order_id": str})
async def lookup_order(args: dict[str, Any]) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": f"Order {args['order_id']}: shipped, arrives in 2 days."}]}


# The CLI the SDK runs reads ANTHROPIC_API_KEY, and ANTHROPIC_BASE_URL when set, from this environment.
options = ClaudeAgentOptions(
    model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5"),
    system_prompt="You are a concise support agent. Always delegate order lookups to the researcher agent.",
    mcp_servers={"orders": create_sdk_mcp_server("orders", tools=[lookup_order])},
    tools=["Agent"],  # only the subagent tool among the built-ins: keeps the prompt small
    allowed_tools=["Agent", "mcp__orders__lookup_order"],
    agents={
        "researcher": AgentDefinition(
            description="Looks up order status with lookup_order",
            prompt="Look up the order with lookup_order and reply with its status in one line.",
            tools=["mcp__orders__lookup_order"],
            model="inherit",
        )
    },
    # Subagents run in the background by default, and their result then arrives in a later
    # system-triggered turn; in the foreground the whole delegation is this one answer.
    env={"CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1"},
    setting_sources=[],  # ignore local Claude Code settings
    max_turns=4,
)


class RunFailed(Exception):
    """The agent run ended with an error result (already recorded by tracked_query)."""


async def main() -> None:
    failure: ResultMessage | None = None
    with ai_context(user_id=USER_ID, anonymous_id=ANONYMOUS_ID, conversation_id=str(uuid.uuid4())):
        async for message in tracked_query(
            prompt="Ask the researcher agent for the status of order 1234, then answer in one sentence.",
            options=options,
            feature="claude_subagents_example",
        ):
            if isinstance(message, ResultMessage):
                if message.is_error:
                    failure = message  # let the stream finish, then fail
                else:
                    print(message.result)
    if failure is not None:
        raise RunFailed(failure.result or failure.subtype)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (ClaudeSDKError, RunFailed) as exc:
        # The interaction already recorded the failure (response_status "error"); just report it.
        print(f"Claude Agent SDK request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        rudder_analytics.flush()  # deliver queued events, including the error event, before exiting
