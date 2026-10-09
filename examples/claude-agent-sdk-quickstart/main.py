"""Claude Agent SDK quickstart: tracked_query is a drop-in for query(); cost comes from the SDK."""

import asyncio
import os
import sys
import uuid
from pathlib import Path
from typing import Any

import rudderstack.analytics as rudder_analytics
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKError,
    ResultMessage,
    TextBlock,
    create_sdk_mcp_server,
    tool,
)
from dotenv import load_dotenv

from rudderstack.ai import ai_context, configure
from rudderstack.ai.claude_agent_sdk import tracked_query

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
# Content capture is opt-in (off by default): review prompts and answers for PII before production use.
configure(analytics=rudder_analytics, capture_content=True)

# Placeholder: forward the anonymousId the RudderStack JavaScript SDK set in the user's browser.
ANONYMOUS_ID = "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c"
USER_ID = "user_42"


@tool("lookup_order", "Look up the status of an order by its ID.", {"order_id": str})
async def lookup_order(args: dict[str, Any]) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": f"Order {args['order_id']} was refunded on 2026-10-01."}]}


# The CLI the SDK runs reads ANTHROPIC_API_KEY, and ANTHROPIC_BASE_URL when set, from this environment.
options = ClaudeAgentOptions(
    model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5"),
    system_prompt="You are a concise support agent. Use lookup_order for order questions.",
    mcp_servers={"support": create_sdk_mcp_server("support", tools=[lookup_order])},
    tools=[],  # no built-in Claude Code tools, only ours
    allowed_tools=["mcp__support__lookup_order"],
    setting_sources=[],  # ignore local Claude Code settings
    max_turns=4,
)


class RunFailed(Exception):
    """The agent run ended with an error result (already recorded by tracked_query)."""


async def main() -> None:
    failure: ResultMessage | None = None
    with ai_context(user_id=USER_ID, anonymous_id=ANONYMOUS_ID, conversation_id=str(uuid.uuid4())):
        async for message in tracked_query(
            prompt="Where is the refund for order 7?",
            options=options,
            feature="support_agent",
            intent="refund_status",
        ):
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, TextBlock):
                        print(block.text)
            elif isinstance(message, ResultMessage) and message.is_error:
                failure = message  # let the stream finish, then fail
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
