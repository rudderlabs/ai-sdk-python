"""OpenAI Agents SDK example: a triage agent hands off to one of two specialists with tools.

The whole multi-agent run is one RudderStack interaction.
"""

import asyncio
import os
import sys
import uuid
from pathlib import Path
from urllib.parse import urlparse

import openai
import rudderstack.analytics as rudder_analytics
from agents import Agent, OpenAIProvider, RunConfig, SQLiteSession, function_tool
from dotenv import load_dotenv

from rudderstack.ai import configure
from rudderstack.ai.openai_agents import tracked_run

load_dotenv(Path(__file__).with_name(".env"))

# Your existing RudderStack setup; rudderstack-ai sends its events through it.
rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
# Content capture is opt-in (off by default): review prompts and answers for PII before production use.
configure(analytics=rudder_analytics, capture_content=True, tool_breakdown=True)

BASE_URL = os.getenv("OPENAI_BASE_URL")
# OpenAI-compatible servers (Ollama, LiteLLM, vLLM) usually speak only Chat Completions.
API = os.getenv("OPENAI_AGENTS_API") or (
    "chat_completions" if BASE_URL and urlparse(BASE_URL).hostname != "api.openai.com" else "responses"
)
if API not in ("responses", "chat_completions"):
    sys.exit(f"OPENAI_AGENTS_API must be responses or chat_completions, got {API}")
provider = OpenAIProvider(
    api_key=os.environ["OPENAI_API_KEY"], base_url=BASE_URL, use_responses=API == "responses"
)
MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")


@function_tool
def lookup_order(order_id: str) -> str:
    """Look up the shipping status of an order."""
    return f"Order {order_id} shipped and arrives Friday."


@function_tool
def start_return(order_id: str) -> str:
    """Start a return for an order."""
    return f"Return started for order {order_id}; label emailed."


orders = Agent(
    name="orders",
    instructions="Answer order-status questions. Always call lookup_order with the order ID.",
    model=MODEL,
    tools=[lookup_order],
)
returns = Agent(
    name="returns",
    instructions="Handle return requests. Always call start_return with the order ID.",
    model=MODEL,
    tools=[start_return],
)
triage = Agent(
    name="triage",
    instructions="Route order-status questions to orders and return requests to returns.",
    model=MODEL,
    handoffs=[orders, returns],
)

# Placeholder: forward the anonymousId the RudderStack JavaScript SDK set in the user's browser.
ANONYMOUS_ID = "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c"
USER_ID = "user_42"


async def main() -> None:
    # The session's ID becomes the interaction's conversation_id.
    session = SQLiteSession(str(uuid.uuid4()))
    try:
        result = await tracked_run(
            triage,
            "Where is order 1234?",
            tracking={"user_id": USER_ID, "anonymous_id": ANONYMOUS_ID, "feature": "support_agent"},
            session=session,
            run_config=RunConfig(model_provider=provider),
        )
        print(result.final_output)
    finally:
        session.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except openai.OpenAIError as exc:
        # The interaction already recorded the failure (response_status "error"); just report it.
        print(f"OpenAI request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        rudder_analytics.flush()  # deliver queued events, including an error event, before exiting
