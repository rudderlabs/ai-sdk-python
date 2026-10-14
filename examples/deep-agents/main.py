"""Deep Agents: a named root agent plans, delegates to a subagent through ``task`` and writes a file.

One callback handler reports every model call and tool run, the subagent's included, in one answer,
with per-agent usage and the parent tool of each subagent tool call.
"""

import os
import sys
import uuid
from pathlib import Path

import anthropic
import rudderstack.analytics as rudder_analytics
from deepagents import create_deep_agent
from dotenv import load_dotenv
from langchain.agents.middleware import TodoListMiddleware
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool

from rudderstack.ai import ai_context, ai_interaction, configure
from rudderstack.ai.langchain import RudderStackCallbackHandler

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
# Content capture is opt-in (off by default): review prompts and answers for PII before production use.
configure(analytics=rudder_analytics, capture_content=True, tool_breakdown=True)


@tool
def lookup_order(order_id: str) -> str:
    """Look up the status of an order by its number."""
    return f'{{"order_id": "{order_id}", "status": "shipped", "eta": "in 2 days"}}'


# ChatAnthropic reads ANTHROPIC_API_KEY, and ANTHROPIC_BASE_URL when set.
model = ChatAnthropic(
    model_name=os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5"),
    max_tokens_to_sample=1024,
    max_retries=0,
    timeout=None,
    stop=None,
)
agent = create_deep_agent(
    model=model,
    # The root agent's name labels its calls in usage_breakdown; subagents carry their own.
    name="support_agent",
    # Deep Agents adds the file and task tools; write_todos comes from LangChain's middleware.
    middleware=[TodoListMiddleware()],
    system_prompt=(
        "You are a concise support agent. Always work in exactly this order: "
        "1) call write_todos once with a two-item plan; "
        '2) call the task tool once with subagent_type "researcher" to look up the order; '
        "3) call write_file once to save a one-sentence answer to /answer.md; "
        "4) reply with that one sentence. Never call a tool twice."
    ),
    subagents=[
        {
            "name": "researcher",
            "description": "Looks up the status of an order",
            "system_prompt": "Call lookup_order exactly once, then reply in one short sentence.",
            "tools": [lookup_order],
        }
    ],
)
handler = RudderStackCallbackHandler()

# Placeholder: forward the anonymousId the RudderStack JavaScript SDK set in the user's browser.
ANONYMOUS_ID = "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c"
USER_ID = "user_42"


def main() -> None:
    question = "Where is my order 1234?"
    with (
        ai_context(user_id=USER_ID, anonymous_id=ANONYMOUS_ID, conversation_id=str(uuid.uuid4())),
        ai_interaction(feature="deep_agents_example", prompt_text=question) as interaction,
    ):
        result = agent.invoke(
            {"messages": [{"role": "user", "content": question}]},
            config={"callbacks": [handler], "recursion_limit": 30},
        )
        answer = result["messages"][-1].text
        interaction.end(response_text=answer)
    print(answer)


if __name__ == "__main__":
    try:
        main()
    except anthropic.AnthropicError as exc:
        # The interaction already recorded the failure (response_status "error"); just report it.
        print(f"anthropic request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        rudder_analytics.flush()  # deliver queued events, including the error event, before exiting
