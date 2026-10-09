"""LangChain agent: the callback handler turns one agent run into one tracked answer."""

import os
import sys
import uuid
from pathlib import Path

import anthropic
import openai
import rudderstack.analytics as rudder_analytics
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from rudderstack.ai import ai_context, ai_interaction, configure
from rudderstack.ai.langchain import RudderStackCallbackHandler

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
# Content capture is opt-in (off by default): review prompts and answers for PII before production use.
configure(analytics=rudder_analytics, capture_content=True)


@tool
def lookup_order(order_id: str) -> str:
    """Look up the status of an order by its ID."""
    return f"Order {order_id} was refunded on 2026-10-01."


# LLM_PROVIDER picks the model provider; it defaults to Anthropic when ANTHROPIC_API_KEY is set.
# The chat models read <PROVIDER>_API_KEY, and <PROVIDER>_BASE_URL when set.
PROVIDER = os.getenv("LLM_PROVIDER") or ("anthropic" if os.getenv("ANTHROPIC_API_KEY") else "openai")
if PROVIDER not in ("anthropic", "openai"):
    sys.exit(f"LLM_PROVIDER must be anthropic or openai, got {PROVIDER}")
model: BaseChatModel = (
    ChatAnthropic(model_name=os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5"), timeout=None, stop=None)
    if PROVIDER == "anthropic"
    else ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
)
agent = create_agent(
    model, tools=[lookup_order], system_prompt="You are a concise support agent.", name="support"
)
handler = RudderStackCallbackHandler()

# Placeholder: forward the anonymousId the RudderStack JavaScript SDK set in the user's browser.
ANONYMOUS_ID = "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c"
USER_ID = "user_42"


def main() -> None:
    question = "Where is the refund for order 7?"
    conversation_id = str(uuid.uuid4())
    # Without an ai_interaction, the handler opens one per run from the run's `metadata`
    # (user_id, anonymous_id, conversation_id, intent...). Here the app owns the answer, so it
    # can also attach the prompt and answer text.
    with (
        ai_context(user_id=USER_ID, anonymous_id=ANONYMOUS_ID, conversation_id=conversation_id),
        ai_interaction(feature="support_agent", intent="refund_status", prompt_text=question) as interaction,
    ):
        result = agent.invoke(
            {"messages": [{"role": "user", "content": question}]}, config={"callbacks": [handler]}
        )
        answer = result["messages"][-1].text
        interaction.end(response_text=answer)
    print(answer)


if __name__ == "__main__":
    try:
        main()
    except (anthropic.AnthropicError, openai.OpenAIError) as exc:
        # The interaction already recorded the failure (response_status "error"); just report it.
        print(f"{PROVIDER} request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        rudder_analytics.flush()  # deliver queued events, including the error event, before exiting
