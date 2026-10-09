"""LangChain agent: the callback handler turns one agent run into one tracked answer."""

import os
import uuid
from pathlib import Path

import rudderstack.analytics as rudder_analytics
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from rudderstack.ai.langchain import RudderStackCallbackHandler

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]


@tool
def lookup_order(order_id: str) -> str:
    """Look up the status of an order by its ID."""
    return f"Order {order_id} was refunded on 2026-10-01."


# ChatOpenAI reads OPENAI_API_KEY, and OPENAI_BASE_URL when set.
model = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
agent = create_agent(
    model, tools=[lookup_order], system_prompt="You are a concise support agent.", name="support"
)
handler = RudderStackCallbackHandler(analytics=rudder_analytics)


def main() -> None:
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "Where is the refund for order 7?"}]},
        config={
            "callbacks": [handler],
            # Identity for the interaction the handler opens for this run.
            "metadata": {
                "user_id": "user_42",
                "conversation_id": f"conv_{uuid.uuid4().hex[:12]}",
                "feature": "support_agent",
                "intent": "refund_status",
            },
        },
    )
    print(result["messages"][-1].content)
    rudder_analytics.flush()


if __name__ == "__main__":
    main()
