"""OpenAI Agents quickstart: a two-call tool workflow reported as one answer."""

import os
import sys
import uuid
from pathlib import Path

import openai
import rudderstack.analytics as rudder_analytics
from agents import Agent, function_tool
from agents.models.openai_responses import OpenAIResponsesModel
from dotenv import load_dotenv
from openai import AsyncOpenAI

from rudderstack.ai import ai_context, configure
from rudderstack.ai.openai import wrap_openai
from rudderstack.ai.openai_agents import run_agent_sync

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
configure(analytics=rudder_analytics, capture_content=True)

client = wrap_openai(AsyncOpenAI())
MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
ANONYMOUS_ID = "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c"


@function_tool
def get_weather(city: str) -> str:
    """Return the current weather for a city."""
    return f"Sunny in {city}"


def main() -> None:
    agent = Agent(
        name="weather_agent",
        instructions="Use get_weather, then answer in one sentence.",
        model=OpenAIResponsesModel(model=MODEL, openai_client=client),
        tools=[get_weather],
    )
    question = "What is the weather in Paris?"
    with ai_context(
        user_id="user_42",
        anonymous_id=ANONYMOUS_ID,
        conversation_id=str(uuid.uuid4()),
        feature="agents_quickstart",
    ):
        result = run_agent_sync(agent, question, interaction={"tool_breakdown": True})
    print(result.final_output)


if __name__ == "__main__":
    try:
        main()
    except openai.OpenAIError as exc:
        print(f"OpenAI request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        rudder_analytics.flush()
