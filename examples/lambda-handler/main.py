"""AWS Lambda-style handlers that flush AI events before the invocation freezes."""

import asyncio
import os
from pathlib import Path
from typing import Any

import rudderstack.analytics as rudder_analytics
from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAI

from rudderstack.ai import aflush, ai_interaction, configure, flush
from rudderstack.ai.openai import wrap_openai

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
CAPTURE_CONTENT = os.getenv("RUDDERSTACK_CAPTURE_CONTENT") == "1"
configure(analytics=rudder_analytics, capture_content=CAPTURE_CONTENT)

MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
client = wrap_openai(OpenAI())
async_client = wrap_openai(AsyncOpenAI())


def handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """Handle one synchronous invocation and deliver telemetry before returning."""
    try:
        question = str(event.get("question") or "What is RudderStack?")
        user_id = str(event.get("user_id") or "user_42")
        with ai_interaction(user_id=user_id, prompt_text=question) as interaction:
            response = client.responses.create(model=MODEL, input=question)
            answer = response.output_text
            interaction.end(response_text=answer)
        return {"statusCode": 200, "body": answer}
    finally:
        flush()


async def async_handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """Handle one asynchronous invocation and await telemetry delivery before returning."""
    try:
        question = str(event.get("question") or "What is RudderStack?")
        user_id = str(event.get("user_id") or "user_42")
        with ai_interaction(user_id=user_id, prompt_text=question) as interaction:
            response = await async_client.responses.create(model=MODEL, input=question)
            answer = response.output_text
            interaction.end(response_text=answer)
        return {"statusCode": 200, "body": answer}
    finally:
        await aflush()


if __name__ == "__main__":
    print(asyncio.run(async_handler({"question": "Describe RudderStack in one sentence."})))
