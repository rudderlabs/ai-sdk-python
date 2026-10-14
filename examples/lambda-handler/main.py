"""AWS Lambda-style handlers that flush AI events before the invocation freezes.

Run locally with ``python main.py [sync|async]`` (default ``async``).
"""

import asyncio
import os
import sys
from pathlib import Path
from typing import Any

import openai
import rudderstack.analytics as rudder_analytics
from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAI

from rudderstack.ai import aflush, ai_interaction, configure, flush
from rudderstack.ai.openai import wrap_openai

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
# Content capture is opt-in (off by default in the library): review prompts and answers for PII
# before enabling it in production. The classifier's event is queued too, so it needs the flush.
configure(
    analytics=rudder_analytics,
    capture_content=True,
    classifier={"classify": lambda _turn: {"intent": "support", "outcome": "resolved"}},
)

MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
client = wrap_openai(OpenAI())
async_client = wrap_openai(AsyncOpenAI())
QUESTION = "Describe RudderStack in one sentence."


def handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """Synchronous entry point: ``flush()`` before returning."""
    try:
        question = str(event.get("question") or QUESTION)
        with ai_interaction(
            user_id=str(event.get("user_id") or "user_42"), prompt_text=question
        ) as interaction:
            answer = client.responses.create(model=MODEL, input=question).output_text
            interaction.end(response_text=answer)
        return {"statusCode": 200, "body": answer}
    finally:
        flush()


async def async_handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """Asynchronous entry point: ``await aflush()`` before returning."""
    try:
        question = str(event.get("question") or QUESTION)
        with ai_interaction(
            user_id=str(event.get("user_id") or "user_42"), prompt_text=question
        ) as interaction:
            answer = (await async_client.responses.create(model=MODEL, input=question)).output_text
            interaction.end(response_text=answer)
        return {"statusCode": 200, "body": answer}
    finally:
        await aflush()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "async"
    try:
        print(handler({}) if mode == "sync" else asyncio.run(async_handler({})))
    except openai.OpenAIError as exc:
        print(f"AI request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
