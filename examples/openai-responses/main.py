"""OpenAI Responses API with a reasoning model.

A streamed function call, its output sent back with ``previous_response_id``, then a follow-up cut
off at ``max_output_tokens`` (status ``incomplete``).
"""

import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

import openai
import rudderstack.analytics as rudder_analytics
from dotenv import load_dotenv
from openai import OpenAI
from prices import MODEL, PRICE

from rudderstack.ai import ai_interaction, configure, register_price
from rudderstack.ai.openai import wrap_openai

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
# Content capture is opt-in (off by default): review prompts and answers for PII before production use.
configure(analytics=rudder_analytics, capture_content=True)
model = os.getenv("OPENAI_MODEL", MODEL)
register_price(model, **PRICE, provider="openai")

client = wrap_openai(OpenAI())  # reads OPENAI_API_KEY, and OPENAI_BASE_URL when set
IDENTITY = {
    "user_id": "user_42",
    # Placeholder: forward the anonymousId the RudderStack JavaScript SDK set in the user's browser.
    "anonymous_id": "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c",
    "conversation_id": str(uuid.uuid4()),
    "feature": "responses_example",
}
LOOKUP_ORDER = {
    "type": "function",
    "name": "lookup_order",
    "description": "Look up an order by its ID.",
    "parameters": {
        "type": "object",
        "properties": {"orderId": {"type": "string"}},
        "required": ["orderId"],
        "additionalProperties": False,
    },
    "strict": True,
}


def lookup_order(order_id: str) -> str:
    return json.dumps({"orderId": order_id, "status": "shipped", "eta": "in 2 days"})


def stream(**params: Any) -> tuple[str, str, list[Any]]:
    """Stream one response: its ID, text and function calls."""
    response_id, text, calls = "", "", []
    for event in client.responses.create(**params, stream=True):
        if event.type == "response.output_text.delta":
            text += event.delta
            print(event.delta, end="", flush=True)
        elif event.type == "response.output_item.done" and event.item.type == "function_call":
            calls.append(event.item)
        elif event.type == "response.completed":
            response_id = event.response.id
    return response_id, text, calls


def main() -> None:
    question = "Where is order 1234?"
    with ai_interaction(**IDENTITY, intent="order_status", prompt_text=question) as interaction:
        first_id, _, calls = stream(
            model=model, input=question, tools=[LOOKUP_ORDER], reasoning={"effort": "low"}
        )
        outputs = [
            {
                "type": "function_call_output",
                "call_id": call.call_id,
                "output": lookup_order(str(json.loads(call.arguments)["orderId"])),
            }
            for call in calls
        ]
        # The API keeps the conversation: only the tool output goes back, chained to the first response.
        answered, text, _ = stream(
            model=model,
            previous_response_id=first_id,
            input=outputs,
            tools=[LOOKUP_ORDER],
            reasoning={"effort": "low"},
        )
        print()
        interaction.end(response_text=text)

    follow_up = "Explain every delivery option in detail."
    with ai_interaction(**IDENTITY, intent="delivery_options", prompt_text=follow_up) as interaction:
        # A reasoning model can spend the whole max_output_tokens on reasoning: status "incomplete".
        response = client.responses.create(
            model=model,
            previous_response_id=answered,
            input=follow_up,
            max_output_tokens=16,
            reasoning={"effort": "low"},
        )
        reason = response.incomplete_details.reason if response.incomplete_details else "complete"
        print(f"status: {response.status} ({reason})")
        interaction.end(response_text=response.output_text)


if __name__ == "__main__":
    try:
        main()
    except openai.OpenAIError as exc:
        # The interaction already recorded the failure (response_status "error"); just report it.
        print(f"AI request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        rudder_analytics.flush()  # deliver queued events, including the error event, before exiting
