"""OpenAI Responses API: a streamed function call, then ``previous_response_id`` with reasoning usage."""

import json
import os
import sys
import uuid
from pathlib import Path

import openai
import rudderstack.analytics as rudder_analytics
from dotenv import load_dotenv
from openai import OpenAI

from rudderstack.ai import ai_interaction, configure, register_price
from rudderstack.ai.openai import wrap_openai

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
# Content capture is opt-in (off by default): review prompts and answers for PII before production use.
configure(analytics=rudder_analytics, capture_content=True, tool_breakdown=True)
register_price(
    "o4-mini", input_per_mtok=1.1, output_per_mtok=4.4, cached_input_per_mtok=0.275, provider="openai"
)

client = wrap_openai(OpenAI())  # reads OPENAI_API_KEY, and OPENAI_BASE_URL when set
MODEL = os.getenv("OPENAI_RESPONSES_MODEL", "o4-mini")
PROMPT = "Look up order 12345 and summarize its shipping status."
LOOKUP_ORDER = {
    "type": "function",
    "name": "lookup_order",
    "description": "Look up an order by ID.",
    "parameters": {
        "type": "object",
        "properties": {"orderId": {"type": "string"}},
        "required": ["orderId"],
        "additionalProperties": False,
    },
    "strict": True,
}


def main() -> None:
    with ai_interaction(
        user_id="user_42",
        # Placeholder: forward the anonymousId the RudderStack JavaScript SDK set in the user's browser.
        anonymous_id="3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c",
        conversation_id=str(uuid.uuid4()),
        feature="openai_responses_example",
        prompt_text=PROMPT,
    ) as interaction:
        stream = client.responses.create(
            model=MODEL, input=PROMPT, stream=True, reasoning={"effort": "medium"}, tools=[LOOKUP_ORDER]
        )
        previous_response_id = call_id = None
        for event in stream:
            if event.type == "response.completed":
                previous_response_id = event.response.id
            if event.type == "response.output_item.done" and event.item.type == "function_call":
                call_id = event.item.call_id
        if not previous_response_id or not call_id:
            raise RuntimeError("The model did not request lookup_order")
        final = client.responses.create(
            model=MODEL,
            previous_response_id=previous_response_id,
            input=[
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": json.dumps({"status": "shipped", "eta": "Friday"}),
                }
            ],
            reasoning={"effort": "medium"},
            max_output_tokens=16,  # small on purpose: the answer may stop early (status "incomplete")
        )
        interaction.set_outcome("answered")
        interaction.end(response_text=final.output_text)
    print(final.output_text)


if __name__ == "__main__":
    try:
        main()
    except (openai.OpenAIError, RuntimeError) as exc:
        # The interaction already recorded the failure (response_status "error"); just report it.
        print(f"AI request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        rudder_analytics.flush()  # deliver queued events, including the error event, before exiting
