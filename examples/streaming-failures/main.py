"""A streamed Anthropic answer with parallel tool calls that does not finish.

    python main.py abort           the user presses stop while the second tool call streams in
    python main.py provider-error  the provider sends an ``error`` event mid-stream

Either way ai_response_received keeps the tokens and tool calls seen before the failure.
"""

import os
import sys
import uuid
from pathlib import Path
from typing import Any

import anthropic
import rudderstack.analytics as rudder_analytics
from anthropic import Anthropic
from dotenv import load_dotenv
from stop_rule import stop_rule

from rudderstack.ai import ai_interaction, configure, register_price
from rudderstack.ai.anthropic import wrap_anthropic

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
configure(analytics=rudder_analytics, capture_content=True, tool_breakdown=True)

MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5")
# A cancelled or failed call is never priced: its usage is partial, not what the provider bills.
register_price(MODEL, input_per_mtok=1, output_per_mtok=5, provider="anthropic")
client = wrap_anthropic(Anthropic(max_retries=0))

QUESTION = "Customer C-42 asks where order 1234 is. Look up the customer and the order."
TOOLS: list[Any] = [
    {
        "name": "lookup_customer",
        "description": "Look up a customer by ID.",
        "input_schema": {
            "type": "object",
            "properties": {"customer_id": {"type": "string"}},
            "required": ["customer_id"],
        },
    },
    {
        "name": "lookup_order",
        "description": "Look up an order by ID.",
        "input_schema": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    },
]


def main(scenario: str) -> None:
    with ai_interaction(
        user_id="user_42",
        anonymous_id="3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c",
        conversation_id=str(uuid.uuid4()),
        feature="streaming_failures_example",
        prompt_text=QUESTION,
    ):
        stops_here = stop_rule()
        with client.messages.create(
            model=MODEL,
            max_tokens=400,
            system="Call independent tools in parallel, in one turn.",
            tools=TOOLS,
            messages=[{"role": "user", "content": QUESTION}],
            stream=True,
        ) as stream:
            for event in stream:
                # Leaving the block closes the stream: the SDK records a cancelled call.
                if scenario == "abort" and stops_here(event):
                    break
    print("Stream stopped by the user" if scenario == "abort" else "Stream finished")


if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else "abort")
    except anthropic.AnthropicError as exc:
        # ai_response_received already carries response_status "error" and the tokens seen so far.
        print(f"AI request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        rudder_analytics.flush()
