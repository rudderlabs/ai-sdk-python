"""Anthropic quickstart: a tool-using answer (two model calls, one event) and a streamed answer."""

import os
import sys
import uuid
from pathlib import Path
from typing import Any

import anthropic
import rudderstack.analytics as rudder_analytics
from anthropic import Anthropic
from dotenv import load_dotenv

from rudderstack.ai import ai_context, ai_interaction, configure, register_price
from rudderstack.ai.anthropic import wrap_anthropic

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
# Content capture is opt-in (off by default): review prompts and answers for PII before production use.
configure(analytics=rudder_analytics, capture_content=True)
# No prices ship with rudderstack-ai. Register yours (USD per 1M tokens) to get
# cost_usd and total_cost_usd; without them events carry tokens only.
register_price(
    "claude-haiku-4-5",
    input_per_mtok=1,
    output_per_mtok=5,
    cached_input_per_mtok=0.1,
    cache_write_per_mtok=1.25,
    provider="anthropic",
)

client = wrap_anthropic(Anthropic())  # reads ANTHROPIC_API_KEY, and ANTHROPIC_BASE_URL when set
MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5")
# Placeholder: forward the anonymousId the RudderStack JavaScript SDK set in the user's browser.
ANONYMOUS_ID = "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c"
USER_ID = "user_42"

TOOLS: list[Any] = [
    {
        "name": "lookup_order",
        "description": "Look up the status of an order by its ID.",
        "input_schema": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    }
]


def lookup_order(order_id: str | None = None, **tool_input: Any) -> str:
    order_id = order_id or tool_input.get("orderId")
    if not isinstance(order_id, str):
        return "Error: lookup_order requires an order_id."
    return f"Order {order_id} was refunded on 2026-10-01."


def answer_with_tools(question: str) -> str:
    messages: list[Any] = [{"role": "user", "content": question}]
    for _ in range(3):
        message = client.messages.create(model=MODEL, max_tokens=512, tools=TOOLS, messages=messages)
        tool_uses = [block for block in message.content if block.type == "tool_use"]
        if not tool_uses:
            return "".join(block.text for block in message.content if block.type == "text")
        messages.append({"role": "assistant", "content": message.content})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": use.id, "content": lookup_order(**use.input)}
                    for use in tool_uses
                ],
            }
        )
    return "I could not complete the order lookup."


def main() -> None:
    conversation_id = str(uuid.uuid4())
    with ai_context(
        user_id=USER_ID, anonymous_id=ANONYMOUS_ID, conversation_id=conversation_id, feature="order_help"
    ):
        question = "Where is the refund for order 7?"
        with ai_interaction(intent="refund_status", prompt_text=question) as interaction:
            answer = answer_with_tools(question)
            interaction.set_outcome("resolved")
            interaction.end(response_text=answer)
        print(answer)

        question = "Say hello in five words."
        with ai_interaction(intent="small_talk", prompt_text=question) as interaction:
            with client.messages.stream(
                model=MODEL, max_tokens=256, messages=[{"role": "user", "content": question}]
            ) as stream:
                for text in stream.text_stream:
                    print(text, end="", flush=True)
                final = stream.get_final_message()
            interaction.end(response_text="".join(b.text for b in final.content if b.type == "text"))
        print()


if __name__ == "__main__":
    try:
        main()
    except anthropic.AnthropicError as exc:
        # The interaction already recorded the failure (response_status "error"); just report it.
        print(f"Anthropic request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        rudder_analytics.flush()  # deliver queued events, including the error event, before exiting
