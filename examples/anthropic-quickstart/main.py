"""Anthropic quickstart: a tool-using answer (two model calls, one event) and a streamed answer."""

import os
import uuid
from pathlib import Path
from typing import Any

import rudderstack.analytics as rudder_analytics
from anthropic import Anthropic
from dotenv import load_dotenv

from rudderstack.ai import ai_context, ai_interaction, configure
from rudderstack.ai.anthropic import wrap_anthropic

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
configure(analytics=rudder_analytics)

client = wrap_anthropic(Anthropic())  # reads ANTHROPIC_API_KEY, and ANTHROPIC_BASE_URL when set
MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")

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


def lookup_order(order_id: str) -> str:
    return f"Order {order_id} was refunded on 2026-10-01."


def answer_with_tools(question: str) -> str:
    messages: list[Any] = [{"role": "user", "content": question}]
    while True:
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


def main() -> None:
    with ai_context(user_id="user_42", conversation_id=f"conv_{uuid.uuid4().hex[:12]}", feature="order_help"):
        with ai_interaction(intent="refund_status") as interaction:
            print(answer_with_tools("Where is the refund for order 7?"))
            interaction.set_outcome("resolved")

        with (
            ai_interaction(intent="small_talk"),
            client.messages.stream(
                model=MODEL,
                max_tokens=256,
                messages=[{"role": "user", "content": "Say hello in five words."}],
            ) as stream,
        ):
            for text in stream.text_stream:
                print(text, end="", flush=True)
        print()

    rudder_analytics.flush()


if __name__ == "__main__":
    main()
