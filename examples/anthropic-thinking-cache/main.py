"""Anthropic extended thinking and prompt caching: a long system prompt cached for one hour.

The first answer writes the cache, the second (streamed) reads it. Run with ``python main.py``.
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
from prices import MODEL, PRICE

from rudderstack.ai import ai_interaction, configure, register_price
from rudderstack.ai.anthropic import wrap_anthropic

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
# Content capture is opt-in (off by default): review prompts and answers for PII before production use.
configure(analytics=rudder_analytics, capture_content=True)
# cache_write_1h_per_mtok prices 1-hour cache writes (usage.cache_creation.ephemeral_1h_input_tokens).
register_price(MODEL, **PRICE, provider="anthropic")

client = wrap_anthropic(Anthropic())  # reads ANTHROPIC_API_KEY, and ANTHROPIC_BASE_URL when set

# About 5,600 tokens: Claude Haiku 4.5 caches a prefix of 4,096 tokens or more.
HANDBOOK = Path(__file__).with_name("handbook.txt").read_text()
REQUEST: dict[str, Any] = {
    "model": MODEL,
    "max_tokens": 2048,
    # Haiku 4.5 takes a thinking budget; newer models use {"type": "adaptive"}.
    "thinking": {"type": "enabled", "budget_tokens": 1024},
    "system": [{"type": "text", "text": HANDBOOK, "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
}
IDENTITY = {
    "user_id": "user_42",
    "anonymous_id": "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c",  # placeholder: forward your browser SDK's
    "conversation_id": str(uuid.uuid4()),
    "feature": "thinking_cache_example",
}


def text(content: Any) -> str:
    return "".join(block.text for block in content if block.type == "text")


def main() -> None:
    # The first call writes the system prompt to the cache.
    address = "Can I change the delivery address after my order has shipped?"
    with ai_interaction(**IDENTITY, prompt_text=address) as interaction:
        message = client.messages.create(**REQUEST, messages=[{"role": "user", "content": address}])
        print(text(message.content))
        interaction.end(response_text=text(message.content))

    # The second reads it: same model, tools and system prompt.
    refund = "How long does a PayPal refund take after I return headphones?"
    with ai_interaction(**IDENTITY, prompt_text=refund) as interaction:
        with client.messages.stream(**REQUEST, messages=[{"role": "user", "content": refund}]) as stream:
            for delta in stream.text_stream:
                print(delta, end="", flush=True)
            message = stream.get_final_message()
        print()
        interaction.end(response_text=text(message.content))


if __name__ == "__main__":
    try:
        main()
    except anthropic.AnthropicError as exc:
        # The failure is already recorded: ai_response_received carries response_status and error_type.
        print(f"AI request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        rudder_analytics.flush()
