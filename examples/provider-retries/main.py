"""The provider SDK's own retries: a throttled call (429) the Anthropic client retries is one model call.

The answer counts one call, priced once. Run with ``python main.py``.
"""

import os
import sys
import uuid
from pathlib import Path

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
register_price(MODEL, **PRICE, provider="anthropic")

# Retries happen inside one messages.create(): 429, 529 and 5xx replies are retried after the
# server's retry-after delay. The wrapper sees one call: only the final reply is recorded.
client = wrap_anthropic(Anthropic(max_retries=2))


def main() -> None:
    question = "Can I change the delivery address after ordering?"
    with ai_interaction(
        user_id="user_42",
        anonymous_id="3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c",  # placeholder: forward your browser SDK's
        conversation_id=str(uuid.uuid4()),
        feature="provider_retries_example",
        prompt_text=question,
    ) as interaction:
        message = client.messages.create(
            model=MODEL,
            max_tokens=300,
            system="You are a concise support assistant for an online shop.",
            messages=[{"role": "user", "content": question}],
        )
        answer = "".join(block.text for block in message.content if block.type == "text")
        print(answer)
        interaction.end(response_text=answer)


if __name__ == "__main__":
    try:
        main()
    except anthropic.AnthropicError as exc:
        # Retries used up: ai_response_received carries response_status error and error_type rate_limit.
        print(f"AI request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        rudder_analytics.flush()
