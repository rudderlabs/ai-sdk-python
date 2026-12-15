"""Cost: override bundled prices with registered rates for ai_response_received.

estimate_cost prices the same usage yourself, for budgets or a what-if on another model.
The mock test uses example-unpriced-model to show what happens when neither price table matches.
"""

import os
import sys
import uuid
from pathlib import Path

import openai
import rudderstack.analytics as rudder_analytics
from dotenv import load_dotenv
from openai import OpenAI

from rudderstack.ai import ai_interaction, configure, estimate_cost, register_prices
from rudderstack.ai.openai import wrap_openai

load_dotenv(Path(__file__).with_name(".env"))

# Your existing RudderStack setup; rudderstack-ai sends its events through it.
rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
configure(analytics=rudder_analytics)

# Override the bundled list prices (USD per million tokens). A name also prices its dated
# versions (gpt-4.1-mini prices gpt-4.1-mini-2025-04-14), never a longer model name.
register_prices(
    {
        "gpt-4.1-mini": {"input_per_mtok": 0.4, "output_per_mtok": 1.6, "cached_input_per_mtok": 0.1},
        "gpt-4.1": {"input_per_mtok": 2, "output_per_mtok": 8, "cached_input_per_mtok": 0.5},
    }
)

client = wrap_openai(OpenAI())  # reads OPENAI_API_KEY, and OPENAI_BASE_URL when set
MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
# Placeholder: forward the anonymousId the RudderStack JavaScript SDK set in the user's browser.
ANONYMOUS_ID = "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c"


def usd(cost: float | None) -> str:
    return "unpriced" if cost is None else f"${cost:.8f}"


def main() -> None:
    question = "How long does standard shipping usually take?"
    with ai_interaction(
        user_id="user_42",
        anonymous_id=ANONYMOUS_ID,
        conversation_id=str(uuid.uuid4()),
        feature="cost_example",
    ):
        completion = client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": question}]
        )
    print(completion.choices[0].message.content or "")
    usage = completion.usage
    if usage is not None:
        details = usage.prompt_tokens_details
        cached = (details.cached_tokens or 0) if details is not None else 0
        # The same price lookup the SDK did for total_cost_usd.
        cost = estimate_cost("openai", completion.model, usage.prompt_tokens, usage.completion_tokens, cached)
        # What the same tokens would cost on a larger model.
        what_if = estimate_cost("openai", "gpt-4.1", usage.prompt_tokens, usage.completion_tokens, cached)
        print(f"Cost on {completion.model}: {usd(cost)}")
        print(f"Same tokens on gpt-4.1: {usd(what_if)}")


if __name__ == "__main__":
    try:
        main()
    except openai.OpenAIError as exc:
        # The interaction already recorded the failure (response_status "error"); just report it.
        print(f"OpenAI request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        rudder_analytics.flush()  # deliver queued events, including the error event, before exiting
