"""Manual instrumentation: ai_interaction + record_call for a provider no wrapper covers.

The app calls Cohere's Chat API (v2) over plain HTTP with httpx and reports the call itself: its model,
tokens and finish reason. The price registered below turns the tokens into ``total_cost_usd``.
"""

import os
import sys
import time
from pathlib import Path

import httpx
import rudderstack.analytics as rudder_analytics
from dotenv import load_dotenv
from prices import MODEL, PRICE

from rudderstack.ai import ai_interaction, configure, register_price

load_dotenv(Path(__file__).with_name(".env"))

# Your existing RudderStack setup; rudderstack-ai sends its events through it.
rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
# Content capture is opt-in (off by default): review prompts and answers for PII before production use.
configure(analytics=rudder_analytics, capture_content=True)
# No prices ship with rudderstack-ai: register yours (USD per 1M tokens) to get total_cost_usd.
register_price(MODEL, **PRICE, provider="cohere")

BASE_URL = os.getenv("COHERE_BASE_URL", "https://api.cohere.com")
API_KEY = os.environ["COHERE_API_KEY"]
# Cohere's finish reasons in the spec's vocabulary.
FINISH_REASONS = {"COMPLETE": "stop", "MAX_TOKENS": "length", "TOOL_CALL": "tool_calls"}
# Placeholder: forward the anonymousId the RudderStack JavaScript SDK set in the user's browser.
ANONYMOUS_ID = "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c"


def main() -> None:
    question = "How long does standard shipping usually take?"
    with ai_interaction(
        user_id="user_42", anonymous_id=ANONYMOUS_ID, feature="record_call_example", prompt_text=question
    ) as interaction:
        started = time.time_ns()
        try:
            response = httpx.post(
                f"{BASE_URL}/v2/chat",
                headers={"authorization": f"Bearer {API_KEY}"},
                json={"model": MODEL, "messages": [{"role": "user", "content": question}]},
                timeout=60,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            # A failed call has no usage: reported unpriced, and the answer ends as an error.
            error_type = "rate_limit" if exc.response.status_code == 429 else "api_error"
            interaction.record_call(
                provider="cohere", model=MODEL, error_type=error_type, usage_known=False, started_ns=started
            )
            interaction.end(status="error", error_type=error_type)
            raise
        body = response.json()
        # billed_units: the tokens the price applies to (usage.tokens also counts Cohere's own prompt).
        tokens = body["usage"]["billed_units"]
        answer = "".join(part["text"] for part in body["message"]["content"] if part["type"] == "text")
        interaction.record_call(
            provider="cohere",
            model=MODEL,
            input_tokens=tokens["input_tokens"],
            output_tokens=tokens["output_tokens"],
            response_id=body["id"],
            finish_reason=FINISH_REASONS.get(body["finish_reason"], body["finish_reason"].lower()),
            started_ns=started,
        )
        interaction.end(response_text=answer)
    print(answer)


if __name__ == "__main__":
    try:
        main()
    except httpx.HTTPError as exc:
        # The interaction already recorded the failure (response_status "error"); just report it.
        print(f"AI request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        rudder_analytics.flush()  # deliver queued events, including the error event, before exiting
