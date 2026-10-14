"""LiteLLM quickstart: instrument_litellm, and a fallback that is still one call."""

import os
import sys
from pathlib import Path

import litellm
import rudderstack.analytics as rudder_analytics
from dotenv import load_dotenv

from rudderstack.ai import ai_interaction, configure
from rudderstack.ai.litellm import instrument_litellm

load_dotenv(Path(__file__).with_name(".env"))

# Your existing RudderStack setup; rudderstack-ai sends its events through it.
rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
# Content capture is opt-in (off by default): review prompts and answers for PII before production use.
configure(analytics=rudder_analytics, capture_content=True)
instrument_litellm()  # once at startup: litellm.completion / acompletion are tracked from now on

# Any OpenAI-compatible endpoint, e.g. a LiteLLM proxy (http://127.0.0.1:4000) in front of Ollama.
BASE_URL = os.getenv("LITELLM_BASE_URL", "http://127.0.0.1:4000")
API_KEY = os.getenv("LITELLM_API_KEY", "litellm")
# The first model fails on purpose; LiteLLM falls back to the second, which answers.
MODEL = os.getenv("LITELLM_MODEL", "openai/not-a-model")
FALLBACK_MODEL = os.getenv("LITELLM_FALLBACK_MODEL", "openai/qwen3:1.7b")
# Placeholder: forward the anonymousId the RudderStack JavaScript SDK set in the user's browser.
ANONYMOUS_ID = "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c"


def main() -> None:
    question = "In one sentence, what is RudderStack?"
    with ai_interaction(
        user_id="user_42", anonymous_id=ANONYMOUS_ID, feature="litellm_quickstart", prompt_text=question
    ) as interaction:
        reply = litellm.completion(
            model=MODEL,
            messages=[{"role": "user", "content": question}],
            fallbacks=[FALLBACK_MODEL],
            api_base=BASE_URL,
            api_key=API_KEY,
            num_retries=0,
        )
        answer = reply.choices[0].message.content or ""
        interaction.end(response_text=answer)
    # One llm call: the served model, with requested_model naming the one that failed.
    print(f"{reply.model}: {answer}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # LiteLLM raises a plain Exception when every fallback failed
        # The interaction already recorded the failure (response_status "error"); just report it.
        print(f"LiteLLM request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        rudder_analytics.flush()  # deliver queued events, including the error event, before exiting
