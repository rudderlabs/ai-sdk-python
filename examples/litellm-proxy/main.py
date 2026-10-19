"""LiteLLM proxy: wrap_openai(provider="litellm"), and a fallback the proxy runs is still one call.

The app asks for a model group that fails over to another model. The proxy runs the fallback, so the app
makes one request: reported from the deployment that served it (``x-litellm-model-name``), priced at the
proxy's ``x-litellm-response-cost``, with ``requested_model`` naming the group the app asked for.
"""

import os
import sys
import uuid
from pathlib import Path

import openai
import rudderstack.analytics as rudder_analytics
from dotenv import load_dotenv
from openai import OpenAI

from rudderstack.ai import ai_interaction, configure
from rudderstack.ai.openai import wrap_openai

load_dotenv(Path(__file__).with_name(".env"))

# Your existing RudderStack setup; rudderstack-ai sends its events through it.
rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
# Content capture is opt-in (off by default): review prompts and answers for PII before production use.
configure(analytics=rudder_analytics, capture_content=True)

client = wrap_openai(
    OpenAI(
        api_key=os.getenv("LITELLM_API_KEY", "sk-litellm"),  # the proxy's master key, when it has one
        base_url=os.getenv("LITELLM_BASE_URL", "http://127.0.0.1:4000/v1"),
    ),
    provider="litellm",
)
# A model group with a fallback in the proxy's config (see README).
MODEL = os.getenv("LITELLM_MODEL", "unavailable-model")
# Placeholder: forward the anonymousId the RudderStack JavaScript SDK set in the user's browser.
ANONYMOUS_ID = "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c"


def main() -> None:
    question = "How long does standard shipping usually take?"
    with ai_interaction(
        user_id="user_42",
        anonymous_id=ANONYMOUS_ID,
        conversation_id=str(uuid.uuid4()),
        feature="litellm_proxy_example",
        prompt_text=question,
    ) as interaction:
        reply = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": question}])
        answer = reply.choices[0].message.content or ""
        interaction.end(response_text=answer)
    print(answer)


if __name__ == "__main__":
    try:
        main()
    except openai.OpenAIError as exc:
        # The interaction already recorded the failure (response_status "error"); just report it.
        print(f"AI request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        rudder_analytics.flush()  # deliver queued events, including the error event, before exiting
