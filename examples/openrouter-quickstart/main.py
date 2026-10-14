"""OpenRouter quickstart: wrap_openai(provider="openrouter") and one streamed answer.

The call is reported under the served model's vendor (``openai/...`` -> ``openai``), with OpenRouter's
own ``usage.cost`` ahead of any registered price.
"""

import os
import sys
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
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
    ),
    provider="openrouter",
)
MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-oss-20b:free")
# Placeholder: forward the anonymousId the RudderStack JavaScript SDK set in the user's browser.
ANONYMOUS_ID = "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c"


def main() -> None:
    question = "How long does standard shipping usually take?"
    with ai_interaction(
        user_id="user_42", anonymous_id=ANONYMOUS_ID, feature="openrouter_quickstart", prompt_text=question
    ) as interaction:
        stream = client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": question}], stream=True
        )
        parts = []
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                parts.append(chunk.choices[0].delta.content)
                print(parts[-1], end="", flush=True)
        interaction.end(response_text="".join(parts))
    print()


if __name__ == "__main__":
    try:
        main()
    except openai.OpenAIError as exc:
        # The interaction already recorded the failure (response_status "error"); just report it.
        print(f"OpenRouter request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        rudder_analytics.flush()  # deliver queued events, including the error event, before exiting
