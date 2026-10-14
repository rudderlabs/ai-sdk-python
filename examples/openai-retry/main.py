"""OpenAI SDK retries: a 429 retried by the SDK and then answered is one call, priced once."""

import os
import sys
import uuid
from pathlib import Path

import openai
import rudderstack.analytics as rudder_analytics
from dotenv import load_dotenv
from openai import OpenAI

from rudderstack.ai import ai_interaction, configure, register_price
from rudderstack.ai.openai import wrap_openai

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
# Content capture is opt-in (off by default): review prompts and answers for PII before production use.
configure(analytics=rudder_analytics, capture_content=True)
register_price("gpt-4.1-mini", input_per_mtok=0.4, output_per_mtok=1.6, provider="openai")

# The SDK's own retries happen inside one create() call: the wrapper sees one logical call.
client = wrap_openai(OpenAI(max_retries=1))  # reads OPENAI_API_KEY, and OPENAI_BASE_URL when set
PROMPT = "How long does standard shipping usually take?"


def main() -> None:
    with ai_interaction(
        user_id="user_42",
        # Placeholder: forward the anonymousId the RudderStack JavaScript SDK set in the user's browser.
        anonymous_id="3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c",
        conversation_id=str(uuid.uuid4()),
        feature="openai_retry_example",
        prompt_text=PROMPT,
    ) as interaction:
        reply = client.chat.completions.create(
            model="gpt-4.1-mini", messages=[{"role": "user", "content": PROMPT}]
        )
        answer = reply.choices[0].message.content or ""
        interaction.set_outcome("answered")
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
