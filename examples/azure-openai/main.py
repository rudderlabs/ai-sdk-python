"""Azure OpenAI: a streamed answer from a deployment, with its token usage (stream_options.include_usage)."""

import os
import sys
import uuid
from pathlib import Path

import openai
import rudderstack.analytics as rudder_analytics
from dotenv import load_dotenv
from openai import AzureOpenAI
from prices import BASE_MODEL, PRICE

from rudderstack.ai import ai_interaction, configure, register_price
from rudderstack.ai.openai import wrap_openai

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "support-chat")
base_model = os.getenv("AZURE_OPENAI_BASE_MODEL", BASE_MODEL)

# Events carry the model Azure reports (the deployment's base model, e.g. gpt-4o-mini-2024-07-18).
# The mapping prices a call by its deployment name when a response names no model.
# Content capture is opt-in (off by default): review prompts and answers for PII before production use.
configure(analytics=rudder_analytics, capture_content=True, azure_deployment_models={DEPLOYMENT: base_model})
register_price(base_model, **PRICE, provider="azure.ai.openai")

azure = AzureOpenAI(
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
    azure_deployment=DEPLOYMENT,
)
# stream_usage asks streamed calls for their usage; Azure supports it from API version 2024-10-21.
client = wrap_openai(azure, provider="azure.ai.openai", stream_usage=True)
QUESTION = "Can I change the delivery address after ordering?"


def main() -> None:
    with ai_interaction(
        user_id="user_42",
        # Placeholder: forward the anonymousId the RudderStack JavaScript SDK set in the user's browser.
        anonymous_id="3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c",
        conversation_id=str(uuid.uuid4()),
        feature="azure_openai_example",
        prompt_text=QUESTION,
    ) as interaction:
        # With a deployment client the model field names the deployment.
        stream = client.chat.completions.create(
            model=DEPLOYMENT,
            stream=True,
            messages=[
                {"role": "system", "content": "You are a concise support assistant for an online shop."},
                {"role": "user", "content": QUESTION},
            ],
        )
        parts = []
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                parts.append(chunk.choices[0].delta.content)
                print(parts[-1], end="", flush=True)
        print()
        interaction.end(response_text="".join(parts))


if __name__ == "__main__":
    try:
        main()
    except openai.OpenAIError as exc:
        # The interaction already recorded the failure (response_status "error"); just report it.
        print(f"AI request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        rudder_analytics.flush()  # deliver queued events, including the error event, before exiting
