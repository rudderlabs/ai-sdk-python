"""Azure OpenAI through the real OpenAI SDK: a streamed answer with usage, priced by deployment mapping."""

import os
import sys
import uuid
from pathlib import Path

import openai
import rudderstack.analytics as rudder_analytics
from dotenv import load_dotenv
from openai import AzureOpenAI

from rudderstack.ai import ai_interaction, configure, register_price
from rudderstack.ai.openai import wrap_openai

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
DEPLOYMENT = os.environ["AZURE_OPENAI_DEPLOYMENT"]
MODEL = os.getenv("AZURE_OPENAI_MODEL", "gpt-4o-mini")

# Azure deployment names are arbitrary. Events keep the deployment; the mapping only picks the price.
# Content capture is opt-in (off by default): review prompts and answers for PII before production use.
configure(analytics=rudder_analytics, capture_content=True, azure_deployment_models={DEPLOYMENT: MODEL})
register_price(
    MODEL, input_per_mtok=0.15, output_per_mtok=0.6, cached_input_per_mtok=0.075, provider="azure.ai.openai"
)

# AZURE_OPENAI_BASE_URL (tests and recordings) replaces the endpoint; the deployment still routes the call.
location = (
    {"base_url": os.environ["AZURE_OPENAI_BASE_URL"]}
    if os.getenv("AZURE_OPENAI_BASE_URL")
    else {"azure_endpoint": os.environ["AZURE_OPENAI_ENDPOINT"]}
)
client = wrap_openai(
    AzureOpenAI(
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
        api_version=os.getenv("OPENAI_API_VERSION", "2024-10-21"),
        **location,
    ),
    provider="azure.ai.openai",
    stream_usage=True,
)
QUESTION = "How long does standard shipping usually take?"


def main() -> None:
    with ai_interaction(
        user_id="user_42",
        # Placeholder: forward the anonymousId the RudderStack JavaScript SDK set in the user's browser.
        anonymous_id="3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c",
        conversation_id=str(uuid.uuid4()),
        feature="azure_openai_example",
        prompt_text=QUESTION,
    ) as interaction:
        # The deployment as the model routes the call (/openai/deployments/<deployment>/...).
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
        interaction.set_outcome("answered")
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
