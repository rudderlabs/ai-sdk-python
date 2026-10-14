"""Anthropic models on Amazon Bedrock (AnthropicBedrock) or Google Vertex AI (AnthropicVertex).

One answer, then one streamed answer. Set ANTHROPIC_CLOUD to ``bedrock`` or ``vertex``; run with
``python main.py``.
"""

import os
import sys
import uuid
from pathlib import Path
from typing import Any

import anthropic
import rudderstack.analytics as rudder_analytics
from anthropic import AnthropicBedrock, AnthropicVertex
from dotenv import load_dotenv
from prices import MODEL, PRICE

from rudderstack.ai import ai_interaction, configure, register_price
from rudderstack.ai.anthropic import wrap_anthropic

load_dotenv(Path(__file__).with_name(".env"))


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        sys.exit(f"Missing {name}. Copy .env.example to .env and fill it in.")
    return value


rudder_analytics.write_key = require_env("RUDDERSTACK_WRITE_KEY")
rudder_analytics.dataPlaneUrl = require_env("RUDDERSTACK_DATA_PLANE_URL")
# Content capture is opt-in (off by default): review prompts and answers for PII before production use.
configure(analytics=rudder_analytics, capture_content=True)

CLOUD = os.getenv("ANTHROPIC_CLOUD", "bedrock")
if CLOUD not in ("bedrock", "vertex"):
    sys.exit("ANTHROPIC_CLOUD must be bedrock or vertex.")
# The provider label is what the wrapper reports (OpenTelemetry names); prices are per provider.
PROVIDER = "aws.bedrock" if CLOUD == "bedrock" else "gcp.vertex_ai"
# A Bedrock inference profile (``us.anthropic.claude-haiku-4-5-...``) and a Vertex ID
# (``claude-haiku-4-5@20251001``) both match the price registered for ``claude-haiku-4-5``.
register_price(MODEL, **PRICE, provider=PROVIDER)

raw: Any
if CLOUD == "bedrock":
    raw = AnthropicBedrock(
        api_key=require_env("AWS_BEARER_TOKEN_BEDROCK"),
        aws_region=require_env("AWS_REGION"),
        base_url=os.getenv("ANTHROPIC_BEDROCK_BASE_URL"),
    )
    model = os.getenv("BEDROCK_MODEL_ID", "us.anthropic.claude-haiku-4-5-20251001-v1:0")
else:
    raw = AnthropicVertex(
        project_id=require_env("ANTHROPIC_VERTEX_PROJECT_ID"),
        region=require_env("CLOUD_ML_REGION"),
        # An access token (``gcloud auth print-access-token``), else Application Default Credentials.
        access_token=os.getenv("ANTHROPIC_VERTEX_ACCESS_TOKEN"),
        base_url=os.getenv("ANTHROPIC_VERTEX_BASE_URL"),
    )
    model = os.getenv("VERTEX_MODEL_ID", "claude-haiku-4-5@20251001")
client = wrap_anthropic(raw, provider=PROVIDER)

IDENTITY = {
    "user_id": "user_42",
    "anonymous_id": "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c",  # placeholder: forward your browser SDK's
    "conversation_id": str(uuid.uuid4()),
    "feature": "anthropic_cloud_example",
}


def text(content: Any) -> str:
    return "".join(block.text for block in content if block.type == "text")


def main() -> None:
    question = "Can I change the delivery address after ordering?"
    with ai_interaction(**IDENTITY, prompt_text=question) as interaction:
        message = client.messages.create(
            model=model,
            max_tokens=300,
            system="You are a concise support assistant for an online shop.",
            messages=[{"role": "user", "content": question}],
        )
        print(text(message.content))
        interaction.end(response_text=text(message.content))

    greeting = "Say hello in five words."
    with ai_interaction(**IDENTITY, prompt_text=greeting) as interaction:
        with client.messages.stream(
            model=model, max_tokens=100, messages=[{"role": "user", "content": greeting}]
        ) as stream:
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
