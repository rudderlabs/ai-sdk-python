"""Anthropic: extended thinking and one-hour prompt caching, or the official Bedrock and Vertex clients.

Run with ``python main.py [advanced|bedrock|vertex]``.
"""

import os
import sys
import uuid
from pathlib import Path
from typing import Any

import anthropic
import rudderstack.analytics as rudder_analytics
from anthropic import Anthropic, AnthropicBedrock, AnthropicVertex
from dotenv import load_dotenv

from rudderstack.ai import ai_interaction, configure, register_price
from rudderstack.ai.anthropic import wrap_anthropic

load_dotenv(Path(__file__).with_name(".env"))

MODES = ("advanced", "bedrock", "vertex")
PROVIDERS = {"advanced": "anthropic", "bedrock": "aws.bedrock", "vertex": "gcp.vertex_ai"}
# Placeholder: forward the anonymousId the RudderStack JavaScript SDK set in the user's browser.
ANONYMOUS_ID = "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c"
USER_ID = "user_42"
QUESTION = "A customer has 37 blue widgets and orders 28 more. How many will they have?"

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
# Content capture is opt-in (off by default): review prompts and answers for PII before production use.
configure(analytics=rudder_analytics, capture_content=True)
# One Anthropic price applies to the direct, Bedrock and Vertex model IDs: Bedrock's vendor and
# inference-profile prefixes are stripped for matching, and Vertex's @revision is a version suffix.
# One-hour cache writes have their own price, separate from the 5-minute cache-write price.
register_price(
    "claude-sonnet-4-5",
    input_per_mtok=3,
    output_per_mtok=15,
    cached_input_per_mtok=0.3,
    cache_write_per_mtok=3.75,
    cache_write_1h_per_mtok=6,
)


def model_for(mode: str) -> str:
    if mode == "bedrock":
        return os.getenv("ANTHROPIC_BEDROCK_MODEL", "global.anthropic.claude-sonnet-4-5-20250929-v1:0")
    if mode == "vertex":
        return os.getenv("ANTHROPIC_VERTEX_MODEL", "claude-sonnet-4-5@20250929")
    return os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5")


def client_for(mode: str) -> Any:
    if mode == "bedrock":
        # AWS credentials from the default chain; ANTHROPIC_BEDROCK_BASE_URL overrides the endpoint.
        raw: Any = AnthropicBedrock(aws_region=os.getenv("AWS_REGION", "us-east-1"), max_retries=0)
    elif mode == "vertex":
        # Application Default Credentials unless ANTHROPIC_VERTEX_ACCESS_TOKEN is set;
        # ANTHROPIC_VERTEX_BASE_URL overrides the endpoint.
        raw = AnthropicVertex(
            region=os.getenv("CLOUD_ML_REGION", "us-east5"),
            project_id=os.getenv("ANTHROPIC_VERTEX_PROJECT_ID", "example-project"),
            access_token=os.getenv("ANTHROPIC_VERTEX_ACCESS_TOKEN"),
            max_retries=0,
        )
    else:
        raw = Anthropic(max_retries=0)  # reads ANTHROPIC_API_KEY, and ANTHROPIC_BASE_URL when set
    return wrap_anthropic(raw, provider=PROVIDERS[mode])


def main(mode: str) -> None:
    client = client_for(mode)
    request: dict[str, Any] = {
        "model": model_for(mode),
        "max_tokens": 1200,
        "messages": [{"role": "user", "content": QUESTION}],
    }
    if mode == "advanced":
        # Cache this stable prefix for one hour: Anthropic reports the writes and the reads separately.
        request["system"] = [
            {
                "type": "text",
                "text": "You are a careful arithmetic assistant. Explain briefly, then give the total.",
                "cache_control": {"type": "ephemeral", "ttl": "1h"},
            }
        ]
        # Thinking tokens are part of output tokens, and are also reported as reasoning tokens.
        request["thinking"] = {"type": "enabled", "budget_tokens": 1024}
    with ai_interaction(
        user_id=USER_ID,
        anonymous_id=ANONYMOUS_ID,
        conversation_id=str(uuid.uuid4()),
        feature=f"anthropic_{mode}_example",
        prompt_text=QUESTION,
    ) as interaction:
        message = client.messages.create(**request)
        if mode == "advanced":
            # The same request again: the first call writes the one-hour cache, this one reads it.
            message = client.messages.create(**request)
        answer = "".join(block.text for block in message.content if block.type == "text")
        interaction.end(response_text=answer)
    print(answer)


if __name__ == "__main__":
    selected = sys.argv[1] if len(sys.argv) > 1 else "advanced"
    if selected not in MODES:
        print(f"Usage: python main.py [{'|'.join(MODES)}]", file=sys.stderr)
        sys.exit(1)
    try:
        main(selected)
    except anthropic.AnthropicError as exc:
        # The interaction already recorded the failure (response_status "error"); just report it.
        print(f"Anthropic request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        rudder_analytics.flush()  # deliver queued events, including the error event, before exiting
