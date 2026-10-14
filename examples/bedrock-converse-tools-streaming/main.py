"""Bedrock Converse: a tool call, then the answer streamed with ConverseStream, as one interaction."""

import os
import sys
from pathlib import Path
from typing import Any

import boto3
import rudderstack.analytics as rudder_analytics
from botocore.exceptions import BotoCoreError, ClientError
from dotenv import load_dotenv

from rudderstack.ai import ai_interaction, configure, register_price
from rudderstack.ai.bedrock import wrap_bedrock

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
# Content capture is opt-in (off by default): review prompts and answers for PII before production use.
configure(analytics=rudder_analytics, capture_content=True, tool_breakdown=True)
# No prices ship with rudderstack-ai. A base-model price also covers Bedrock model IDs and
# inference profiles (us.anthropic.claude-sonnet-4-5-...). USD per 1M tokens.
register_price(
    "claude-sonnet-4-5",
    input_per_mtok=3,
    output_per_mtok=15,
    cached_input_per_mtok=0.3,
    cache_write_per_mtok=3.75,
)

# Credentials come from boto3's standard chain; AWS_ENDPOINT_URL_BEDROCK_RUNTIME overrides the endpoint.
client = wrap_bedrock(boto3.client("bedrock-runtime", region_name=os.getenv("AWS_REGION", "us-east-1")))
MODEL = os.getenv("BEDROCK_MODEL_ID", "us.anthropic.claude-sonnet-4-5-20250929-v1:0")
# Placeholder: forward the anonymousId the RudderStack JavaScript SDK set in the user's browser.
ANONYMOUS_ID = "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c"
USER_ID = "user_42"

# The cache point after the system prompt lets Bedrock reuse it across both calls.
SYSTEM: list[Any] = [
    {"text": "You are a weather assistant. Use the get_weather tool, then answer in one sentence."},
    {"cachePoint": {"type": "default"}},
]
TOOL_CONFIG: dict[str, Any] = {
    "tools": [
        {
            "toolSpec": {
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    }
                },
            }
        }
    ]
}


def get_weather(city: str) -> dict[str, Any]:
    return {"temperature_c": 18, "conditions": "cloudy"}


def text_of(message: dict[str, Any]) -> str:
    return "".join(block.get("text", "") for block in message["content"])


def main() -> None:
    question = "What is the weather in Paris?"
    messages: list[Any] = [{"role": "user", "content": [{"text": question}]}]
    with ai_interaction(user_id=USER_ID, anonymous_id=ANONYMOUS_ID, prompt_text=question) as interaction:
        first = client.converse(modelId=MODEL, system=SYSTEM, messages=messages, toolConfig=TOOL_CONFIG)
        message = first["output"]["message"]
        tool_uses = [block["toolUse"] for block in message["content"] if "toolUse" in block]
        if not tool_uses:  # the model answered without the tool
            answer = text_of(message)
            print(answer)
            interaction.end(response_text=answer)
            return
        results = [
            {
                "toolResult": {
                    "toolUseId": use["toolUseId"],
                    "content": [{"json": get_weather(**use["input"])}],
                    "status": "success",
                }
            }
            for use in tool_uses
        ]
        messages += [message, {"role": "user", "content": results}]
        response = client.converse_stream(
            modelId=MODEL, system=SYSTEM, messages=messages, toolConfig=TOOL_CONFIG
        )
        parts: list[str] = []
        for event in response["stream"]:
            text = event.get("contentBlockDelta", {}).get("delta", {}).get("text")
            if text:
                parts.append(text)
                print(text, end="", flush=True)
        print()
        interaction.end(response_text="".join(parts))


if __name__ == "__main__":
    try:
        main()
    except (BotoCoreError, ClientError) as exc:
        # The interaction already recorded the failure (response_status "error"); just report it.
        print(f"Bedrock request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        rudder_analytics.flush()  # deliver queued events, including the error event, before exiting
