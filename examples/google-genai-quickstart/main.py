"""Google Gen AI quickstart: a Gemini chat calls a function and streams the answer, as one interaction."""

import os
import sys
import uuid
from pathlib import Path

import rudderstack.analytics as rudder_analytics
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from rudderstack.ai import ai_context, ai_interaction, configure, register_price
from rudderstack.ai.google_genai import wrap_google_genai

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
# Content capture is opt-in (off by default in the library): review prompts and answers for PII first.
# tool_breakdown adds per-tool counts (tool_breakdown) to ai_response_received.
configure(analytics=rudder_analytics, capture_content=True, tool_breakdown=True)

# No prices ship with rudderstack-ai. Register yours (USD per 1M tokens; Gemini bills thinking
# tokens as output). A ``google`` price also applies to Vertex AI (``google.vertex``) calls.
register_price("gemini-3.5-flash-lite", input_per_mtok=0.3, output_per_mtok=2.5, provider="google")

base_url = os.getenv("GEMINI_BASE_URL")
client = wrap_google_genai(
    genai.Client(
        vertexai=False,
        api_key=os.environ["GEMINI_API_KEY"],
        http_options=types.HttpOptions(base_url=base_url) if base_url else None,
    )
)
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
ANONYMOUS_ID = "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c"  # placeholder: forward your browser SDK's anonymousId
USER_ID = "user_42"
GET_WEATHER = types.FunctionDeclaration(
    name="get_weather",
    description="Current weather for a city",
    parameters=types.Schema(
        type=types.Type.OBJECT, properties={"city": types.Schema(type=types.Type.STRING)}, required=["city"]
    ),
)


def get_weather(city: str) -> dict[str, object]:
    return {"city": city, "conditions": "sunny", "temperatureC": 20}


def main() -> None:
    question = "What is the weather in Paris? Answer in one sentence."
    with (
        ai_context(user_id=USER_ID, anonymous_id=ANONYMOUS_ID, conversation_id=str(uuid.uuid4())),
        ai_interaction(feature="google_genai_example", prompt_text=question) as interaction,
    ):
        chat = client.chats.create(
            model=MODEL,
            config=types.GenerateContentConfig(tools=[types.Tool(function_declarations=[GET_WEATHER])]),
        )
        # Gemini reports finish_reason STOP for a function call too: the call is in the parts.
        first = chat.send_message(question)
        results = [
            types.Part(
                function_response=types.FunctionResponse(
                    id=call.id,
                    name=call.name or "get_weather",
                    response={"output": get_weather(str((call.args or {}).get("city", "Paris")))},
                )
            )
            for call in first.function_calls or []
        ]
        answer = ""
        for chunk in chat.send_message_stream(results or question):
            print(chunk.text or "", end="", flush=True)
            answer += chunk.text or ""
        print()
        interaction.end(response_text=answer)


if __name__ == "__main__":
    try:
        main()
    except errors.APIError as exc:
        # The failure is already recorded: ai_response_received carries response_status and error_type.
        print(f"AI request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        client.close()
        rudder_analytics.flush()
