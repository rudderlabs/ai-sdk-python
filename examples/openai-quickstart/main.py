"""OpenAI quickstart: a tracked answer, a tracked streamed answer and a thumbs-up."""

import os
import sys
import uuid
from pathlib import Path

import openai
import rudderstack.analytics as rudder_analytics
from dotenv import load_dotenv
from openai import OpenAI

from rudderstack.ai import ai_context, ai_interaction, configure, track_action
from rudderstack.ai.openai import wrap_openai

load_dotenv(Path(__file__).with_name(".env"))

# Your existing RudderStack setup; rudderstack-ai sends its events through it.
rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
# Content capture is opt-in (off by default): review prompts and answers for PII before production use.
# EMIT_SPANS=1 adds one ai_otel_span per model call: product events and traces, no OpenTelemetry SDK.
configure(analytics=rudder_analytics, capture_content=True, emit_spans=os.getenv("EMIT_SPANS") == "1")

# stream_usage: streamed answers report their tokens on any OpenAI-compatible endpoint too.
client = wrap_openai(OpenAI(), stream_usage=True)  # reads OPENAI_API_KEY, and OPENAI_BASE_URL when set
MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
# Placeholder: forward the anonymousId the RudderStack JavaScript SDK set in the user's browser.
ANONYMOUS_ID = "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c"
USER_ID = "user_42"


def main() -> None:
    conversation_id = str(uuid.uuid4())
    with ai_context(
        user_id=USER_ID, anonymous_id=ANONYMOUS_ID, conversation_id=conversation_id, feature="quickstart"
    ):
        question = "In one sentence, what is RudderStack?"
        with ai_interaction(
            intent="product_question", input_method="text", prompt_text=question
        ) as interaction:
            reply = client.chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": question}]
            )
            answer = reply.choices[0].message.content or ""
            interaction.set_outcome("answered")
            interaction.end(response_text=answer)  # end now, with the answer text
        print(answer)

        question = "Write a haiku about event data."
        with ai_interaction(intent="haiku", prompt_text=question) as interaction:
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

        # Normally sent from your feedback endpoint, with the interaction_id the client got back.
        track_action(
            "feedback_given",
            interaction_id=interaction.id,
            action_details={"feedback_type": "thumbs", "feedback_value": True},
        )


if __name__ == "__main__":
    try:
        main()
    except openai.OpenAIError as exc:
        # The interaction already recorded the failure (response_status "error"); just report it.
        print(f"OpenAI request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        rudder_analytics.flush()  # deliver queued events, including the error event, before exiting
