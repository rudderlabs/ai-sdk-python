"""OpenAI quickstart: a tracked answer, a tracked streamed answer and a thumbs-up."""

import os
import uuid
from pathlib import Path

import rudderstack.analytics as rudder_analytics
from dotenv import load_dotenv
from openai import OpenAI

from rudderstack.ai import ai_context, ai_interaction, configure, track_action
from rudderstack.ai.openai import wrap_openai

load_dotenv(Path(__file__).with_name(".env"))

# Your existing RudderStack setup; rudderstack-ai sends its events through it.
rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
configure(analytics=rudder_analytics)

client = wrap_openai(OpenAI())  # reads OPENAI_API_KEY, and OPENAI_BASE_URL when set
MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")


def main() -> None:
    with ai_context(user_id="user_42", conversation_id=f"conv_{uuid.uuid4().hex[:12]}", feature="quickstart"):
        with ai_interaction(intent="product_question", input_method="text") as interaction:
            reply = client.chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": "In one sentence, what is RudderStack?"}]
            )
            interaction.set_outcome("answered")
        print(reply.choices[0].message.content)

        with ai_interaction(intent="haiku") as interaction:
            stream = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": "Write a haiku about event data."}],
                stream=True,
            )
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    print(chunk.choices[0].delta.content, end="", flush=True)
        print()

        # Normally sent from your feedback endpoint, with the interaction_id the client got back.
        track_action(
            "feedback_given",
            interaction_id=interaction.id,
            action_details={"feedback_type": "thumbs", "feedback_value": True},
        )

    rudder_analytics.flush()  # scripts exit right away: deliver queued events first


if __name__ == "__main__":
    main()
