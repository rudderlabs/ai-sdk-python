"""OpenAI client + the official OpenTelemetry GenAI instrumentation, exported to RudderStack."""

import os

from dotenv import load_dotenv
from openai import OpenAI
from opentelemetry.instrumentation.openai_v2 import OpenAIInstrumentor
from opentelemetry.sdk.resources import Resource
from rudderstack.analytics import Client

from rudderstack.ai.tracing import register_tracing

load_dotenv()

analytics = Client(os.environ["RUDDERSTACK_WRITE_KEY"], host=os.environ["RUDDERSTACK_DATA_PLANE_URL"])
tracing = register_tracing(analytics, resource=Resource.create({"service.name": "openai-basic-example"}))
OpenAIInstrumentor().instrument(tracer_provider=tracing.tracer_provider)


def main() -> None:
    client = OpenAI()
    model = os.environ.get("OPENAI_MODEL") or "gpt-5-mini"
    reply = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "What is the capital of France? One sentence."}],
    )
    print(reply.choices[0].message.content)

    stream = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Say hello in three words."}],
        stream=True,
        stream_options={"include_usage": True},
    )
    print("".join(chunk.choices[0].delta.content or "" for chunk in stream if chunk.choices))


if __name__ == "__main__":
    try:
        main()
    finally:
        # Exports pending spans and flushes the RudderStack client before the process exits.
        tracing.shutdown()
        analytics.shutdown()
