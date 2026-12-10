"""A FastAPI chat endpoint whose LLM spans go to RudderStack, attributed to the calling user.

Run: uvicorn app:app --port 8000
Try: curl -s localhost:8000/chat -H 'content-type: application/json' \
       -d '{"message": "What is the capital of France?", "user_id": "u-1", "session_id": "s-1"}'
"""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from openai import AsyncOpenAI
from opentelemetry import baggage, context
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.openai_v2 import OpenAIInstrumentor
from opentelemetry.processor.baggage import BaggageSpanProcessor
from opentelemetry.sdk.resources import Resource
from pydantic import BaseModel
from rudderstack.analytics import Client

from rudderstack.ai.tracing import register_tracing

load_dotenv()

analytics = Client(os.environ["RUDDERSTACK_WRITE_KEY"], host=os.environ["RUDDERSTACK_DATA_PLANE_URL"])
tracing = register_tracing(analytics, resource=Resource.create({"service.name": "fastapi-chat-example"}))
# Copies request-scoped baggage (user.id, session.id) onto every span started in the request,
# so the exporter's default identity resolver attributes LLM spans to the user. Only these keys:
# inbound W3C baggage is client-controlled, so any other key a caller sends is not recorded.
BAGGAGE_KEYS = frozenset({"user.id", "session.id"})
tracing.tracer_provider.add_span_processor(BaggageSpanProcessor(lambda key: key in BAGGAGE_KEYS))
OpenAIInstrumentor().instrument(tracer_provider=tracing.tracer_provider)

openai = AsyncOpenAI()
MODEL = os.environ.get("OPENAI_MODEL") or "gpt-5-mini"


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    yield
    tracing.shutdown()
    analytics.shutdown()


app = FastAPI(lifespan=lifespan)
FastAPIInstrumentor.instrument_app(app, tracer_provider=tracing.tracer_provider)


class ChatRequest(BaseModel):
    """One user message, with who sent it."""

    message: str
    user_id: str
    session_id: str


class ChatResponse(BaseModel):
    """The assistant's reply."""

    reply: str


@app.post("/chat")
async def chat(request: ChatRequest) -> ChatResponse:
    ctx = baggage.set_baggage("user.id", request.user_id)
    ctx = baggage.set_baggage("session.id", request.session_id, ctx)
    token = context.attach(ctx)
    try:
        completion = await openai.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are a concise assistant."},
                {"role": "user", "content": request.message},
            ],
        )
    finally:
        context.detach(token)
    return ChatResponse(reply=completion.choices[0].message.content or "")


@app.get("/health")
async def health() -> dict[str, bool]:
    return {"ok": True}
