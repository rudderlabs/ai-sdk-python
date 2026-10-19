"""Chat app backend: streamed Anthropic answers and thumbs feedback, tracked with rudderstack-ai.

Run: ``uv run main.py`` from this directory, then open http://localhost:3000.
"""

import os
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, Header
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from rudderstack.analytics.client import Client

from rudderstack.ai import ai_context, ai_interaction, configure, flush, register_price, track_action
from rudderstack.ai.anthropic import wrap_anthropic
from rudderstack.ai.middleware import AIContextMiddleware

load_dotenv(Path(__file__).with_name(".env"))

WRITE_KEY = os.environ["RUDDERSTACK_WRITE_KEY"]
DATA_PLANE_URL = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
# The page needs a JavaScript source's write key; the server uses your Python source's.
JS_WRITE_KEY = os.getenv("RUDDERSTACK_JS_WRITE_KEY") or WRITE_KEY
CONFIG_URL = os.getenv("RUDDERSTACK_CONFIG_URL")  # optional control plane for the JS SDK (non-prod)
MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5")
SYSTEM = "You are a friendly, concise assistant."

rudder = Client(WRITE_KEY, host=DATA_PLANE_URL)
# Content capture is opt-in (off by default): review prompts and answers for PII before production use.
configure(analytics=rudder, capture_content=True)
# No prices ship with rudderstack-ai. Register yours (USD per 1M tokens) to get
# cost_usd and total_cost_usd; without them events carry tokens only.
register_price(
    "claude-haiku-4-5",
    input_per_mtok=1,
    output_per_mtok=5,
    cached_input_per_mtok=0.1,
    cache_write_per_mtok=1.25,
    provider="anthropic",
)

# Opt-in OpenTelemetry tracing (RUDDERSTACK_TRACING=1): the Anthropic calls' spans go to RudderStack as
# ai_otel_span events, joined to the AI events by trace_id and interaction_id. RUDDERSTACK_PRODUCT_EVENTS=1
# also builds the AI events from those spans (a call the wrapper reports too is counted once), and
# RUDDERSTACK_WRAP_CLIENT=0 leaves the client unwrapped, so the AI events come from the spans alone.
tracing = None
if os.getenv("RUDDERSTACK_TRACING") == "1":
    from opentelemetry.instrumentation.anthropic import AnthropicInstrumentor

    from rudderstack.ai.tracing import register_tracing

    # The client and content capture setting from configure().
    tracing = register_tracing(
        product_events=os.getenv("RUDDERSTACK_PRODUCT_EVENTS") == "1",
        link_trace_id=True,  # opt-in: ai_response_received.trace_id = the spans' trace id
    )
    AnthropicInstrumentor().instrument(tracer_provider=tracing.tracer_provider)

claude = anthropic.AsyncAnthropic()  # reads ANTHROPIC_API_KEY, and ANTHROPIC_BASE_URL when set
if os.getenv("RUDDERSTACK_WRAP_CLIENT") != "0":
    claude = wrap_anthropic(claude)

# Opt-in intent classification (RUDDERSTACK_CLASSIFY=1): after each answer, the same model labels the
# turn and the SDK sends ai_interaction_classified. The classifier's own call is never tracked.
if os.getenv("RUDDERSTACK_CLASSIFY") == "1":
    configure(
        classifier={
            "client": claude,
            "model": MODEL,
            "intents": ["refund_request", "order_status", "product_question", "small_talk"],
            "intent_summary": True,
        }
    )

# Demo only: conversation history in memory, keyed by conversation ID.
history: dict[str, list[Any]] = defaultdict(list)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    yield
    if tracing is not None:
        tracing.shutdown()  # export pending spans
    flush()  # wait for pending classifications, then deliver queued events before the process exits


app = FastAPI(title="Chat app", lifespan=lifespan)
# Reads the RudderStack JavaScript SDK's cookies on every request, so server-side AI events carry the
# browser's anonymousId and context.sessionId: the same profile and session as the browser's events.
app.add_middleware(AIContextMiddleware)

# Demo only: the user ID comes from a header; in production take it from your authenticated
# session, never from a client-controlled value.
UserId = Annotated[str | None, Header(alias="x-user-id")]


class ChatRequest(BaseModel):
    message: str
    conversation_id: str | None = None


class FeedbackRequest(BaseModel):
    interaction_id: str
    conversation_id: str
    helpful: bool


@app.get("/config")
async def config() -> dict[str, str]:
    """Settings for the browser SDK. A write key is public by design."""
    settings = {"writeKey": JS_WRITE_KEY, "dataPlaneUrl": DATA_PLANE_URL}
    if CONFIG_URL:
        settings["configUrl"] = CONFIG_URL
    return settings


@app.post("/api/chat")
async def chat(request: ChatRequest, user_id: UserId = None) -> StreamingResponse:
    conversation_id = request.conversation_id or str(uuid.uuid4())
    question = {"role": "user", "content": request.message}
    # A copy: overlapping requests for one conversation don't interleave their turns.
    messages = [*history[conversation_id], question]
    with (
        ai_context(user_id=user_id, conversation_id=conversation_id, feature="chat"),
        ai_interaction(input_method="text", prompt_text=request.message) as turn,
    ):

        async def tokens() -> AsyncIterator[str]:
            parts: list[str] = []
            try:
                async with claude.messages.stream(
                    model=MODEL, max_tokens=1024, system=SYSTEM, messages=messages
                ) as stream:
                    async for text in stream.text_stream:
                        parts.append(text)
                        yield text
            except anthropic.AnthropicError as exc:
                # The wrapper already recorded the failed call, so the answer is sent as an error.
                yield f"\n[The model provider failed: {type(exc).__name__}]"
                return
            answer = "".join(parts)
            history[conversation_id] += [question, {"role": "assistant", "content": answer}]
            turn.end(response_text=answer)

        # bind(): the interaction ends when the stream finishes, not when this handler returns.
        body = turn.bind(tokens())
    headers = {"x-interaction-id": turn.id, "x-conversation-id": conversation_id}
    return StreamingResponse(body, media_type="text/plain; charset=utf-8", headers=headers)


@app.post("/api/feedback", status_code=204)
async def feedback(request: FeedbackRequest, user_id: UserId = None) -> None:
    track_action(
        "feedback_given",
        interaction_id=request.interaction_id,
        conversation_id=request.conversation_id,
        user_id=user_id,
        action_details={"feedback_type": "thumbs", "feedback_value": request.helpful},
    )


app.mount("/", StaticFiles(directory=Path(__file__).with_name("static"), html=True), name="static")
