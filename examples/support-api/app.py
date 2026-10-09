"""Support chat API: tracked answers (plain and streamed) and a feedback endpoint.

Run: ``uv run uvicorn app:app --port 8000`` from this directory.
"""

import json
import os
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI
from pydantic import BaseModel
from rudderstack.analytics.client import Client

from rudderstack.ai import ai_context, ai_interaction, configure, current_interaction, track_action
from rudderstack.ai.openai import wrap_openai

load_dotenv(Path(__file__).with_name(".env"))

MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
SYSTEM = "You are a concise support agent for an online store. Use lookup_order for order questions."
TOOLS: list[Any] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up the status of an order by its ID.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    }
]

rudder = Client(os.environ["RUDDERSTACK_WRITE_KEY"], host=os.environ["RUDDERSTACK_DATA_PLANE_URL"])
configure(analytics=rudder)
openai = wrap_openai(AsyncOpenAI())  # reads OPENAI_API_KEY, and OPENAI_BASE_URL when set


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    yield
    rudder.flush()  # deliver queued events before the process exits


app = FastAPI(title="Support API", lifespan=lifespan)


class ChatRequest(BaseModel):
    user_id: str
    message: str
    conversation_id: str | None = None


class ChatResponse(BaseModel):
    answer: str
    conversation_id: str
    interaction_id: str


class FeedbackRequest(BaseModel):
    user_id: str
    conversation_id: str
    interaction_id: str
    helpful: bool
    comment: str | None = None


def lookup_order(order_id: str) -> str:
    return f"Order {order_id} was refunded on 2026-10-01."


def classify(message: str) -> str:
    """Stand-in for your own intent detection."""
    return "refund_status" if "refund" in message.lower() else "general_question"


async def run_tools(messages: list[Any]) -> tuple[str | None, bool]:
    """Call the model, resolving tool calls, until it answers.

    Returns the answer and whether a tool ran. ``messages`` gains the tool turns.
    """
    used_tool = False
    while True:
        reply = await openai.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
        message = reply.choices[0].message
        if not message.tool_calls:
            return message.content, used_tool
        used_tool = True
        messages.append(message.model_dump(exclude_none=True))
        for call in message.tool_calls:
            args = json.loads(call.function.arguments or "{}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": lookup_order(**args)})


@app.post("/chat")
async def chat(request: ChatRequest) -> ChatResponse:
    conversation_id = request.conversation_id or f"conv_{uuid.uuid4().hex[:12]}"
    with (
        ai_context(user_id=request.user_id, conversation_id=conversation_id, feature="support_chat"),
        ai_interaction(
            intent=classify(request.message), input_method="text", prompt_text=request.message
        ) as turn,
    ):
        messages: list[Any] = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": request.message},
        ]
        answer, used_tool = await run_tools(messages)
        turn.set_outcome("resolved" if used_tool else "answered")
    return ChatResponse(answer=answer or "", conversation_id=conversation_id, interaction_id=turn.id)


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    conversation_id = request.conversation_id or f"conv_{uuid.uuid4().hex[:12]}"
    with (
        ai_context(user_id=request.user_id, conversation_id=conversation_id, feature="support_chat"),
        ai_interaction(intent=classify(request.message), input_method="text") as turn,
    ):

        async def tokens() -> AsyncIterator[str]:
            messages: list[Any] = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": request.message},
            ]
            # Resolve tools first, then stream the final answer to the browser.
            _, used_tool = await run_tools(messages)
            if used_tool and (active := current_interaction()):
                active.set_outcome("resolved")
            stream = await openai.chat.completions.create(model=MODEL, messages=messages, stream=True)
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        # bind(): the interaction ends when the stream finishes, not when this handler returns.
        body = turn.bind(tokens())
    headers = {"x-interaction-id": turn.id, "x-conversation-id": conversation_id}
    return StreamingResponse(body, media_type="text/plain", headers=headers)


@app.post("/feedback", status_code=204)
async def feedback(request: FeedbackRequest) -> None:
    track_action(
        "feedback_given",
        interaction_id=request.interaction_id,
        conversation_id=request.conversation_id,
        user_id=request.user_id,
        action_details={
            "feedback_type": "thumbs",
            "feedback_value": request.helpful,
            "feedback_text": request.comment,
        }
        if request.comment
        else {"feedback_type": "thumbs", "feedback_value": request.helpful},
    )


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
