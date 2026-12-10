"""A model call cancelled when its interaction ends is recorded with only its own details.

Ending an interaction reports its open model calls as cancelled on whichever thread ends it. That thread
can be inside another call's details: a wrapped provider call made outside any interaction ends its own
interaction there, which runs the TTL sweep; a SIGTERM handler's ``shutdown()`` runs wherever the main
thread was. The cancelled call never takes that other call's purpose, flags, first token or prompt.
"""

import contextvars
import json
from uuid import uuid4

import httpx
import openai
import pytest

import rudderstack.ai
from rudderstack.ai import _core, configure
from rudderstack.ai.langchain import RudderStackCallbackHandler
from rudderstack.ai.openai import wrap_openai

PROMPT = "the wrapped call's prompt"
CHUNK = {"id": "chatcmpl-s1", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4o-mini"}
STREAM = [
    {
        **CHUNK,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": None}],
    },
    {**CHUNK, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    {**CHUNK, "choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}},
]
REPLY = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "gpt-4o-mini",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hi"}}],
    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
}


def open_call(handler):
    """A root run the handler owns, with a model call in flight: its interaction.

    The call's input is not captured yet: ``on_chat_model_start`` opens the call before it captures the
    messages, and an end on another thread can land between the two.
    """
    root = uuid4()
    handler.on_chain_start({}, {}, run_id=root, metadata={"user_id": "u1"})
    handler._on_model_start(uuid4(), root, None, {"ls_provider": "anthropic"}, {"model": "claude-sonnet-4-5"})
    assert handler._runs[root].interaction.captures_call_content
    return handler._runs[root].interaction


@pytest.mark.parametrize("spans", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("trigger", ["ttl", "end", "pause", "shutdown"])
def test_a_call_cancelled_inside_another_calls_details_keeps_only_its_own(
    analytics, server, monkeypatch, trigger, stream, spans
):
    configure(
        emit_spans=spans, emit_llm_calls=True, capture_content=True, limits={"interaction_ttl_ms": 1000}
    )
    handler = RudderStackCallbackHandler()
    # Another request's run, in its own context: the wrapped call below is outside it.
    first = contextvars.Context().run(open_call, handler)

    def on_response(_response):
        """Runs inside the wrapped call, with its call details current."""
        if trigger == "ttl":  # the wrapped call's own interaction ends it once the call finishes
            first._started -= 1.001
            monkeypatch.setattr(_core, "_next_sweep", 0.0)
        elif trigger == "end":
            first.end()
        elif trigger == "pause":
            first.pause()
        else:
            rudderstack.ai.shutdown()

    server.script(
        "chat", {"sse": "".join(f"data: {json.dumps(c)}\n\n" for c in STREAM)} if stream else {"json": REPLY}
    )
    client = wrap_openai(
        openai.OpenAI(
            api_key="test",
            base_url=f"{server.url}/v1",
            max_retries=0,
            http_client=httpx.Client(event_hooks={"response": [on_response]}),
        ),
        call_purpose="summary",
        fallback_used=True,
        byok=True,
    )
    reply = client.chat.completions.create(
        model="gpt-4o-mini", messages=[{"role": "user", "content": PROMPT}], stream=stream
    )
    if stream:
        list(reply)

    cancelled = next(
        e["properties"]
        for e in analytics.named("ai_llm_response_received")
        if e["properties"]["interaction_id"] == first.id
    )
    assert cancelled["error_type"] == "cancelled"
    taken = ("call_purpose", "fallback_used", "byok", "time_to_first_token_ms", "input_messages")
    assert {key: cancelled[key] for key in taken if key in cancelled} == {}
    assert PROMPT not in json.dumps([e for e in analytics.events if first.id in json.dumps(e)])
    if trigger != "shutdown":  # shutdown ended the wrapped call's interaction before it reported
        own = next(
            e["properties"]
            for e in analytics.named("ai_llm_response_received")
            if e["properties"]["interaction_id"] != first.id
        )
        assert (own["call_purpose"], own["fallback_used"], own["byok"]) == ("summary", True, True)
