"""Streamed content goes through the app's serializer, like a non-stream response's does."""

import json
from types import SimpleNamespace

import pytest

from rudderstack.ai import configure, start_interaction

HIDDEN, VISIBLE = "HIDDEN_CANARY", "visible"
calls = []


class Ser:
    """Native attributes hold HIDDEN; model_dump (the app serializer) returns VISIBLE."""

    def __init__(self, dumped, **native):
        self.__dict__.update(native)
        self._dumped = dumped

    def model_dump(self, **kw):
        calls.append(type(self).__name__)
        return self._dumped


class SerDict(dict):
    def model_dump(self, **kw):
        calls.append("SerDict")
        return {"text": VISIBLE}


def output(analytics):
    props = analytics.one("ai_llm_response_received")["properties"]
    return props.get("output_text"), props


def drive(observer, chunks):
    observer.started_ns = 1
    for c in chunks:
        observer.on_chunk(c)
    observer.finish(None, None)


def anthropic_chunks():
    delta = Ser({"type": "text_delta", "text": VISIBLE}, type="text_delta", text=HIDDEN)
    return [
        {"type": "message_start", "message": {"id": "m", "model": "claude", "usage": {"input_tokens": 2}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": delta},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
        {"type": "message_stop"},
    ]


def chat_chunks():
    delta = Ser({"role": "assistant", "content": VISIBLE}, role="assistant", content=HIDDEN, tool_calls=None)
    return [
        {"id": "c", "model": "gpt-4o", "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
        {"id": "c", "model": "gpt-4o", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"id": "c", "model": "gpt-4o", "choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 1}},
    ]


def google_chunks():
    part = Ser({"text": VISIBLE}, text=HIDDEN, thought=None, function_call=None, executable_code=None)
    return [
        {
            "candidates": [{"content": {"role": "model", "parts": [part]}, "finish_reason": "STOP"}],
            "usage_metadata": {"prompt_token_count": 2, "candidates_token_count": 1},
            "model_version": "gemini",
        }
    ]


def bedrock_chunks():
    delta = SerDict(text=HIDDEN)
    return [
        {"messageStart": {"role": "assistant"}},
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": delta}},
        {"contentBlockStop": {"contentBlockIndex": 0}},
        {"messageStop": {"stopReason": "end_turn"}},
        {"metadata": {"usage": {"inputTokens": 2, "outputTokens": 1}}},
    ]


def responses_delta_chunks():
    ev = Ser(
        {"type": "response.output_text.delta", "delta": VISIBLE},
        type="response.output_text.delta",
        delta=HIDDEN,
    )
    return [ev]  # no terminal: the observer reports the streamed text


def make(provider, interaction):
    from rudderstack.ai import anthropic, bedrock, google_genai, litellm, openai

    if provider == "anthropic":
        return anthropic._MessagesStreamObserver(
            interaction, False, "claude", "anthropic", {}
        ), anthropic_chunks()
    if provider == "openai_chat":
        return openai._ChatStreamObserver(interaction, False, "gpt-4o", "openai", False, {}), chat_chunks()
    if provider == "openai_responses_truncated":
        return openai._ResponsesStreamObserver(
            interaction, False, "gpt-4o", "openai", {}
        ), responses_delta_chunks()
    if provider == "google":
        return google_genai._GoogleStreamObserver(interaction, False, "gemini", "gcp.gemini"), google_chunks()
    if provider == "bedrock":
        return bedrock._ConverseStreamObserver(interaction, False, "m"), bedrock_chunks()
    if provider == "litellm_chat":
        return litellm._StreamObserver(interaction, False, "gpt-4o", 1, False, {}), chat_chunks()
    raise AssertionError(provider)


PROVIDERS = ["anthropic", "openai_chat", "openai_responses_truncated", "google", "bedrock", "litellm_chat"]


@pytest.mark.parametrize("provider", PROVIDERS)
def test_stream_delta_serializer(analytics, provider):
    configure(capture_content=True, emit_llm_calls=True, redact=False)
    calls.clear()
    i = start_interaction(user_id="u", emit_prompt=False)
    observer, chunks = make(provider, i)
    drive(observer, chunks)
    i.end()
    text, _ = output(analytics)
    assert HIDDEN not in json.dumps(analytics.events), "serializer-hidden text emitted"
    assert text == VISIBLE


@pytest.mark.parametrize("provider", PROVIDERS)
def test_stream_capture_off_zero_serializer_calls(analytics, provider):
    """Capture, spans, classifier and evaluator off: no serializer runs for streamed content."""
    configure(capture_content=False, emit_llm_calls=True, emit_spans=False, classifier=None, evaluator=None)
    calls.clear()
    i = start_interaction(user_id="u", emit_prompt=False)
    observer, chunks = make(provider, i)
    drive(observer, chunks)
    i.end()
    assert calls == []


def test_responses_completed_control(analytics):
    """Control: the terminal response object's serializer is honoured on the Responses stream."""
    from rudderstack.ai import openai

    configure(capture_content=True, emit_llm_calls=True, redact=False)
    calls.clear()
    i = start_interaction(user_id="u", emit_prompt=False)
    observer = openai._ResponsesStreamObserver(i, False, "gpt-4o", "openai", {})
    resp = Ser(
        {
            "model": "gpt-4o",
            "id": "r",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": VISIBLE}]}],
            "usage": {"input_tokens": 2, "output_tokens": 1},
        },
        model="gpt-4o",
        id="r",
        output=[{"type": "message", "content": [{"type": "output_text", "text": HIDDEN}]}],
        usage={"input_tokens": 2, "output_tokens": 1},
        status="completed",
    )
    drive(observer, [{"type": "response.completed", "response": resp}])
    i.end()
    text, _ = output(analytics)
    assert text == VISIBLE


def test_anthropic_nonstream_control(analytics):
    """Control: the same delta-shaped block in a non-stream response is serialized."""
    from rudderstack.ai import anthropic

    configure(capture_content=True, emit_llm_calls=True, redact=False)
    calls.clear()
    i = start_interaction(user_id="u", emit_prompt=False)
    block = Ser({"type": "text", "text": VISIBLE}, type="text", text=HIDDEN)
    response = SimpleNamespace(
        model="claude",
        id="m",
        content=[block],
        stop_reason="end_turn",
        usage={"input_tokens": 2, "output_tokens": 1},
    )
    anthropic._record_message("anthropic")(i, response, "claude")
    i.end()
    text, _ = output(analytics)
    assert text == VISIBLE


@pytest.mark.parametrize("provider", ["openai_chat", "anthropic"])
def test_real_sdk_stream_through_wrapper(analytics, monkeypatch, provider):
    """End to end: real SDK client, real wrapper proxy, SSE transport; the SDK's own delta class gets a
    model_dump that hides its native text (as an app pydantic serializer would)."""
    configure(capture_content=True, emit_llm_calls=True, redact=False)
    calls.clear()
    if provider == "openai_chat":
        import httpx
        from openai import OpenAI
        from openai.types.chat.chat_completion_chunk import ChoiceDelta

        from rudderstack.ai.openai import wrap_openai

        base = {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4o"}
        chunks_json = [
            {**base, "choices": [{"index": 0, "delta": {"content": HIDDEN}, "finish_reason": None}]},
            {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {**base, "choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}},
        ]
        sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks_json) + "data: [DONE]\n\n"
        transport = httpx.MockTransport(
            lambda r: httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse)
        )

        def dump(self, **kw):
            calls.append("ChoiceDelta")
            return {"role": "assistant", "content": VISIBLE}

        monkeypatch.setattr(ChoiceDelta, "model_dump", dump)
        client = wrap_openai(
            OpenAI(api_key="t", max_retries=0, http_client=httpx.Client(transport=transport))
        )
        i = start_interaction(user_id="u", emit_prompt=False)
        with i.activate():
            chunks = list(
                client.chat.completions.create(
                    model="gpt-4o", messages=[{"role": "user", "content": "hi"}], stream=True
                )
            )
        app_saw = chunks[0].choices[0].delta.content
    else:
        import httpx2
        from anthropic import Anthropic
        from anthropic.types import TextDelta

        from rudderstack.ai.anthropic import wrap_anthropic

        events = [
            (
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "m",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude",
                        "content": [],
                        "stop_reason": None,
                        "usage": {"input_tokens": 2, "output_tokens": 0},
                    },
                },
            ),
            (
                "content_block_start",
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            ),
            (
                "content_block_delta",
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": HIDDEN}},
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 1},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
        sse = "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events)
        transport = httpx2.MockTransport(
            lambda r: httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=sse)
        )

        def dump(self, **kw):
            calls.append("TextDelta")
            return {"type": "text_delta", "text": VISIBLE}

        monkeypatch.setattr(TextDelta, "model_dump", dump)
        client = wrap_anthropic(
            Anthropic(api_key="t", max_retries=0, http_client=httpx2.Client(transport=transport))
        )
        i = start_interaction(user_id="u", emit_prompt=False)
        with i.activate():
            chunks = list(
                client.messages.create(
                    model="claude", max_tokens=5, messages=[{"role": "user", "content": "hi"}], stream=True
                )
            )
        app_saw = chunks[2].delta.text
    i.end()
    text, _ = output(analytics)
    assert app_saw == HIDDEN  # the app's chunks are the originals
    assert text == VISIBLE
