"""Per-call content of ``ai_llm_response_received`` for the Google Gen AI and Bedrock wrappers."""

import copy
import itertools
import json
from typing import Any

import pytest
from google import genai
from google.genai import errors

import rudderstack.ai
from rudderstack.ai import ai_interaction
from rudderstack.ai.bedrock import wrap_bedrock
from rudderstack.ai.google_genai import wrap_google_genai
from test_bedrock import EventStream, FakeBedrock, converse_response
from test_google_genai import MODEL as GOOGLE_MODEL
from test_google_genai import as_json, as_sse, client, reply, weather

CONTENT_FIELDS = ("input_messages", "input_truncated", "output_text", "output_tool_calls")
USAGE = {"promptTokenCount": 10, "candidatesTokenCount": 3}
BEDROCK_MODEL = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"


@pytest.fixture(autouse=True)
def capture(analytics):
    rudderstack.ai.configure(emit_llm_calls=True, capture_content=True)


def llm_calls(analytics: Any) -> list[dict[str, Any]]:
    return [e["properties"] for e in analytics.named("ai_llm_response_received")]


def text(role: str, content: str) -> dict[str, Any]:
    return {"role": role, "parts": [{"type": "text", "content": content}]}


# ------------------------------------------------------------------ Google


GOOGLE_CONTENTS = [
    {"role": "user", "parts": [{"text": "Weather in Paris? Mail jane@example.com"}]},
    {"role": "model", "parts": [{"text": "Checking"}, weather("w1")]},
    {
        "role": "user",
        "parts": [
            {"functionResponse": {"id": "w1", "name": "get_weather", "response": {"output": {"tempC": 20}}}}
        ],
    },
    {
        "role": "user",
        "parts": [
            {"text": "Thanks, and this image?"},
            {"inlineData": {"mimeType": "image/png", "data": "AAAA"}},
            {"fileData": {"mimeType": "application/pdf", "fileUri": "gs://b/a.pdf"}},
        ],
    },
]


def test_google_sends_system_history_tool_result_and_answer_masked(analytics, server):
    server.script("google.generate", as_json(reply([{"text": "Sunny"}, weather("w2")], USAGE)))
    contents = copy.deepcopy(GOOGLE_CONTENTS)
    with ai_interaction(user_id="u"):
        wrap_google_genai(client(server)).models.generate_content(
            model=GOOGLE_MODEL, contents=contents, config={"system_instruction": "Be brief."}
        )
    assert contents == GOOGLE_CONTENTS
    [call] = llm_calls(analytics)
    assert call["call_index"] == 1 and call["output_text"] == "Sunny"
    assert call["output_tool_calls"] == [{"id": "w2", "name": "get_weather", "arguments": {"city": "Paris"}}]
    assert call["input_messages"] == [
        text("system", "Be brief."),
        text("user", "Weather in Paris? Mail [email]"),
        {
            "role": "assistant",
            "parts": [
                {"type": "text", "content": "Checking"},
                {"type": "tool_call", "id": "w1", "name": "get_weather", "arguments": {"city": "Paris"}},
            ],
        },
        {
            "role": "tool",
            "parts": [{"type": "tool_call_response", "id": "w1", "response": {"output": {"tempC": 20}}}],
        },
        {
            "role": "user",
            "parts": [
                {"type": "text", "content": "Thanks, and this image?"},
                {"type": "blob", "modality": "image", "mime_type": "image/png"},
                {
                    "type": "uri",
                    "modality": "document",
                    "uri": "gs://b/a.pdf",
                    "mime_type": "application/pdf",
                },
            ],
        },
    ]
    assert "AAAA" not in str(call)


def test_google_maps_sdk_objects_strings_and_unmapped_parts(analytics, server):
    from google.genai import types

    server.script(
        "google.generate", as_json(reply([{"text": "a"}], USAGE)), as_json(reply([{"text": "b"}], USAGE))
    )
    google = wrap_google_genai(client(server))
    with ai_interaction(user_id="u"):
        google.models.generate_content(model=GOOGLE_MODEL, contents="Hello")
        google.models.generate_content(
            model=GOOGLE_MODEL,
            contents=[
                types.Content(role="model", parts=[types.Part(text="earlier")]),
                types.Content(
                    role="user",
                    parts=[
                        types.Part(text="one"),
                        types.Part(executable_code=types.ExecutableCode(code="x")),
                    ],
                ),
            ],
        )
    first, second = llm_calls(analytics)
    assert [first["call_index"], second["call_index"]] == [1, 2]
    assert first["input_messages"] == [text("user", "Hello")]
    assert second["input_messages"] == [
        text("assistant", "earlier"),
        {"role": "user", "parts": [{"type": "text", "content": "one"}, {"type": "executableCode"}]},
    ]


def test_google_streamed_call_collects_text_and_tool_calls(analytics, server):
    server.script(
        "google.stream",
        as_sse(
            reply([{"text": "It is "}], USAGE, finish=None), reply([{"text": "sunny"}, weather("w3")], USAGE)
        ),
    )
    with ai_interaction(user_id="u"):
        stream = wrap_google_genai(client(server)).models.generate_content_stream(
            model=GOOGLE_MODEL, contents="Weather?", config={"system_instruction": "Sys"}
        )
        list(stream)
    [call] = llm_calls(analytics)
    assert call["output_text"] == "It is sunny"
    assert call["output_tool_calls"] == [{"id": "w3", "name": "get_weather", "arguments": {"city": "Paris"}}]
    assert call["input_messages"] == [text("system", "Sys"), text("user", "Weather?")]


def test_google_errored_stream_keeps_input_and_partial_output(analytics):
    def broken():
        yield genai.types.GenerateContentResponse.model_validate(reply([{"text": "Sun"}], USAGE, finish=None))
        raise errors.APIError(429, {"error": {"message": "quota"}})

    class Models:
        def generate_content_stream(self, **kwargs: Any) -> Any:
            return broken()

    class Fake:
        models = Models()

    with ai_interaction(user_id="u"), pytest.raises(errors.APIError):
        list(wrap_google_genai(Fake()).models.generate_content_stream(model=GOOGLE_MODEL, contents="Hi"))
    [call] = llm_calls(analytics)
    assert call["error_type"] == "rate_limit" and call["output_text"] == "Sun"
    assert call["input_messages"] == [text("user", "Hi")]


def test_google_failed_request_keeps_input(analytics):
    class Models:
        def generate_content(self, **kwargs: Any) -> Any:
            raise errors.APIError(400, {"error": {"message": "bad"}})

    class Fake:
        models = Models()

    with ai_interaction(user_id="u"), pytest.raises(errors.APIError):
        wrap_google_genai(Fake()).models.generate_content(model=GOOGLE_MODEL, contents="Hi")
    [call] = llm_calls(analytics)
    assert call["input_messages"] == [text("user", "Hi")] and "output_text" not in call


def test_google_chat_includes_history_and_system_instruction(analytics, server):
    server.script(
        "google.generate", as_json(reply([{"text": "one"}], USAGE)), as_json(reply([{"text": "two"}], USAGE))
    )
    chat = wrap_google_genai(client(server)).chats.create(
        model=GOOGLE_MODEL, config={"system_instruction": "Chat sys"}
    )
    with ai_interaction(user_id="u"):
        chat.send_message("first")
        chat.send_message("second")
    first, second = llm_calls(analytics)
    assert [first["call_index"], second["call_index"]] == [1, 2]
    assert second["input_messages"] == [
        text("system", "Chat sys"),
        text("user", "first"),
        text("assistant", "one"),
        text("user", "second"),
    ]


@pytest.mark.parametrize(("capture_content", "emit"), [(False, True), (True, False)])
def test_google_content_needs_both_options(analytics, server, capture_content, emit):
    rudderstack.ai.configure(emit_llm_calls=emit, capture_content=capture_content)
    server.script("google.generate", as_json(reply([{"text": "a"}], USAGE)))
    with ai_interaction(user_id="u"):
        wrap_google_genai(client(server)).models.generate_content(model=GOOGLE_MODEL, contents="Hi")
    calls = llm_calls(analytics)
    if emit:
        assert calls[0]["call_index"] == 1
        assert not [f for f in CONTENT_FIELDS if f in calls[0]]
    else:
        assert calls == []


# ------------------------------------------------------------------ Bedrock

_request_ids = itertools.count(1)


class FreshIds(FakeBedrock):
    """Each call gets its own request id: a repeated response id is one call."""

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        out = super().converse(**kwargs)
        return {**out, "ResponseMetadata": {"RequestId": f"req-{next(_request_ids)}"}}

    def converse_stream(self, **kwargs: Any) -> dict[str, Any]:
        out = super().converse_stream(**kwargs)
        return {**out, "ResponseMetadata": {"RequestId": f"req-{next(_request_ids)}"}}


SYSTEM = [{"text": "You are brief."}, {"cachePoint": {"type": "default"}}]
HISTORY = [
    {"role": "user", "content": [{"text": "Order for jane@example.com?"}]},
    {
        "role": "assistant",
        "content": [
            {"reasoningContent": {"reasoningText": {"text": "Look it up", "signature": "sig"}}},
            {"text": "Checking"},
            {"toolUse": {"toolUseId": "t1", "name": "lookup", "input": {"order": 7}}},
        ],
    },
    {
        "role": "user",
        "content": [
            {"toolResult": {"toolUseId": "t1", "content": [{"json": {"status": "shipped"}}]}},
            {"text": "And this picture and file?"},
            {"image": {"format": "png", "source": {"bytes": b"\x01\x02\x03"}}},
            {
                "document": {
                    "format": "pdf",
                    "name": "a",
                    "source": {"s3Location": {"uri": "s3://bucket/a.pdf"}},
                }
            },
            {"guardContent": {"text": {"text": "x"}}},
        ],
    },
]


def test_bedrock_captures_system_every_block_kind_tool_results_and_output(analytics):
    answer = converse_response(
        "tool_use",
        [{"text": "Shipped"}, {"toolUse": {"toolUseId": "t2", "name": "notify", "input": {"ok": 1}}}],
    )
    fake = FreshIds(answer)
    bedrock = wrap_bedrock(fake)
    messages = copy.deepcopy(HISTORY)
    with ai_interaction(user_id="u"):
        bedrock.converse(modelId=BEDROCK_MODEL, system=SYSTEM, messages=messages)
        fake.response = converse_response()
        bedrock.converse(modelId=BEDROCK_MODEL, messages=[{"role": "user", "content": [{"text": "Hi"}]}])
    assert messages == HISTORY
    first, second = llm_calls(analytics)
    assert [first["call_index"], second["call_index"]] == [1, 2]
    assert first["output_text"] == "Shipped"
    assert first["output_tool_calls"] == [{"id": "t2", "name": "notify", "arguments": {"ok": 1}}]
    assert first["input_messages"] == [
        {"role": "system", "parts": [{"type": "text", "content": "You are brief."}, {"type": "cachePoint"}]},
        text("user", "Order for [email]?"),
        {
            "role": "assistant",
            "parts": [
                {"type": "reasoning", "content": "Look it up"},
                {"type": "text", "content": "Checking"},
                {"type": "tool_call", "id": "t1", "name": "lookup", "arguments": {"order": 7}},
            ],
        },
        {
            "role": "tool",
            "parts": [{"type": "tool_call_response", "id": "t1", "response": {"status": "shipped"}}],
        },
        {
            "role": "user",
            "parts": [
                {"type": "text", "content": "And this picture and file?"},
                {"type": "blob", "modality": "image", "mime_type": "image/png"},
                {"type": "uri", "modality": "document", "uri": "s3://bucket/a.pdf"},
                {"type": "guardContent"},
            ],
        },
    ]
    assert second["input_messages"] == [text("user", "Hi")]


def test_bedrock_tool_result_binary_is_never_sent(analytics):
    secret = b"SECRETBYTES"
    content = [
        {"text": "chart"},
        {"image": {"format": "png", "source": {"bytes": secret}}},
        {"document": {"format": "pdf", "name": "a", "source": {"bytes": secret}}},
    ]
    turn = [{"role": "user", "content": [{"toolResult": {"toolUseId": "t1", "content": content}}]}]
    with ai_interaction(user_id="u"):
        wrap_bedrock(FreshIds(converse_response())).converse(modelId=BEDROCK_MODEL, messages=turn)
    (call,) = llm_calls(analytics)
    assert call["input_messages"] == [
        {
            "role": "tool",
            "parts": [
                {
                    "type": "tool_call_response",
                    "id": "t1",
                    "response": [
                        {"type": "text", "content": "chart"},
                        {"type": "blob", "modality": "image", "mime_type": "image/png"},
                        {"type": "blob", "modality": "document"},
                    ],
                }
            ],
        }
    ]
    assert "SECRETBYTES" not in json.dumps(analytics.events, default=str)


def test_bedrock_stream_collects_output_and_keeps_input_on_a_cut_off_one(analytics):
    full = [
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "Hel"}}},
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "lo"}}},
        {
            "contentBlockStart": {
                "contentBlockIndex": 1,
                "start": {"toolUse": {"toolUseId": "t9", "name": "lookup"}},
            }
        },
        {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"toolUse": {"input": '{"order":'}}}},
        {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"toolUse": {"input": "7}"}}}},
        {"messageStop": {"stopReason": "tool_use"}},
        {"metadata": {"usage": {"inputTokens": 3, "outputTokens": 2}}},
    ]
    fake = FreshIds(stream=EventStream(full))
    bedrock = wrap_bedrock(fake)
    messages = [{"role": "user", "content": [{"text": "Hi"}]}]
    with ai_interaction(user_id="u"):
        list(bedrock.converse_stream(modelId=BEDROCK_MODEL, system=SYSTEM, messages=messages)["stream"])
        fake.stream = EventStream(full[:2])
        list(bedrock.converse_stream(modelId=BEDROCK_MODEL, system=SYSTEM, messages=messages)["stream"])
    first, cut = llm_calls(analytics)
    assert first["output_text"] == "Hello"
    assert first["output_tool_calls"] == [{"id": "t9", "name": "lookup", "arguments": {"order": 7}}]
    assert first["input_messages"][-1] == text("user", "Hi")
    assert len(first["input_messages"]) == 2
    assert cut["call_index"] == 2 and cut["output_text"] == "Hello"
    assert len(cut["input_messages"]) == 2


def test_bedrock_failed_request_keeps_input(analytics):
    fake = FakeBedrock()
    fake.error = RuntimeError("boom")
    with ai_interaction(user_id="u"), pytest.raises(RuntimeError):
        wrap_bedrock(fake).converse(modelId=BEDROCK_MODEL, messages=HISTORY[:1])
    [call] = llm_calls(analytics)
    assert call["input_messages"] == [text("user", "Order for [email]?")]


@pytest.mark.parametrize(("capture_content", "emit"), [(False, True), (True, False)])
def test_bedrock_content_needs_both_options(analytics, capture_content, emit):
    rudderstack.ai.configure(emit_llm_calls=emit, capture_content=capture_content)
    with ai_interaction(user_id="u"):
        wrap_bedrock(FakeBedrock()).converse(modelId=BEDROCK_MODEL, messages=HISTORY)
    calls = llm_calls(analytics)
    if emit:
        assert calls[0]["call_index"] == 1
        assert not [f for f in CONTENT_FIELDS if f in calls[0]]
    else:
        assert calls == []


# ------------------------------------------------------------------ Google async (client.aio)


async def test_google_async_generate_and_stream_collect_content(analytics, server):
    server.script(
        "google.generate",
        as_json(reply([{"text": "Sunny"}, weather("w2")], USAGE)),
    )
    server.script(
        "google.stream",
        as_sse(
            reply([{"text": "It is "}], USAGE, finish=None), reply([{"text": "sunny"}, weather("w3")], USAGE)
        ),
    )
    google = wrap_google_genai(client(server))
    contents = copy.deepcopy(GOOGLE_CONTENTS)
    async with ai_interaction(user_id="u"):
        await google.aio.models.generate_content(
            model=GOOGLE_MODEL, contents=contents, config={"system_instruction": "Be brief."}
        )
        async for _ in await google.aio.models.generate_content_stream(
            model=GOOGLE_MODEL, contents="Weather?", config={"system_instruction": "Sys"}
        ):
            pass
    assert contents == GOOGLE_CONTENTS
    plain, streamed = llm_calls(analytics)
    assert [plain["call_index"], streamed["call_index"]] == [1, 2]
    assert plain["output_text"] == "Sunny"
    assert plain["output_tool_calls"] == [{"id": "w2", "name": "get_weather", "arguments": {"city": "Paris"}}]
    assert plain["input_messages"][:2] == [
        text("system", "Be brief."),
        text("user", "Weather in Paris? Mail [email]"),
    ]
    assert "AAAA" not in str(plain)
    assert streamed["output_text"] == "It is sunny"
    assert streamed["output_tool_calls"] == [
        {"id": "w3", "name": "get_weather", "arguments": {"city": "Paris"}}
    ]
    assert streamed["input_messages"] == [text("system", "Sys"), text("user", "Weather?")]


async def test_google_async_errored_stream_keeps_input_and_partial_output(analytics):
    async def broken():
        yield genai.types.GenerateContentResponse.model_validate(reply([{"text": "Sun"}], USAGE, finish=None))
        raise errors.APIError(429, {"error": {"message": "quota"}})

    class Models:
        async def generate_content_stream(self, **kwargs: Any) -> Any:
            return broken()

    class Aio:
        models = Models()

    class Fake:
        aio = Aio()

    async with ai_interaction(user_id="u"):
        with pytest.raises(errors.APIError):
            async for _ in await wrap_google_genai(Fake()).aio.models.generate_content_stream(
                model=GOOGLE_MODEL, contents="Hi"
            ):
                pass
    [call] = llm_calls(analytics)
    assert call["call_index"] == 1
    assert call["error_type"] == "rate_limit" and call["output_text"] == "Sun"
    assert call["input_messages"] == [text("user", "Hi")]


async def test_google_async_cut_off_stream_keeps_input_and_partial_output(analytics, server):
    server.script(
        "google.stream",
        {
            **as_sse(reply([{"text": "Partial"}], USAGE, finish=None)),
            "hang_after": True,
        },
    )
    google = wrap_google_genai(client(server))
    async with ai_interaction(user_id="u"):
        async for _ in await google.aio.models.generate_content_stream(model=GOOGLE_MODEL, contents="Q1"):
            break
    [call] = llm_calls(analytics)
    assert call["call_index"] == 1 and call["error_type"] == "cancelled"
    assert call["input_messages"] == [text("user", "Q1")] and call["output_text"] == "Partial"


async def test_google_async_failed_request_keeps_input(analytics):
    class Models:
        async def generate_content(self, **kwargs: Any) -> Any:
            raise errors.APIError(400, {"error": {"message": "bad"}})

    class Aio:
        models = Models()

    class Fake:
        aio = Aio()

    async with ai_interaction(user_id="u"):
        with pytest.raises(errors.APIError):
            await wrap_google_genai(Fake()).aio.models.generate_content(model=GOOGLE_MODEL, contents="Hi")
    [call] = llm_calls(analytics)
    assert call["input_messages"] == [text("user", "Hi")] and "output_text" not in call


async def test_google_async_content_needs_both_options(analytics, server):
    rudderstack.ai.configure(emit_llm_calls=True, capture_content=False)
    server.script("google.generate", as_json(reply([{"text": "a"}], USAGE)))
    async with ai_interaction(user_id="u"):
        await wrap_google_genai(client(server)).aio.models.generate_content(model=GOOGLE_MODEL, contents="Hi")
    [call] = llm_calls(analytics)
    assert call["call_index"] == 1
    assert not [f for f in CONTENT_FIELDS if f in call]
