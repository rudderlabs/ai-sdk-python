"""Per-call content of ``ai_llm_response_received`` for the OpenAI and Anthropic wrappers."""

from __future__ import annotations

import json
from typing import Any

import anthropic
import openai
import pytest

from rudderstack.ai import ai_interaction, configure
from rudderstack.ai.anthropic import wrap_anthropic
from rudderstack.ai.openai import wrap_openai

CONTENT = ("input_messages", "input_truncated", "output_text", "output_tool_calls")


def text(role: str, content: str) -> dict[str, Any]:
    return {"role": role, "parts": [{"type": "text", "content": content}]}


def calls(analytics: Any) -> list[dict[str, Any]]:
    return [e["properties"] for e in analytics.named("ai_llm_response_received")]


@pytest.fixture
def oai(server: Any) -> Any:
    return wrap_openai(
        openai.OpenAI(api_key="t", base_url=f"{server.url}/v1", max_retries=0), stream_usage=True
    )


@pytest.fixture
def ant(server: Any) -> Any:
    return wrap_anthropic(anthropic.Anthropic(api_key="t", base_url=server.url, max_retries=0))


def chat_reply(rid: str, **message: Any) -> dict[str, Any]:
    return {
        "json": {
            "id": rid,
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", **message}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
        }
    }


def chunk(delta: dict[str, Any], **extra: Any) -> str:
    body = {
        "id": "chat-s",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        **extra,
    }
    return f"data: {json.dumps(body)}\n\n"


def anthropic_message(mid: str, content: list[dict[str, Any]], stop: str = "end_turn") -> dict[str, Any]:
    return {
        "json": {
            "id": mid,
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-4-5",
            "content": content,
            "stop_reason": stop,
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 4},
        }
    }


def test_chat_sends_conversation_tools_blobs_and_call_index(analytics: Any, server: Any, oai: Any) -> None:
    configure(emit_llm_calls=True, capture_content=True)
    server.script(
        "chat",
        chat_reply(
            "c1",
            content=None,
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"id":"7"}'},
                }
            ],
        ),
        chat_reply("c2", content="It shipped."),
    )
    base = [{"role": "developer", "content": "Be brief."}, {"role": "user", "content": "Where is order 7?"}]
    before = json.dumps(base)
    with ai_interaction(user_id="u"):
        oai.chat.completions.create(model="gpt-4o-mini", messages=base)
        oai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                *base,
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": '{"id":"7"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": '{"status":"shipped"}'},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Thanks"},
                        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                        {"type": "mystery"},
                    ],
                },
            ],
        )
    assert json.dumps(base) == before
    first, second = calls(analytics)
    assert first["call_index"] == 1
    assert first["input_messages"] == [text("system", "Be brief."), text("user", "Where is order 7?")]
    assert first["output_tool_calls"] == [{"id": "call_1", "name": "lookup", "arguments": {"id": "7"}}]
    assert "output_text" not in first
    assert second["call_index"] == 2 and second["output_text"] == "It shipped."
    assert second["input_messages"][2:] == [
        {
            "role": "assistant",
            "parts": [{"type": "tool_call", "id": "call_1", "name": "lookup", "arguments": {"id": "7"}}],
        },
        {
            "role": "tool",
            "parts": [{"type": "tool_call_response", "id": "call_1", "response": '{"status":"shipped"}'}],
        },
        {
            "role": "user",
            "parts": [
                {"type": "text", "content": "Thanks"},
                {"type": "uri", "modality": "image", "uri": "https://example.com/a.png"},
                {"type": "blob", "modality": "image", "mime_type": "image/png"},
                {"type": "mystery"},
            ],
        },
    ]
    assert "AAAA" not in json.dumps(analytics.events)


def test_capture_off_sends_only_call_index(analytics: Any, server: Any, oai: Any, ant: Any) -> None:
    configure(emit_llm_calls=True)
    server.script("chat", chat_reply("c3", content="Hello"))
    server.script("messages", anthropic_message("m3", [{"type": "text", "text": "Hello"}]))
    oai.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": "Hi there"}])
    ant.messages.create(
        model="claude-haiku-4-5", max_tokens=20, messages=[{"role": "user", "content": "Hi there"}]
    )
    for p in calls(analytics):
        assert p["call_index"] == 1
        assert not set(CONTENT) & p.keys()
    assert "Hi there" not in json.dumps(analytics.events)


def test_masks_prompt_and_answer(analytics: Any, server: Any, oai: Any) -> None:
    configure(emit_llm_calls=True, capture_content=True)
    server.script("chat", chat_reply("c4", content="Mailed ann@example.com"))
    oai.chat.completions.create(
        model="gpt-4o-mini", messages=[{"role": "user", "content": "Mail ann@example.com"}]
    )
    (p,) = calls(analytics)
    assert p["input_messages"] == [text("user", "Mail [email]")]
    assert p["output_text"] == "Mailed [email]"


def test_chat_stream_collects_text_and_tool_call(analytics: Any, server: Any, oai: Any) -> None:
    configure(emit_llm_calls=True, capture_content=True)
    sse = "".join(
        [
            chunk({"role": "assistant", "content": "Let me "}),
            chunk({"content": "check."}),
            chunk(
                {
                    "tool_calls": [
                        {"index": 0, "id": "call_9", "function": {"name": "lookup", "arguments": '{"id"'}}
                    ]
                }
            ),
            chunk({"tool_calls": [{"index": 0, "function": {"arguments": ':"9"}'}}]}),
            chunk({}, choices=[], usage={"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12}),
            "data: [DONE]\n\n",
        ]
    )
    server.script("chat", {"sse": sse})
    with ai_interaction(user_id="u"):
        for _ in oai.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "Order 9?"}], stream=True
        ):
            pass
    (p,) = calls(analytics)
    assert p["input_messages"] == [text("user", "Order 9?")]
    assert p["output_text"] == "Let me check."
    assert p["output_tool_calls"] == [{"id": "call_9", "name": "lookup", "arguments": {"id": "9"}}]


@pytest.mark.parametrize("later_id", ["", "call_other"])
def test_streamed_tool_call_keeps_its_first_id(analytics: Any, server: Any, oai: Any, later_id: str) -> None:
    # The output id is the call's tool_call_id: the first non-empty one streamed.
    configure(emit_llm_calls=True, capture_content=True)
    first = {"index": 0, "id": "call_9", "function": {"name": "lookup", "arguments": '{"id"'}}
    later = {"index": 0, "id": later_id, "function": {"arguments": ':"9"}'}}
    usage = {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12}
    sse = "".join(
        [
            chunk({"tool_calls": [first]}),
            chunk({"tool_calls": [later]}),
            chunk({}, choices=[], usage=usage),
            "data: [DONE]\n\n",
        ]
    )
    server.script("chat", {"sse": sse})
    with ai_interaction(user_id="u"):
        for _ in oai.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True):
            pass
    (p,) = calls(analytics)
    assert p["output_tool_calls"] == [{"id": "call_9", "name": "lookup", "arguments": {"id": "9"}}]


def test_cut_off_stream_and_failed_call_keep_input(analytics: Any, server: Any, oai: Any) -> None:
    configure(emit_llm_calls=True, capture_content=True)
    server.script("chat", {"sse": chunk({"role": "assistant", "content": "Partial ans"}), "hang_after": True})
    server.script("chat", {"status": 400, "json": {"error": {"message": "bad"}}})
    with ai_interaction(user_id="u"):
        stream = oai.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "Q1"}], stream=True
        )
        for _ in stream:
            break
        with pytest.raises(openai.BadRequestError):
            oai.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": "Q2"}])
    cut, failed = calls(analytics)
    assert cut["error_type"] == "cancelled" and cut["call_index"] == 1
    assert cut["input_messages"] == [text("user", "Q1")] and cut["output_text"] == "Partial ans"
    assert failed["call_index"] == 2 and failed["input_messages"] == [text("user", "Q2")]
    assert "output_text" not in failed


def test_responses_instructions_items_and_output(analytics: Any, server: Any, oai: Any) -> None:
    configure(emit_llm_calls=True, capture_content=True)
    server.script(
        "responses",
        {
            "json": {
                "id": "r1",
                "object": "response",
                "created_at": 1,
                "model": "gpt-4o-mini",
                "status": "completed",
                "output": [
                    {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_2",
                        "name": "lookup",
                        "arguments": '{"id":"2"}',
                    },
                    {
                        "type": "message",
                        "id": "msg_1",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "Looking.", "annotations": []}],
                    },
                ],
                "usage": {"input_tokens": 8, "output_tokens": 3, "total_tokens": 11},
            }
        },
    )
    oai.responses.create(
        model="gpt-4o-mini",
        instructions="Be brief.",
        input=[
            {"role": "user", "content": [{"type": "input_text", "text": "Order 2?"}]},
            {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": '{"id":"1"}'},
            {"type": "function_call_output", "call_id": "call_1", "output": "shipped"},
        ],
    )
    (p,) = calls(analytics)
    assert p["input_messages"] == [
        text("system", "Be brief."),
        text("user", "Order 2?"),
        {
            "role": "assistant",
            "parts": [{"type": "tool_call", "id": "call_1", "name": "lookup", "arguments": {"id": "1"}}],
        },
        {"role": "tool", "parts": [{"type": "tool_call_response", "id": "call_1", "response": "shipped"}]},
    ]
    assert p["output_text"] == "Looking."
    assert p["output_tool_calls"] == [{"id": "call_2", "name": "lookup", "arguments": {"id": "2"}}]


def test_responses_string_input(analytics: Any, server: Any, oai: Any) -> None:
    configure(emit_llm_calls=True, capture_content=True)
    server.script(
        "responses",
        {
            "json": {
                "id": "r2",
                "object": "response",
                "created_at": 1,
                "model": "gpt-4o-mini",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "id": "m",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "ok", "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            }
        },
    )
    oai.responses.create(model="gpt-4o-mini", input="hello")
    (p,) = calls(analytics)
    assert p["input_messages"] == [text("user", "hello")] and p["output_text"] == "ok"


def test_anthropic_system_history_tool_results_and_blobs(analytics: Any, server: Any, ant: Any) -> None:
    configure(emit_llm_calls=True, capture_content=True)
    server.script(
        "messages",
        anthropic_message(
            "m1",
            [
                {"type": "text", "text": "Checking."},
                {"type": "tool_use", "id": "tu_2", "name": "lookup", "input": {"id": "2"}},
            ],
            "tool_use",
        ),
        anthropic_message("m2", [{"type": "text", "text": "Done."}]),
    )
    with ai_interaction(user_id="u"):
        ant.messages.create(
            model="claude-haiku-4-5",
            max_tokens=20,
            system=[{"type": "text", "text": "Be brief."}],
            messages=[{"role": "user", "content": "Order 2?"}],
        )
        ant.messages.create(
            model="claude-haiku-4-5",
            max_tokens=20,
            system="Be brief.",
            messages=[
                {"role": "user", "content": "Order 2?"},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "tu_1", "name": "lookup", "input": {"id": "1"}}],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "tu_1", "content": "shipped"},
                        {"type": "text", "text": "and?"},
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"},
                        },
                    ],
                },
            ],
        )
    first, second = calls(analytics)
    assert first["input_messages"] == [text("system", "Be brief."), text("user", "Order 2?")]
    assert first["output_text"] == "Checking."
    assert first["output_tool_calls"] == [{"id": "tu_2", "name": "lookup", "arguments": {"id": "2"}}]
    assert second["call_index"] == 2 and second["output_text"] == "Done."
    assert second["input_messages"] == [
        text("system", "Be brief."),
        text("user", "Order 2?"),
        {
            "role": "assistant",
            "parts": [{"type": "tool_call", "id": "tu_1", "name": "lookup", "arguments": {"id": "1"}}],
        },
        {"role": "tool", "parts": [{"type": "tool_call_response", "id": "tu_1", "response": "shipped"}]},
        {
            "role": "user",
            "parts": [
                {"type": "text", "content": "and?"},
                {"type": "blob", "modality": "image", "mime_type": "image/png"},
            ],
        },
    ]
    assert "AAAA" not in json.dumps(analytics.events)


def test_anthropic_stream_tool_and_cut_off(analytics: Any, server: Any, ant: Any) -> None:
    configure(emit_llm_calls=True, capture_content=True)

    def event(name: str, data: dict[str, Any]) -> str:
        return f"event: {name}\ndata: {json.dumps(data)}\n\n"

    start = event(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": "m_s", "type": "message", "role": "assistant", "model": "claude-haiku-4-5",
                "content": [], "stop_reason": None, "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        },
    )  # fmt: skip
    text_block = event(
        "content_block_start",
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    ) + event(
        "content_block_delta",
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Let me check."}},
    )
    tool = (
        event(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "tool_use", "id": "tu_9", "name": "lookup", "input": {}},
            },
        )
        + event(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": '{"id":"9"}'},
            },
        )
        + event(
            "message_delta",
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 5}},
        )
        + event("message_stop", {"type": "message_stop"})
    )
    server.script(
        "messages",
        {"sse": start + text_block + tool},
        {"sse": start.replace("m_s", "m_t") + text_block, "hang_after": True},
    )
    with ai_interaction(user_id="u"):
        for _ in ant.messages.create(
            model="claude-haiku-4-5",
            max_tokens=20,
            messages=[{"role": "user", "content": "Order 9?"}],
            stream=True,
        ):
            pass
        stream = ant.messages.create(
            model="claude-haiku-4-5", max_tokens=20, messages=[{"role": "user", "content": "Q2"}], stream=True
        )
        for e in stream:
            if getattr(e, "type", "") == "content_block_delta":
                break
    done, cut = calls(analytics)
    assert done["output_text"] == "Let me check."
    assert done["output_tool_calls"] == [{"id": "tu_9", "name": "lookup", "arguments": {"id": "9"}}]
    assert cut["error_type"] == "cancelled"
    assert cut["input_messages"] == [text("user", "Q2")] and cut["output_text"] == "Let me check."


# ------------------------------------------------------------------ async clients


@pytest.fixture
def aoai(server: Any) -> Any:
    return wrap_openai(
        openai.AsyncOpenAI(api_key="t", base_url=f"{server.url}/v1", max_retries=0), stream_usage=True
    )


@pytest.fixture
def aant(server: Any) -> Any:
    return wrap_anthropic(anthropic.AsyncAnthropic(api_key="t", base_url=server.url, max_retries=0))


def sse_event(name: str, data: dict[str, Any]) -> str:
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


def anthropic_text_stream(mid: str) -> str:
    start = {
        "id": mid, "type": "message", "role": "assistant", "model": "claude-haiku-4-5",
        "content": [], "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 1},
    }  # fmt: skip
    return (
        sse_event("message_start", {"type": "message_start", "message": start})
        + sse_event(
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        )
        + sse_event(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "Let me check."},
            },
        )
    )


async def test_async_chat_non_stream_and_stream(analytics: Any, server: Any, aoai: Any) -> None:
    configure(emit_llm_calls=True, capture_content=True)
    sse = "".join(
        [
            chunk({"role": "assistant", "content": "Let me "}),
            chunk({"content": "check."}),
            chunk(
                {
                    "tool_calls": [
                        {"index": 0, "id": "call_9", "function": {"name": "lookup", "arguments": '{"id"'}}
                    ]
                }
            ),
            chunk({"tool_calls": [{"index": 0, "function": {"arguments": ':"9"}'}}]}),
            chunk({}, choices=[], usage={"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12}),
            "data: [DONE]\n\n",
        ]
    )
    server.script("chat", chat_reply("ac1", content="Hello"), {"sse": sse})
    async with ai_interaction(user_id="u"):
        await aoai.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": "Hi"}])
        stream = await aoai.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "Order 9?"}], stream=True
        )
        async for _ in stream:
            pass
    plain, streamed = calls(analytics)
    assert plain["call_index"] == 1 and plain["input_messages"] == [text("user", "Hi")]
    assert plain["output_text"] == "Hello"
    assert streamed["call_index"] == 2
    assert streamed["input_messages"] == [text("user", "Order 9?")]
    assert streamed["output_text"] == "Let me check."
    assert streamed["output_tool_calls"] == [{"id": "call_9", "name": "lookup", "arguments": {"id": "9"}}]


async def test_async_cut_off_stream_and_failed_call_keep_input(
    analytics: Any, server: Any, aoai: Any
) -> None:
    configure(emit_llm_calls=True, capture_content=True)
    server.script("chat", {"sse": chunk({"role": "assistant", "content": "Partial ans"}), "hang_after": True})
    server.script("chat", {"status": 400, "json": {"error": {"message": "bad"}}})
    async with ai_interaction(user_id="u"):
        stream = await aoai.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "Q1"}], stream=True
        )
        async for _ in stream:
            break
        with pytest.raises(openai.BadRequestError):
            await aoai.chat.completions.create(
                model="gpt-4o-mini", messages=[{"role": "user", "content": "Q2"}]
            )
    # An async generator is not closed on break: the interaction closes the cut-off call out last,
    # so call_index follows the order of recording.
    failed, cut = calls(analytics)
    assert cut["error_type"] == "cancelled" and cut["call_index"] == 2
    assert cut["input_messages"] == [text("user", "Q1")] and cut["output_text"] == "Partial ans"
    assert failed["call_index"] == 1 and failed["input_messages"] == [text("user", "Q2")]
    assert "output_text" not in failed


async def test_async_responses_instructions_and_output(analytics: Any, server: Any, aoai: Any) -> None:
    configure(emit_llm_calls=True, capture_content=True)
    server.script(
        "responses",
        {
            "json": {
                "id": "ar1",
                "object": "response",
                "created_at": 1,
                "model": "gpt-4o-mini",
                "status": "completed",
                "output": [
                    {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_2",
                        "name": "lookup",
                        "arguments": '{"id":"2"}',
                    },
                    {
                        "type": "message",
                        "id": "msg_1",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "Looking.", "annotations": []}],
                    },
                ],
                "usage": {"input_tokens": 8, "output_tokens": 3, "total_tokens": 11},
            }
        },
    )
    await aoai.responses.create(model="gpt-4o-mini", instructions="Be brief.", input="Order 2?")
    (p,) = calls(analytics)
    assert p["input_messages"] == [text("system", "Be brief."), text("user", "Order 2?")]
    assert p["output_text"] == "Looking."
    assert p["output_tool_calls"] == [{"id": "call_2", "name": "lookup", "arguments": {"id": "2"}}]


async def test_async_capture_off_sends_only_call_index(
    analytics: Any, server: Any, aoai: Any, aant: Any
) -> None:
    configure(emit_llm_calls=True)
    server.script("chat", chat_reply("ac3", content="Hello"))
    server.script("messages", anthropic_message("am3", [{"type": "text", "text": "Hello"}]))
    await aoai.chat.completions.create(
        model="gpt-4o-mini", messages=[{"role": "user", "content": "Hi there"}]
    )
    await aant.messages.create(
        model="claude-haiku-4-5", max_tokens=20, messages=[{"role": "user", "content": "Hi there"}]
    )
    for p in calls(analytics):
        assert p["call_index"] == 1
        assert not set(CONTENT) & p.keys()
    assert "Hi there" not in json.dumps(analytics.events)


async def test_async_anthropic_message_and_stream(analytics: Any, server: Any, aant: Any) -> None:
    configure(emit_llm_calls=True, capture_content=True)
    tool_tail = (
        sse_event(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "tool_use", "id": "tu_9", "name": "lookup", "input": {}},
            },
        )
        + sse_event(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": '{"id":"9"}'},
            },
        )
        + sse_event(
            "message_delta",
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 5}},
        )
        + sse_event("message_stop", {"type": "message_stop"})
    )
    server.script(
        "messages",
        anthropic_message(
            "am1",
            [
                {"type": "text", "text": "Checking."},
                {"type": "tool_use", "id": "tu_2", "name": "lookup", "input": {"id": "2"}},
            ],
            "tool_use",
        ),
        {"sse": anthropic_text_stream("am_s") + tool_tail},
    )
    async with ai_interaction(user_id="u"):
        await aant.messages.create(
            model="claude-haiku-4-5",
            max_tokens=20,
            system="Be brief.",
            messages=[{"role": "user", "content": "Order 2?"}],
        )
        stream = await aant.messages.create(
            model="claude-haiku-4-5",
            max_tokens=20,
            messages=[{"role": "user", "content": "Order 9?"}],
            stream=True,
        )
        async for _ in stream:
            pass
    plain, streamed = calls(analytics)
    assert plain["call_index"] == 1
    assert plain["input_messages"] == [text("system", "Be brief."), text("user", "Order 2?")]
    assert plain["output_text"] == "Checking."
    assert plain["output_tool_calls"] == [{"id": "tu_2", "name": "lookup", "arguments": {"id": "2"}}]
    assert streamed["call_index"] == 2 and streamed["input_messages"] == [text("user", "Order 9?")]
    assert streamed["output_text"] == "Let me check."
    assert streamed["output_tool_calls"] == [{"id": "tu_9", "name": "lookup", "arguments": {"id": "9"}}]


async def test_async_anthropic_cut_off_stream(analytics: Any, server: Any, aant: Any) -> None:
    configure(emit_llm_calls=True, capture_content=True)
    server.script("messages", {"sse": anthropic_text_stream("am_t"), "hang_after": True})
    async with ai_interaction(user_id="u"):
        stream = await aant.messages.create(
            model="claude-haiku-4-5", max_tokens=20, messages=[{"role": "user", "content": "Q2"}], stream=True
        )
        async for e in stream:
            if getattr(e, "type", "") == "content_block_delta":
                break
    (cut,) = calls(analytics)
    assert cut["error_type"] == "cancelled" and cut["call_index"] == 1
    assert cut["input_messages"] == [text("user", "Q2")] and cut["output_text"] == "Let me check."


def test_openai_file_audio_and_tool_result_parts(analytics: Any, server: Any, oai: Any) -> None:
    configure(emit_llm_calls=True, capture_content=True)
    server.script("chat/completions", chat_reply("c1", content="ok"))
    with ai_interaction(user_id="u"):
        oai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "file", "file": {"file_id": "file-1"}},
                        {"type": "file", "file": {"file_data": "data:application/pdf;base64,QUJD"}},
                        {"type": "input_audio", "input_audio": {"data": "QUJD", "format": "mp3"}},
                    ],
                },
                {"role": "tool", "tool_call_id": "t1", "content": [{"type": "text", "text": "a"}]},
            ],
        )
    (call,) = calls(analytics)
    assert call["input_messages"] == [
        {
            "role": "user",
            "parts": [
                {"type": "file", "modality": "document", "file_id": "file-1"},
                {"type": "blob", "modality": "document", "mime_type": "application/pdf"},
                {"type": "blob", "modality": "audio", "mime_type": "audio/mpeg"},
            ],
        },
        {"role": "tool", "parts": [{"type": "tool_call_response", "id": "t1", "response": "a"}]},
    ]
    assert "QUJD" not in json.dumps(analytics.events)


def test_anthropic_source_kinds(analytics: Any, server: Any, ant: Any) -> None:
    configure(emit_llm_calls=True, capture_content=True)
    server.script("messages", anthropic_message("m1", [{"type": "text", "text": "ok"}]))
    with ai_interaction(user_id="u"):
        ant.messages.create(
            model="claude-haiku-4-5",
            max_tokens=20,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "document", "source": {"type": "file", "file_id": "file_9"}},
                        {
                            "type": "document",
                            "source": {"type": "text", "media_type": "text/plain", "data": "hi"},
                        },
                        {
                            "type": "document",
                            "source": {"type": "content", "content": [{"type": "text", "text": "inner"}]},
                        },
                    ],
                }
            ],
        )
    (call,) = calls(analytics)
    assert call["input_messages"] == [
        {
            "role": "user",
            "parts": [
                {"type": "file", "modality": "document", "file_id": "file_9"},
                {"type": "text", "content": "hi"},
                {"type": "text", "content": "inner"},
            ],
        }
    ]


def test_raw_base64_file_data_is_a_blob_without_bytes(analytics: Any, server: Any, oai: Any) -> None:
    configure(emit_llm_calls=True, capture_content=True)
    server.script("chat/completions", chat_reply("c1", content="ok"))
    server.script(
        "responses",
        {
            "json": {
                "id": "r3",
                "object": "response",
                "created_at": 1,
                "model": "gpt-4o-mini",
                "status": "completed",
                "output": [],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            }
        },
    )
    with ai_interaction(user_id="u"):
        oai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": [{"type": "file", "file": {"file_data": "SECRETBASE64"}}]}],
        )
        oai.responses.create(
            model="gpt-4o-mini",
            input=[{"role": "user", "content": [{"type": "input_file", "file_data": "SECRETBASE64"}]}],
        )
    blob = {"type": "blob", "modality": "document"}
    for call in calls(analytics):
        assert call["input_messages"] == [{"role": "user", "parts": [blob]}]
    assert "SECRETBASE64" not in json.dumps(analytics.events)
