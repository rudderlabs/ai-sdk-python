"""Per-call content of ``ai_llm_response_received`` for the LiteLLM wrapper."""

import importlib
import json
from typing import Any

import pytest

import rudderstack.ai
from rudderstack.ai import ai_interaction
from rudderstack.ai.litellm import instrument_litellm, uninstrument_litellm

# Not just "litellm": tests/litellm/ (the proxy's CI config) imports as an empty namespace package.
pytest.importorskip("litellm.main", reason="needs the litellm dependency group (uv sync --group litellm)")
litellm = importlib.import_module("litellm")

# LiteLLM's own warnings (pydantic deprecations, its background logging coroutines), not ours.
pytestmark = [
    pytest.mark.filterwarnings("ignore::DeprecationWarning:litellm.*"),
    pytest.mark.filterwarnings("ignore::pydantic.warnings.PydanticDeprecatedSince211"),
    pytest.mark.filterwarnings("ignore::RuntimeWarning"),
    pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning"),
]

CONTENT = ("input_messages", "input_truncated", "output_text", "output_tool_calls")
TOOL_CALL = {
    "id": "call_w",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
}


def text(role: str, content: str) -> dict[str, Any]:
    return {"role": role, "parts": [{"type": "text", "content": content}]}


def calls(analytics: Any) -> list[dict[str, Any]]:
    return [e["properties"] for e in analytics.named("ai_llm_response_received")]


def chat(rid: str, **message: Any) -> dict[str, Any]:
    finish = "tool_calls" if message.get("tool_calls") else "stop"
    return {
        "id": rid,
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish,
                "message": {"role": "assistant", "content": None, **message},
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
    }


def sse(chunks: list[dict[str, Any]]) -> str:
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


def delta(d: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
    return {
        "id": "chatcmpl-pc",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "delta": d, "finish_reason": finish}],
    }


USAGE_CHUNK = {
    **delta({}),
    "choices": [],
    "usage": {"prompt_tokens": 25, "completion_tokens": 2, "total_tokens": 27},
}


@pytest.fixture
def lite(server: Any) -> Any:
    instrument_litellm(litellm)
    yield {"api_base": server.openai_base_url, "api_key": "sk-test"}
    uninstrument_litellm(litellm)


def test_completion_sends_conversation_and_answer_masked(analytics: Any, server: Any, lite: Any) -> None:
    rudderstack.ai.configure(emit_llm_calls=True, capture_content=True)
    server.script("chat", {"json": chat("c1", content="Mailed ann@example.com")})
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Mail ann@example.com"},
    ]
    before = json.dumps(messages)
    with ai_interaction(user_id="u"):
        litellm.completion(model="openai/gpt-4o-mini", messages=messages, **lite)
    assert json.dumps(messages) == before
    (p,) = calls(analytics)
    assert p["call_index"] == 1
    assert p["input_messages"] == [text("system", "Be brief."), text("user", "Mail [email]")]
    assert p["output_text"] == "Mailed [email]"
    assert "output_tool_calls" not in p


async def test_acompletion_positional_arguments_send_content(analytics: Any, server: Any, lite: Any) -> None:
    rudderstack.ai.configure(emit_llm_calls=True, capture_content=True)
    server.script("chat", {"json": chat("c2", content="Hello")})
    async with ai_interaction(user_id="u"):
        await litellm.acompletion("openai/gpt-4o-mini", [{"role": "user", "content": "Hi"}], **lite)
    (p,) = calls(analytics)
    assert p["input_messages"] == [text("user", "Hi")] and p["output_text"] == "Hello"


def test_stream_collects_text(analytics: Any, server: Any, lite: Any) -> None:
    rudderstack.ai.configure(emit_llm_calls=True, capture_content=True)
    chunks = [
        delta({"role": "assistant", "content": "Hel"}),
        delta({"content": "lo"}, "stop"),
        USAGE_CHUNK,
    ]
    server.script("chat", {"sse": sse(chunks)})
    with ai_interaction(user_id="u"):
        for _ in litellm.completion(
            model="openai/gpt-4o-mini", messages=[{"role": "user", "content": "Hi"}], stream=True, **lite
        ):
            pass
    (p,) = calls(analytics)
    assert p["input_messages"] == [text("user", "Hi")] and p["output_text"] == "Hello"


async def test_async_stream_collects_text_and_tool_calls(analytics: Any, server: Any, lite: Any) -> None:
    rudderstack.ai.configure(emit_llm_calls=True, capture_content=True)
    first = {
        "index": 0,
        "id": "call_w",
        "type": "function",
        "function": {"name": "get_weather", "arguments": ""},
    }
    rest = {"index": 0, "function": {"arguments": '{"city":"Paris"}'}}
    chunks = [
        delta({"role": "assistant", "content": "Checking."}),
        delta({"tool_calls": [first]}),
        delta({"tool_calls": [rest]}, "tool_calls"),
        USAGE_CHUNK,
    ]
    server.script("chat", {"sse": sse(chunks)})
    async with ai_interaction(user_id="u"):
        stream = await litellm.acompletion(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "Weather?"}],
            stream=True,
            **lite,
        )
        async for _ in stream:
            pass
    (p,) = calls(analytics)
    assert p["call_index"] == 1 and p["input_messages"] == [text("user", "Weather?")]
    assert p["output_text"] == "Checking."
    assert p["output_tool_calls"] == [{"id": "call_w", "name": "get_weather", "arguments": {"city": "Paris"}}]


def test_tool_calls_and_their_results_in_the_next_call(analytics: Any, server: Any, lite: Any) -> None:
    rudderstack.ai.configure(emit_llm_calls=True, capture_content=True)
    server.script(
        "chat",
        {"json": chat("c3", tool_calls=[TOOL_CALL])},
        {"json": chat("c4", content="It is 20C.")},
    )
    messages: list[dict[str, Any]] = [{"role": "user", "content": "Weather in Paris?"}]
    with ai_interaction(user_id="u"):
        litellm.completion(model="openai/gpt-4o-mini", messages=messages, **lite)
        messages += [
            {"role": "assistant", "content": None, "tool_calls": [TOOL_CALL]},
            {"role": "tool", "tool_call_id": "call_w", "content": '{"tempC": 20}'},
        ]
        litellm.completion(model="openai/gpt-4o-mini", messages=messages, **lite)
    first, second = calls(analytics)
    assert first["call_index"] == 1 and "output_text" not in first
    assert first["output_tool_calls"] == [
        {"id": "call_w", "name": "get_weather", "arguments": {"city": "Paris"}}
    ]
    assert second["call_index"] == 2 and second["output_text"] == "It is 20C."
    assert second["input_messages"] == [
        text("user", "Weather in Paris?"),
        {
            "role": "assistant",
            "parts": [
                {"type": "tool_call", "id": "call_w", "name": "get_weather", "arguments": {"city": "Paris"}}
            ],
        },
        {
            "role": "tool",
            "parts": [{"type": "tool_call_response", "id": "call_w", "response": '{"tempC": 20}'}],
        },
    ]


def test_failed_call_keeps_input(analytics: Any, server: Any, lite: Any) -> None:
    rudderstack.ai.configure(emit_llm_calls=True, capture_content=True)
    server.script(
        "chat", {"status": 400, "json": {"error": {"message": "bad", "type": "invalid_request_error"}}}
    )
    with pytest.raises(litellm.exceptions.BadRequestError), ai_interaction(user_id="u"):
        litellm.completion(
            model="openai/gpt-4o-mini", messages=[{"role": "user", "content": "Q"}], num_retries=0, **lite
        )
    (p,) = calls(analytics)
    assert p["input_messages"] == [text("user", "Q")] and "output_text" not in p


def test_capture_off_sends_only_call_index(analytics: Any, server: Any, lite: Any) -> None:
    rudderstack.ai.configure(emit_llm_calls=True)
    server.script("chat", {"json": chat("c5", content="Hello")})
    with ai_interaction(user_id="u"):
        litellm.completion(
            model="openai/gpt-4o-mini", messages=[{"role": "user", "content": "Hi there"}], **lite
        )
    (p,) = calls(analytics)
    assert p["call_index"] == 1 and not set(CONTENT) & p.keys()
    assert "Hi there" not in json.dumps(analytics.events)
