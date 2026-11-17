"""Property tests for provider usage parsing: whatever a provider puts in its usage field, the app
gets the provider SDK's result unchanged and every event the SDK sends still conforms to the spec."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import httpx
import pytest
from hypothesis import given
from hypothesis import strategies as st
from property_support import (
    Collect,
    answering,
    json_value,
    non_negative_int,
    odd_number,
    outcome,
    spec_errors,
)

import rudderstack.ai
from conftest import reset
from rudderstack.ai import ai_interaction

TOKEN_TOTALS = [
    "total_input_tokens",
    "total_output_tokens",
    "total_tokens",
    "total_cached_input_tokens",
    "total_cache_write_tokens",
]
analytics = Collect()


@pytest.fixture(scope="module", autouse=True)
def _restore() -> Iterator[None]:
    yield
    reset()


def usage(shape: dict[str, st.SearchStrategy[Any]]) -> st.SearchStrategy[Any]:
    """An object with some of ``shape``'s keys, each holding an odd value; or no usage; or any JSON."""
    return st.fixed_dictionaries({}, optional=shape) | st.just(None) | st.just("absent") | json_value


def check(
    make: Callable[[Any], Any],
    wrap: Callable[[Any], Any],
    call: Callable[[Any], Any],
    body: Any,
    http: Any = httpx,
    rejects: bool = False,
) -> None:
    """Runs ``call`` on the raw and the wrapped client: the app sees the same result or the same error
    (a provider SDK that ``rejects`` odd usage fails the call itself), and the SDK sends one
    conforming answer."""
    rudderstack.ai.configure(analytics=analytics, capture_content=False, emit_spans=False)
    analytics.events.clear()
    raw = outcome(lambda: call(make(answering(body, http))))
    wrapped = wrap(make(answering(body, http)))

    def tracked() -> Any:
        with ai_interaction(user_id="u", conversation_id="c"):
            return call(wrapped)

    assert outcome(tracked) == raw
    assert rejects or "value" in raw, raw
    assert spec_errors(analytics.events) == []
    answers = analytics.named("ai_response_received")
    assert len(answers) == 1
    for key in TOKEN_TOTALS:
        value = answers[0].get(key)
        assert value is None or non_negative_int(value), (key, value)


def with_usage(body: dict[str, Any], key: str, value: Any) -> dict[str, Any]:
    return body if value == "absent" else {**body, key: value}


@given(
    usage(
        {
            "prompt_tokens": odd_number,
            "completion_tokens": odd_number,
            "total_tokens": odd_number,
            "prompt_tokens_details": odd_number
            | st.fixed_dictionaries({}, optional={"cached_tokens": odd_number, "audio_tokens": odd_number}),
            "completion_tokens_details": odd_number
            | st.fixed_dictionaries({}, optional={"reasoning_tokens": odd_number}),
        }
    )
)
def test_openai_chat_completions(u: Any) -> None:
    openai = pytest.importorskip("openai")
    from rudderstack.ai.openai import wrap_openai

    body = {
        "id": "chatcmpl-p",
        "object": "chat.completion",
        "created": 1760400000,
        "model": "gpt-4.1-mini-2025-04-14",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    }
    check(
        lambda t: openai.OpenAI(
            api_key="p",
            base_url="http://property.invalid/v1",
            max_retries=0,
            http_client=httpx.Client(transport=t),
        ),
        wrap_openai,
        lambda c: c.chat.completions.create(
            model="gpt-4.1-mini", messages=[{"role": "user", "content": "hi"}]
        ).model_dump(mode="json", warnings=False),
        with_usage(body, "usage", u),
    )


@given(
    usage(
        {
            "input_tokens": odd_number,
            "output_tokens": odd_number,
            "cache_read_input_tokens": odd_number,
            "cache_creation_input_tokens": odd_number,
            "cache_creation": odd_number
            | st.fixed_dictionaries(
                {},
                optional={"ephemeral_5m_input_tokens": odd_number, "ephemeral_1h_input_tokens": odd_number},
            ),
            "server_tool_use": odd_number
            | st.fixed_dictionaries(
                {}, optional={"web_search_requests": odd_number, "web_fetch_requests": odd_number}
            ),
            "service_tier": st.sampled_from(["standard", "priority", "batch"]) | odd_number,
        }
    )
)
def test_anthropic_messages(u: Any) -> None:
    anthropic = pytest.importorskip("anthropic")
    httpx2 = pytest.importorskip("httpx2")  # the HTTP package Anthropic's SDK uses
    from rudderstack.ai.anthropic import wrap_anthropic

    body = {
        "id": "msg_p",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-4-5-20251001",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
    }
    check(
        lambda t: anthropic.Anthropic(
            api_key="p",
            base_url="http://property.invalid",
            max_retries=0,
            http_client=httpx2.Client(transport=t),
        ),
        wrap_anthropic,
        lambda c: c.messages.create(
            model="claude-haiku-4-5-20251001", max_tokens=64, messages=[{"role": "user", "content": "hi"}]
        ).model_dump(mode="json", warnings=False),
        with_usage(body, "usage", u),
        httpx2,
    )


@given(
    usage(
        {
            "promptTokenCount": odd_number,
            "candidatesTokenCount": odd_number,
            "cachedContentTokenCount": odd_number,
            "thoughtsTokenCount": odd_number,
            "toolUsePromptTokenCount": odd_number,
            "totalTokenCount": odd_number,
        }
    )
)
def test_google_genai_generate_content(u: Any) -> None:
    genai = pytest.importorskip("google.genai")
    from rudderstack.ai.google_genai import wrap_google_genai

    body = {
        "candidates": [
            {"content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP", "index": 0}
        ],
        "modelVersion": "gemini-2.5-flash",
        "responseId": "resp-p",
    }
    check(
        lambda t: genai.Client(
            api_key="p",
            http_options={"base_url": "http://property.invalid", "httpx_client": httpx.Client(transport=t)},
        ),
        wrap_google_genai,
        lambda c: c.models.generate_content(model="gemini-2.5-flash", contents="hi").model_dump(
            mode="json", warnings=False
        ),
        with_usage(body, "usageMetadata", u),
        rejects=True,
    )
