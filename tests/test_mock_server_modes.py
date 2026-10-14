"""The mock LLM server's edge modes (spec/fixtures/CASSETTE-FORMAT.md), through the real provider clients."""

from __future__ import annotations

import anthropic
import httpx
import openai
import pytest

from mock_server import FORBIDDEN, OVERLOADED, RATE_LIMITED, STREAM_ERROR, UNAUTHORIZED


@pytest.fixture
def oai(server):
    return openai.OpenAI(api_key="test", base_url=server.openai_base_url, max_retries=0)


@pytest.fixture
def claude(server):
    return anthropic.Anthropic(api_key="test", base_url=server.url, max_retries=0)


@pytest.mark.parametrize(
    ("model", "error", "code"),
    [
        (UNAUTHORIZED, openai.AuthenticationError, "invalid_api_key"),
        (FORBIDDEN, openai.PermissionDeniedError, "permission_denied"),
    ],
)
def test_openai_auth_failures(oai, model, error, code):
    with pytest.raises(error) as chat:
        oai.chat.completions.create(model=model, messages=[{"role": "user", "content": "hi"}])
    assert chat.value.code == code and chat.value.type == "invalid_request_error"
    with pytest.raises(error):
        oai.responses.create(model=model, input="hi")


@pytest.mark.parametrize(
    ("model", "error", "kind"),
    [
        (UNAUTHORIZED, anthropic.AuthenticationError, "authentication_error"),
        (FORBIDDEN, anthropic.PermissionDeniedError, "permission_error"),
    ],
)
def test_anthropic_auth_failures(claude, model, error, kind):
    with pytest.raises(error) as raised:
        claude.messages.create(model=model, max_tokens=10, messages=[{"role": "user", "content": "hi"}])
    assert raised.value.body["error"]["type"] == kind  # type: ignore[index]


def test_openai_rate_limit_has_retry_after(oai):
    with pytest.raises(openai.RateLimitError) as chat:
        oai.chat.completions.create(model=RATE_LIMITED, messages=[{"role": "user", "content": "hi"}])
    with pytest.raises(openai.RateLimitError) as responses:
        oai.responses.create(model=RATE_LIMITED, input="hi")
    assert (
        chat.value.response.headers["retry-after"] == responses.value.response.headers["retry-after"] == "1"
    )


@pytest.mark.parametrize(
    ("model", "error"), [(RATE_LIMITED, anthropic.RateLimitError), (OVERLOADED, anthropic.APIStatusError)]
)
def test_anthropic_429_and_529_have_retry_after(claude, model, error):
    with pytest.raises(error) as raised:
        claude.messages.create(model=model, max_tokens=10, messages=[{"role": "user", "content": "hi"}])
    assert raised.value.response.headers["retry-after"] == "1"


def test_scripted_429_has_retry_after(server, oai):
    server.script("chat", {"status": 429, "json": {"error": {"message": "slow down", "type": "requests"}}})
    with pytest.raises(openai.RateLimitError) as raised:
        oai.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}])
    assert raised.value.response.headers["retry-after"] == "1"


def test_anthropic_thinking_block(claude):
    thinking = {"type": "enabled", "budget_tokens": 1024}
    message = claude.messages.create(
        model="m", max_tokens=2048, thinking=thinking, messages=[{"role": "user", "content": "hi"}]
    )
    first = message.content[0]
    assert first.type == "thinking" and first.thinking == "I should answer concisely."
    assert first.signature == "mock-signature" and message.content[1].type == "text"
    with claude.messages.stream(
        model="m", max_tokens=2048, thinking=thinking, messages=[{"role": "user", "content": "hi"}]
    ) as stream:
        streamed = stream.get_final_message()
    assert streamed.content[0].type == "thinking"
    assert streamed.content[0].thinking == "I should answer concisely."
    assert streamed.content[0].signature == "mock-signature"
    assert streamed.content[1].type == "text"


def test_anthropic_stream_ping_right_after_message_start(server, claude):
    body = {"model": "m", "max_tokens": 10, "messages": [], "stream": True}
    text = httpx.post(f"{server.url}/v1/messages", json=body).text
    names = [line[7:] for line in text.splitlines() if line.startswith("event: ")]
    assert names[:3] == ["message_start", "ping", "content_block_start"]
    # The client tolerates it.
    with claude.messages.stream(
        model="m", max_tokens=10, messages=[{"role": "user", "content": "hi"}]
    ) as stream:
        assert stream.get_final_message().content[0].type == "text"


def test_anthropic_mid_stream_error_raises(claude):
    with pytest.raises(anthropic.APIStatusError) as raised:  # noqa: PT012
        with claude.messages.stream(
            model=STREAM_ERROR, max_tokens=10, messages=[{"role": "user", "content": "hi"}]
        ) as stream:
            for _ in stream:
                pass
    assert "Overloaded (mock)" in str(raised.value)


def test_openai_reasoning_tokens(oai):
    reply = oai.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}])
    assert reply.usage and reply.usage.completion_tokens_details
    assert reply.usage.completion_tokens_details.reasoning_tokens == 4
    response = oai.responses.create(model="m", input="hi")
    assert response.usage and response.usage.output_tokens_details.reasoning_tokens == 4
