"""Tracking failures never reach the caller: they get their own exception or result, untracked."""

import json

import openai
import pytest

import rudderstack.ai
from rudderstack.ai import _intercept, ai_interaction, bedrock, litellm
from rudderstack.ai.bedrock import wrap_bedrock
from rudderstack.ai.openai import wrap_openai
from test_bedrock import MODEL, STREAM, USER, EventStream, FakeBedrock


def broken(*args, **kwargs):
    raise RuntimeError("tracking bug")


@pytest.fixture
def client(server):
    return wrap_openai(openai.OpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0))


def chunk(content=None, finish_reason=None):
    delta = {"content": content} if content else {}
    choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
    return {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [choice]}


def test_a_failing_error_mapping_still_raises_the_provider_error(analytics, client, monkeypatch):
    monkeypatch.setattr(_intercept, "error_type_for_exception", broken)
    with pytest.raises(openai.RateLimitError), ai_interaction(user_id="u"):
        client.chat.completions.create(model="mock-rate-limited", messages=[])


def test_a_failing_stream_proxy_returns_the_raw_stream(local_analytics, server, monkeypatch):
    monkeypatch.setattr(_intercept, "wrap_stream", broken)
    events = [chunk("Hi"), chunk(finish_reason="stop")]
    server.script("chat", {"sse": "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"})
    client = wrap_openai(
        openai.OpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0),
        analytics=local_analytics.client,
    )
    stream = client.chat.completions.create(model="m", messages=[], stream=True)
    assert [c.choices[0].delta.content for c in stream] == ["Hi", None]
    # The call outside an interaction still ends its own interaction, without the stream's details.
    assert local_analytics.names() == ["ai_response_received"]


def test_a_failing_bedrock_stream_proxy_returns_the_raw_response(analytics, monkeypatch):
    monkeypatch.setattr(bedrock, "wrap_stream", broken)
    stream = EventStream(STREAM)
    with ai_interaction(user_id="u"):
        response = wrap_bedrock(FakeBedrock(stream=stream)).converse_stream(modelId=MODEL, messages=USER)
    assert response["stream"] is stream


def test_a_failing_litellm_stream_proxy_returns_the_raw_stream(analytics, monkeypatch):
    monkeypatch.setattr(litellm, "SyncStreamProxy", broken)
    raw = iter(["chunk"])
    with ai_interaction(user_id="u") as interaction:
        result = litellm._handle(raw, interaction, False, "m", 0, True, False, False)
    assert result is raw


@pytest.fixture
def errors():
    seen = []
    rudderstack.ai.configure(on_error=lambda error, info: seen.append(info))
    yield seen
    rudderstack.ai.configure(on_error=None)


def test_a_failing_litellm_setup_still_makes_the_call(analytics, errors, monkeypatch):
    import types

    module = types.ModuleType("fake_litellm")
    module.completion = lambda *args, **kwargs: "the answer"

    async def acompletion(*args, **kwargs):
        return "the async answer"

    module.acompletion = acompletion
    module.responses = module.completion
    module.aresponses = acompletion
    litellm.instrument_litellm(module)
    try:
        monkeypatch.setattr(litellm, "_request", broken)
        with ai_interaction(user_id="u"):
            assert module.completion(model="m", messages=[]) == "the answer"
        assert errors[0] == {"kind": "internal", "where": "litellm.completion"}
    finally:
        litellm.uninstrument_litellm(module)


@pytest.mark.parametrize("raw", ["[" * 100_000, "{bad", "1e999999"], ids=["deep", "invalid", "huge"])
def test_parse_arguments_never_raises(raw):
    assert _intercept.parse_arguments(raw) in (raw, float("inf"))
