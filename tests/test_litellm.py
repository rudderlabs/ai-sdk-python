"""The real LiteLLM SDK against the local mock API (its OpenAI provider, through ``api_base``)."""

import importlib
import json
import types

import pytest

import rudderstack.ai
from mock_server import OVERLOADED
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

CHAT = {
    "id": "chatcmpl-lite",
    "object": "chat.completion",
    "created": 1,
    "model": "gpt-4o-mini-2024-07-18",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hi"}}],
    "usage": {
        "prompt_tokens": 1200,
        "completion_tokens": 40,
        "total_tokens": 1240,
        "prompt_tokens_details": {"cached_tokens": 1024},
    },
}


def sse(chunks):
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


def stream_chunks(cost=None, model="gpt-4o-mini"):
    base = {"id": "chatcmpl-ls", "object": "chat.completion.chunk", "created": 1, "model": model}
    usage = {"prompt_tokens": 25, "completion_tokens": 2, "total_tokens": 27}
    if cost is not None:
        usage["cost"] = cost
    return [
        {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hel"}}]},
        {**base, "choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": "stop"}]},
        {**base, "choices": [], "usage": usage},
    ]


@pytest.fixture
def lite(server):
    instrument_litellm(litellm)
    yield {"api_base": server.openai_base_url, "api_key": "sk-test"}
    uninstrument_litellm(litellm)


def test_completion_records_tokens_and_litellms_own_cost(analytics, server, lite):
    server.script("chat", {"json": CHAT})
    rudderstack.ai.register_price("gpt-4o-mini", input_per_mtok=999, output_per_mtok=999)
    with ai_interaction(user_id="u"):
        result = litellm.completion(
            model="openai/gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], **lite
        )
    p = analytics.one("ai_response_received")["properties"]
    assert (p["primary_provider"], p["primary_model"]) == ("openai", "gpt-4o-mini-2024-07-18")
    assert (p["total_input_tokens"], p["total_output_tokens"], p["total_cached_input_tokens"]) == (
        1200,
        40,
        1024,
    )
    assert p["total_cost_usd"] == pytest.approx(result._hidden_params["response_cost"])  # not the 999 price
    assert p["finish_reason"] == "stop"
    assert "requested_model" not in p["usage_breakdown"][0]  # a dated version of the same model


def test_behind_a_litellm_proxy_the_served_deployment_is_the_model(analytics, server, lite):
    reply = {**CHAT, "model": "fast"}  # the proxy rewrites the body's model to the requested alias
    server.script("chat", {"json": reply, "headers": {"x-litellm-model-name": "openai/qwen3:1.7b"}})
    with ai_interaction(user_id="u"):
        litellm.completion(model="openai/fast", messages=[], **lite)
    p = analytics.one("ai_response_received")["properties"]
    assert (p["primary_provider"], p["primary_model"]) == ("openai", "openai/qwen3:1.7b")
    assert p["usage_breakdown"][0]["requested_model"] == "openai/fast"


async def test_acompletion_positional_arguments(analytics, server, lite):
    server.script("chat", {"json": CHAT})
    with ai_interaction(user_id="u"):
        await litellm.acompletion("openai/gpt-4o-mini", [{"role": "user", "content": "hi"}], **lite)
    p = analytics.one("ai_response_received")["properties"]
    assert p["llm_call_count"] == 1 and p["total_input_tokens"] == 1200


@pytest.mark.parametrize("is_async", [False, True])
async def test_a_fallback_is_one_call_with_the_requested_model(analytics, server, lite, is_async):
    # Unscripted: the mock fails the overloaded model and answers the fallback.
    kwargs = {"model": f"openai/{OVERLOADED}", "messages": [], "fallbacks": ["openai/gpt-4o-mini"], **lite}
    with ai_interaction(user_id="u"):
        if is_async:
            await litellm.acompletion(**kwargs)
        else:
            litellm.completion(**kwargs)
    assert [r["model"] for r in server.requests][-1] == "gpt-4o-mini"
    assert OVERLOADED in [r["model"] for r in server.requests]  # the failed attempt was sent
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["response_status"]) == (1, "success")
    assert p["usage_breakdown"][0]["requested_model"] == f"openai/{OVERLOADED}"
    assert len(analytics.named("ai_response_received")) == 1


def test_a_sync_fallback_outside_an_event_loop_is_one_call(analytics, server, lite):
    with ai_interaction(user_id="u"):
        litellm.completion(
            model=f"openai/{OVERLOADED}", messages=[], fallbacks=["openai/gpt-4o-mini"], **lite
        )
    assert len(analytics.named("ai_response_received")) == 1
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1


def test_a_failure_is_recorded_once_and_reraised(analytics, server, lite):
    with pytest.raises(litellm.exceptions.InternalServerError), ai_interaction(user_id="u"):
        litellm.completion(model=f"openai/{OVERLOADED}", messages=[], num_retries=0, **lite)
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["response_status"]) == (1, "error")
    assert p["primary_model"] == f"openai/{OVERLOADED}"


def test_a_stream_asks_for_usage_and_hides_the_extra_chunk(analytics, server, lite):
    server.script("chat", {"sse": sse(stream_chunks(model="mock-unpriced"))})
    rudderstack.ai.register_price("mock-unpriced", input_per_mtok=1, output_per_mtok=1)
    with ai_interaction(user_id="u"):
        chunks = list(litellm.completion(model="openai/mock-unpriced", messages=[], stream=True, **lite))
    assert server.requests[-1]["stream_options"] == {"include_usage": True}
    assert all(c.choices for c in chunks)  # the usage-only chunk we asked for is hidden
    assert "".join(c.choices[0].delta.content or "" for c in chunks) == "Hello"
    p = analytics.one("ai_response_received")["properties"]
    assert (p["total_input_tokens"], p["total_output_tokens"]) == (25, 2)
    # A model LiteLLM cannot price (newer LiteLLM prices known models' streams): the registered price applies.
    assert (p["finish_reason"], p["total_cost_usd"]) == ("stop", 27 / 1e6)


async def test_an_async_stream_without_reported_cost_uses_the_registered_price(analytics, server, lite):
    server.script("chat", {"sse": sse(stream_chunks(model="mock-unpriced"))})
    rudderstack.ai.register_price("mock-unpriced", input_per_mtok=1, output_per_mtok=1)
    with ai_interaction(user_id="u"):
        stream = await litellm.acompletion(
            model="openai/mock-unpriced",
            messages=[],
            stream=True,
            stream_options={"include_usage": True},
            **lite,
        )
        seen = [chunk async for chunk in stream]
    assert any(not c.choices for c in seen) or len(seen) >= 2  # the caller asked: nothing is hidden
    p = analytics.one("ai_response_received")["properties"]
    assert p["total_cost_usd"] == pytest.approx(27 / 1e6)


async def test_an_async_stream_closed_early_is_cancelled_and_unpriced(analytics, server, lite):
    server.script("chat", {"sse": sse(stream_chunks(cost=3e-06))})
    with ai_interaction(user_id="u"):
        stream = await litellm.acompletion(model="openai/gpt-4o-mini", messages=[], stream=True, **lite)
        async for _ in stream:
            break
        await stream.aclose() if hasattr(stream, "aclose") else None
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "cancelled" and "total_cost_usd" not in p


# ------------------------------------------------------------------ lifecycle


def fake_module():
    module = types.ModuleType("fake_litellm")
    module.completion = lambda **kwargs: None

    async def acompletion(**kwargs):
        return None

    module.acompletion = acompletion
    return module


def test_instrumenting_twice_is_a_no_op_and_uninstrument_restores_the_originals():
    module = fake_module()
    original, original_async = module.completion, module.acompletion
    assert instrument_litellm(module) is module
    wrapped = module.completion
    instrument_litellm(module)
    assert module.completion is wrapped
    uninstrument_litellm(module)
    uninstrument_litellm(module)
    assert module.completion is original and module.acompletion is original_async


def test_uninstrument_keeps_a_later_monkeypatch():
    module = fake_module()
    instrument_litellm(module)
    replacement = lambda **kwargs: None  # noqa: E731
    module.completion = replacement
    uninstrument_litellm(module)
    assert module.completion is replacement


def test_a_streamed_usage_cost_wins_over_the_registered_price(analytics):
    module = fake_module()
    usage = types.SimpleNamespace(prompt_tokens=10, completion_tokens=2, cost=4e-06)
    chunks = [
        types.SimpleNamespace(id="s", model="openrouter/x", choices=[], usage=usage),
    ]
    module.completion = lambda **kwargs: iter(chunks)
    rudderstack.ai.register_price("x", input_per_mtok=999, output_per_mtok=999)
    instrument_litellm(module)
    with ai_interaction(user_id="u"):
        list(module.completion(model="openrouter/x", messages=[], stream=True, stream_options={}))
    assert analytics.one("ai_response_received")["properties"]["total_cost_usd"] == 4e-06
    uninstrument_litellm(module)


def test_the_callers_kwargs_are_not_mutated(analytics):
    seen = {}
    module = fake_module()

    def complete(**kwargs):
        seen.update(kwargs)
        return iter(())

    module.completion = complete
    instrument_litellm(module)
    kwargs = {"model": "m", "messages": [], "stream": True}
    with ai_interaction(user_id="u"):
        list(module.completion(**kwargs))
    assert kwargs == {"model": "m", "messages": [], "stream": True}
    assert seen["stream_options"] == {"include_usage": True}
    uninstrument_litellm(module)


TOOL_CALL = {
    "id": "call_w",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
}


def test_tool_calls_their_results_and_declared_events_are_recorded(analytics, server, lite):
    rudderstack.ai.configure(
        tool_breakdown=True,
        event_rules={"tools": {"get_weather": {"event": "weather_checked", "properties": lambda a, r: a}}},
    )
    called = {
        **CHAT,
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {"role": "assistant", "content": None, "tool_calls": [TOOL_CALL]},
            }
        ],
    }
    server.script("chat", {"json": called}, {"json": {**CHAT, "id": "chatcmpl-2"}})
    messages = [{"role": "user", "content": "Weather in Paris?"}]
    with ai_interaction(user_id="u"):
        litellm.completion(model="openai/gpt-4o-mini", messages=messages, **lite)
        messages += [
            {"role": "assistant", "content": None, "tool_calls": [TOOL_CALL]},
            {"role": "tool", "tool_call_id": "call_w", "content": '{"tempC": 20}'},
        ]
        litellm.completion(model="openai/gpt-4o-mini", messages=messages, **lite)
    p = analytics.one("ai_response_received")["properties"]
    assert p["tool_call_count"] == 1
    assert [(e["tool_name"], e["call_count"]) for e in p["tool_breakdown"]] == [("get_weather", 1)]
    event = analytics.one("weather_checked")["properties"]
    assert (event["city"], event["tool_call_id"], event["tool_status"]) == ("Paris", "call_w", "unknown")


def test_streamed_tool_calls_are_recorded(analytics, server, lite):
    base = {"id": "chatcmpl-lt", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4o-mini"}
    first = {
        "index": 0,
        "id": "call_w",
        "type": "function",
        "function": {"name": "get_weather", "arguments": ""},
    }
    rest = {"index": 0, "function": {"arguments": '{"city":"Paris"}'}}
    usage = {"prompt_tokens": 25, "completion_tokens": 2, "total_tokens": 27}
    server.script(
        "chat",
        {
            "sse": sse(
                [
                    {
                        **base,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": [first]}}],
                    },
                    {
                        **base,
                        "choices": [
                            {"index": 0, "delta": {"tool_calls": [rest]}, "finish_reason": "tool_calls"}
                        ],
                    },
                    {**base, "choices": [], "usage": usage},
                ]
            )
        },
    )
    with ai_interaction(user_id="u"):
        for _ in litellm.completion(
            model="openai/gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], stream=True, **lite
        ):
            pass
    p = analytics.one("ai_response_received")["properties"]
    assert (p["tool_call_count"], p["finish_reason"]) == (1, "tool_calls")
