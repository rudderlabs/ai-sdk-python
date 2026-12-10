"""The real LiteLLM SDK against the local mock API (its OpenAI provider, through ``api_base``)."""

import asyncio
import contextlib
import importlib
import json
import threading
import types
from pathlib import Path

import httpx
import pytest

import rudderstack.ai
from mock_server import OVERLOADED, responses_sse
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
    module.responses = lambda **kwargs: None
    module.aresponses = acompletion
    return module


def test_instrumenting_twice_is_a_no_op_and_uninstrument_restores_the_originals():
    module = fake_module()
    names = ("completion", "acompletion", "responses", "aresponses")
    originals = [getattr(module, name) for name in names]
    assert instrument_litellm(module) is module
    wrapped = module.completion
    instrument_litellm(module)
    assert module.completion is wrapped
    uninstrument_litellm(module)
    uninstrument_litellm(module)
    assert all(getattr(module, name) is original for name, original in zip(names, originals, strict=True))


@pytest.mark.parametrize("name", ["completion", "acompletion", "responses", "aresponses"])
def test_uninstrument_keeps_a_later_monkeypatch(name):
    module = fake_module()
    instrument_litellm(module)
    replacement = lambda **kwargs: None  # noqa: E731
    setattr(module, name, replacement)
    uninstrument_litellm(module)
    assert getattr(module, name) is replacement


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


@pytest.fixture
def responses_fixture():
    return json.loads((Path(__file__).parent / "litellm" / "responses.json").read_text())


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(("capture", "emit"), [(False, True), (True, False), (True, True)])
async def test_responses_usage_tools_results_and_content(
    analytics, server, lite, responses_fixture, is_async, stream, capture, emit
):
    rudderstack.ai.configure(
        capture_content=capture,
        emit_llm_calls=emit,
        tool_breakdown=True,
        event_rules={"tools": {"get_weather": {"event": "weather_checked"}}},
    )
    replies = [responses_fixture["tool_call"], responses_fixture["answer"]]
    server.script("responses", *[{"sse": responses_sse(r)} if stream else {"json": r} for r in replies])
    results = []
    inputs = [
        "secret Weather?",
        [
            {
                "type": "function_call_output",
                "call_id": "call_w",
                "output": '{"successful":false,"error":"secret down"}',
            }
        ],
    ]
    with ai_interaction(user_id="u"):
        for value in inputs:
            if is_async:
                result = await litellm.aresponses(
                    model="openai/gpt-4o-mini", input=value, stream=stream, **lite
                )
                if stream:
                    chunks = [chunk async for chunk in result]
                    result = chunks[-1].response
            else:
                result = litellm.responses(model="openai/gpt-4o-mini", input=value, stream=stream, **lite)
                if stream:
                    result = list(result)[-1].response
            results.append(result)
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["tool_call_count"]) == (2, 1)
    assert (
        p["total_input_tokens"],
        p["total_output_tokens"],
        p["total_cached_input_tokens"],
        p["total_reasoning_tokens"],
    ) == (2400, 80, 2048, 16)
    costs = [
        r._hidden_params.get(
            "response_cost", (r.usage if isinstance(r.usage, dict) else r.usage.model_dump()).get("cost")
        )
        for r in results
    ]
    # Older LiteLLM sends no cost on streamed Responses; unpriced without a registered price.
    if any(c is None for c in costs):
        assert "total_cost_usd" not in p
    else:
        assert p["total_cost_usd"] == pytest.approx(sum(costs))
    assert p["tool_breakdown"][0]["error_count"] == 1
    assert analytics.one("weather_checked")["properties"]["tool_status"] == "error"
    assert all("stream_options" not in r for r in server.requests)
    calls = analytics.named("ai_llm_response_received")
    assert len(calls) == (2 if emit else 0)
    if capture and emit:
        first, second = [e["properties"] for e in calls]
        assert first["finish_reason"] == "tool_calls"
        assert first["output_tool_calls"] == [
            {"id": "call_w", "name": "get_weather", "arguments": {"city": "secret Paris"}}
        ]
        assert first["input_messages"][0]["parts"][0]["content"] == "secret Weather?"
        assert second["output_text"] == "secret [email]"
        assert second["input_messages"][0]["role"] == "tool"
    else:
        assert "secret" not in json.dumps(analytics.events)


@pytest.mark.parametrize("is_async", [False, True])
async def test_responses_http_error_is_recorded_once(analytics, server, lite, is_async):
    server.script(
        "responses", {"status": 400, "json": {"error": {"message": "bad", "type": "invalid_request_error"}}}
    )
    with ai_interaction(user_id="u"):
        if is_async:
            with pytest.raises(litellm.exceptions.BadRequestError):
                await litellm.aresponses(model="openai/gpt-4o-mini", input="hi", num_retries=0, **lite)
        else:
            with pytest.raises(litellm.exceptions.BadRequestError):
                litellm.responses(model="openai/gpt-4o-mini", input="hi", num_retries=0, **lite)
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["response_status"]) == (1, "error")


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("stream", [False, True])
async def test_responses_anthropic_completion_bridge_is_one_call(analytics, server, lite, is_async, stream):
    # Real LiteLLM translates Responses to its completion/acompletion API for this provider.
    with ai_interaction(user_id="u"):
        if is_async:
            result = await litellm.aresponses(
                model="anthropic/claude-haiku-4-5", input="Hi", stream=stream, **lite
            )
            if stream:
                chunks = [c async for c in result]
                result = chunks[-1].response
        else:
            result = litellm.responses(model="anthropic/claude-haiku-4-5", input="Hi", stream=stream, **lite)
            if stream:
                result = list(result)[-1].response
    p = analytics.one("ai_response_received")["properties"]
    assert (p["primary_provider"], p["llm_call_count"]) == ("anthropic", 1)
    assert p["total_input_tokens"] == result.usage.input_tokens
    assert p["total_output_tokens"] == result.usage.output_tokens
    assert len(server.requests) == 1


@pytest.fixture
def fake_responses(responses_fixture):
    module = fake_module()
    reply = json.loads(json.dumps(responses_fixture["tool_call"]))
    reply["model"] = "unpriced"
    module.responses = lambda **kwargs: (
        iter([{"type": f"response.{reply['status']}", "response": reply}]) if kwargs.get("stream") else reply
    )
    instrument_litellm(module)
    yield module, reply
    uninstrument_litellm(module)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("status", "finish", "outcome"),
    [
        ("completed", "tool_calls", "success"),
        ("incomplete", "length", "incomplete"),
        ("failed", None, "error"),
        ("cancelled", None, "cancelled"),
    ],
)
def test_responses_status_usage_and_response_id_dedupe(
    analytics, fake_responses, stream, status, finish, outcome
):
    module, reply = fake_responses
    reply.update(
        status=status, incomplete_details={"reason": "max_output_tokens"}, error={"code": "server_error"}
    )
    reply["usage"]["input_tokens_details"]["cache_write_tokens"] = 30
    rudderstack.ai.register_price("unpriced", input_per_mtok=1, output_per_mtok=1)
    with ai_interaction(user_id="u"):
        for _ in range(2):
            result = module.responses(model="anthropic/unpriced", input="hi", stream=stream)
            if stream:
                list(result)
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["tool_call_count"], p.get("finish_reason"), p["response_status"]) == (
        1,
        1,
        finish,
        outcome,
    )
    assert (p["total_input_tokens"], p["total_output_tokens"], p["total_cache_write_tokens"]) == (
        1200,
        40,
        30,
    )
    assert ("total_cost_usd" in p) == (status in ("completed", "incomplete"))


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("hidden_cost", "usage_cost", "expected"), [(0, 9, 0), (None, 0.25, 0.25), ("invalid", None, 0.002824)]
)
def test_responses_litellm_metadata_and_cost_priority(
    analytics, fake_responses, stream, hidden_cost, usage_cost, expected
):
    module, reply = fake_responses
    reply["_hidden_params"] = {
        "custom_llm_provider": "vertex_ai",
        "response_cost": hidden_cost,
        "additional_headers": {"llm_provider-x-litellm-model-name": "served"},
    }
    reply["usage"]["cost"] = usage_cost
    rudderstack.ai.register_price("served", input_per_mtok=10, cached_input_per_mtok=1, output_per_mtok=1)
    with ai_interaction(user_id="u"):
        result = module.responses(model="alias", input="hi", stream=stream)
        if stream:
            list(result)
    p = analytics.one("ai_response_received")["properties"]
    assert (p["primary_provider"], p["primary_model"]) == ("gcp.vertex_ai", "served")
    assert p["usage_breakdown"][0]["requested_model"] == "alias"
    assert p["total_cost_usd"] == pytest.approx(expected)


def test_responses_hosted_tools_are_counted_and_priced(analytics, fake_responses):
    module, reply = fake_responses
    reply["output"].append({"type": "web_search_call", "id": "ws_1", "status": "completed"})
    rudderstack.ai.register_price(
        "unpriced", input_per_mtok=0, output_per_mtok=0, server_tool_per_call={"web_search": 0.01}
    )
    with ai_interaction(user_id="u"):
        module.responses(model="openai/unpriced", input="hi")
    p = analytics.one("ai_response_received")["properties"]
    assert p["tool_call_count"] == 2
    assert p["total_cost_usd"] == 0.01


@pytest.mark.parametrize("is_async", [False, True])
async def test_lazy_responses_bridge_does_not_suppress_calls_between_chunks(
    analytics, responses_fixture, is_async
):
    module = fake_module()

    def responses(input, model, **kwargs):
        assert rudderstack.ai.litellm._inside_call.get()
        module.completion(model="openai/inner", messages=[])
        yield {"type": "response.completed", "response": responses_fixture["answer"]}

    async def aresponses(input, model, **kwargs):
        assert rudderstack.ai.litellm._inside_call.get()
        await module.acompletion(model="openai/inner", messages=[])
        yield {"type": "response.completed", "response": responses_fixture["answer"]}

    module.responses = responses

    # LiteLLM aresponses returns an awaitable yielding an async iterator.
    async def async_call(*args, **kwargs):
        return aresponses(*args, **kwargs)

    module.aresponses = async_call
    instrument_litellm(module)
    try:
        with ai_interaction(user_id="u"):
            if is_async:
                result = await module.aresponses("hi", "openai/gpt-4o-mini", stream=True)
                async for _ in result:
                    assert not rudderstack.ai.litellm._inside_call.get()
                    await module.acompletion(model="openai/separate", messages=[])
            else:
                for _ in module.responses("hi", "openai/gpt-4o-mini", stream=True):
                    assert not rudderstack.ai.litellm._inside_call.get()
                    module.completion(model="openai/separate", messages=[])
        assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 2
    finally:
        uninstrument_litellm(module)


@pytest.mark.parametrize("mode", ["truncated", "cancelled", "error"])
def test_responses_stream_interruption_keeps_started_tools(analytics, responses_fixture, mode):
    module = fake_module()
    item = responses_fixture["tool_call"]["output"][0]

    def chunks(**kwargs):
        yield {"type": "response.output_item.added", "item": {**item, "arguments": ""}}
        yield {"type": "response.output_item.done", "item": item}
        if mode == "error":
            raise RuntimeError("provider stream failed")

    module.responses = chunks
    instrument_litellm(module)
    try:
        with ai_interaction(user_id="u"):
            stream = module.responses(model="anthropic/unpriced", input="hi", stream=True)
            if mode == "cancelled":
                iterator = iter(stream)
                next(iterator)
                iterator.close()
            elif mode == "error":
                with pytest.raises(RuntimeError, match="provider stream failed"):
                    list(stream)
            else:
                list(stream)
        p = analytics.one("ai_response_received")["properties"]
        assert p["response_status"] == ("cancelled" if mode == "cancelled" else "error")
        assert (p["llm_call_count"], p["tool_call_count"]) == (1, 1)
        assert "total_cost_usd" not in p
    finally:
        uninstrument_litellm(module)


@pytest.mark.parametrize("inside", [False, True])
@pytest.mark.parametrize("closer", ["close", "aclose"])
async def test_responses_async_close_finishes_observer_and_http(
    analytics, lite, responses_fixture, inside, closer
):
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    class Body(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            yield responses_sse(responses_fixture["answer"]).encode()

        async def aclose(self):
            self.closed = True

    body = Body()
    client = AsyncHTTPHandler()
    await client.close()
    client.client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body)
        )
    )
    try:
        with ai_interaction(user_id="u") if inside else contextlib.nullcontext():
            result = await litellm.aresponses(
                model="openai/gpt-4o-mini", input="hi", stream=True, client=client, **lite
            )
            await anext(result)
            await getattr(result, closer)()
            assert body.closed
            # Closing must settle the observer before the interaction itself ends.
            if inside:
                assert result._done
            else:
                assert analytics.one("ai_response_received")["properties"]["response_status"] == "cancelled"
            await getattr(result, closer)()
        p = analytics.one("ai_response_received")["properties"]
        assert (p["llm_call_count"], p["response_status"]) == (1, "cancelled")
    finally:
        await client.client.aclose()


@pytest.mark.parametrize("is_async", [False, True])
async def test_responses_failed_stream_keeps_retained_usage(
    analytics, server, lite, responses_fixture, is_async
):
    reply = {
        **responses_fixture["answer"],
        "status": "failed",
        "error": {"code": "server_error", "message": "failed"},
    }
    server.script("responses", {"sse": responses_sse(reply)})
    with ai_interaction(user_id="u"):
        # Newer LiteLLM raises on response.failed; older versions yield the failed event.
        failure = getattr(litellm.exceptions, "MidStreamFallbackError", None)
        expected = (failure,) if failure else ()
        if is_async:
            result = await litellm.aresponses(model="openai/gpt-4o-mini", input="hi", stream=True, **lite)
            with contextlib.suppress(*expected):
                _ = [chunk async for chunk in result]
        else:
            result = litellm.responses(model="openai/gpt-4o-mini", input="hi", stream=True, **lite)
            with contextlib.suppress(*expected):
                list(result)
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["response_status"]) == (1, "error")
    assert (
        p["total_input_tokens"],
        p["total_output_tokens"],
        p["total_cached_input_tokens"],
        p["total_reasoning_tokens"],
    ) == (1200, 40, 1024, 8)
    assert "total_cost_usd" not in p


@pytest.mark.parametrize("is_async", [False, True])
async def test_responses_success_callback_completion_is_recorded(
    analytics, server, lite, responses_fixture, monkeypatch, is_async
):
    from litellm.integrations.custom_logger import CustomLogger

    finished = threading.Event()
    errors = []
    callback_lock = threading.Lock()
    started = False
    marker = f"callback-{'async' if is_async else 'sync'}"

    class Callback(CustomLogger):
        def log_success_event(self, kwargs, response_obj, start_time, end_time):
            nonlocal started
            if kwargs.get("call_type") not in ("responses", "aresponses"):
                return
            # Pending LiteLLM logs from earlier calls can see newly registered global callbacks.
            if not any(
                getattr(part, "text", None) == marker
                for item in getattr(response_obj, "output", [])
                for part in getattr(item, "content", [])
            ):
                return
            # Some LiteLLM versions dispatch both sync and async success hooks for aresponses.
            with callback_lock:
                if started:
                    return
                started = True
            try:
                litellm.completion(model="openai/gpt-4o-mini", messages=[], **lite)
            except Exception as exc:
                errors.append(exc)
            finally:
                finished.set()

        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
            self.log_success_event(kwargs, response_obj, start_time, end_time)

    monkeypatch.setattr(litellm, "callbacks", [Callback()])
    for name in (
        "success_callback",
        "_async_success_callback",
        "failure_callback",
        "_async_failure_callback",
        "input_callback",
    ):
        monkeypatch.setattr(litellm, name, [])
    reply = json.loads(json.dumps(responses_fixture["answer"]))
    reply["id"] = f"resp_{marker}"
    reply["output"][0]["content"][0]["text"] = marker
    server.script("responses", {"json": reply})
    server.script("chat", {"json": {**CHAT, "id": "chatcmpl-callback"}})
    with ai_interaction(user_id="u"):
        if is_async:
            await litellm.aresponses(model="openai/gpt-4o-mini", input="hi", **lite)
        else:
            litellm.responses(model="openai/gpt-4o-mini", input="hi", **lite)
        assert await asyncio.to_thread(finished.wait, 10)
        assert not errors
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["total_input_tokens"]) == (2, 2400)


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("inside", [False, True])
async def test_responses_background_queue_is_untracked(
    analytics, server, lite, responses_fixture, is_async, inside
):
    reply = {**responses_fixture["answer"], "status": "queued", "usage": None, "output": []}
    server.script("responses", {"json": reply})
    with ai_interaction(user_id="u") if inside else contextlib.nullcontext():
        if is_async:
            result = await litellm.aresponses(
                model="openai/gpt-4o-mini", input="hi", background=True, stream=False, **lite
            )
        else:
            result = litellm.responses(
                model="openai/gpt-4o-mini", input="hi", background=True, stream=False, **lite
            )
        assert result.status == "queued"
    assert not analytics.named("ai_llm_response_received")
    assert all(e["properties"]["llm_call_count"] == 0 for e in analytics.named("ai_response_received"))


@pytest.mark.parametrize("is_async", [False, True])
async def test_responses_positional_stream_is_observed(analytics, server, lite, responses_fixture, is_async):
    server.script("responses", {"sse": responses_sse(responses_fixture["answer"])})
    args = ("hi", "openai/gpt-4o-mini", *([None] * 10), True)
    with ai_interaction(user_id="u"):
        if is_async:
            result = await litellm.aresponses(*args, **lite)
            chunks = [chunk async for chunk in result]
        else:
            chunks = list(litellm.responses(*args, **lite))
        assert chunks[-1].type == "response.completed"
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["total_input_tokens"], p["total_output_tokens"]) == (1, 1200, 40)
