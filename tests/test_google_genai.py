"""The real google-genai client against the local mock API's scripted replies."""

import functools
import itertools
import json
import sys

import pytest
from google import genai
from google.genai import errors, types

import rudderstack.ai
from rudderstack.ai import ai_interaction, register_price, unwrap
from rudderstack.ai.google_genai import wrap_google_genai

MODEL = "gemini-2.5-flash"
_ids = itertools.count(1)


_clients = []


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("override", [False, True])
async def test_forced_chat_named_result_or_override(analytics, server, stream, asynchronous, override):
    rudderstack.ai.configure(tool_breakdown=True, event_rules={"tools": {"Schema": "schema_done"}})
    usage = {"promptTokenCount": 10, "candidatesTokenCount": 5}
    response = reply([{"functionCall": {"name": "Schema", "args": {"answer": "yes"}}}], usage)
    answer = reply([{"text": "Done."}], usage)
    encode = as_sse if stream else as_json
    server.script("google.stream" if stream else "google.generate", encode(response), encode(answer))
    tools = [{"function_declarations": [{"name": "Schema"}]}]
    config = types.GenerateContentConfig(
        tools=tools,
        tool_config={"function_calling_config": {"mode": "ANY", "allowed_function_names": ["Schema"]}},
    )
    google = wrap_google_genai(client(server))
    chats = google.aio.chats if asynchronous else google.chats
    chat = chats.create(model=MODEL, config=config)

    async def send(message, **kwargs):
        if asynchronous:
            if stream:
                async for _ in await chat.send_message_stream(message, **kwargs):
                    pass
            else:
                await chat.send_message(message, **kwargs)
        elif stream:
            list(chat.send_message_stream(message, **kwargs))
        else:
            chat.send_message(message, **kwargs)

    with ai_interaction(user_id="u"):
        if override:
            await send("Answer?", config=types.GenerateContentConfig(tools=tools, temperature=0.2))
        else:
            await send("Answer?")
            await send(
                [
                    types.Part(
                        function_response=types.FunctionResponse(
                            name="Schema", response={"output": {"answer": "yes"}}
                        )
                    )
                ]
            )
    if override:
        assert server.requests[0]["tools"] == [{"functionDeclarations": [{"name": "Schema"}]}]
        assert server.requests[0]["generationConfig"]["temperature"] == 0.2
        assert "toolConfig" not in server.requests[0]
    p = analytics.one("ai_response_received")["properties"]
    assert p["tool_call_count"] == 1
    assert p["tool_breakdown"][0]["call_count"] == 1
    assert len(analytics.named("schema_done")) == 1


def client(server, vertexai=False):
    # Kept alive: a genai.Client closes its HTTP client when it is garbage-collected.
    made = genai.Client(vertexai=vertexai, api_key="test-key", http_options={"base_url": server.url})
    _clients.append(made)
    return made


def reply(parts, usage, finish="STOP"):
    """A GenerateContentResponse body; ``finish=None`` is a chunk before the stream's last one."""
    candidate = {"content": {"role": "model", "parts": parts}, "index": 0}
    if finish:
        candidate["finishReason"] = finish
    return {
        "candidates": [candidate],
        "usageMetadata": usage,
        "modelVersion": MODEL,
        "responseId": f"resp-{next(_ids)}",
    }


def as_json(body):
    return {"json": body}


def as_sse(*chunks):
    return {"sse": "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)}


RATE_LIMITED = {
    "json": {"error": {"code": 429, "message": "slow down", "status": "RESOURCE_EXHAUSTED"}},
    "status": 429,
}


def request_errors():
    """A failed request's errors: the SDK's API error, or the loaded HTTP clients' (each raises its own)."""
    names = (("httpx", "HTTPError"), ("httpx2", "HTTPError"), ("aiohttp", "ClientError"))
    loaded = tuple(getattr(sys.modules[module], name) for module, name in names if module in sys.modules)
    return (genai.errors.APIError, *loaded)


def weather(call_id=None):
    call = {"name": "get_weather", "args": {"city": "Paris"}}
    if call_id:
        call["id"] = call_id
    return {"functionCall": call}


def get_weather(city: str) -> dict:
    """Weather for a city."""
    return {"tempC": 20}


def test_thinking_cached_tool_use_tokens_parallel_calls_and_one_price(analytics, server):
    register_price(
        MODEL, input_per_mtok=0.3, output_per_mtok=2.5, cached_input_per_mtok=0.03, provider="google"
    )
    usage = {
        "promptTokenCount": 40,
        "cachedContentTokenCount": 10,
        "toolUsePromptTokenCount": 5,
        "candidatesTokenCount": 8,
        "thoughtsTokenCount": 12,
        "totalTokenCount": 65,
    }
    parts = [
        {"text": "Planning the lookups", "thought": True},
        {"text": "Checking."},
        weather("a"),
        weather("b"),
    ]
    server.script("google.generate", as_json(reply(parts, usage)))
    with ai_interaction(user_id="u"):
        wrap_google_genai(client(server)).models.generate_content(model=MODEL, contents="Weather?")
    p = analytics.one("ai_response_received")["properties"]
    assert p["primary_provider"] == "gcp.gemini"
    assert (p["total_input_tokens"], p["total_output_tokens"], p["total_tokens"]) == (45, 20, 65)
    assert p["total_reasoning_tokens"] == 12 and p["total_cached_input_tokens"] == 10
    assert p["tool_call_count"] == 2 and p["finish_reason"] == "tool_calls"
    assert p["total_cost_usd"] == pytest.approx((35 * 0.3 + 10 * 0.03 + 20 * 2.5) / 1e6)


def test_no_thoughts_means_no_reasoning_tokens(analytics, server):
    server.script(
        "google.generate",
        as_json(reply([{"text": "Hi"}], {"promptTokenCount": 3, "candidatesTokenCount": 1})),
    )
    wrap_google_genai(client(server)).models.generate_content(model=MODEL, contents="Hi")
    p = analytics.one("ai_response_received")["properties"]
    assert "total_reasoning_tokens" not in p and "reasoning_tokens" not in p["usage_breakdown"][0]


def test_requested_model_when_gemini_serves_another_model_for_an_alias(analytics, server):
    body = reply([{"text": "Hi"}], {"promptTokenCount": 3, "candidatesTokenCount": 1})
    server.script("google.generate", as_json({**body, "modelVersion": "gemini-3.6-flash"}))
    wrap_google_genai(client(server)).models.generate_content(model="gemini-3.5-flash", contents="Hi")
    (entry,) = analytics.one("ai_response_received")["properties"]["usage_breakdown"]
    assert (entry["model"], entry["requested_model"]) == ("gemini-3.6-flash", "gemini-3.5-flash")


def test_stream_takes_the_last_running_total_never_the_sum(analytics, server):
    server.script(
        "google.stream",
        as_sse(
            reply(
                [{"text": "It is "}],
                {"promptTokenCount": 10, "candidatesTokenCount": 2, "thoughtsTokenCount": 4},
                None,
            ),
            reply(
                [{"text": "sunny."}],
                {"promptTokenCount": 10, "candidatesTokenCount": 5, "thoughtsTokenCount": 4},
            ),
        ),
    )
    with ai_interaction(user_id="u"):
        for _ in wrap_google_genai(client(server)).models.generate_content_stream(model=MODEL, contents="Hi"):
            pass
    p = analytics.one("ai_response_received")["properties"]
    assert p["llm_call_count"] == 1 and p["finish_reason"] == "stop"
    assert (p["total_input_tokens"], p["total_output_tokens"], p["total_reasoning_tokens"]) == (10, 9, 4)
    assert "time_to_first_token_ms" in p


def test_a_stream_sends_requested_model_when_gemini_serves_another_model(analytics, server):
    body = reply([{"text": "Hi"}], {"promptTokenCount": 3, "candidatesTokenCount": 1})
    server.script("google.stream", as_sse({**body, "modelVersion": "gemini-3.6-flash"}))
    for _ in wrap_google_genai(client(server)).models.generate_content_stream(
        model="gemini-3.5-flash", contents="Hi"
    ):
        pass
    (entry,) = analytics.one("ai_response_received")["properties"]["usage_breakdown"]
    assert (entry["model"], entry["requested_model"]) == ("gemini-3.6-flash", "gemini-3.5-flash")


def test_vertex_chat_is_gcp_vertex_ai_and_priced_from_a_google_vertex_price(analytics, server):
    register_price(MODEL, input_per_mtok=9, output_per_mtok=9, provider="google")
    register_price(MODEL, input_per_mtok=1, output_per_mtok=2, provider="google.vertex")
    server.script(
        "google.generate",
        as_json(reply([{"text": "Hi"}], {"promptTokenCount": 4, "candidatesTokenCount": 1})),
    )
    chat = wrap_google_genai(client(server, vertexai=True)).chats.create(model=MODEL)
    chat.send_message("hello")  # positional, as the SDK documents it
    p = analytics.one("ai_response_received")["properties"]
    assert p["primary_provider"] == "gcp.vertex_ai" and p["total_cost_usd"] == pytest.approx(6 / 1e6)
    assert server.requests[0]["_path"] == f"/v1beta1/publishers/google/models/{MODEL}:generateContent"


def test_automatic_function_calling_counts_each_request_and_its_tools_unpriced(analytics, server):
    rudderstack.ai.configure(event_rules={"tools": {"get_weather": "weather_checked"}})
    register_price(MODEL, input_per_mtok=1, output_per_mtok=2, provider="google")
    server.script(
        "google.generate",
        as_json(reply([weather("w1")], {"promptTokenCount": 10, "candidatesTokenCount": 3})),
        as_json(reply([{"text": "Sunny."}], {"promptTokenCount": 20, "candidatesTokenCount": 2})),
    )
    with ai_interaction(user_id="u"):
        wrap_google_genai(client(server)).models.generate_content(
            model=MODEL, contents="Weather in Paris?", config=types.GenerateContentConfig(tools=[get_weather])
        )
    assert len(server.requests) == 2
    p = analytics.one("ai_response_received")["properties"]
    # Only the final request's usage comes back: partial, so it stays unpriced.
    assert (p["llm_call_count"], p["tool_call_count"]) == (2, 1)
    assert (p["total_input_tokens"], p["total_output_tokens"]) == (20, 2)
    assert "total_cost_usd" not in p
    assert len(analytics.named("weather_checked")) == 1


def test_streamed_automatic_function_calling_sums_its_requests_exactly(analytics, server):
    register_price(MODEL, input_per_mtok=1, output_per_mtok=2, provider="google")
    server.script(
        "google.stream",
        as_sse(
            reply(
                [weather("w1")], {"promptTokenCount": 10, "candidatesTokenCount": 3, "thoughtsTokenCount": 2}
            )
        ),
        as_sse(
            reply([{"text": "Sun"}], {"promptTokenCount": 20, "candidatesTokenCount": 1}, None),
            reply([{"text": "ny."}], {"promptTokenCount": 20, "candidatesTokenCount": 2}),
            # a usage-only chunk after the finish still belongs to that request
            {"usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 2}, "modelVersion": MODEL},
        ),
    )
    with ai_interaction(user_id="u"):
        stream = wrap_google_genai(client(server)).models.generate_content_stream(
            model=MODEL, contents="Weather in Paris?", config=types.GenerateContentConfig(tools=[get_weather])
        )
        chunks = list(stream)
    assert len(server.requests) == 2
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["tool_call_count"]) == (2, 1)
    if any(c.function_calls for c in chunks):
        assert (p["total_input_tokens"], p["total_output_tokens"], p["total_reasoning_tokens"]) == (30, 7, 2)
        assert p["total_cost_usd"] == pytest.approx((30 + 7 * 2) / 1e6)
    else:  # older SDKs don't stream the function-calling request: its usage is unknown, so unpriced
        assert (p["total_input_tokens"], p["total_output_tokens"]) == (20, 2)
        assert "total_cost_usd" not in p


def test_a_chat_does_not_count_earlier_tool_turns_again(analytics, server):
    server.script(
        "google.generate",
        as_json(reply([weather("w1")], {"promptTokenCount": 10, "candidatesTokenCount": 3})),
        as_json(reply([{"text": "Sunny."}], {"promptTokenCount": 20, "candidatesTokenCount": 2})),
        as_json(reply([{"text": "You are welcome."}], {"promptTokenCount": 30, "candidatesTokenCount": 4})),
    )
    chat = wrap_google_genai(client(server)).chats.create(
        model=MODEL, config=types.GenerateContentConfig(tools=[get_weather])
    )
    chat.send_message("Weather in Paris?")
    chat.send_message("Thanks")
    first, second = (e["properties"] for e in analytics.named("ai_response_received"))
    assert (first["llm_call_count"], first["tool_call_count"]) == (2, 1)
    assert (second["llm_call_count"], second["tool_call_count"], second["total_input_tokens"]) == (1, 0, 30)


def test_a_chat_stream_with_automatic_function_calling_sums_its_requests(analytics, server):
    server.script(
        "google.stream",
        as_sse(reply([weather("w1")], {"promptTokenCount": 10, "candidatesTokenCount": 3})),
        as_sse(reply([{"text": "Sunny."}], {"promptTokenCount": 20, "candidatesTokenCount": 2})),
    )
    chat = wrap_google_genai(client(server)).chats.create(
        model=MODEL, config=types.GenerateContentConfig(tools=[get_weather])
    )
    chunks = list(chat.send_message_stream("Weather in Paris?"))
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["tool_call_count"]) == (2, 1)
    # Older SDKs don't stream the function-calling request: then only the last one's usage is known.
    tokens = (30, 5) if any(c.function_calls for c in chunks) else (20, 2)
    assert (p["total_input_tokens"], p["total_output_tokens"]) == tokens


def test_a_function_response_error_key_is_a_failed_tool_call(analytics, server):
    rudderstack.ai.configure(tool_breakdown=True)
    server.script(
        "google.generate",
        as_json(reply([weather("w1")], {"promptTokenCount": 10, "candidatesTokenCount": 3})),
        as_json(reply([{"text": "Sorry."}], {"promptTokenCount": 20, "candidatesTokenCount": 2})),
    )
    google = wrap_google_genai(client(server))
    with ai_interaction(user_id="u"):
        chat = google.chats.create(model=MODEL)
        chat.send_message("Weather in Paris?")
        chat.send_message(
            [
                types.Part(
                    function_response=types.FunctionResponse(
                        id="w1", name="get_weather", response={"error": "down"}
                    )
                )
            ]
        )
    p = analytics.one("ai_response_received")["properties"]
    assert p["llm_call_count"] == 2
    assert p["tool_breakdown"] == [
        {"tool_name": "get_weather", "call_count": 1, "error_count": 1, "error_types": {"api_error": 1}}
    ]


@pytest.mark.parametrize("follow_up", ["answers", "429"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_a_tool_that_raises_is_a_failed_tool_call(analytics, server, asynchronous, stream, follow_up):
    rudderstack.ai.configure(tool_breakdown=True, event_rules={"tools": {"get_weather": "weather_checked"}})

    def get_weather(city: str) -> dict:
        """Weather for a city."""
        raise RuntimeError("down")

    usage = {"promptTokenCount": 10, "candidatesTokenCount": 3}
    encode = as_sse if stream else as_json
    last = encode(reply([{"text": "Sorry."}], usage)) if follow_up == "answers" else RATE_LIMITED
    server.script(
        "google.stream" if stream else "google.generate", encode(reply([weather("w1")], usage)), last
    )
    google = wrap_google_genai(client(server))
    models = google.aio.models if asynchronous else google.models
    config = types.GenerateContentConfig(tools=[get_weather])
    with ai_interaction(user_id="u"):
        try:
            if stream:
                chunks = models.generate_content_stream(model=MODEL, contents="Hi", config=config)
                if asynchronous:
                    async for _ in await chunks:
                        pass
                else:
                    list(chunks)
            else:
                result = models.generate_content(model=MODEL, contents="Hi", config=config)
                if asynchronous:
                    await result
        except errors.APIError:
            assert follow_up == "429"
    # google-genai sends the error back as the function response, without the call's ID.
    assert "error" in server.requests[-1]["contents"][-1]["parts"][0]["functionResponse"]["response"]
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["tool_call_count"]) == (2, 1)
    assert p["tool_breakdown"] == [
        {"tool_name": "get_weather", "call_count": 1, "error_count": 1, "error_types": {"api_error": 1}}
    ]
    assert [e["properties"]["tool_status"] for e in analytics.named("weather_checked")] == ["error"]


def test_streamed_partial_arguments_assemble_into_one_call(analytics, server):
    rudderstack.ai.configure(tool_breakdown=True)
    first = {
        "functionCall": {
            "name": "get_weather",
            "willContinue": True,
            "partialArgs": [{"jsonPath": "$.city", "stringValue": "Par", "willContinue": True}],
        }
    }
    rest = {"functionCall": {"partialArgs": [{"jsonPath": "$.city", "stringValue": "is"}]}}
    server.script(
        "google.stream",
        as_sse(
            reply([first], {"promptTokenCount": 4, "candidatesTokenCount": 1}, None),
            reply([rest], {"promptTokenCount": 4, "candidatesTokenCount": 2}),
        ),
    )
    with ai_interaction(user_id="u"):
        for _ in wrap_google_genai(client(server, vertexai=True)).models.generate_content_stream(
            model=MODEL, contents="Hi"
        ):
            pass
    p = analytics.one("ai_response_received")["properties"]
    assert p["tool_call_count"] == 1 and p["tool_breakdown"] == [
        {"tool_name": "get_weather", "call_count": 1}
    ]


def test_a_provider_error_is_recorded_and_reraised_unchanged(analytics, server):
    server.script(
        "google.generate",
        {"status": 429, "json": {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}}},
    )
    with pytest.raises(errors.ClientError):
        wrap_google_genai(client(server)).models.generate_content(model=MODEL, contents="Hi")
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "error" and p["error_type"] == "rate_limit"


async def test_async_client_generate_and_stream(analytics, server):
    server.script(
        "google.generate",
        as_json(reply([{"text": "Hi"}], {"promptTokenCount": 4, "candidatesTokenCount": 1})),
    )
    server.script(
        "google.stream",
        as_sse(
            reply(
                [{"text": "Hi"}], {"promptTokenCount": 6, "candidatesTokenCount": 2, "thoughtsTokenCount": 1}
            )
        ),
    )
    google = wrap_google_genai(client(server))
    async with ai_interaction(user_id="u"):
        await google.aio.models.generate_content(model=MODEL, contents="Hi")
        async for _ in await google.aio.models.generate_content_stream(model=MODEL, contents="Hi"):
            pass
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["total_input_tokens"], p["total_output_tokens"]) == (2, 10, 4)
    assert p["total_reasoning_tokens"] == 1


def test_embed_content_passes_through_untracked(analytics, server):
    with pytest.raises(errors.APIError):  # the mock has no embeddings route
        wrap_google_genai(client(server)).models.embed_content(model="gemini-embedding-001", contents="Hi")
    # google-genai 3.x calls v1, earlier releases v1beta.
    assert [r["_path"].split("/", 2)[2] for r in server.requests] == [
        "models/gemini-embedding-001:batchEmbedContents"
    ]
    assert analytics.events == []


def test_unwrap_returns_the_original_client(server):
    original = client(server)
    assert unwrap(wrap_google_genai(original)) is original


def test_a_stream_failing_after_its_usage_keeps_it_and_counts_every_request(analytics, server):
    rudderstack.ai.configure(emit_llm_calls=True)
    server.script(
        "google.stream",
        as_sse(
            reply(
                [weather("w1")], {"promptTokenCount": 10, "candidatesTokenCount": 3, "thoughtsTokenCount": 2}
            )
        ),
        {"status": 429, "json": {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}}},
    )
    chunks = []

    def read():
        stream = wrap_google_genai(client(server)).models.generate_content_stream(
            model=MODEL, contents="Weather in Paris?", config=types.GenerateContentConfig(tools=[get_weather])
        )
        for chunk in stream:
            chunks.append(chunk)

    with pytest.raises(errors.ClientError), ai_interaction(user_id="u"):
        read()
    p = analytics.one("ai_response_received")["properties"]
    assert (p["response_status"], p["error_type"]) == ("error", "rate_limit")
    if any(c.function_calls for c in chunks):  # older SDKs don't stream the function-calling request
        assert (p["llm_call_count"], p["total_input_tokens"], p["total_output_tokens"]) == (2, 10, 5)
        assert p["total_reasoning_tokens"] == 2


def test_a_tool_failing_during_automatic_function_calling_counts_no_extra_call(analytics, server):
    # The SDK runs tools before it yields the chunk that called them; an unknown name raises there.
    unknown = {"functionCall": {"id": "u1", "name": "not_a_tool", "args": {}}}
    server.script(
        "google.stream", as_sse(reply([unknown], {"promptTokenCount": 10, "candidatesTokenCount": 3}))
    )
    with pytest.raises(KeyError), ai_interaction(user_id="u"):
        list(
            wrap_google_genai(client(server)).models.generate_content_stream(
                model=MODEL, contents="Hi", config=types.GenerateContentConfig(tools=[get_weather])
            )
        )
    assert len(server.requests) == 1
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1


def test_only_a_failed_request_after_a_tool_call_counts_as_another_call(analytics):
    from google.genai import errors as genai_errors

    from rudderstack.ai.google_genai import _SENT, _GoogleStreamObserver, _Sent

    chunk = types.GenerateContentResponse.model_validate(
        reply([weather("w1")], {"promptTokenCount": 10, "candidatesTokenCount": 3})
    )
    user = {"role": "user", "parts": [{"text": "Hi"}]}
    result = {"role": "user", "parts": [{"functionResponse": {"name": "get_weather", "response": {}}}]}
    # An error after the tool call, before or after automatic function calling sends the next request.
    for requests in ([[user]], [[user], [user, {"role": "model", "parts": [weather("w1")]}, result]]):
        with ai_interaction(user_id="u") as interaction:
            observer = _GoogleStreamObserver(interaction, False, MODEL, "google")
            observer.details[_SENT] = sent = _Sent()
            for contents in requests:
                sent.sending({"contents": contents})
            observer.on_chunk(chunk)
            observer.finish("error", genai_errors.APIError(429, {}))
    counts = [
        (e["properties"]["llm_call_count"], e["properties"]["tool_call_count"])
        for e in analytics.named("ai_response_received")
    ]
    assert counts == [(1, 1), (2, 1)]


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "method", ["generate_content", "generate_content_stream", "send_message", "send_message_stream"]
)
@pytest.mark.parametrize(
    ("drop", "sent"),
    [
        ("abort", 2),  # a follow-up request gets no answer
        ("abort", 3),
        ("abort_body", 2),  # a follow-up answers, then drops before its first chunk
        ("abort_body", 3),
        ("429", 2),  # a follow-up is rate limited
        ("429", 3),
        ("abort_after", 1),  # the response that called the tool is cut off
    ],
)
async def test_a_dropped_connection_counts_every_request_sent(
    analytics, server, asynchronous, method, drop, sent
):
    # Real sockets: httpx or httpx2 (sync) and aiohttp or httpx (async), whichever the installed SDK uses.
    stream = method.endswith("_stream")
    route = "google.stream" if stream else "google.generate"
    usage = {"promptTokenCount": 10, "candidatesTokenCount": 3}
    if drop == "abort_after":
        body = (
            as_sse(reply([weather("w1")], usage))["sse"]
            if stream
            else json.dumps(reply([weather("w1")], usage))
        )
        server.script(route, {"sse": body[: len(body) // 2], "abort_after": True})
    else:
        rounds = [(as_sse if stream else as_json)(reply([weather(f"w{i}")], usage)) for i in range(1, sent)]
        failed = {
            "abort": {"abort": True},
            "abort_body": {"sse": "", "abort_after": True},
            "429": RATE_LIMITED,
        }[drop]
        # aiohttp under google-genai 1.x resends a request that got no answer once, on a new connection.
        server.script(route, *rounds, failed, {"abort": True})
    # One attempt: the SDK would otherwise resend a request that got no answer, after a backoff.
    original = genai.Client(
        api_key="test-key", http_options={"base_url": server.url, "retry_options": {"attempts": 1}}
    )
    google = wrap_google_genai(original)
    target = google.aio if asynchronous else google
    config = types.GenerateContentConfig(tools=[get_weather])

    async def call():
        if method.startswith("send_message"):
            conversation = target.chats.create(model=MODEL, config=config)
            result = getattr(conversation, method)("Hi")
        else:
            result = getattr(target.models, method)(model=MODEL, contents="Hi", config=config)
        if asynchronous:
            result = await result
            if stream:
                async for _ in result:
                    pass
        elif stream:
            for _ in result:
                pass

    with ai_interaction(user_id="u"), pytest.raises(request_errors()):
        await call()
    assert sent <= len(server.requests) <= sent + (drop == "abort")
    if sent > 1:  # the failed request sent the earlier rounds' tool results
        assert json.dumps(server.requests[sent - 1]["contents"]).count("functionResponse") == sent - 1
    p = analytics.one("ai_response_received")["properties"]
    assert [b["error_count"] for b in p["usage_breakdown"]] == [1]  # only the last request failed
    if drop == "abort_after":
        assert p["llm_call_count"] == 1
    else:
        assert (p["llm_call_count"], p["tool_call_count"]) == (sent, sent - 1)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "other", ["count_tokens", "same model", "same model, longer prompt", "another model"]
)
@pytest.mark.parametrize("failure", ["429", "abort_body"])
async def test_a_tool_s_own_google_requests_do_not_count_as_calls(
    analytics, server, asynchronous, stream, other, failure
):
    route = "google.stream" if stream else "google.generate"
    usage = {"promptTokenCount": 10, "candidatesTokenCount": 3}
    failed = RATE_LIMITED if failure == "429" else {"sse": "", "abort_after": True}
    server.script(route, (as_sse if stream else as_json)(reply([weather("w1")], usage)))
    if other != "count_tokens":
        server.script("google.generate", as_json(reply([{"text": "Sunny"}], usage)))
    server.script(route, failed)
    original = genai.Client(
        api_key="test-key", http_options={"base_url": server.url, "retry_options": {"attempts": 1}}
    )
    # The tool forwards the outer call's prompt through the unwrapped client.
    prompt: object = "Hi"
    if other == "same model, longer prompt":
        prompt = [types.Content(role="user", parts=[types.Part(text="Hi")])] * 2
    if other == "count_tokens":
        request = functools.partial(original.models.count_tokens, model=MODEL, contents=prompt)
    else:
        model = "gemini-2.5-pro" if other == "another model" else MODEL
        request = functools.partial(original.models.generate_content, model=model, contents=prompt)

    def get_weather(city: str) -> dict:
        """Weather for a city."""
        request()  # a failure goes back to the model
        return {"tempC": 20}

    async def get_weather_async(city: str) -> dict:
        """Weather for a city."""
        await getattr(original.aio.models, request.func.__name__)(**request.keywords)
        return {"tempC": 20}

    google = wrap_google_genai(original)
    target = google.aio if asynchronous else google
    tool = get_weather_async if asynchronous else get_weather
    tool.__name__ = "get_weather"
    config = types.GenerateContentConfig(tools=[tool])

    async def call():
        if stream:
            result = target.models.generate_content_stream(model=MODEL, contents="Hi", config=config)
            if asynchronous:
                async for _ in await result:
                    pass
            else:
                list(result)
        else:
            result = target.models.generate_content(model=MODEL, contents="Hi", config=config)
            if asynchronous:
                await result

    with ai_interaction(user_id="u"), pytest.raises(request_errors()):
        await call()
    assert [r["_path"].rsplit("/", 1)[-1].split("?")[0] for r in server.requests] == [
        f"{MODEL}:{'streamGenerateContent' if stream else 'generateContent'}",
        "gemini-2.5-pro:generateContent"
        if other == "another model"
        else f"{MODEL}:{'countTokens' if other == 'count_tokens' else 'generateContent'}",
        f"{MODEL}:{'streamGenerateContent' if stream else 'generateContent'}",
    ]
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["tool_call_count"]) == (2, 1)
    assert [(b["model"], b["call_count"], b["error_count"]) for b in p["usage_breakdown"]] == [(MODEL, 2, 1)]


def test_a_tool_s_wrapped_call_counts_its_own_requests(analytics, server):
    usage = {"promptTokenCount": 10, "candidatesTokenCount": 3}
    # The outer call's first round, the tool's call (a round, then a 429), the outer call's last round.
    server.script("google.generate", as_json(reply([weather("w1")], usage)))
    asks_time = {"functionCall": {"name": "time", "args": {"city": "Paris"}, "id": "t1"}}
    server.script("google.generate", as_json(reply([asks_time], usage)), RATE_LIMITED)
    server.script("google.generate", as_json(reply([{"text": "Sunny"}], usage)))
    google = wrap_google_genai(client(server))

    def get_weather(city: str) -> dict:
        """Weather for a city."""
        google.models.generate_content(
            model=MODEL, contents="Hi", config=types.GenerateContentConfig(tools=[time])
        )
        return {"tempC": 20}

    def time(city: str) -> dict:
        """Time in a city."""
        return {"time": "noon"}

    config = types.GenerateContentConfig(tools=[get_weather])
    with ai_interaction(user_id="u"):
        google.models.generate_content(model=MODEL, contents="Hi", config=config)
    assert len(server.requests) == 4
    p = analytics.one("ai_response_received")["properties"]
    assert [(b["model"], b["call_count"], b["error_count"]) for b in p["usage_breakdown"]] == [(MODEL, 4, 1)]


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("chat", [False, True])
@pytest.mark.parametrize(
    ("error", "failing", "afc"),
    [
        ("ConnectError", "follow-up", True),  # the follow-up request fails
        ("ReadTimeout", "follow-up", True),
        ("ReadError", "follow-up body", True),  # the follow-up answers, then fails before its first chunk
        ("ReadError", "first body", True),  # reading the first response fails after its tool call
        ("ReadError", "first body", False),
    ],
)
async def test_an_httpx2_error_after_a_tool_call_counts_another_call_only_for_a_sent_request(
    analytics, asynchronous, chat, error, failing, afc
):
    httpx2 = pytest.importorskip("httpx2")
    if int(genai.__version__.split(".")[0]) < 3:
        pytest.skip("httpx2 transport support requires google-genai 3.x")

    requests = []
    sent = 1 if failing == "first body" else 2
    failure = getattr(httpx2, error)("transport failed")
    sse = as_sse(reply([weather("w1")], {"promptTokenCount": 10, "candidatesTokenCount": 3}))["sse"].encode()

    class Body(httpx2.SyncByteStream, httpx2.AsyncByteStream):
        """The first response's stream, then a read failure where ``failing`` says."""

        def __init__(self, first):
            self.first = first

        def __iter__(self):
            if self.first:
                yield sse
            if failing == ("first body" if self.first else "follow-up body"):
                raise failure

        async def __aiter__(self):
            for chunk in self:
                yield chunk

    def respond(request):
        requests.append(request)
        if len(requests) == 2 and failing == "follow-up":
            raise failure
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, stream=Body(first=len(requests) == 1)
        )

    transport = httpx2.MockTransport(respond)
    http_client = httpx2.Client(transport=transport)
    async_http_client = httpx2.AsyncClient(transport=transport)
    original = genai.Client(
        api_key="test-key",
        http_options=types.HttpOptions(
            httpx_client=http_client,
            httpx_async_client=async_http_client,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    google = wrap_google_genai(original)
    config = types.GenerateContentConfig(
        tools=[get_weather], automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=not afc)
    )
    target = google.aio if asynchronous else google
    chunks = []

    async def read():
        if chat:
            conversation = target.chats.create(model=MODEL, config=config)
            stream = conversation.send_message_stream("Weather in Paris?")
        else:
            stream = target.models.generate_content_stream(
                model=MODEL, contents="Weather in Paris?", config=config
            )
        if asynchronous:
            async for chunk in await stream:
                chunks.append(chunk)
        else:
            chunks.extend(stream)

    try:
        with ai_interaction(user_id="u"), pytest.raises(type(failure)) as caught:
            await read()
        assert caught.value is failure
    finally:
        await original.aio.aclose()
        original.close()
        await async_http_client.aclose()
        http_client.close()

    assert len(requests) == sent
    assert any(chunk.function_calls for chunk in chunks)
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["tool_call_count"]) == (sent, 1)
    assert (p["total_input_tokens"], p["total_output_tokens"]) == (10, 3)
    assert (p["response_status"], p["error_type"]) == (
        ("timeout", "timeout") if error == "ReadTimeout" else ("error", "api_error")
    )
