"""Real provider lifecycle exercises for the shared serializer fixture."""

import pytest
from pydantic import BaseModel

from rudderstack.ai import configure, start_interaction


async def exercise_agents_callback_identity_and_exception(analytics):
    from types import SimpleNamespace

    from rudderstack.ai.openai_agents import RudderStackRunHooks

    configure(capture_content=True, emit_llm_calls=True)
    context = SimpleNamespace(tool_call_id="t", tool_name="lookup", tool_arguments='{"n": 1}')
    agent, tool = (SimpleNamespace(name="agent"), SimpleNamespace(name="lookup"))
    expected = ValueError("application error")
    seen = []

    class Hooks:
        async def on_tool_start(self, *args):
            seen.append(args)
            raise expected

    i = start_interaction(user_id="u", emit_prompt=False)
    hooks = RudderStackRunHooks(i, hooks=Hooks())
    with i.activate():
        with pytest.raises(ValueError, match="application error") as caught:
            await hooks.on_tool_start(context, agent, tool)
    i.end()
    assert caught.value is expected
    assert seen == [(context, agent, tool)]
    assert all((actual is original for actual, original in zip(seen[0], (context, agent, tool), strict=True)))
    return [actual is original for actual, original in zip(seen[0], (context, agent, tool), strict=True)]


def exercise_real_stream_cancel_with_tracing_twin(analytics, provider, spans):
    import httpx

    if provider == "anthropic":
        import httpx2 as httpx
    pytest.importorskip("opentelemetry.sdk", reason="needs the tracing extra")
    from opentelemetry.sdk.trace import TracerProvider

    from rudderstack.ai.tracing import create_span_processor

    configure(capture_content=True, emit_llm_calls=True, emit_spans=spans, credits=lambda _: 7)
    tracing = TracerProvider()
    tracing.add_span_processor(create_span_processor(processor="simple", product_events=True))
    tracer = tracing.get_tracer("provider-stream-instrumentation")
    twins = []
    bodies = []

    class Body(httpx.SyncByteStream):
        def __init__(self, payload, span):
            self.payload, self.span, self.closed = (payload, span, False)

        def __iter__(self):
            yield self.payload.encode()

        def close(self):
            if not self.closed:
                self.closed = True
                self.span.set_attributes({"gen_ai.usage.input_tokens": 10, "gen_ai.usage.output_tokens": 2})
                self.span.end()

    def respond(request):
        span = tracer.start_span(
            "chat",
            attributes={
                "gen_ai.operation.name": "chat",
                "gen_ai.provider.name": api_provider,
                "gen_ai.request.model": model,
            },
        )
        twins.append(span)
        body = Body(payload, span)
        bodies.append(body)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body)

    if provider.startswith("openai"):
        from openai import OpenAI

        from rudderstack.ai.openai import wrap_openai
        from test_openai import RESPONSES_RESPONSE, responses_sse, sse, stream_chunks

        api_provider, model = ("openai", "gpt-4o-mini" if provider == "openai-chat" else "gpt-4.1")
        payload = sse(stream_chunks()) if provider == "openai-chat" else responses_sse(RESPONSES_RESPONSE)
        raw = OpenAI(
            api_key="test", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(respond))
        )
        client = wrap_openai(raw)
        make = (
            (lambda: client.chat.completions.create(model=model, messages=[], stream=True))
            if provider == "openai-chat"
            else lambda: client.responses.create(model=model, input="hi", stream=True)
        )
    elif provider == "anthropic":
        from anthropic import Anthropic

        from rudderstack.ai.anthropic import wrap_anthropic
        from test_anthropic import sse_events

        api_provider, model = ("anthropic", "claude-haiku-4-5")
        payload = sse_events()
        raw = Anthropic(
            api_key="test", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(respond))
        )
        client = wrap_anthropic(raw)

        def make():
            return client.messages.create(
                model=model, max_tokens=30, messages=[{"role": "user", "content": "hi"}], stream=True
            )
    elif provider == "bedrock":
        from rudderstack.ai.bedrock import wrap_bedrock
        from test_bedrock import MODEL, STREAM, USER, EventStream, FakeBedrock

        api_provider, model = "aws.bedrock", MODEL

        class TracedEvents(EventStream):
            def close(self):
                super().close()
                if self.span.end_time is None:
                    self.span.set_attributes(
                        {"gen_ai.usage.input_tokens": 10, "gen_ai.usage.output_tokens": 2}
                    )
                    self.span.end()

        class Provider(FakeBedrock):
            def converse_stream(self, **kwargs):
                self.stream = TracedEvents(STREAM)
                self.stream.span = tracer.start_span(
                    "chat",
                    attributes={
                        "gen_ai.operation.name": "chat",
                        "gen_ai.provider.name": api_provider,
                        "gen_ai.request.model": model,
                    },
                )
                twins.append(self.stream.span)
                return super().converse_stream(**kwargs)

            def close(self):
                pass

        raw = Provider()
        client = wrap_bedrock(raw)

        def make():
            return client.converse_stream(modelId=model, messages=USER)["stream"]
    else:
        from google import genai
        from google.genai import types

        from rudderstack.ai.google_genai import wrap_google_genai
        from test_google_genai import as_sse, reply

        api_provider, model = ("gcp.gemini", "gemini-2.5-flash")
        chunk = reply([{"text": "partial"}], {"promptTokenCount": 10, "candidatesTokenCount": 2}, finish=None)
        payload = as_sse(chunk, chunk)["sse"]
        raw = genai.Client(
            api_key="test",
            http_options=types.HttpOptions(httpx_client=httpx.Client(transport=httpx.MockTransport(respond))),
        )
        client = wrap_google_genai(raw)

        def make():
            return client.models.generate_content_stream(model=model, contents="hi")

    i = start_interaction(user_id="u", emit_prompt=False)
    try:
        with i.activate():
            stream = make()
            iterator = iter(stream)
            next(iterator)
            stream.close()
            # The tracing twin reports when its stream scope closes; Google leaves the externally
            # supplied HTTP client's response open, so close that scope explicitly in this fixture.
            for body in bodies:
                body.close()
        i.end()
    finally:
        raw.close()
        tracing.shutdown()
    calls = analytics.named("ai_llm_response_received")
    response = analytics.one("ai_response_received")["properties"]
    print(
        f"cancel {provider} spans={spans}: call_events={len(calls)} count={response['llm_call_count']} "
        f"status={response['response_status']} credits={response.get('total_credits')}"
    )
    assert twins and all(span.end_time is not None for span in twins)
    assert len(calls) == response["llm_call_count"] == 1
    assert response["response_status"] == "cancelled"
    assert response["error_type"] == calls[0]["properties"]["error_type"] == "cancelled"
    assert "total_credits" not in response and "credits" not in calls[0]["properties"]


async def exercise_late_real_openai_completion(analytics, typed_control):
    import asyncio

    import httpx
    from openai import AsyncOpenAI

    from rudderstack.ai.openai import wrap_openai
    from test_emit_spans import attrs

    class Choice(BaseModel):
        type: str = "function"
        function: dict[str, str] = {"name": "answer"}

    entered, release = (asyncio.Event(), asyncio.Event())

    async def respond(request):
        entered.set()
        await release.wait()
        return httpx.Response(
            200,
            json={
                "id": "late",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "DELIVERED-ANSWER"},
                    }
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            },
        )

    configure(capture_content=True, emit_spans=True, emit_llm_calls=True)
    client = wrap_openai(
        AsyncOpenAI(
            api_key="test",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        )
    )
    i = start_interaction(user_id="u", emit_prompt=False)
    try:
        with i.activate():
            task = asyncio.create_task(
                client.chat.completions.create(
                    model="gpt-4o",
                    messages=[{"role": "user", "content": "hello"}],
                    tool_choice=Choice()
                    if typed_control
                    else {"type": "function", "function": {"name": "answer"}},
                    tools=[
                        {"type": "function", "function": {"name": "answer", "parameters": {"type": "object"}}}
                    ],
                )
            )
        await entered.wait()
        i.end()
        release.set()
        result = await task
        actual = attrs(analytics.one("ai_otel_span"))
        assert (
            result.text if hasattr(result, "text") else result.choices[0].message.content
        ) == "DELIVERED-ANSWER"
        assert actual["gen_ai.output.messages"][0]["parts"][0]["content"] == "DELIVERED-ANSWER"
        assert actual["gen_ai.response.id"] == "late"
        assert actual["gen_ai.response.finish_reasons"] == ["stop"]
        assert actual["gen_ai.usage.input_tokens"] == 3
        assert actual["gen_ai.usage.output_tokens"] == 2
    finally:
        await client.close()


async def exercise_late_real_google_completion(analytics):
    import asyncio

    import httpx
    from google import genai
    from google.genai import types

    from rudderstack.ai.google_genai import wrap_google_genai
    from test_emit_spans import attrs

    entered, release = (asyncio.Event(), asyncio.Event())

    async def respond(request):
        entered.set()
        await release.wait()
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": "DELIVERED-ANSWER"}]},
                        "index": 0,
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2, "totalTokenCount": 5},
                "modelVersion": "gemini-2.5-flash",
                "responseId": "late",
            },
        )

    configure(capture_content=True, emit_spans=True, emit_llm_calls=True)
    raw = genai.Client(
        api_key="test",
        http_options=types.HttpOptions(
            httpx_async_client=httpx.AsyncClient(transport=httpx.MockTransport(respond))
        ),
    )
    client = wrap_google_genai(raw)
    i = start_interaction(user_id="u", emit_prompt=False)
    try:
        with i.activate():
            task = asyncio.create_task(
                client.aio.models.generate_content(
                    model="gemini-2.5-flash",
                    contents="hello",
                    config=types.GenerateContentConfig(temperature=0.1),
                )
            )
        await entered.wait()
        i.end()
        release.set()
        result = await task
        actual = attrs(analytics.one("ai_otel_span"))
        assert (
            result.text if hasattr(result, "text") else result.choices[0].message.content
        ) == "DELIVERED-ANSWER"
        assert actual["gen_ai.output.messages"][0]["parts"][0]["content"] == "DELIVERED-ANSWER"
        assert actual["gen_ai.response.id"] == "late"
        assert actual["gen_ai.response.finish_reasons"] == ["stop"]
        assert actual["gen_ai.usage.input_tokens"] == 3
        assert actual["gen_ai.usage.output_tokens"] == 2
    finally:
        await raw.aio.aclose()
        raw.close()


def exercise_late_real_sync_completion(analytics, provider, typed_control=True):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import httpx
    from google import genai
    from google.genai import types
    from openai import OpenAI

    from rudderstack.ai.google_genai import wrap_google_genai
    from rudderstack.ai.openai import wrap_openai
    from test_emit_spans import attrs
    from test_google_genai import reply

    entered, release = threading.Event(), threading.Event()
    answer = "DELIVERED-ANSWER"

    def respond(request):
        entered.set()
        assert release.wait(5)
        payload = (
            reply([{"text": answer}], {"promptTokenCount": 3, "candidatesTokenCount": 2})
            if provider == "google"
            else {
                "id": "late",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o",
                "choices": [
                    {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": answer}}
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            }
        )
        if provider == "google":
            payload["responseId"] = "late"
        return httpx.Response(200, json=payload)

    configure(capture_content=True, emit_spans=True, emit_llm_calls=True)
    transport = httpx.Client(transport=httpx.MockTransport(respond))
    if provider == "google":
        raw = genai.Client(api_key="test", http_options=types.HttpOptions(httpx_client=transport))
        client = wrap_google_genai(raw)
    else:
        raw = OpenAI(api_key="test", max_retries=0, http_client=transport)
        client = wrap_openai(raw)
    interaction = start_interaction(user_id="u", emit_prompt=False)

    class Choice(BaseModel):
        type: str = "function"
        function: dict[str, str] = {"name": "answer"}

    def call():
        with interaction.activate():
            if provider == "google":
                return client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents="hi",
                    config=types.GenerateContentConfig(temperature=0.1),
                ).text
            result = client.chat.completions.create(
                model="gpt-4o",
                messages=[],
                tool_choice=Choice()
                if typed_control
                else {"type": "function", "function": {"name": "answer"}},
            )
            return result.choices[0].message.content

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(call)
            try:
                assert entered.wait(5)
                interaction.end()
            finally:
                release.set()
            assert task.result(timeout=5) == answer
    finally:
        raw.close()
    attributes = attrs(analytics.one("ai_otel_span"))
    assert attributes["gen_ai.output.messages"][0]["parts"][0]["content"] == answer
    assert attributes["gen_ai.response.id"] == "late"
    assert attributes["gen_ai.response.finish_reasons"] == ["stop"]
    assert attributes["gen_ai.usage.input_tokens"] == 3
    assert attributes["gen_ai.usage.output_tokens"] == 2
