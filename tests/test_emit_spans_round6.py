"""Maintainer decisions D17-D24 and regressions for other SDK findings."""

from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import rudderstack.ai as ai
from rudderstack.ai._call_content import MAX_DEPTH, strip_binary
from rudderstack.ai._intercept import BaseStreamObserver, build_stream_helper_interceptor
from rudderstack.ai._span_otlp import any_value
from rudderstack.ai._version import __version__
from test_emit_spans import attrs, intercepted


@pytest.mark.parametrize("wrapper", [False, True])
def test_ended_context_uses_current_identity_and_client(
    analytics: Any, make_client: Any, wrapper: bool
) -> None:
    ai.configure(emit_spans=True)
    bob = make_client()
    alice = ai.start_interaction(user_id="alice", analytics=analytics.client)
    with alice.activate(), ai.span(name="alice", operation="invoke_agent") as parent:
        alice.end()
        with ai.ai_context(user_id="bob", analytics=bob.client, context={"tenant": "bob"}):
            if wrapper:
                intercepted(lambda **kwargs: {})(model="m")
            else:
                with ai.span(name="bob", operation="retrieval") as handle:
                    assert handle.interaction is None
                    assert handle.interaction_id is None
    event = bob.one("ai_otel_span")
    assert event["userId"] == "bob"
    assert event["context"]["tenant"] == "bob"
    assert event["properties"]["trace_id"] != parent.trace_id
    assert event["properties"]["parent_span_id"] is None
    assert attrs(event).get("rudderstack.interaction_id") != alice.id
    assert len(analytics.named("ai_otel_span")) == 1


@pytest.mark.parametrize("async_call", [False, True])
async def test_helper_entered_after_owner_ended_uses_current_context(
    analytics: Any, make_client: Any, async_call: bool
) -> None:
    ai.configure(emit_spans=True)
    bob = make_client()
    stream = SimpleNamespace()

    class Manager:
        def __enter__(self) -> Any:
            return stream

        def __exit__(self, *args: Any) -> None:
            pass

        async def __aenter__(self) -> Any:
            return stream

        async def __aexit__(self, *args: Any) -> None:
            pass

    alice = ai.start_interaction(user_id="alice")
    with alice.activate():
        helper = build_stream_helper_interceptor(
            provider="openai",
            integration="openai",
            analytics=None,
            make_observer=lambda i, e, m, s, k: BaseStreamObserver(i, e, m, "openai"),
        )(lambda **kwargs: Manager())(model="m")
        alice.end()
        with ai.ai_context(user_id="bob", analytics=bob.client):
            if async_call:
                async with helper as returned:
                    assert returned is stream
            else:
                with helper as returned:
                    assert returned is stream
    event = bob.one("ai_otel_span")
    assert event["userId"] == "bob"
    assert event["properties"]["status_code"] == "ok"
    assert attrs(event).get("rudderstack.interaction_id") != alice.id
    assert not analytics.named("ai_otel_span")


@pytest.mark.parametrize("drain", ["flush", "aflush", "shutdown", "ashutdown"])
@pytest.mark.parametrize("explicit", [False, True])
async def test_late_unread_stream_finishes_at_drain(analytics: Any, drain: str, explicit: bool) -> None:
    ai.configure(emit_spans=True)
    reads = []
    i = ai.start_interaction() if explicit else None

    async def chunks() -> Any:
        reads.append(True)
        yield "chunk"

    async def respond(**kwargs: Any) -> Any:
        if i is not None:
            i.end()
        return chunks()

    with i.activate() if i else contextlib.nullcontext():
        stream = await intercepted(respond)(model="m", stream=True)
    assert not analytics.named("ai_otel_span")
    for _ in range(2):
        result = getattr(ai, drain)()
        assert await result if asyncio.iscoroutine(result) else result
    event = analytics.one("ai_otel_span")
    assert event["properties"]["status_code"] == "error"
    assert "gen_ai.usage.input_tokens" not in attrs(event)
    assert reads == []
    await stream.aclose()
    assert len(analytics.named("ai_otel_span")) == 1


@pytest.mark.parametrize("explicit", [False, True])
async def test_blocked_decoder_cancellation_finishes_span(analytics: Any, explicit: bool) -> None:
    ai.configure(emit_spans=True)
    blocked = asyncio.Event()

    async def chunks() -> Any:
        blocked.set()
        await asyncio.Event().wait()
        yield "unreachable"

    async def work() -> None:
        with ai.ai_interaction() if explicit else contextlib.nullcontext():
            stream = intercepted(lambda **kwargs: chunks())(model="m", stream=True)
            await anext(stream)

    task = asyncio.create_task(work())
    await blocked.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    event = analytics.one("ai_otel_span")
    assert event["properties"]["status_code"] == "error"
    assert "gen_ai.usage.input_tokens" not in attrs(event)


@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.parametrize("failure", ["observer", "proxy", "no_raw", "on_stream"])
async def test_helper_setup_failure_finishes_span(
    analytics: Any, monkeypatch: Any, async_call: bool, failure: str
) -> None:
    from rudderstack.ai import _intercept

    ai.configure(emit_spans=True, on_error=lambda *args: None)
    raw = iter([])
    stream = SimpleNamespace() if failure == "no_raw" else SimpleNamespace(_raw_stream=raw)

    class Manager:
        def __enter__(self) -> Any:
            return stream

        def __exit__(self, *args: Any) -> None:
            pass

        async def __aenter__(self) -> Any:
            return stream

        async def __aexit__(self, *args: Any) -> None:
            pass

    def broken(*args: Any) -> Any:
        raise ValueError("observer setup")

    if failure == "on_stream":
        monkeypatch.setattr(BaseStreamObserver, "on_stream", broken)

    if failure == "proxy":
        monkeypatch.setattr(_intercept, "wrap_stream", broken)
    helper = build_stream_helper_interceptor(
        provider="openai",
        integration="openai",
        analytics=None,
        make_observer=broken
        if failure == "observer"
        else lambda i, e, m, s, k: BaseStreamObserver(i, e, m, "openai"),
    )(lambda **kwargs: Manager())
    with ai.ai_interaction():
        if async_call:
            async with helper(model="m") as returned:
                assert returned is stream
        else:
            with helper(model="m") as returned:
                assert returned is stream
        event = analytics.one("ai_otel_span")
        assert event["properties"]["status_code"] == ("ok" if failure == "no_raw" else "error")
        assert "gen_ai.usage.input_tokens" not in attrs(event)
        if failure in ("observer", "proxy"):
            assert stream._raw_stream is raw
    ai.flush()
    assert len(analytics.named("ai_otel_span")) == 1


def test_stream_observer_on_stream_failure_finishes_span(analytics: Any, monkeypatch: Any) -> None:
    ai.configure(emit_spans=True, on_error=lambda *args: None)

    def broken(*args: Any) -> Any:
        raise ValueError("stream setup")

    monkeypatch.setattr(BaseStreamObserver, "on_stream", broken)
    with ai.ai_interaction():
        stream = intercepted(lambda **kwargs: iter([]))(model="m", stream=True)
        assert analytics.one("ai_otel_span")["properties"]["status_code"] == "error"
        assert list(stream) == []
    ai.flush()
    assert len(analytics.named("ai_otel_span")) == 1


@pytest.mark.parametrize("failure", ["content", "missing_stream", "null_stream", "observer"])
def test_bedrock_extraction_failure_preserves_response(
    analytics: Any, monkeypatch: Any, failure: str
) -> None:
    from rudderstack.ai import bedrock

    ai.configure(emit_spans=True, on_error=lambda *args: None)
    response: Any = {
        "output": {"message": {"content": [{"text": 123}]}},
        "usage": {"inputTokens": 2},
    }
    if failure == "missing_stream":
        response = {}
    elif failure == "null_stream":
        response = {"stream": None}
    elif failure == "observer":
        response = {"stream": iter([])}

        def broken(*args: Any) -> Any:
            raise ValueError("observer setup")

        monkeypatch.setattr(bedrock, "_ConverseStreamObserver", broken)
    client = bedrock.wrap_bedrock(
        SimpleNamespace(converse=lambda **kwargs: response, converse_stream=lambda **kwargs: response)
    )
    with ai.ai_interaction():
        returned = (client.converse if failure == "content" else client.converse_stream)(modelId="m")
        assert returned is response
        assert analytics.one("ai_otel_span")["properties"]["status_code"] == "error"
    ai.flush()
    assert len(analytics.named("ai_otel_span")) == 1


@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("value", [1.0, 1e20, 1.5, 2**63 - 1, -(2**63), 2**63, -(2**63) - 1])
def test_otlp_number_type_and_protobuf_round_trip(analytics: Any, emit_spans: bool, value: Any) -> None:
    pytest.importorskip("opentelemetry.proto.common.v1.common_pb2")
    from google.protobuf.json_format import MessageToDict, ParseDict
    from opentelemetry.proto.common.v1.common_pb2 import AnyValue

    ai.configure(emit_spans=emit_spans)
    expected = (
        {"intValue": str(value)}
        if isinstance(value, int) and -(2**63) <= value < 2**63
        else {"doubleValue": float(value)}
    )
    encoded = any_value(value)
    assert encoded == expected
    parsed = ParseDict(json.loads(json.dumps(encoded)), AnyValue())
    restored = AnyValue.FromString(parsed.SerializeToString())
    assert MessageToDict(restored) == expected


@pytest.mark.parametrize("value", [10**1000, -(10**1000)])
def test_otlp_huge_integer_uses_double(value: int) -> None:
    assert any_value(value) == {"doubleValue": "Infinity" if value > 0 else "-Infinity"}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
async def test_google_chat_double_wrap_one_span(
    analytics: Any, server: Any, stream: bool, async_call: bool, explicit: bool
) -> None:
    from rudderstack.ai.google_genai import wrap_google_genai
    from test_google_genai import MODEL, as_json, as_sse, client, reply

    ai.configure(emit_spans=True, emit_llm_calls=True)
    body = reply([{"text": "Hi"}], {"promptTokenCount": 3, "candidatesTokenCount": 1})
    server.script("google.stream" if stream else "google.generate", as_sse(body) if stream else as_json(body))
    wrapped = wrap_google_genai(wrap_google_genai(client(server)))
    chat = (wrapped.aio if async_call else wrapped).chats.create(model=MODEL)
    with ai.ai_interaction() if explicit else contextlib.nullcontext():
        result = (chat.send_message_stream if stream else chat.send_message)("hello")
        if async_call:
            result = await result
        if stream:
            if async_call:
                async for _ in result:
                    pass
            else:
                list(result)
    assert len(analytics.named("ai_otel_span")) == 1
    assert len(analytics.named("ai_llm_response_received")) == 1


@pytest.mark.parametrize("emit_spans", [False, True])
def test_object_attribute_chain_is_bounded(analytics: Any, emit_spans: bool) -> None:
    ai.configure(emit_spans=emit_spans)
    value: Any = "leaf"
    for _ in range(100):
        value = SimpleNamespace(child=value)
    normal = strip_binary(value)
    hops = 0
    while "child" in normal:
        normal = normal["child"]
        hops += 1
    assert normal == {}
    assert hops == MAX_DEPTH - 1


def test_docs_define_sdk_event_budget_and_pending_completion() -> None:
    docs = (Path(__file__).parents[1] / "docs/tracing.md").read_text()
    assert "event the SDK builds" in docs
    assert "analytics client may add" in docs
    assert "every still-pending wrapper span" in docs
    assert "whole event" not in docs


@pytest.mark.parametrize("path", ["unmapped", "observer", "bedrock", "helper"])
def test_spans_off_completion_bytes_match_main(analytics: Any, monkeypatch: Any, path: str) -> None:
    from rudderstack.ai import _core
    from rudderstack.ai._intercept import build_interceptor
    from rudderstack.ai.bedrock import wrap_bedrock

    messages: list[Any] = []
    client = SimpleNamespace(track=lambda **kwargs: messages.append(kwargs), flush=lambda: None)
    ai.configure(analytics=client, emit_spans=False, on_error=lambda *args: None)
    monkeypatch.setattr(_core, "_new_id", lambda: "fixed")
    monkeypatch.setattr(_core.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(_core.time, "time_ns", lambda: 100_000_000_000)
    response = object()

    def broken(*args: Any) -> Any:
        raise ValueError("observer setup")

    if path == "bedrock":
        result = wrap_bedrock(SimpleNamespace(converse_stream=lambda **kwargs: response)).converse_stream()
    elif path == "helper":
        manager = contextlib.nullcontext(SimpleNamespace(_raw_stream=response))
        wrapped = build_stream_helper_interceptor(
            provider="openai", integration="openai", analytics=None, make_observer=broken
        )(lambda **kwargs: manager)
        with wrapped() as result:
            assert result._raw_stream is response
        result = response
    else:
        wrapped = build_interceptor(
            provider="openai",
            integration="openai",
            analytics=None,
            on_response=lambda *args: None,
            make_observer=broken,
        )(lambda **kwargs: response)
        result = wrapped(stream=path == "observer")
    assert result is response
    # Pinned from origin/main (2c8a841): Python emits an empty answer only for the
    # non-streaming unmapped response, unlike the Go HTTP 204 path in G9.
    expected = []
    if path == "unmapped":
        expected = [
            {
                "user_id": None,
                "anonymous_id": "ai_system",
                "event": "ai_response_received",
                "properties": {
                    "conversation_id": "fixed",
                    "interaction_id": "fixed",
                    "response_status": "success",
                    "trigger": "system",
                    "latency_ms": 0,
                    "llm_call_count": 0,
                    "tool_call_count": 0,
                    "total_input_tokens": 0,
                    "total_output_tokens": 0,
                    "total_tokens": 0,
                    "total_cached_input_tokens": 0,
                    "total_cache_write_tokens": 0,
                },
                "context": {
                    "wrapperLibrary": {
                        "name": "rudderstack-ai",
                        "version": __version__,
                        "integration": "openai",
                        "specVersion": "0.4.0",
                    }
                },
            }
        ]
    assert json.dumps(messages, sort_keys=True).encode() == json.dumps(expected, sort_keys=True).encode()
    assert ai.flush()
    assert json.dumps(messages, sort_keys=True).encode() == json.dumps(expected, sort_keys=True).encode()


def test_spans_off_null_bedrock_stream_keeps_main_completion(analytics: Any) -> None:
    from rudderstack.ai.bedrock import wrap_bedrock

    ai.configure(emit_spans=False)
    response = {"stream": None}
    client = wrap_bedrock(SimpleNamespace(converse_stream=lambda **kwargs: response))
    result = client.converse_stream(modelId="m")
    with pytest.raises(TypeError):
        list(result["stream"])
    event = analytics.one("ai_response_received")
    assert event["properties"]["response_status"] == "error"
    assert event["properties"]["llm_call_count"] == 1
    assert event["properties"]["error_type"] == "api_error"
    assert not analytics.named("ai_otel_span")


def test_spans_off_already_recorded_error_does_not_add_answer(analytics: Any) -> None:
    from rudderstack.ai._core import mark_recorded

    ai.configure(emit_spans=False)
    error = RuntimeError("already recorded by inner wrapper")
    mark_recorded(error)

    def provider(**kwargs: Any) -> Any:
        raise error

    with pytest.raises(RuntimeError) as caught:
        intercepted(provider)(model="m")
    assert caught.value is error
    assert analytics.events == []
    assert ai.flush()
    assert analytics.events == []
