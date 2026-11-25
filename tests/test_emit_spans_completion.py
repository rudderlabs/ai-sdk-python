"""Span completion preserves terminal outcomes, privacy and flush ordering."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

import rudderstack.ai as ai
from rudderstack.ai import _span
from rudderstack.ai._proxy import SyncStreamProxy
from rudderstack.ai.google_genai import _GoogleStreamObserver, wrap_google_genai
from rudderstack.ai.openai import wrap_openai
from test_emit_spans import attrs, intercepted


@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.parametrize("manager", [False, True])
async def test_raw_failure_never_captures_content(analytics: Any, async_call: bool, manager: bool) -> None:
    ai.configure(emit_spans=True, capture_content=True)
    error = ValueError("private response")

    def fail(**kwargs: Any) -> Any:
        raise error

    async def afail(**kwargs: Any) -> Any:
        fail(**kwargs)

    class Manager:
        def __enter__(self) -> Any:
            return fail()

        def __exit__(self, *args: Any) -> None:
            pass

        async def __aenter__(self) -> Any:
            return await afail()

        async def __aexit__(self, *args: Any) -> None:
            pass

    original = (lambda **kwargs: Manager()) if manager else afail if async_call else fail
    raw = SimpleNamespace(create=original)
    resource = SimpleNamespace(with_raw_response=raw, with_streaming_response=raw)
    client = wrap_openai(SimpleNamespace(chat=SimpleNamespace(completions=resource)))
    endpoint = client.chat.completions
    with pytest.raises(ValueError, match="private response"):  # noqa: PT012 - sync/async managers
        request = {"model": "m", "messages": [{"role": "user", "content": "private request"}]}
        if manager:
            result = endpoint.with_streaming_response.create(**request)
            if async_call:
                async with result:
                    pass
            else:
                with result:
                    pass
        else:
            result = endpoint.with_raw_response.create(**request)
            if async_call:
                await result
    event = analytics.one("ai_otel_span")
    assert event["properties"]["status_code"] == "error"
    assert "private" not in json.dumps(event, default=str)
    assert not _span._pending_wrappers


def google_observer(owner: Any) -> Any:
    observer = _GoogleStreamObserver(owner, False, "m", "gcp.gemini")
    observer.details["wrapper_span"] = _span.begin_wrapper(
        owner, time.time_ns(), provider="gcp.gemini", model="m"
    )
    return observer


def test_google_afc_tool_stop_is_not_final(analytics: Any) -> None:
    ai.configure(emit_spans=True)
    with ai.ai_interaction() as owner:
        observer = google_observer(owner)
        observer.on_chunk(
            {
                "candidates": [
                    {
                        "finish_reason": "STOP",
                        "content": {"parts": [{"function_call": {"name": "tool", "args": {}}}]},
                    }
                ]
            }
        )
        SyncStreamProxy(iter([]), observer, owner).close()
    event = analytics.one("ai_otel_span")
    assert event["properties"]["status_code"] == "error"
    assert owner._calls[0].error_type == "cancelled"


def test_google_exhaustion_without_terminal_is_incomplete(analytics: Any) -> None:
    ai.configure(emit_spans=True)
    with ai.ai_interaction() as owner:
        observer = google_observer(owner)
        list(SyncStreamProxy(iter([{"usage_metadata": {"prompt_token_count": 7}}]), observer, owner))
    assert analytics.one("ai_otel_span")["properties"]["status_code"] == "error"


@pytest.mark.parametrize("disabled", [False, True])
def test_google_function_stop_without_afc_is_final(analytics: Any, disabled: bool) -> None:
    ai.configure(emit_spans=True)
    chunk = {
        "candidates": [
            {
                "finish_reason": "STOP",
                "content": {"parts": [{"function_call": {"name": "tool", "args": {}}}]},
            }
        ]
    }
    raw = SimpleNamespace(models=SimpleNamespace(generate_content_stream=lambda **kwargs: iter([chunk])))
    config = {
        "tools": [lambda: None] if disabled else [{"function_declarations": [{"name": "tool"}]}],
        "automatic_function_calling": {"disable": disabled},
    }
    with ai.ai_interaction():
        stream = wrap_google_genai(raw).models.generate_content_stream(model="m", config=config)
        next(stream)
        stream.close()
    assert analytics.one("ai_otel_span")["properties"]["status_code"] == "ok"


def test_malformed_terminal_finishes_once(analytics: Any) -> None:
    ai.configure(emit_spans=True)

    class Malformed(dict):
        def __iter__(self) -> Any:
            raise ValueError("malformed output")

    chunk = {"type": "response.completed", "response": {"model": "m", "output": Malformed(bad=None)}}
    resource = SimpleNamespace(create=lambda **kwargs: iter([chunk]))
    stream = wrap_openai(SimpleNamespace(responses=resource)).responses.create(model="m", stream=True)
    list(stream)
    stream.close()
    assert ai.flush()
    assert analytics.one("ai_otel_span")["properties"]["status_code"] == "error"
    assert not _span._pending_wrappers


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("async_flush", [False, True])
async def test_flush_waits_for_terminal_reporting(analytics: Any, streamed: bool, async_flush: bool) -> None:
    entered, release = threading.Event(), threading.Event()
    failures = []

    def credits(call: Any) -> float:
        entered.set()
        assert release.wait(5)
        return 1.0

    ai.configure(emit_spans=True, emit_llm_calls=True, credits=credits)
    owner = ai.start_interaction()
    resource = SimpleNamespace(
        create=lambda **kwargs: iter(
            [
                {
                    "choices": [{"index": 0, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 7, "completion_tokens": 3},
                }
            ]
        )
    )
    with owner.activate():
        stream = (
            wrap_openai(SimpleNamespace(chat=SimpleNamespace(completions=resource))).chat.completions.create(
                model="m", stream=True
            )
            if streamed
            else None
        )

    def complete() -> None:
        try:
            with owner.activate():
                if streamed:
                    list(stream)
                else:
                    intercepted(lambda **kwargs: {"input_tokens": 7})(model="m")
        except BaseException as exc:
            failures.append(exc)

    thread = threading.Thread(target=complete)
    thread.start()
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        if async_flush:
            result = await ai.aflush(timeout=0.02)
        else:
            result = await asyncio.to_thread(ai.flush, timeout=0.02)
        assert result is False
        assert not analytics.named("ai_otel_span")
    finally:
        release.set()
        await asyncio.to_thread(thread.join, 5)
    assert not thread.is_alive()
    assert not failures
    assert await ai.aflush()
    event = analytics.one("ai_otel_span")
    assert event["properties"]["status_code"] == "ok"
    assert attrs(event)["gen_ai.usage.input_tokens"] == 7
    assert len(analytics.named("ai_llm_response_received")) == 1
    assert len(owner._calls) == 1
    owner.end()


def test_span_end_guard_is_set_after_send(analytics: Any, monkeypatch: Any) -> None:
    ai.configure(emit_spans=True)
    observed = []
    send = _span._send

    def inspect(handle: Any, *args: Any) -> None:
        observed.append((handle.ended, handle.span_id in _span._pending_wrappers))
        send(handle, *args)

    monkeypatch.setattr(_span, "_send", inspect)
    intercepted(lambda **kwargs: {"input_tokens": 7})(model="m")
    assert observed == [(False, True)]
    assert not _span._pending_wrappers
