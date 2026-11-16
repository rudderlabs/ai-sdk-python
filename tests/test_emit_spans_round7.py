"""Maintainer decisions D25-D32: invocation lifetime and compatibility."""

from __future__ import annotations

import asyncio
import gc
import importlib.util
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import rudderstack.ai as ai
from rudderstack.ai._intercept import BaseStreamObserver, build_interceptor, build_stream_helper_interceptor
from rudderstack.ai._version import __version__
from test_emit_spans import attrs, intercepted


@pytest.mark.parametrize("async_call", [False, True])
async def test_helper_captures_owner_policy_and_parent_at_entry(
    analytics: Any, make_client: Any, async_call: bool
) -> None:
    ai.configure(emit_spans=True, capture_content=True)
    bob_client = make_client()
    alice = ai.start_interaction(user_id="alice", analytics=analytics.client)
    bob = ai.start_interaction(user_id="bob", analytics=bob_client.client, capture_content=False)
    seen = []

    class Manager:
        def __enter__(self) -> Any:
            return SimpleNamespace(_raw_stream=iter([]))

        def __exit__(self, *args: Any) -> None:
            pass

        async def __aenter__(self) -> Any:
            return self.__enter__()

        async def __aexit__(self, *args: Any) -> None:
            pass

    with alice.activate(), ai.span(name="alice", operation="invoke_agent"):
        helper = build_stream_helper_interceptor(
            provider="openai",
            integration="openai",
            analytics=None,
            make_observer=lambda i, e, m, s, k: BaseStreamObserver(i, e, m, "openai"),
            on_request=lambda i, k: seen.append(i),
        )(lambda **kwargs: Manager())(model="m", messages=[{"role": "user", "content": "secret"}])
    with bob.activate(), ai.span(name="bob", operation="invoke_agent") as parent:
        if async_call:
            async with helper as stream:
                list(stream._raw_stream)
        else:
            with helper as stream:
                list(stream._raw_stream)
    alice.end()
    bob.end()
    ai.flush()
    spans = [e for e in bob_client.named("ai_otel_span") if attrs(e)["rudderstack.span_source"] == "wrapper"]
    assert len(spans) == 1
    event = spans[0]
    assert event["userId"] == "bob"
    assert event["properties"]["parent_span_id"] == parent.span_id
    assert event["properties"]["trace_id"] == parent.trace_id
    assert "gen_ai.input.messages" not in attrs(event)
    assert seen == [bob]
    assert len(analytics.named("ai_otel_span")) == 1


@pytest.mark.parametrize("end_at", ["request_callback", "provider"])
@pytest.mark.parametrize("failed", [False, True])
def test_owner_ending_during_invocation_keeps_real_outcome(analytics: Any, end_at: str, failed: bool) -> None:
    ai.configure(emit_spans=True)
    owner = ai.start_interaction(user_id="alice")

    def respond(**kwargs: Any) -> Any:
        if end_at == "provider":
            owner.end()
        if failed:
            raise ValueError("provider failure")
        return {"input_tokens": 7, "output_tokens": 3}

    call = build_interceptor(
        provider="openai",
        integration="openai",
        analytics=None,
        on_request=lambda i, k: i.end() if end_at == "request_callback" else None,
        on_response=lambda i, r, m, t, k: i.record_call(provider="openai", model=m, **r),
        make_observer=lambda i, e, m, s, k: BaseStreamObserver(i, e, m, "openai"),
    )(respond)
    with owner.activate():
        if failed:
            with pytest.raises(ValueError, match="provider failure"):
                call(model="m")
        else:
            call(model="m")
    event = analytics.one("ai_otel_span")
    assert attrs(event)["rudderstack.interaction_id"] == owner.id
    assert event["userId"] == "alice"
    assert event["properties"]["status_code"] == ("error" if failed else "ok")
    if not failed:
        assert attrs(event)["gen_ai.usage.input_tokens"] == 7
    assert ai.flush()
    assert len(analytics.named("ai_otel_span")) == 1


@pytest.mark.parametrize("drain", ["flush", "aflush", "shutdown", "ashutdown"])
async def test_pending_span_enqueue_respects_drain_deadline(analytics: Any, drain: str) -> None:
    gc.collect()  # 3.13's full GC can otherwise land inside the 20 ms drain window
    release = threading.Event()
    entered = threading.Event()

    def track(**event: Any) -> None:
        if event["event"] == "ai_otel_span":
            entered.set()
            release.wait(1)

    ai.configure(
        emit_spans=True,
        analytics=SimpleNamespace(track=track, flush=lambda: None),
        on_error=lambda *args: None,
    )
    stream = intercepted(lambda **kwargs: iter([]))(model="m", stream=True)
    try:
        start = time.monotonic()
        result = getattr(ai, drain)(timeout=0.02)
        if asyncio.iscoroutine(result):
            result = await result
        elapsed = time.monotonic() - start
        assert entered.is_set()
        assert elapsed < 0.3
        assert result is False
    finally:
        release.set()
        list(stream)


@pytest.mark.parametrize("provider", ["openai", "anthropic", "bedrock", "google", "responses"])
@pytest.mark.parametrize("ending", ["close", "interaction", "cancelled_task"])
async def test_terminal_observed_wins_over_cancellation(analytics: Any, provider: str, ending: str) -> None:
    from rudderstack.ai._proxy import AsyncStreamProxy, SyncStreamProxy
    from rudderstack.ai._span import begin_wrapper
    from rudderstack.ai.anthropic import _MessagesStreamObserver
    from rudderstack.ai.bedrock import _ConverseStreamObserver
    from rudderstack.ai.google_genai import _GoogleStreamObserver
    from rudderstack.ai.openai import _ChatStreamObserver, _ResponsesStreamObserver

    ai.configure(emit_spans=True)
    owner = ai.start_interaction()
    with owner.activate():
        if provider == "openai":
            observer = _ChatStreamObserver(owner, False, "m", "openai", False)
            chunk = {
                "choices": [{"index": 0, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3},
            }
        elif provider == "anthropic":
            observer = _MessagesStreamObserver(owner, False, "m", "anthropic")
            observer.on_chunk(
                {"type": "message_start", "message": {"usage": {"input_tokens": 7, "output_tokens": 3}}}
            )
            chunk = {"type": "message_stop"}
        elif provider == "bedrock":
            observer = _ConverseStreamObserver(owner, False, "m")
            observer.on_chunk({"metadata": {"usage": {"inputTokens": 7, "outputTokens": 3}}})
            chunk = {"messageStop": {"stopReason": "end_turn"}}
        elif provider == "google":
            observer = _GoogleStreamObserver(owner, False, "m", "gcp.gemini")
            chunk = {
                "candidates": [{"finish_reason": "STOP"}],
                "usage_metadata": {"prompt_token_count": 7, "candidates_token_count": 3},
            }
        else:
            observer = _ResponsesStreamObserver(owner, False, "m", "openai")
            chunk = {
                "type": "response.completed",
                "response": {
                    "model": "m",
                    "status": "completed",
                    "usage": {"input_tokens": 7, "output_tokens": 3},
                    "output": [],
                },
            }
        observer.details["wrapper_span"] = begin_wrapper(owner, time.time_ns(), provider=provider, model="m")
        observer.on_chunk(chunk)
        if ending == "cancelled_task":

            async def raw() -> Any:
                await asyncio.Event().wait()
                yield None

            stream = AsyncStreamProxy(raw(), observer, owner)
            task = asyncio.create_task(anext(stream))
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            stream = SyncStreamProxy(iter([]), observer, owner)
            if ending == "close":
                stream.close()
            else:
                owner.end()
    event = analytics.one("ai_otel_span")
    assert event["properties"]["status_code"] == "ok"
    assert attrs(event)["gen_ai.usage.input_tokens"] == 7
    owner.end()


@pytest.mark.parametrize("emit_spans", [False, True])
def test_record_call_contains_throwing_content_getters(analytics: Any, emit_spans: bool) -> None:
    class Throwing(dict):
        def items(self) -> Any:
            raise ValueError("content getter")

    ai.configure(emit_spans=emit_spans, emit_llm_calls=True, capture_content=True)
    with ai.ai_interaction() as owner:
        assert owner.record_call(
            provider="openai", model="m", input_messages=[Throwing(role="user", parts=[])]
        )
    assert "input_messages" not in analytics.one("ai_llm_response_received")["properties"]


def test_import_alias_cannot_double_wrap(analytics: Any) -> None:
    from rudderstack.ai.openai import wrap_openai

    ai.configure(emit_spans=True)
    path = Path(ai.__file__).parent / "openai.py"
    spec = importlib.util.spec_from_file_location("rudderstack.ai.openai_copy", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        response = {"model": "m", "usage": {"prompt_tokens": 7, "completion_tokens": 3}, "choices": []}
        raw = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: response))
        )
        module.wrap_openai(wrap_openai(raw)).chat.completions.create(model="m", messages=[])
        assert ai.flush()
        assert len(analytics.named("ai_otel_span")) == 1
    finally:
        sys.modules.pop(spec.name, None)


# Deterministic origin/main outputs, including its product-content normalization.
MAIN = json.loads(
    (Path(__file__).parent / "fixtures/emit-spans-off-main.json")
    .read_text()
    .replace("<sdk-version>", __version__)
)
MAIN_EVENTS, MAIN_OUTPUTS = MAIN["cases"], MAIN["outputs"]


@pytest.mark.parametrize("case", MAIN_EVENTS)
def test_spans_off_product_events_match_origin_main(case: str, monkeypatch: Any) -> None:
    from emit_spans_differential import run
    from rudderstack.ai import _core

    for name in ("monotonic", "time_ns", "time"):
        monkeypatch.setattr(_core.time, name, getattr(_core.time, name))
    monkeypatch.setattr(_core, "_new_id", _core._new_id)
    provider, scenario, capture, calls = case.split("/")
    assert (
        json.dumps(
            run(provider, scenario, capture == "True", calls == "True"), sort_keys=True, default=str
        ).encode()
        == json.dumps(MAIN_OUTPUTS[MAIN_EVENTS[case]], sort_keys=True).encode()
    )


async def test_close_aborts_provider_while_next_is_blocked(analytics: Any) -> None:
    ai.configure(emit_spans=True)
    blocked, aborted = asyncio.Event(), asyncio.Event()

    class Raw:
        async def __aiter__(self) -> Any:
            blocked.set()
            await asyncio.Event().wait()
            yield None

        async def close(self) -> None:
            aborted.set()

    stream = intercepted(lambda **kwargs: Raw())(model="m", stream=True)
    task = asyncio.create_task(anext(stream))
    await blocked.wait()
    await stream.close()
    assert analytics.one("ai_otel_span")["properties"]["status_code"] == "error"
    assert aborted.is_set()
    await asyncio.sleep(0)
    if not task.done():
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        pytest.fail("close left next blocked")
    with pytest.raises(asyncio.CancelledError):
        await task


def test_vendored_package_copy_cannot_double_wrap(analytics: Any) -> None:
    from rudderstack.ai.openai import wrap_openai

    ai.configure(emit_spans=True)
    spec = importlib.util.spec_from_file_location(
        "vendored_ai", ai.__file__, submodule_search_locations=[str(Path(ai.__file__).parent)]
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        module.configure(emit_spans=True, analytics=analytics.client)
        copied_openai = __import__("vendored_ai.openai", fromlist=["wrap_openai"])
        response = {"model": "m", "usage": {"prompt_tokens": 7, "completion_tokens": 3}, "choices": []}
        raw = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: response))
        )
        wrap_openai(copied_openai.wrap_openai(raw)).chat.completions.create(model="m", messages=[])
        assert ai.flush()
        assert module.flush()
        assert len(analytics.named("ai_otel_span")) == 1
    finally:
        for name in list(sys.modules):
            if name == "vendored_ai" or name.startswith("vendored_ai."):
                sys.modules.pop(name, None)


async def test_awaitable_captures_owner_when_provider_starts(analytics: Any, make_client: Any) -> None:
    ai.configure(emit_spans=True, capture_content=True)
    alice = ai.start_interaction(user_id="alice")
    bob_client = make_client()
    bob = ai.start_interaction(user_id="bob", analytics=bob_client.client, capture_content=False)

    async def provider(**kwargs: Any) -> Any:
        return {"input_tokens": 7, "output_tokens": 3, "output_text": "secret"}

    with alice.activate():
        deferred = intercepted(provider)(model="m")
    with bob.activate(), ai.span(name="bob", operation="invoke_agent") as parent:
        await deferred
    event = [e for e in bob_client.named("ai_otel_span") if attrs(e)["rudderstack.span_source"] == "wrapper"]
    assert len(event) == 1
    assert event[0]["userId"] == "bob"
    assert event[0]["properties"]["parent_span_id"] == parent.span_id
    assert "gen_ai.output.messages" not in attrs(event[0])
    alice.end()
    bob.end()
    assert not analytics.named("ai_otel_span")


@pytest.mark.parametrize("ending", ["flush", "task_done"])
async def test_terminal_completion_survives_pending_cleanup(analytics: Any, ending: str) -> None:
    from rudderstack.ai._proxy import AsyncStreamProxy
    from rudderstack.ai._span import begin_wrapper
    from rudderstack.ai.openai import _ChatStreamObserver

    ai.configure(emit_spans=True)
    owner = ai.start_interaction()
    observer = _ChatStreamObserver(owner, False, "m", "openai", False)
    with owner.activate():
        observer.details["wrapper_span"] = begin_wrapper(owner, time.time_ns(), provider="openai", model="m")
    observer.on_chunk(
        {
            "choices": [{"index": 0, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3},
        }
    )
    stream = AsyncStreamProxy(SimpleNamespace(), observer, owner)
    if ending == "flush":
        assert await ai.aflush()
    else:
        task = asyncio.create_task(asyncio.sleep(1))
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        stream._task_done(task)
    event = analytics.one("ai_otel_span")
    assert event["properties"]["status_code"] == "ok"
    assert attrs(event)["gen_ai.usage.input_tokens"] == 7
    owner.end()


@pytest.mark.parametrize("provider", ["openai", "anthropic", "bedrock"])
def test_tool_properties_ending_owner_before_allocation_keeps_outcome(analytics: Any, provider: str) -> None:
    from rudderstack.ai.anthropic import wrap_anthropic
    from rudderstack.ai.bedrock import wrap_bedrock
    from rudderstack.ai.openai import wrap_openai

    owner = ai.start_interaction(user_id="alice")

    def properties(args: Any, result: Any) -> dict[str, Any]:
        owner.end()
        return {}

    ai.configure(
        emit_spans=True, event_rules={"tools": {"tool": {"event": "tool_done", "properties": properties}}}
    )
    owner.record_tool_call(tool_call_ids=["t"], tool_names=["tool"])
    if provider == "openai":
        response = {"model": "m", "usage": {"prompt_tokens": 7, "completion_tokens": 3}, "choices": []}
        raw = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: response))
        )
        call = wrap_openai(raw).chat.completions.create
        request = {"model": "m", "messages": [{"role": "tool", "tool_call_id": "t", "content": "done"}]}
    elif provider == "anthropic":
        response = {"model": "m", "usage": {"input_tokens": 7, "output_tokens": 3}, "content": []}
        call = wrap_anthropic(
            SimpleNamespace(messages=SimpleNamespace(create=lambda **kwargs: response))
        ).messages.create
        request = {
            "model": "m",
            "messages": [
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "done"}]}
            ],
        }
    else:
        response = {"usage": {"inputTokens": 7, "outputTokens": 3}, "output": {"message": {"content": []}}}
        call = wrap_bedrock(SimpleNamespace(converse=lambda **kwargs: response)).converse
        request = {
            "modelId": "m",
            "messages": [
                {
                    "role": "user",
                    "content": [{"toolResult": {"toolUseId": "t", "content": [{"text": "done"}]}}],
                }
            ],
        }
    with owner.activate():
        call(**request)
    assert owner.ended
    event = analytics.one("ai_otel_span")
    assert event["properties"]["status_code"] == "ok"
    assert attrs(event)["rudderstack.interaction_id"] == owner.id
    assert attrs(event)["gen_ai.usage.input_tokens"] == 7
    assert ai.flush()
    assert len(analytics.named("ai_otel_span")) == 1


def test_owner_ending_between_resolution_and_allocation_keeps_outcome(
    analytics: Any, monkeypatch: Any
) -> None:
    from rudderstack.ai import _intercept
    from rudderstack.ai._span import begin_wrapper

    ai.configure(emit_spans=True)
    owner = ai.start_interaction(user_id="alice")

    def delayed_begin(interaction: Any, started: int, **kwargs: Any) -> Any:
        interaction.end()
        return begin_wrapper(interaction, started, **kwargs)

    monkeypatch.setattr(_intercept, "begin_wrapper", delayed_begin)
    with owner.activate():
        intercepted(lambda **kwargs: {"input_tokens": 7})(model="m")
    event = analytics.one("ai_otel_span")
    assert attrs(event)["rudderstack.interaction_id"] == owner.id
    assert event["properties"]["status_code"] == "ok"


async def test_cancelling_blocked_reader_closes_provider(analytics: Any) -> None:
    ai.configure(emit_spans=True)
    blocked, aborted = asyncio.Event(), asyncio.Event()

    class Raw:
        async def __aiter__(self) -> Any:
            blocked.set()
            await asyncio.Event().wait()
            yield None

        async def close(self) -> None:
            aborted.set()

    stream = intercepted(lambda **kwargs: Raw())(model="m", stream=True)
    task = asyncio.create_task(anext(stream))
    await blocked.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert analytics.one("ai_otel_span")["properties"]["status_code"] == "error"
    assert aborted.is_set()


def test_google_next_afc_turn_clears_terminal_completion(analytics: Any) -> None:
    from rudderstack.ai._proxy import SyncStreamProxy
    from rudderstack.ai._span import begin_wrapper
    from rudderstack.ai.google_genai import _GoogleStreamObserver

    ai.configure(emit_spans=True)
    owner = ai.start_interaction()
    with owner.activate():
        observer = _GoogleStreamObserver(owner, False, "m", "gcp.gemini")
        observer.details["wrapper_span"] = begin_wrapper(
            owner, time.time_ns(), provider="gcp.gemini", model="m"
        )
        observer.on_chunk(
            {
                "candidates": [
                    {
                        "content": {"parts": [{"function_call": {"name": "tool", "args": {}}}]},
                        "finish_reason": "STOP",
                    }
                ]
            }
        )
        observer.on_chunk(
            {
                "candidates": [{"content": {"parts": [{"text": "next turn"}]}}],
                "usage_metadata": {"prompt_token_count": 7},
            }
        )
        stream = SyncStreamProxy(iter([]), observer, owner)
        stream.close()
    assert analytics.one("ai_otel_span")["properties"]["status_code"] == "error"
    owner.end()
