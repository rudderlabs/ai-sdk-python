"""Wrapper/manual parity, including the shared deterministic fixture."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from jsonschema import Draft202012Validator

import rudderstack.ai as ai
from rudderstack.ai._call_content import strip_binary
from rudderstack.ai._intercept import BaseStreamObserver, build_interceptor
from stream_support import blocked_close as blocked_close
from stream_support import recorded_chunks as recorded_chunks

CASES = json.loads((Path(__file__).parents[1] / "spec/fixtures/emit-spans-v0.1.json").read_text())[
    "scenarios"
]


class PortableMap(Mapping[Any, Any]):
    """Map preserving distinct bool/int keys and nonportable keys from Node fixtures."""

    def __init__(self, entries: list[tuple[Any, Any]]) -> None:
        self.entries = entries

    def __iter__(self) -> Iterator[Any]:
        return iter(k for k, _ in self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, key: Any) -> Any:
        return next(v for k, v in self.entries if k is key)

    def items(self) -> Any:
        return self.entries


def materialize(value: Any) -> Any:
    if isinstance(value, list):
        return [materialize(v) for v in value]
    if not isinstance(value, dict):
        return value
    kind = value.get("$container")
    if kind == "bytes":
        return bytes(value["values"])
    if kind == "bigint":
        return int(value["value"])
    if kind == "symbol":
        return object()
    if kind == "map":
        return PortableMap([(materialize(k), materialize(v)) for k, v in value["entries"]])
    if kind == "set":
        return {materialize(v) for v in value["values"]}
    if kind == "class":
        return SimpleNamespace(**materialize(value["fields"]))
    if kind == "cycle":
        out = materialize(value["value"])
        out[value["self_key"]] = out
        return out
    return {k: materialize(v) for k, v in value.items()}


def decode(value: dict[str, Any]) -> Any:
    for key in ("stringValue", "boolValue", "doubleValue"):
        if key in value:
            return value[key]
    if "intValue" in value:
        return int(value["intValue"])
    if "arrayValue" in value:
        return [decode(v) for v in value["arrayValue"]["values"]]
    if "kvlistValue" in value:
        return {v["key"]: decode(v["value"]) for v in value["kvlistValue"]["values"]}
    return None


def attrs(event: dict[str, Any]) -> dict[str, Any]:
    return {
        v["key"]: decode(v["value"])
        for v in event["properties"]["otlp"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["attributes"]
    }


def intercepted(fn: Any, provider: str = "openai") -> Any:
    def response(i: Any, result: Any, model: Any, started: int, kwargs: Any) -> None:
        i.record_call(provider=provider, model=model, requested_model=model, started_ns=started, **result)

    return build_interceptor(
        provider=provider,
        integration="openai",
        analytics=None,
        on_response=response,
        make_observer=lambda i, e, m, s, k: BaseStreamObserver(i, e, m, provider),
    )(fn)


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_shared_fixture(case: Any, analytics: Any, monkeypatch: Any) -> None:
    from rudderstack.ai import _span

    ai.configure(**case["config"])
    now = [case["clock"]["start_ms"] * 1_000_000]
    traces = iter(case["ids"]["trace_ids"])
    spans = list(case["ids"]["span_ids"])
    monkeypatch.setattr(_span, "new_trace_id", lambda: next(traces))
    monkeypatch.setattr(_span, "new_span_id", lambda: spans.pop(0))
    monkeypatch.setattr(_span.time, "time_ns", lambda: now[0])
    i = ai.start_interaction(
        user_id="u", interaction_id="fixture-interaction", conversation_id="fixture-conversation"
    )
    sequence = [0]
    completed: list[tuple[Any, int]] = []

    def run(step: Any) -> None:
        def advance() -> None:
            now[0] += sum(step.get("attempt_durations_ms", [step["advance_ms"]])) * 1_000_000

        error = RuntimeError(step["error"]) if step.get("error") else None
        try:
            if step["kind"] == "span":
                with ai.span(
                    name=step["name"],
                    operation=step["operation"],
                    attributes=materialize(step.get("attributes", {})),
                ):
                    for child in step.get("steps", []):
                        run(child)
                    advance()
                    if error:
                        raise error
            else:
                sequence[0] += 1

                def respond(**kwargs: Any) -> Any:
                    advance()
                    if error:
                        raise error
                    return {
                        "input_tokens": 2,
                        "output_tokens": 1,
                        "response_id": f"response-{sequence[0]}",
                        "finish_reason": "stop",
                        "output_text": "answer",
                        "input_messages": [{"role": "user", "parts": [{"type": "text", "content": "hello"}]}],
                        "call_count": step.get("afc_turns", 0) + 1,
                        "usage_known": not step.get("afc_turns"),
                    }

                provider_fixture_call(step["provider"], respond, step.get("afc_turns", 0))
        except RuntimeError as exc:
            assert exc is error  # noqa: PT017 - identity parity for recursive fixture failures
        completed.append((step, sequence[0]))

    with i.activate():
        for step in case["steps"]:
            run(step)
    i.end()
    actual = analytics.named("ai_otel_span")
    schema = json.loads((Path(__file__).parents[1] / "spec/ai-otel-span-v0.1.schema.json").read_text())
    for event in actual:
        Draft202012Validator(schema).validate(event)
    assert len(actual) == len(case["expected_spans"])
    for event, expected, (step, response_number) in zip(
        actual, case["expected_spans"], completed if case["config"]["emit_spans"] else [], strict=True
    ):
        assert {k: event["properties"][k] for k in expected if k != "attributes"} == {
            k: v for k, v in expected.items() if k != "attributes"
        }
        # The shared fixture lists core attributes; the driver adds these explicit fields.
        expected_attributes = {
            **expected["attributes"],
            "rudderstack.interaction_id": "fixture-interaction",
            "gen_ai.conversation.id": "fixture-conversation",
            "user.id": "u",
        }
        if step["kind"] == "chat":
            if not step.get("error"):
                expected_attributes.update(
                    {
                        "gen_ai.response.id": f"response-{response_number}",
                        "gen_ai.response.finish_reasons": [
                            "end_turn" if step["provider"] == "anthropic" else "stop"
                        ],
                    }
                )
                if not step.get("afc_turns"):
                    expected_attributes.update(
                        {"gen_ai.usage.input_tokens": 2, "gen_ai.usage.output_tokens": 1}
                    )
            if case["config"].get("capture_content"):
                expected_attributes["gen_ai.input.messages"] = [
                    {"role": "user", "parts": [{"type": "text", "content": "hello"}]}
                ]
                if not step.get("error"):
                    expected_attributes["gen_ai.output.messages"] = [
                        {"role": "assistant", "parts": [{"type": "text", "content": "answer"}]}
                    ]
        assert attrs(event) == expected_attributes
    assert [e["properties"].get("span_id") for e in analytics.named("ai_llm_response_received")] == case[
        "expected_call_span_ids"
    ]
    assert not spans


def test_duplicate_and_late(analytics: Any) -> None:
    ai.configure(emit_spans=True, emit_llm_calls=True)
    i = ai.start_interaction()
    call = intercepted(lambda **k: {"response_id": "same"})
    with i.activate():
        call(model="m")
        call(model="m")
    i.end()
    spans = analytics.named("ai_otel_span")
    assert len(spans) == 2
    assert spans[0]["properties"]["span_id"] != spans[1]["properties"]["span_id"]
    assert (
        analytics.one("ai_llm_response_received")["properties"]["span_id"]
        == spans[0]["properties"]["span_id"]
    )


def test_manual_attribute_update_replaces_with_none(analytics: Any) -> None:
    ai.configure(emit_spans=True, capture_content=True, redact=False)
    with ai.span(
        name="manual",
        operation="execute_tool",
        attributes={"gen_ai.output.messages": [{"role": "assistant", "content": "old answer"}], "x": 1},
    ) as handle:
        handle.set_attributes({"gen_ai.output.messages": None, "x": None})
        assert handle.attributes["gen_ai.output.messages"] is None
        assert handle.attributes["x"] is None
    event = analytics.one("ai_otel_span")
    assert attrs(event)["gen_ai.output.messages"] is None
    assert attrs(event)["x"] is None
    assert "old answer" not in json.dumps(event)


async def test_concurrent_nesting_and_error(analytics: Any) -> None:
    ai.configure(emit_spans=True)

    async def work(label: str) -> None:
        async with ai.span(name=label, operation="invoke_agent") as parent:
            await asyncio.sleep(0)
            with ai.span(name=label + "child", operation="retrieval") as child:
                child.set_attributes({"a": 1})
                assert child.trace_id == parent.trace_id

    with ai.ai_interaction():
        await asyncio.gather(work("a"), work("b"))
    events = {e["properties"]["span_name"]: e for e in analytics.named("ai_otel_span")}
    for label in ("a", "b"):
        assert (
            events[label + "child"]["properties"]["parent_span_id"] == events[label]["properties"]["span_id"]
        )
    error = ValueError("user@example.com")
    with (
        pytest.raises(ValueError, match=r"user@example\.com") as caught,
        ai.span(name="fail", operation="execute_tool"),
    ):
        raise error
    assert caught.value is error
    e = analytics.named("ai_otel_span")[-1]
    assert e["properties"]["status_code"] == "error"
    assert "user@example.com" not in json.dumps(e)


def test_content_containers() -> None:
    @dataclass
    class Container:
        text: str
        data: bytes

    cycle: dict[str, Any] = {"text": "keep"}
    cycle["self"] = cycle
    value = {
        3: 7,
        2.5: 8,
        True: ["keep", bytes([1])],
        object(): "drop",
        "cycle": cycle,
        "class": Container("keep", b"secret"),
        "tuple": (b"secret", "keep"),
        "set": {b"secret", "keep"},
    }
    result = strip_binary(value)
    assert result == {
        "3": 7,
        "true": ["keep"],
        "2.5": 8,
        "cycle": {"text": "keep"},
        "class": {"text": "keep"},
        "tuple": ["keep"],
        "set": ["keep"],
    }
    assert strip_binary({"1": 7, "2": 8}) == {"1": 7, "2": 8}


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.parametrize("raw_stream", [False, True])
async def test_raw_provider_paths(
    analytics: Any, server: Any, provider: str, async_call: bool, raw_stream: bool
) -> None:
    import anthropic
    import openai

    from rudderstack.ai.anthropic import wrap_anthropic
    from rudderstack.ai.openai import wrap_openai

    ai.configure(emit_spans=True)
    if provider == "openai":
        server.script(
            "chat",
            *[
                {
                    "json": {
                        "id": "r",
                        "model": "m",
                        "choices": [],
                        "usage": {"prompt_tokens": 2, "completion_tokens": 1},
                    }
                }
            ],
        )
        client = wrap_openai(
            (openai.AsyncOpenAI if async_call else openai.OpenAI)(
                api_key="test", base_url=server.url + "/v1", max_retries=0
            )
        )
        resource = client.chat.completions
    else:
        server.script(
            "anthropic",
            *[
                {
                    "json": {
                        "id": "r",
                        "type": "message",
                        "role": "assistant",
                        "model": "m",
                        "content": [],
                        "stop_reason": "end_turn",
                        "usage": {"input_tokens": 2, "output_tokens": 1},
                    }
                }
            ],
        )
        client = wrap_anthropic(
            (anthropic.AsyncAnthropic if async_call else anthropic.Anthropic)(
                api_key="test", base_url=server.url, max_retries=0
            )
        )
        resource = client.messages
    with ai.ai_interaction():
        result = resource.with_raw_response.create(model="m", messages=[], max_tokens=10, stream=raw_stream)
        if async_call:
            result = await result
        if raw_stream:
            assert len(analytics.named("ai_otel_span")) == 1
            if async_call:
                await result.http_response.aread()
                await result.http_response.aclose()
            else:
                result.http_response.read()
                result.http_response.close()
    assert len(analytics.named("ai_otel_span")) == 1
    if async_call:
        await client.close()
    else:
        client.close()


async def test_late_settlement_preserves_parent(analytics: Any) -> None:
    ai.configure(emit_spans=True, emit_llm_calls=True)
    ready = asyncio.Event()

    async def provider(**kwargs: Any) -> Any:
        await ready.wait()
        return {"response_id": "late"}

    i = ai.start_interaction()
    with i.activate(), ai.span(name="parent", operation="invoke_agent") as parent:
        pending = asyncio.create_task(intercepted(provider)(model="m"))
        await asyncio.sleep(0)
    i.end()
    ready.set()
    await pending
    e = analytics.named("ai_otel_span")[-1]["properties"]
    assert e["interaction_id"] == i.id
    assert e["trace_id"] == parent.trace_id
    assert e["parent_span_id"] == parent.span_id
    assert not analytics.named("ai_llm_response_received")


def test_pending_pause_restore_does_not_replay(analytics: Any) -> None:
    ai.configure(emit_spans=True, emit_llm_calls=True)
    first = ai.start_interaction()
    with first.activate():
        intercepted(lambda **k: {"response_id": "a"})(model="m")
    snapshot = json.loads(json.dumps(first.pause()))
    trace = analytics.one("ai_otel_span")["properties"]["trace_id"]
    assert snapshot["sdk_trace_id"] == trace
    second = ai.start_interaction(resume=snapshot)
    with second.activate():
        intercepted(lambda **k: {"response_id": "b"})(model="m")
    second.end()
    spans = analytics.named("ai_otel_span")
    assert len(spans) == 2
    assert all(e["properties"]["trace_id"] == trace for e in spans)
    assert [e["properties"]["span_id"] for e in analytics.named("ai_llm_response_received")] == [
        e["properties"]["span_id"] for e in spans
    ]


def test_transport_reentrancy_admits_before_sending(analytics: Any) -> None:
    ai.configure(emit_spans=True, emit_llm_calls=True)
    i = ai.start_interaction()
    original = analytics.client.track
    seen = []

    def track(**kwargs: Any) -> Any:
        if kwargs["event"] == "ai_otel_span":
            seen.append(i._call_count)
            assert len(i._calls) == 1
            assert i._calls[0].call_event_pending
            raise RuntimeError("transport")
        return original(**kwargs)

    analytics.client.track = track

    def on_error(error: Any, info: Any) -> None:
        assert i._call_count == 1
        i.end()
        raise RuntimeError("callback")

    ai.configure(on_error=on_error)
    with i.activate():
        intercepted(lambda **k: {"input_tokens": 3})(model="m")
    assert seen == [1]
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1
    assert analytics.names()[-2:] == ["ai_llm_response_received", "ai_response_received"]


@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
async def test_streaming_response_context(
    analytics: Any, server: Any, async_call: bool, provider: str
) -> None:
    import anthropic
    import openai

    from rudderstack.ai.anthropic import wrap_anthropic
    from rudderstack.ai.openai import wrap_openai

    ai.configure(emit_spans=True)
    if provider == "openai":
        server.script("chat", {"json": {"id": "r", "choices": []}})
        client = wrap_openai(
            (openai.AsyncOpenAI if async_call else openai.OpenAI)(
                api_key="test", base_url=server.url + "/v1", max_retries=0
            )
        )
        resource = client.chat.completions
    else:
        server.script("anthropic", {"json": {"id": "r", "content": []}})
        client = wrap_anthropic(
            (anthropic.AsyncAnthropic if async_call else anthropic.Anthropic)(
                api_key="test", base_url=server.url, max_retries=0
            )
        )
        resource = client.messages
    with ai.ai_interaction():
        manager = resource.with_streaming_response.create(model="m", messages=[], max_tokens=10)
        if async_call:
            async with manager as response:
                assert response.status_code == 200
                assert len(analytics.named("ai_otel_span")) == 1
                await response.read()
        else:
            with manager as response:
                assert response.status_code == 200
                assert len(analytics.named("ai_otel_span")) == 1
                response.read()
    assert len(analytics.named("ai_otel_span")) == 1
    if async_call:
        await client.close()
    else:
        client.close()


@pytest.mark.parametrize("outcome", ["success", "break", "abort", "unread", "missing-terminal", "error"])
@pytest.mark.parametrize("async_call", [False, True])
async def test_stream_outcomes(analytics: Any, outcome: str, async_call: bool) -> None:
    ai.configure(emit_spans=True, emit_llm_calls=True)
    children = []

    def chunk() -> str:
        with ai.span(name="inside", operation="execute_tool") as child:
            children.append(child)
        return "chunk"

    def sync_stream() -> Any:
        yield chunk()
        if outcome == "error":
            raise RuntimeError("provider")
        yield chunk()

    async def async_stream() -> Any:
        yield chunk()
        await asyncio.sleep(0)
        if outcome == "error":
            raise RuntimeError("provider")
        yield chunk()

    async def respond(**kwargs: Any) -> Any:
        return async_stream()

    call = intercepted(respond if async_call else lambda **kwargs: sync_stream())
    i = ai.start_interaction()
    with i.activate():
        stream = await call(model="m", stream=True) if async_call else call(model="m", stream=True)
        try:
            if outcome != "unread":
                if async_call:
                    async for _ in stream:
                        with ai.span(name="outside", operation="retrieval") as outside:
                            assert outside.span_id
                        if outcome in ("break", "abort"):
                            await stream.close()
                            break
                else:
                    for _ in stream:
                        if outcome in ("break", "abort"):
                            stream.close()
                            break
        except RuntimeError:
            if outcome != "error":
                raise
    i.end()
    wrapper = [e for e in analytics.named("ai_otel_span") if attrs(e)["rudderstack.span_source"] == "wrapper"]
    assert len(wrapper) == 1
    sid = wrapper[0]["properties"]["span_id"]
    assert analytics.one("ai_llm_response_received")["properties"]["span_id"] == sid
    for e in analytics.named("ai_otel_span"):
        if e["properties"]["span_name"] == "inside":
            assert e["properties"]["parent_span_id"] == sid
        if e["properties"]["span_name"] == "outside":
            assert e["properties"]["parent_span_id"] is None


def test_manual_noop_and_idempotent(analytics: Any) -> None:
    with ai.span(name="off", operation="retrieval") as off:
        assert off.trace_id == off.span_id == ""
        off.set_attributes({"input.value": "secret"})
        off.end()
    ai.configure(emit_spans=True)
    with ai.span(name="on", operation="retrieval") as handle:
        handle.end()
        handle.end()
        handle.set_attributes({"x": 2})
        with ai.span(name="next", operation="retrieval"):
            pass
    assert len(analytics.named("ai_otel_span")) == 2
    assert analytics.named("ai_otel_span")[1]["properties"]["parent_span_id"] is None


def test_optional_otel_parent(analytics: Any) -> None:
    from opentelemetry.trace import NonRecordingSpan, SpanContext, use_span

    ai.configure(emit_spans=True)
    ctx = SpanContext(0x123, 0x456, True)
    with use_span(NonRecordingSpan(ctx)), ai.span(name="child", operation="execute_tool") as child:
        assert child.trace_id == f"{0x123:032x}"
    assert analytics.one("ai_otel_span")["properties"]["parent_span_id"] == f"{0x456:016x}"


def provider_fixture_call(provider: str, respond: Any, turns: int = 0) -> None:
    from rudderstack.ai.anthropic import wrap_anthropic
    from rudderstack.ai.bedrock import wrap_bedrock
    from rudderstack.ai.google_genai import wrap_google_genai
    from rudderstack.ai.openai import wrap_openai

    def original(**kwargs: Any) -> Any:
        r = respond(**kwargs)
        if provider == "openai":
            return {
                "id": r["response_id"],
                "model": "m",
                "choices": [{"finish_reason": "stop", "message": {"content": "answer"}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1},
            }
        if provider == "anthropic":
            return {
                "id": r["response_id"],
                "model": "m",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "answer"}],
                "usage": {"input_tokens": 2, "output_tokens": 1},
            }
        if provider == "aws.bedrock":
            return {
                "ResponseMetadata": {"RequestId": r["response_id"]},
                "output": {"message": {"role": "assistant", "content": [{"text": "answer"}]}},
                "usage": {"inputTokens": 2, "outputTokens": 1},
                "stopReason": "end_turn",
            }
        history = []
        for _ in range(turns):
            history.extend(
                [
                    {"role": "model", "parts": [{"function_call": {"name": "lookup", "args": {}}}]},
                    {"role": "user", "parts": [{"function_response": {"name": "lookup", "response": {}}}]},
                ]
            )
        return {
            "response_id": r["response_id"],
            "model_version": "m",
            "candidates": [
                {"finish_reason": "STOP", "content": {"role": "model", "parts": [{"text": "answer"}]}}
            ],
            "usage_metadata": {"prompt_token_count": 2, "candidates_token_count": 1},
            "automatic_function_calling_history": history,
        }

    if provider == "openai":
        wrap_openai(
            SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=original)))
        ).chat.completions.create(model="m", messages=[{"role": "user", "content": "hello"}])
    elif provider == "anthropic":
        wrap_anthropic(SimpleNamespace(messages=SimpleNamespace(create=original))).messages.create(
            model="m", messages=[{"role": "user", "content": "hello"}]
        )
    elif provider == "aws.bedrock":
        wrap_bedrock(SimpleNamespace(converse=original)).converse(
            modelId="m", messages=[{"role": "user", "content": [{"text": "hello"}]}]
        )
    else:
        wrap_google_genai(
            SimpleNamespace(models=SimpleNamespace(generate_content=original))
        ).models.generate_content(model="m", contents="hello")


def test_encoder_and_masker_self_reference() -> None:
    from rudderstack.ai._redact import mask_value
    from rudderstack.ai._span_otlp import any_value

    value: list[Any] = ["keep", lambda: None]
    value.append(value)
    assert decode(any_value(value)) == ["keep", None]
    assert mask_value(value, lambda s: s.upper()) == ["KEEP", None]
    assert strip_binary({"type": "Buffer", "data": [1, 2]}) is None
    assert strip_binary(PortableMap([(True, 1), (1, 2), (1e-7, 3), (1e21, 4), (1e-6, 5)])) == {
        "true": 1,
        "1": 2,
        "1e-7": 3,
        "1e+21": 4,
        "0.000001": 5,
    }


@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.parametrize("fallback", [False, True])
async def test_real_sdk_retry_is_one_span(
    analytics: Any, server: Any, async_call: bool, fallback: bool
) -> None:
    import openai

    from rudderstack.ai.openai import wrap_openai
    from test_openai import CHAT_RESPONSE, sse, stream_chunks

    ai.configure(emit_spans=True, emit_llm_calls=True)
    failure = {
        "status": 400 if fallback else 500,
        "json": {
            "error": {
                "message": "stream_options not accepted" if fallback else "retry",
                "type": "invalid_request_error",
            }
        },
    }
    server.script("chat", failure, {"sse": sse(stream_chunks())} if fallback else {"json": CHAT_RESPONSE})
    client = wrap_openai(
        (openai.AsyncOpenAI if async_call else openai.OpenAI)(
            api_key="test", base_url=server.url + "/v1", max_retries=1
        )
    )
    with ai.ai_interaction():
        call = client.chat.completions.create(model="m", messages=[], stream=fallback)
        result = await call if async_call else call
        if fallback:
            if async_call:
                async for _ in result:
                    pass
            else:
                list(result)
    assert len(analytics.named("ai_otel_span")) == 1
    assert len(analytics.named("ai_llm_response_received")) == 1
    assert analytics.one("ai_otel_span")["properties"]["status_code"] == "ok"
    assert len(server.requests) == 2
    if async_call:
        await client.close()
    else:
        client.close()


def test_emits_without_otel_importable() -> None:
    from test_no_extra_baggage import run

    result = run("""
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.startswith('opentelemetry'):
            raise ModuleNotFoundError(name)
sys.meta_path.insert(0, Block())
from rudderstack.ai import configure, span
class Client:
    def __init__(self): self.events=[]
    def track(self, **event): self.events.append(event)
    def flush(self): pass
c=Client()
configure(analytics=c,emit_spans=True)
with span(name='manual',operation='retrieval'): pass
assert len(c.events)==1
assert not any(m.startswith('opentelemetry') for m in sys.modules)
""")
    assert result.returncode == 0, result.stderr


def test_reused_error_still_emits_each_invocation(analytics: Any) -> None:
    ai.configure(emit_spans=True)
    error = RuntimeError("provider")

    def fail(**kwargs: Any) -> None:
        raise error

    call = intercepted(fail)
    with ai.ai_interaction():
        for _ in range(2):
            with pytest.raises(RuntimeError, match="provider") as caught:
                call(model="m")
            assert caught.value is error
    assert len(analytics.named("ai_otel_span")) == 2
    assert all(e["properties"]["status_code"] == "error" for e in analytics.named("ai_otel_span"))


def test_wrapper_content_masked_once_and_spans_unsampled(analytics: Any) -> None:
    seen = []

    def mask(text: str) -> str:
        seen.append(text)
        return text + "!"

    ai.configure(
        emit_spans=True,
        capture_content=True,
        emit_llm_calls=False,
        redact=mask,
        sample_rates={"ai_response_received": 0},
    )
    i = ai.start_interaction(emit_prompt=False)
    with i.activate():
        intercepted(
            lambda **kwargs: {
                "output_text": "answer",
                "input_messages": [{"role": "user", "parts": [{"type": "text", "content": "hello"}]}],
            }
        )(model="m")
    i.end()
    e = analytics.one("ai_otel_span")
    assert attrs(e)["gen_ai.output.messages"][0]["parts"][0]["content"] == "answer!"
    assert seen.count("answer") == 1
    assert not analytics.named("ai_response_received")


def test_wrapper_span_keeps_a_question_mark_the_redact_hook_adds(analytics: Any) -> None:
    ai.configure(
        emit_spans=True,
        emit_llm_calls=True,
        capture_content=True,
        redact=lambda text: text.replace("MASKME", "[redacted?]"),
    )
    parts = [{"type": "uri", "modality": "image", "uri": "https://example.com/MASKME.png"}]
    with ai.ai_interaction(emit_prompt=False):
        intercepted(
            lambda **kwargs: {"output_text": "ok", "input_messages": [{"role": "user", "parts": parts}]}
        )(model="m")
    uri = "https://example.com/[redacted?].png"
    assert (
        analytics.one("ai_llm_response_received")["properties"]["input_messages"][0]["parts"][0]["uri"] == uri
    )
    assert attrs(analytics.one("ai_otel_span"))["gen_ai.input.messages"][0]["parts"][0]["uri"] == uri


def test_billed_parse_exception_span_is_error(analytics: Any) -> None:
    ai.configure(emit_spans=True)
    error = RuntimeError("parse")
    error.completion = {"response_id": "completed", "input_tokens": 3}  # type: ignore[attr-defined]

    def provider(**kwargs: Any) -> None:
        raise error

    with ai.ai_interaction(), pytest.raises(RuntimeError, match="parse") as caught:
        intercepted(provider)(model="m")
    assert caught.value is error
    span = analytics.one("ai_otel_span")
    assert span["properties"]["status_code"] == "error"
    assert attrs(span)["gen_ai.usage.input_tokens"] == 3


def test_nested_provider_uses_nearest_manual_span(analytics: Any) -> None:
    ai.configure(emit_spans=True)
    from rudderstack.ai._intercept import scoped_interceptor

    inner = scoped_interceptor(lambda fn: intercepted(fn), {"call_purpose": "tool"})(lambda **k: {})

    def outer(**kwargs: Any) -> Any:
        with ai.span(name="tool", operation="execute_tool"):
            inner(model="inner")
        return {}

    with ai.ai_interaction():
        intercepted(outer)(model="outer")
    events = {e["properties"]["span_name"]: e["properties"] for e in analytics.named("ai_otel_span")}
    assert events["chat inner"]["parent_span_id"] == events["tool"]["span_id"]
    assert events["tool"]["parent_span_id"] == events["chat outer"]["span_id"]


@pytest.mark.parametrize("pending", [False, True])
async def test_retained_metadata_does_not_restore_trace_with_real_openai(
    analytics: Any, pending: bool
) -> None:
    import httpx
    import openai

    from rudderstack.ai._core import _call_details
    from rudderstack.ai._intercept import scoped_interceptor
    from rudderstack.ai.openai import wrap_openai

    ai.configure(emit_spans=True)
    retained = []
    first = ai.start_interaction()
    ready, release = asyncio.Event(), asyncio.Event()

    async def retain(**kwargs: Any) -> Any:
        retained.append(dict(_call_details.get() or {}))
        ready.set()
        await release.wait()
        return {}

    with first.activate():
        original = asyncio.create_task(intercepted(retain)(model="outer"))
        await ready.wait()
    if not pending:
        release.set()
        await original
    first.end()
    response = {"id": "r", "model": "m", "choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 1}}
    with httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=response))
    ) as http:
        with openai.OpenAI(api_key="test", http_client=http, max_retries=0) as raw:
            client = wrap_openai(raw)
            call = scoped_interceptor(lambda fn: fn, retained[0])(client.chat.completions.create)
            second = ai.start_interaction()
            with second.activate(), ai.span(name="new tool", operation="execute_tool") as tool:
                call(model="m", messages=[])
            second.end()
    release.set()
    await original
    event = next(e for e in analytics.named("ai_otel_span") if e["properties"]["span_name"] == "chat m")
    assert event["properties"]["trace_id"] == second.sdk_trace_id == tool.trace_id
    assert event["properties"]["parent_span_id"] == tool.span_id
    assert event["properties"]["trace_id"] != first.sdk_trace_id


def test_failure_without_usage_omits_token_attributes(analytics: Any) -> None:
    ai.configure(emit_spans=True)

    def fail(**kwargs: Any) -> None:
        raise RuntimeError("provider")

    with ai.ai_interaction(), pytest.raises(RuntimeError, match="provider"):
        intercepted(fail)(model="m")
    assert not any(k.startswith("gen_ai.usage.") for k in attrs(analytics.one("ai_otel_span")))


@pytest.mark.parametrize("late", [False, True])
def test_openrouter_duplicate_and_late_use_normalized_provider(analytics: Any, late: bool) -> None:
    import time

    from rudderstack.ai._core import call_details
    from rudderstack.ai._span import begin_wrapper

    ai.configure(emit_spans=True)
    i = ai.start_interaction()
    call = intercepted(lambda **k: {"response_id": "same"}, provider="openrouter")
    with i.activate():
        call(model="anthropic/claude-sonnet-4-5")
        if late:
            handle = begin_wrapper(i, time.time_ns())
            i.end()
            with call_details({"wrapper_span": handle}):
                i.record_call(provider="openrouter", model="anthropic/claude-sonnet-4-5", response_id="same")
        else:
            call(model="anthropic/claude-sonnet-4-5")
    i.end()
    assert [attrs(e)["gen_ai.provider.name"] for e in analytics.named("ai_otel_span")] == [
        "anthropic",
        "anthropic",
    ]


@pytest.mark.parametrize("path", ["bedrock", "helper", "iteration"])
def test_reused_exception_finishes_each_path(analytics: Any, path: str) -> None:
    from rudderstack.ai._intercept import build_stream_helper_interceptor
    from rudderstack.ai.bedrock import wrap_bedrock

    ai.configure(emit_spans=True, emit_llm_calls=True)
    error = RuntimeError("provider")

    def fail(**kwargs: Any) -> Any:
        raise error

    def stream() -> Any:
        raise error
        yield

    class Manager:
        def __enter__(self) -> Any:
            raise error

        def __exit__(self, *args: Any) -> None:
            pass

    helper = build_stream_helper_interceptor(
        provider="openai",
        integration="openai",
        analytics=None,
        make_observer=lambda i, e, m, s, k: BaseStreamObserver(i, e, m, "openai"),
    )(lambda **kwargs: Manager())
    bedrock = wrap_bedrock(SimpleNamespace(converse=fail))
    call = intercepted(lambda **kwargs: stream())

    def invoke() -> None:
        if path == "bedrock":
            bedrock.converse(modelId="m", messages=[])
        elif path == "helper":
            with helper(model="m"):
                pass
        else:
            list(call(model="m", stream=True))

    with ai.ai_interaction():
        for _ in range(2):
            with pytest.raises(RuntimeError, match="provider") as caught:
                invoke()
            assert caught.value is error
    assert len(analytics.named("ai_otel_span")) == 2
    assert len(analytics.named("ai_llm_response_received")) == 1


def test_serialized_buffer_in_list_is_removed() -> None:
    assert strip_binary([{"type": "Buffer", "data": [1, 2]}, "keep", lambda: None]) == ["keep", None]


@pytest.mark.parametrize("enabled", [False, True])
def test_dates_serialize_independently_of_emit_spans(enabled: bool) -> None:
    from datetime import UTC, date, datetime, time, timedelta, timezone

    ai.configure(emit_spans=enabled)
    values = [
        datetime(2026, 1, 1, tzinfo=UTC),
        datetime(2026, 1, 1, microsecond=123456, tzinfo=UTC),
        datetime(2026, 1, 1),
        datetime(2026, 1, 1, tzinfo=timezone(timedelta(hours=5, minutes=30))),
        date(2026, 1, 1),
        time(12, 30, 45),
    ]
    expected = [
        "2026-01-01T00:00:00.000Z",
        "2026-01-01T00:00:00.123Z",
        "2026-01-01T00:00:00",
        "2026-01-01T00:00:00+05:30",
        "2026-01-01",
        "12:30:45",
    ]
    assert strip_binary(values) == expected


@pytest.mark.parametrize("enabled", [False, True])
def test_captured_dates_match_in_product_events_and_spans(analytics: Any, enabled: bool) -> None:
    from datetime import UTC, datetime

    ai.configure(emit_spans=enabled, emit_llm_calls=True, capture_content=True)
    occurred = datetime(2026, 1, 1, microsecond=123456, tzinfo=UTC)
    messages = [
        {"role": "user", "parts": [{"type": "text", "content": occurred}]},
        {
            "role": "assistant",
            "parts": [{"type": "tool_call", "name": "lookup", "arguments": {"at": occurred}}],
        },
    ]
    with ai.ai_interaction():
        intercepted(
            lambda **kwargs: {
                "input_messages": messages,
                "output_text": "Checking.",
                "output_tool_calls": [{"name": "lookup", "arguments": {"at": occurred}}],
            }
        )(model="m")
    expected = "2026-01-01T00:00:00.123Z" if enabled else str(occurred)
    product = analytics.one("ai_llm_response_received")["properties"]
    assert product["input_messages"][0]["parts"][0]["content"] == expected
    assert product["input_messages"][1]["parts"][0]["arguments"] == {"at": expected}
    assert product["output_tool_calls"][0]["arguments"] == {"at": expected}
    if enabled:
        span = attrs(analytics.one("ai_otel_span"))
        assert span["gen_ai.input.messages"] == product["input_messages"]
        assert span["gen_ai.output.messages"][0]["parts"][0]["content"] == "Checking."
        assert span["gen_ai.output.messages"][0]["parts"][1]["arguments"] == {"at": expected}
    else:
        assert not analytics.named("ai_otel_span")


def test_wrapper_span_tool_call_parts_carry_the_call_id(analytics: Any) -> None:
    ai.configure(emit_spans=True, emit_llm_calls=True, capture_content=True)
    with ai.ai_interaction():
        intercepted(
            lambda **kwargs: {
                "output_tool_calls": [
                    {"id": "call_1", "name": "lookup", "arguments": '{"q": 1}'},
                    {"id": "", "name": "noop"},
                ]
            }
        )(model="m")
    calls = [{"id": "call_1", "name": "lookup", "arguments": {"q": 1}}, {"name": "noop"}]
    assert analytics.one("ai_llm_response_received")["properties"]["output_tool_calls"] == calls
    span = attrs(analytics.one("ai_otel_span"))
    assert span["gen_ai.output.messages"] == [
        {"role": "assistant", "parts": [{"type": "tool_call", **c} for c in calls]}
    ]


@pytest.mark.parametrize("kind", ["dataclass", "object", "model", "tuple", "mapping"])
@pytest.mark.parametrize("levels", [40, 64, 65])
def test_typed_containers_count_one_depth_level(kind: str, levels: int) -> None:
    @dataclass
    class Link:
        child: Any

    class Model:
        def __init__(self, child: Any) -> None:
            self.child = child

        def model_dump(self) -> Any:
            return {"child": self.child}

    value: Any = "leaf"
    for _ in range(levels):
        if kind == "tuple":
            value = (value,)
        elif kind == "mapping":
            value = PortableMap([("child", value)])
        else:
            value = {"dataclass": Link, "object": lambda child: SimpleNamespace(child=child), "model": Model}[
                kind
            ](value)
    # At the depth boundary the entire edge disappears, including in arrays.
    expected: Any = "leaf"
    for n in range(min(levels, 64)):
        if levels > 64 and n == 0:
            expected = [] if kind == "tuple" else {}
        else:
            expected = [expected] if kind == "tuple" else {"child": expected}
    assert strip_binary(value) == expected


@pytest.mark.parametrize("async_call", [False, True])
async def test_raw_response_identity_stays_with_alice(analytics: Any, async_call: bool) -> None:
    import httpx
    import openai

    from rudderstack.ai.openai import wrap_openai

    ai.configure(emit_spans=True)
    response = {"id": "r", "model": "m", "choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 1}}
    http = (httpx.AsyncClient if async_call else httpx.Client)(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=response))
    )
    client = wrap_openai(
        (openai.AsyncOpenAI if async_call else openai.OpenAI)(api_key="test", http_client=http)
    )
    with ai.ai_context(anonymous_id="alice"), ai.ai_interaction():
        call = client.chat.completions.with_raw_response.create(model="m", messages=[])
        raw = await call if async_call else call
    with ai.ai_context(user_id="bob", anonymous_id="bob"):
        assert raw.parse().id == "r"
    event = analytics.one("ai_otel_span")
    assert event["anonymousId"] == "alice"
    assert not event.get("userId")
    assert attrs(event)["rudderstack.anonymous_id"] == "alice"
    assert "user.id" not in attrs(event)
    if async_call:
        await client.close()
    else:
        client.close()


@pytest.mark.parametrize("wrapper", [False, True])
def test_span_identity_is_captured_at_start(analytics: Any, wrapper: bool) -> None:
    from rudderstack.ai._span import begin_wrapper, finish_wrapper

    ai.configure(emit_spans=True)
    interaction = ai.start_interaction(anonymous_id="alice", conversation_id="alice-conversation")
    with interaction.activate():
        scope = ai.span(name="manual", operation="retrieval")
        handle = begin_wrapper(interaction, 1) if wrapper else scope.__enter__()
    interaction.user_id = "bob"
    interaction.anonymous_id = "bob"
    interaction.conversation_id = "bob-conversation"
    interaction.end()
    with ai.ai_context(user_id="bob", anonymous_id="bob"):
        if wrapper:
            finish_wrapper(handle, interaction, {"provider": "openai", "model": "m"})
        else:
            scope.__exit__(None, None, None)
    event = analytics.one("ai_otel_span")
    assert event["anonymousId"] == "alice"
    assert not event.get("userId")
    assert attrs(event)["gen_ai.conversation.id"] == "alice-conversation"


def test_ownerless_manual_span_never_uses_finishing_context(analytics: Any) -> None:
    ai.configure(emit_spans=True)
    with ai.ai_context(user_id="alice", anonymous_id="alice"):
        scope = ai.span(name="ownerless", operation="retrieval")
        scope.__enter__()
    with ai.ai_context(user_id="bob", anonymous_id="bob"):
        scope.__exit__(None, None, None)
    event = analytics.one("ai_otel_span")
    assert event["userId"] == "alice"
    assert event["anonymousId"] == "alice"
    assert attrs(event)["user.id"] == "alice"
    assert attrs(event)["rudderstack.anonymous_id"] == "alice"


@pytest.mark.parametrize("wrapper", [False, True])
@pytest.mark.parametrize("unrelated_task", [False, True])
def test_cross_interaction_spans_do_not_inherit_parent_or_anonymous_trace(
    analytics: Any, wrapper: bool, unrelated_task: bool
) -> None:
    ai.configure(emit_spans=True)
    with ai.ai_interaction() as alice, ai.span(name="alice", operation="retrieval") as parent:
        scope = (
            ai.ai_task("unrelated", parent_interaction_id=None, flush=False)
            if unrelated_task
            else ai.ai_interaction(user_id="bob")
        )
        with scope as bob:
            if unrelated_task:
                assert bob.parent_interaction_id is None
            if wrapper:
                intercepted(lambda **kwargs: {})(model="bob")
            else:
                with ai.span(name="bob", operation="retrieval"):
                    pass
        with ai.span(name="alice-again", operation="retrieval") as sibling:
            assert sibling.trace_id == parent.trace_id
    events = {e["properties"]["span_name"]: e for e in analytics.named("ai_otel_span")}
    child = events["chat bob" if wrapper else "bob"]
    assert child["properties"]["parent_span_id"] is None
    assert child["properties"]["trace_id"] == bob.sdk_trace_id
    assert bob.sdk_trace_id != alice.sdk_trace_id == parent.trace_id
    assert child.get("anonymousId") == ("ai_system" if unrelated_task else None)
    assert events["alice-again"]["properties"]["parent_span_id"] == parent.span_id


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("async_stream", [False, True])
async def test_iterator_error_never_invokes_rejecting_or_hanging_cleanup(
    analytics: Any, enabled: bool, async_stream: bool
) -> None:
    ai.configure(emit_spans=enabled, emit_llm_calls=True)
    error = RuntimeError("provider failed")
    closed = []

    class SyncStream:
        def __iter__(self) -> Any:
            return self

        def __next__(self) -> Any:
            raise error

        def close(self) -> None:
            closed.append(True)
            raise RuntimeError("cleanup failed")

    class AsyncStream:
        def __aiter__(self) -> Any:
            return self

        async def __anext__(self) -> Any:
            raise error

        close = blocked_close(closed)

    with ai.ai_interaction():
        stream = intercepted(lambda **kwargs: AsyncStream() if async_stream else SyncStream())(
            model="m", stream=True
        )
        if async_stream:
            async with asyncio.timeout(1):
                with pytest.raises(RuntimeError, match="provider failed") as caught:
                    await anext(stream)
        else:
            with pytest.raises(RuntimeError, match="provider failed") as caught:
                next(stream)
        assert caught.value is error
    assert closed == []
    assert len(analytics.named("ai_otel_span")) == int(enabled)
    assert analytics.one("ai_llm_response_received")["properties"]["error_type"] == "api_error"


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("raw_response", [False, True])
@pytest.mark.parametrize("async_call", [False, True])
async def test_invalid_json_finishes_wrapper_once_without_changing_product_events(
    analytics: Any, enabled: bool, raw_response: bool, async_call: bool
) -> None:
    import httpx
    import openai

    from rudderstack.ai.openai import wrap_openai

    ai.configure(emit_spans=enabled, emit_llm_calls=True)
    http = (httpx.AsyncClient if async_call else httpx.Client)(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, content=b"{invalid", headers={"content-type": "application/json"}
            )
        )
    )
    client = wrap_openai(
        (openai.AsyncOpenAI if async_call else openai.OpenAI)(api_key="test", http_client=http, max_retries=0)
    )
    with ai.ai_interaction():
        endpoint = client.chat.completions
        if raw_response:
            endpoint = endpoint.with_raw_response
            call = endpoint.create(model="m", messages=[])
            raw = await call if async_call else call
            with pytest.raises(json.JSONDecodeError):
                raw.parse()
        else:
            if async_call:
                with pytest.raises(json.JSONDecodeError):
                    await endpoint.create(model="m", messages=[])
            else:
                with pytest.raises(json.JSONDecodeError):
                    endpoint.create(model="m", messages=[])
    products = analytics.named("ai_llm_response_received")
    assert len(products) == int(not raw_response)
    if products:
        assert products[0]["properties"]["error_type"] == "api_error"
    assert len(analytics.named("ai_otel_span")) == int(enabled)
    if enabled:
        assert analytics.one("ai_otel_span")["properties"]["status_code"] == (
            "ok" if raw_response else "error"
        )
    if async_call:
        await client.close()
    else:
        client.close()


@pytest.mark.parametrize("streaming", [False, True])
def test_bedrock_middleware_manual_span_is_child_of_wrapper(
    analytics: Any, server: Any, streaming: bool
) -> None:
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config

    from rudderstack.ai.bedrock import wrap_bedrock

    ai.configure(emit_spans=True)
    raw = boto3.client(
        "bedrock-runtime",
        region_name="us-east-1",
        endpoint_url=server.url,
        aws_access_key_id="test",
        aws_secret_access_key="test",
        config=Config(signature_version=UNSIGNED, retries={"max_attempts": 0}),
    )

    def middleware(**kwargs: Any) -> None:
        with ai.span(name="middleware", operation="retrieval"):
            pass

    raw.meta.events.register("before-call.bedrock-runtime", middleware)
    client = wrap_bedrock(raw)
    with ai.ai_interaction():
        response = (client.converse_stream if streaming else client.converse)(
            modelId="m", messages=[{"role": "user", "content": [{"text": "hello"}]}]
        )
        if streaming:
            list(response["stream"])
    events = {e["properties"]["span_name"]: e["properties"] for e in analytics.named("ai_otel_span")}
    assert events["middleware"]["parent_span_id"] == events["chat m"]["span_id"]
    assert events["middleware"]["trace_id"] == events["chat m"]["trace_id"]
    raw.close()


def test_reentrant_credits_cannot_steal_wrapper(analytics: Any) -> None:
    bob = ai.start_interaction(user_id="bob")

    def credits(call: Any) -> int:
        if call.model == "alice":
            bob.record_call(provider="openai", model="bob", credits=1)
        return 1

    ai.configure(emit_spans=True, emit_llm_calls=True, credits=credits)
    with ai.ai_interaction(user_id="alice") as alice:
        intercepted(lambda **k: {})(model="alice")
    bob.end()
    span = analytics.one("ai_otel_span")
    assert span["properties"]["interaction_id"] == alice.id
    assert span["properties"]["span_name"] == "chat alice"
    calls = {e["properties"]["model"]: e["properties"] for e in analytics.named("ai_llm_response_received")}
    assert calls["alice"]["span_id"] == span["properties"]["span_id"]
    assert "span_id" not in calls["bob"]


def test_standalone_captures_destination_identity_and_context(analytics: Any, make_client: Any) -> None:
    alice, bob = make_client(), make_client()
    ai.configure(emit_spans=True)
    with ai.ai_context(analytics=alice.client, user_id="alice", context={"traits": {"name": "Alice"}}):
        scope = ai.span(name="manual", operation="retrieval")
        scope.__enter__()
    with ai.ai_context(analytics=bob.client, user_id="bob"):
        scope.__exit__(None, None, None)
    event = alice.one("ai_otel_span")
    assert event["userId"] == "alice"
    assert not event.get("anonymousId")
    assert event["context"]["traits"] == {"name": "Alice"}
    assert not bob.events


@pytest.mark.parametrize("wrapper", [False, True])
def test_external_otel_identity_matches_product(analytics: Any, wrapper: bool) -> None:
    from opentelemetry.trace import NonRecordingSpan, SpanContext, use_span

    ai.configure(emit_spans=True, emit_llm_calls=True)
    with use_span(NonRecordingSpan(SpanContext(0x123, 0x456, True))):
        for user in ("alice", "bob", None):
            scope = ai.ai_interaction(user_id=user) if user else ai.ai_task("system", flush=False)
            with scope:
                if not wrapper:
                    with ai.span(name="manual", operation="retrieval"):
                        pass
                    ai.current_interaction().record_call(provider="openai", model="m")
                else:
                    intercepted(lambda **k: {})(model="m")
    for span, product in zip(
        analytics.named("ai_otel_span"), analytics.named("ai_llm_response_received"), strict=True
    ):
        assert span.get("userId") == product.get("userId")
        assert span.get("anonymousId") == product.get("anonymousId")
        assert span.get("anonymousId") != span["properties"]["trace_id"]


@pytest.mark.parametrize("wrapper", [False, True])
def test_trace_pinned_across_otel_changes_and_resume(analytics: Any, wrapper: bool) -> None:
    from opentelemetry.trace import NonRecordingSpan, SpanContext, use_span

    ai.configure(emit_spans=True)
    first = ai.start_interaction()

    def invoke(i: Any) -> None:
        with i.activate():
            if wrapper:
                intercepted(lambda **k: {})(model="m")
            else:
                with ai.span(name="manual", operation="retrieval"):
                    pass

    with use_span(NonRecordingSpan(SpanContext(0x123, 0x456, True))):
        invoke(first)
    assert first._sdk_trace_id == f"{0x123:032x}"
    with use_span(NonRecordingSpan(SpanContext(0x789, 0xABC, True))):
        invoke(first)
        snapshot = json.loads(json.dumps(first.pause()))
        assert snapshot["sdk_trace_id"] == f"{0x123:032x}"
        second = ai.start_interaction(resume=snapshot)
        invoke(second)
        second.end()
    events = analytics.named("ai_otel_span")
    assert all(e["properties"]["trace_id"] == f"{0x123:032x}" for e in events)
    assert [e["properties"]["parent_span_id"] for e in events] == [f"{0x456:016x}", None, None]
    # A superseded scope follows its continuation. Once that continuation ends, new work
    # starts a separate trace, just as work after an ordinary interaction ends does.
    invoke(first)
    late = analytics.named("ai_otel_span")[-1]["properties"]
    assert late["trace_id"] != f"{0x123:032x}"
    assert late.get("parent_span_id") is None
    first.end()


@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
async def test_double_wrap_one_logical_span(analytics: Any, async_call: bool, explicit: bool) -> None:
    import contextlib

    import httpx
    import openai

    from rudderstack.ai.openai import wrap_openai

    ai.configure(emit_spans=True, emit_llm_calls=True)
    requests = []

    def respond(request: Any) -> Any:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "r",
                "model": "m",
                "choices": [],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1},
            },
        )

    http = (httpx.AsyncClient if async_call else httpx.Client)(transport=httpx.MockTransport(respond))
    client = wrap_openai(
        wrap_openai((openai.AsyncOpenAI if async_call else openai.OpenAI)(api_key="test", http_client=http))
    )
    with ai.ai_interaction() if explicit else contextlib.nullcontext():
        result = client.chat.completions.create(model="m", messages=[])
        if async_call:
            await result
    assert len(requests) == 1
    assert len(analytics.named("ai_otel_span")) == 1
    assert len(analytics.named("ai_llm_response_received")) == 1
    if async_call:
        await client.close()
    else:
        client.close()


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("async_call", [False, True])
async def test_raw_response_only_finishes_span(
    analytics: Any, enabled: bool, provider: str, async_call: bool
) -> None:
    import anthropic
    import httpx
    import openai

    from rudderstack.ai.anthropic import wrap_anthropic
    from rudderstack.ai.openai import wrap_openai

    if provider == "anthropic" and hasattr(anthropic._base_client, "httpx2"):
        import httpx2 as httpx
    ai.configure(emit_spans=enabled, emit_llm_calls=True)
    response = (
        {"id": "r", "model": "m", "choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 1}}
        if provider == "openai"
        else {
            "id": "r",
            "model": "m",
            "type": "message",
            "role": "assistant",
            "content": [],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 2, "output_tokens": 1},
        }
    )
    http = (httpx.AsyncClient if async_call else httpx.Client)(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=response))
    )
    cls = (
        (openai.AsyncOpenAI if async_call else openai.OpenAI)
        if provider == "openai"
        else (anthropic.AsyncAnthropic if async_call else anthropic.Anthropic)
    )
    client = (wrap_openai if provider == "openai" else wrap_anthropic)(cls(api_key="test", http_client=http))
    endpoint = client.chat.completions if provider == "openai" else client.messages
    result = endpoint.with_raw_response.create(
        model="m", messages=[], **({"max_tokens": 10} if provider == "anthropic" else {})
    )
    raw = await result if async_call else result
    legacy_raw = provider == "openai" and not enabled
    assert len(analytics.named("ai_llm_response_received")) == int(legacy_raw)
    assert len(analytics.named("ai_response_received")) == int(legacy_raw)
    assert len(analytics.named("ai_otel_span")) == int(enabled)
    parsed = raw.parse()
    if hasattr(parsed, "__await__"):
        parsed = await parsed
    assert parsed.id == "r"
    if async_call:
        await client.close()
    else:
        client.close()


@pytest.mark.parametrize("capture", [False, True])
def test_masked_wrapper_error_still_redacts(analytics: Any, capture: bool) -> None:
    from rudderstack.ai._span import begin_wrapper

    ai.configure(
        emit_spans=True, capture_content=capture, redact=lambda text: text.replace("secret", "hidden")
    )
    with ai.ai_interaction() as i:
        handle = begin_wrapper(i, 1)
        handle.attributes = {"gen_ai.operation.name": "chat", "rudderstack.span_source": "wrapper"}
        handle._end(RuntimeError("secret"), failed=True, content_masked=True)
    event = analytics.one("ai_otel_span")
    assert "secret" not in json.dumps(event)
    assert ("hidden" in json.dumps(event)) == capture


@pytest.mark.parametrize("capture", [False, True])
def test_summary_uses_normalized_attributes(analytics: Any, capture: bool) -> None:
    ai.configure(emit_spans=True, capture_content=capture)
    with ai.span(
        name="manual",
        operation="retrieval",
        attributes={"gen_ai.response.finish_reasons": {"type": "Buffer", "data": [115, 116, 111, 112]}},
    ):
        pass
    event = analytics.one("ai_otel_span")
    assert "finish_reasons" not in event["properties"]["gen_ai"]
    assert "Buffer" not in json.dumps(event)


@pytest.mark.parametrize("async_stream", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
async def test_consumer_throw_preserves_error_without_cleanup(
    analytics: Any, async_stream: bool, enabled: bool
) -> None:
    ai.configure(emit_spans=enabled)
    error = RuntimeError("consumer")
    closed = []

    class Sync:
        def __iter__(self) -> Any:
            yield {"text": "hello"}

        def close(self) -> None:
            closed.append(True)
            raise RuntimeError("cleanup")

    class Async:
        async def __aiter__(self) -> Any:
            yield {"text": "hello"}

        close = blocked_close(closed)

    with ai.ai_interaction():
        stream = intercepted(lambda **kwargs: Async() if async_stream else Sync())(model="m", stream=True)
        iterator = aiter(stream) if async_stream else iter(stream)
        if async_stream:
            await anext(iterator)
            async with asyncio.timeout(1):
                with pytest.raises(RuntimeError) as caught:
                    await iterator.athrow(error)
        else:
            next(iterator)
            with pytest.raises(RuntimeError) as caught:
                iterator.throw(error)
        assert caught.value is error
    assert not closed


@pytest.mark.parametrize("failure", ["reset", "refused", "timeout"])
@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("async_call", [False, True])
async def test_connection_retry_one_span(
    analytics: Any, failure: str, explicit: bool, async_call: bool
) -> None:
    import contextlib

    import httpx
    import openai

    from rudderstack.ai.openai import wrap_openai

    ai.configure(emit_spans=True, emit_llm_calls=True)
    requests = []

    def respond(request: Any) -> Any:
        requests.append(request)
        if len(requests) == 1:
            cls = (
                httpx.ReadTimeout
                if failure == "timeout"
                else httpx.ConnectError
                if failure == "refused"
                else httpx.ReadError
            )
            raise cls(failure, request=request)
        return httpx.Response(
            200,
            json={
                "id": "r",
                "model": "m",
                "choices": [],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1},
            },
        )

    http = (httpx.AsyncClient if async_call else httpx.Client)(transport=httpx.MockTransport(respond))
    client = wrap_openai(
        (openai.AsyncOpenAI if async_call else openai.OpenAI)(api_key="test", http_client=http, max_retries=1)
    )
    with ai.ai_interaction() if explicit else contextlib.nullcontext():
        result = client.chat.completions.create(model="m", messages=[])
        if async_call:
            await result
    assert len(requests) == 2
    assert len(analytics.named("ai_otel_span")) == 1
    assert analytics.one("ai_otel_span")["properties"]["status_code"] == "ok"
    assert len(analytics.named("ai_llm_response_received")) == 1
    if async_call:
        await client.close()
    else:
        client.close()


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("capture", [False, True])
def test_provider_exception_text_is_content(analytics: Any, streaming: bool, capture: bool) -> None:
    ai.configure(
        emit_spans=True, capture_content=capture, redact=lambda text: text.replace("secret", "hidden")
    )
    error = RuntimeError("secret")

    def fail(**kwargs: Any) -> Any:
        raise error

    def stream() -> Any:
        yield {}
        raise error

    call = intercepted((lambda **kwargs: stream()) if streaming else fail)
    with ai.ai_interaction():
        if streaming:
            with pytest.raises(RuntimeError) as caught:
                list(call(model="m", stream=True))
        else:
            with pytest.raises(RuntimeError) as caught:
                call(model="m")
    assert caught.value is error
    event = analytics.one("ai_otel_span")
    assert "secret" not in json.dumps(event)
    assert (event["properties"].get("status_message") == "hidden") == capture
    exception = event["properties"]["otlp"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["events"][0]
    assert (
        {"key": "exception.message", "value": {"stringValue": "hidden"}} in exception["attributes"]
    ) == capture


@pytest.mark.parametrize("helper", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_double_wrapped_stream_one_span(analytics: Any, server: Any, helper: bool, explicit: bool) -> None:
    import contextlib

    import openai

    from rudderstack.ai.openai import wrap_openai
    from test_openai import sse

    ai.configure(emit_spans=True, emit_llm_calls=True)
    server.script(
        "chat",
        {
            "sse": sse(
                [
                    {
                        "id": "r",
                        "object": "chat.completion.chunk",
                        "model": "m",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": "hello"},
                                "finish_reason": None,
                            }
                        ],
                    },
                    {
                        "id": "r",
                        "object": "chat.completion.chunk",
                        "model": "m",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 2, "completion_tokens": 1},
                    },
                ]
            )
        },
    )
    with openai.OpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0) as raw:
        client = wrap_openai(wrap_openai(raw))
        with ai.ai_interaction() if explicit else contextlib.nullcontext():
            if helper:
                with client.chat.completions.stream(model="m", messages=[]) as stream:
                    list(stream)
            else:
                list(client.chat.completions.create(model="m", messages=[], stream=True))
    assert len(analytics.named("ai_otel_span")) == 1
    assert len(analytics.named("ai_llm_response_received")) == 1


@pytest.mark.parametrize("path", ["manual", "provider", "google", "bedrock"])
@pytest.mark.parametrize("kind", ["proxy", "uncopyable", "getter"])
def test_span_setup_failure_never_blocks_work(analytics: Any, path: str, kind: str) -> None:
    from types import MappingProxyType

    class Uncopyable(dict):
        def __deepcopy__(self, memo: Any) -> Any:
            raise TypeError("no pickle")

    class Getter(dict):
        def items(self) -> Any:
            raise RuntimeError("context getter")

    context = {
        "proxy": MappingProxyType({"app": "safe"}),
        "uncopyable": Uncopyable(app="safe"),
        "getter": Getter(),
    }[kind]
    errors = []
    ai.configure(emit_spans=True, on_error=lambda error, info: errors.append(error))
    ran = []
    with ai.ai_interaction() as i:
        i._track_context = context
        if path == "manual":
            with ai.span(name="work", operation="retrieval"):
                ran.append(True)
        elif path == "provider":
            intercepted(lambda **kwargs: ran.append(True) or {})(model="m")
        else:
            provider_fixture_call(
                "aws.bedrock" if path == "bedrock" else "google",
                lambda **kwargs: ran.append(True) or {"response_id": "r"},
            )
    assert ran == [True]
    if kind == "getter":
        assert errors
    else:
        assert analytics.one("ai_otel_span")["context"]["app"] == "safe"


@pytest.mark.parametrize("where", ["credits", "provider"])
def test_auxiliary_report_cannot_claim_invocation_span(analytics: Any, where: str) -> None:
    ai.configure(emit_spans=True, emit_llm_calls=True)
    with ai.ai_interaction() as i:

        def auxiliary(*args: Any) -> int:
            i.record_call(provider="openai", model="aux", response_id="aux", credits=0)
            return 1

        if where == "credits":
            ai.configure(credits=auxiliary)

        def provider(**kwargs: Any) -> Any:
            if where == "provider":
                auxiliary()
            return {"response_id": "primary", "input_tokens": 3}

        intercepted(provider)(model="primary")
    span = analytics.one("ai_otel_span")
    assert span["properties"]["span_name"] == "chat primary"
    calls = {e["properties"]["model"]: e["properties"] for e in analytics.named("ai_llm_response_received")}
    assert "span_id" not in calls["aux"]
    assert calls["primary"]["span_id"] == span["properties"]["span_id"]


@pytest.mark.parametrize("async_call", [False, True])
async def test_null_response_finishes_error_span(analytics: Any, async_call: bool) -> None:
    ai.configure(emit_spans=True, emit_llm_calls=True, on_error=lambda *args: None)

    async def provider(**kwargs: Any) -> Any:
        return None

    with ai.ai_interaction():
        call = intercepted(provider if async_call else lambda **kwargs: None)(model="m")
        assert (await call if async_call else call) is None
    assert analytics.one("ai_otel_span")["properties"]["status_code"] == "error"
    assert not analytics.named("ai_llm_response_received")


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_double_bedrock_wrap_one_span(analytics: Any, explicit: bool, stream: bool) -> None:
    import contextlib

    from rudderstack.ai.bedrock import wrap_bedrock

    ai.configure(emit_spans=True)

    def respond(**kwargs: Any) -> Any:
        return (
            {"stream": iter([{"messageStop": {"stopReason": "end_turn"}}])}
            if stream
            else {"usage": {"inputTokens": 1}}
        )

    client = wrap_bedrock(wrap_bedrock(SimpleNamespace(converse=respond, converse_stream=respond)))
    with ai.ai_interaction() if explicit else contextlib.nullcontext():
        result = (client.converse_stream if stream else client.converse)(modelId="m", messages=[])
        if stream:
            list(result["stream"])
    assert len(analytics.named("ai_otel_span")) == 1


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("path", ["raw", "manager"])
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("async_call", [False, True])
async def test_double_response_wrap_one_span(
    analytics: Any, explicit: bool, path: str, provider: str, async_call: bool
) -> None:
    import contextlib

    import anthropic
    import httpx
    import openai

    from rudderstack.ai.anthropic import wrap_anthropic
    from rudderstack.ai.openai import wrap_openai

    if provider == "anthropic" and hasattr(anthropic._base_client, "httpx2"):
        import httpx2 as httpx
    ai.configure(emit_spans=True)
    http = (httpx.AsyncClient if async_call else httpx.Client)(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"id": "r"}))
    )
    cls = (
        (openai.AsyncOpenAI if async_call else openai.OpenAI)
        if provider == "openai"
        else (anthropic.AsyncAnthropic if async_call else anthropic.Anthropic)
    )
    wrap = wrap_openai if provider == "openai" else wrap_anthropic
    client = wrap(wrap(cls(api_key="test", http_client=http)))
    resource = client.chat.completions if provider == "openai" else client.messages
    kwargs = {"model": "m", "messages": [], **({"max_tokens": 10} if provider == "anthropic" else {})}
    with ai.ai_interaction() if explicit else contextlib.nullcontext():
        if path == "raw":
            result = resource.with_raw_response.create(**kwargs)
            if async_call:
                await result
        else:
            manager = resource.with_streaming_response.create(**kwargs)
            if async_call:
                async with manager:
                    pass
            else:
                with manager:
                    pass
    assert len(analytics.named("ai_otel_span")) == 1
    if async_call:
        await client.close()
    else:
        client.close()


def test_span_budget_includes_track_context_and_identity(analytics: Any, monkeypatch: Any) -> None:
    from rudderstack.ai._span_event import message_size

    sent = []
    monkeypatch.setattr(analytics.client, "track", lambda **event: sent.append(event))
    ai.configure(emit_spans=True)
    with ai.ai_context(user_id="u" * 1000, context={"app": "x" * 4000}):
        with ai.span(name="large", operation="retrieval", attributes={"app.long": "a" * 32000}):
            pass
    assert len(sent) == 1
    event = sent[0]
    message = {
        "event": event["event"],
        "userId": event["user_id"],
        "anonymousId": event["anonymous_id"],
        "context": event["context"],
        "properties": event["properties"],
        "messageId": event["message_id"],
        "timestamp": event["timestamp"].isoformat(timespec="milliseconds").replace("+00:00", "Z"),
    }
    assert message_size(message) <= 32000


def test_span_docs_match_identity_and_raw_behavior() -> None:
    root = Path(__file__).parents[1]
    tracing = (root / "docs/tracing.md").read_text()
    readme = (root / "README.md").read_text()
    assert "manual span without an interaction has no user identity" not in tracing
    assert "non-streamed `with_raw_response` paths parse normally" not in tracing
    assert "Non-streamed raw responses parse normally" not in readme
    events = (root / "docs/events.md").read_text()
    assert "`span_id` joins a provider wrapper call" in events
    assert "when `emit_spans=True`" in events
    assert "[Events](docs/events.md)" in readme


@pytest.mark.parametrize("stage", ["setup", "finish", "attributes"])
def test_manual_span_instrumentation_failure_is_contained(
    analytics: Any, monkeypatch: Any, stage: str
) -> None:
    from rudderstack.ai import _span

    errors = []
    ai.configure(emit_spans=True, on_error=lambda error, info: errors.append(error))

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise TypeError("pickle failed")

    class BadAttributes(dict):
        def __iter__(self) -> Any:
            return super().__iter__()

        def keys(self) -> Any:
            raise RuntimeError("attribute getter")

    if stage != "attributes":
        monkeypatch.setattr(_span, "_begin" if stage == "setup" else "_send", fail)
    ran = []
    with ai.span(name="manual", operation="retrieval") as handle:
        if stage == "attributes":
            handle.set_attributes(BadAttributes(x=1))
        ran.append(True)
    assert ran == [True]
    assert errors


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("async_stream", [False, True])
async def test_normal_stream_close_awaits_and_surfaces_cleanup(
    analytics: Any, enabled: bool, async_stream: bool
) -> None:
    ai.configure(emit_spans=enabled)
    closed = []
    error = RuntimeError("cleanup")

    class Sync:
        def __iter__(self) -> Any:
            yield "chunk"

        def close(self) -> None:
            closed.append(True)
            raise error

    class Async:
        async def __aiter__(self) -> Any:
            yield "chunk"

        async def close(self) -> None:
            await asyncio.sleep(0)
            closed.append(True)
            raise error

    with ai.ai_interaction():
        stream = intercepted(lambda **kwargs: Async() if async_stream else Sync())(model="m", stream=True)
        if async_stream:
            with pytest.raises(RuntimeError) as caught:
                await stream.close()
        else:
            with pytest.raises(RuntimeError) as caught:
                stream.close()
        assert caught.value is error
    assert closed == [True]
    assert len(analytics.named("ai_otel_span")) == int(enabled)


@pytest.mark.parametrize("explicit", [False, True])
async def test_google_no_retry_refusal_settles_before_flush(analytics: Any, explicit: bool) -> None:
    import contextlib

    from rudderstack.ai.google_genai import wrap_google_genai

    ai.configure(emit_spans=True)
    error = ConnectionRefusedError("connection refused")

    def provider(**kwargs: Any) -> Any:
        raise error

    client = wrap_google_genai(SimpleNamespace(models=SimpleNamespace(generate_content=provider)))
    with ai.ai_interaction() if explicit else contextlib.nullcontext():
        with pytest.raises(ConnectionRefusedError) as caught:
            client.models.generate_content(model="m", contents="hello")
        assert caught.value is error
        assert analytics.one("ai_otel_span")["properties"]["status_code"] == "error"
        async with asyncio.timeout(1):
            await asyncio.to_thread(ai.flush)


@pytest.mark.parametrize("explicit", [False, True])
async def test_cancelled_context_finishes_unread_stream_before_flush(analytics: Any, explicit: bool) -> None:
    import contextlib

    ai.configure(emit_spans=True)
    ready = asyncio.Event()
    reads = []

    chunks = recorded_chunks(reads)

    async def work() -> None:
        with ai.ai_interaction() if explicit else contextlib.nullcontext():
            intercepted(lambda **kwargs: chunks())(model="m", stream=True)
            ready.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(work())
    await ready.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert reads == []
    assert analytics.one("ai_otel_span")["properties"]["status_code"] == "error"
    async with asyncio.timeout(1):
        await asyncio.to_thread(ai.flush)


async def test_fallback_resend_callback_cannot_claim_span(analytics: Any) -> None:
    from rudderstack.ai._intercept import Prepared

    ai.configure(emit_spans=True, emit_llm_calls=True)
    with ai.ai_interaction() as i:

        def provider(**kwargs: Any) -> Any:
            if not kwargs.get("stream_options"):
                i.record_call(provider="openai", model="aux", response_id="aux", credits=0)

            async def result() -> Any:
                if kwargs.get("stream_options"):
                    error = RuntimeError("stream_options")
                    error.status_code = 400  # type: ignore[attr-defined]
                    raise error

                async def chunks() -> Any:
                    yield "chunk"

                return chunks()

            return result()

        def prepare(kwargs: Any) -> Any:
            fallback = dict(kwargs)
            kwargs["stream_options"] = {"include_usage": True}
            return Prepared(None, fallback, None, lambda: None, ("stream_options",))

        call = build_interceptor(
            provider="openai",
            integration="openai",
            analytics=None,
            on_response=lambda *args: None,
            make_observer=lambda i, e, m, s, k: BaseStreamObserver(i, e, m, "openai"),
            prepare_stream=prepare,
        )(provider)
        stream = await call(model="primary", stream=True)
        async for _ in stream:
            pass
    span = analytics.one("ai_otel_span")
    assert span["properties"]["span_name"] == "chat primary"
    calls = {e["properties"]["model"]: e["properties"] for e in analytics.named("ai_llm_response_received")}
    assert "span_id" not in calls["aux"]
    assert calls["primary"]["span_id"] == span["properties"]["span_id"]


def test_content_callback_cannot_claim_invocation_span(analytics: Any) -> None:
    ai.configure(emit_spans=True, emit_llm_calls=True, capture_content=True)
    with ai.ai_interaction(emit_prompt=False) as i:

        def redact(text: str) -> str:
            if text == "answer":
                i.record_call(provider="openai", model="aux", credits=0)
            return text

        ai.configure(redact=redact)
        intercepted(lambda **kwargs: {"output_text": "answer"})(model="primary")
    span = analytics.one("ai_otel_span")
    assert span["properties"]["span_name"] == "chat primary"
    calls = {e["properties"]["model"]: e["properties"] for e in analytics.named("ai_llm_response_received")}
    assert "span_id" not in calls["aux"]
    assert calls["primary"]["span_id"] == span["properties"]["span_id"]


def test_failed_stream_observer_setup_settles_span(analytics: Any) -> None:
    ai.configure(emit_spans=True, on_error=lambda *args: None)
    raw = iter(["chunk"])

    def fail(*args: Any) -> Any:
        raise TypeError("observer setup")

    call = build_interceptor(
        provider="openai",
        integration="openai",
        analytics=None,
        on_response=lambda *args: None,
        make_observer=fail,
    )(lambda **kwargs: raw)
    with ai.ai_interaction():
        result = call(model="m", stream=True)
        assert list(result) == ["chunk"]
        assert analytics.one("ai_otel_span")["properties"]["status_code"] == "error"


def test_throwing_manual_entry_attributes_never_blocks_callback(analytics: Any) -> None:
    class BadAttributes(dict):
        def __iter__(self) -> Any:
            return super().__iter__()

        def keys(self) -> Any:
            raise RuntimeError("attributes getter")

    errors = []
    ai.configure(emit_spans=True, on_error=lambda error, info: errors.append(error))
    ran = []
    with ai.span(name="manual", operation="retrieval", attributes=BadAttributes(x=1)):
        ran.append(True)
    assert ran == [True]
    assert errors


def test_error_callback_cannot_claim_invocation_span(analytics: Any) -> None:
    ai.configure(emit_spans=True, emit_llm_calls=True)
    with ai.ai_interaction() as i:
        ai.configure(on_error=lambda *args: i.record_call(provider="openai", model="aux", credits=0))
        assert intercepted(lambda **kwargs: None)(model="primary") is None
    span = analytics.one("ai_otel_span")
    assert span["properties"]["span_name"] == "chat primary"
    assert span["properties"]["status_code"] == "error"
    assert "span_id" not in analytics.one("ai_llm_response_received")["properties"]


@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
async def test_json_null_provider_result_preserves_product_events(
    analytics: Any, async_call: bool, enabled: bool
) -> None:
    import httpx
    import openai

    from rudderstack.ai.openai import wrap_openai

    ai.configure(emit_spans=enabled, emit_llm_calls=True)
    http = (httpx.AsyncClient if async_call else httpx.Client)(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, content=b"null", headers={"content-type": "application/json"})
        )
    )
    client = wrap_openai(
        (openai.AsyncOpenAI if async_call else openai.OpenAI)(api_key="test", http_client=http)
    )
    with ai.ai_interaction():
        result = client.chat.completions.create(model="m", messages=[])
        assert (await result if async_call else result) is None
    span = analytics.one("ai_otel_span") if enabled else None
    if span is not None:
        assert span["properties"]["status_code"] == "error"
    # origin/main accepts the null result and records a call with unknown usage.
    product = analytics.one("ai_llm_response_received")["properties"]
    if span is not None:
        assert product["span_id"] == span["properties"]["span_id"]
    else:
        assert "span_id" not in product
    assert product["total_tokens"] == 0
    assert "cost_usd" not in product
    assert "error_type" not in product
    if async_call:
        await client.close()
    else:
        client.close()


def test_stream_finish_capture_failure_is_contained_and_settled(analytics: Any) -> None:
    ai.configure(emit_spans=True, on_error=lambda *args: None)

    class Observer(BaseStreamObserver):
        def finish(self, status: Any, exc: Any) -> None:
            raise TypeError("capture failed")

    call = build_interceptor(
        provider="openai",
        integration="openai",
        analytics=None,
        on_response=lambda *args: None,
        make_observer=lambda i, e, m, s, k: Observer(i, e, m, "openai"),
    )(lambda **kwargs: iter(["chunk"]))
    with ai.ai_interaction():
        assert list(call(model="m", stream=True)) == ["chunk"]
        assert analytics.one("ai_otel_span")["properties"]["status_code"] == "error"
