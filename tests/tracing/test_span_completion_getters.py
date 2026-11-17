"""A completion failure after an SDK span suppressed an OTel span still sends one span (SDK-6799 part 3).

Caller-owned values (exceptions, integration attributes) are read one field at a time; if the full
message still cannot be built, the admitted core goes out with the final IDs, timing and status.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider

import rudderstack.ai as ai
from rudderstack.ai._intercept import BaseStreamObserver, build_interceptor
from rudderstack.ai._span import activate, begin_integration, finish_integration
from rudderstack.ai.tracing import create_span_processor

MODEL = {"gen_ai.operation.name": "chat", "gen_ai.provider.name": "openai"}


class _Boom(RuntimeError):
    pass


def hostile_error(field: str) -> BaseException:
    """A provider or framework error whose ``field`` raises when read."""

    def boom(*args: Any) -> Any:
        raise _Boom(field)

    members: dict[str, Any] = (
        {"__str__": boom} if field == "str" else {"__repr__": boom} if field == "repr" else {}
    )
    if field == "property":
        members.update(
            {name: property(boom) for name in ("status_code", "code", "response", "body", "error")}
        )
    if field == "args":
        members["args"] = property(boom)
    return type(f"Hostile{field.title()}Error", (Exception,), members)()


class Hostile:
    """A caller-owned attribute value that raises on every conversion."""

    def __str__(self) -> str:
        raise _Boom("str")

    def __repr__(self) -> str:
        raise _Boom("repr")

    def __iter__(self) -> Any:
        raise _Boom("iter")

    def __getattr__(self, name: str) -> Any:
        raise _Boom(name)


class Run:
    """One RudderStack processor; the call runs inside an outer OTel model span or covers an inner one."""

    def __init__(self, analytics: Any, inner: bool) -> None:
        ai.configure(emit_spans=True)
        self.analytics, self.inner = analytics, inner
        self.provider = TracerProvider()
        self.provider.add_span_processor(create_span_processor(analytics.client, processor="simple"))
        self.tracer = self.provider.get_tracer("app")
        self.otel: Any = None

    def nested(self) -> None:
        if self.inner:
            self.otel = self.tracer.start_span("inner", attributes=MODEL)
            self.otel.end()

    def around(self, work: Callable[[], Any]) -> Any:
        if self.inner:
            return work()
        self.otel = self.tracer.start_span("outer", attributes=MODEL)
        with trace.use_span(self.otel, end_on_exit=False):
            try:
                return work()
            finally:
                self.otel.end()

    def one_span(self, status: str = "error") -> dict[str, Any]:
        assert self.provider.force_flush()
        events = self.analytics.named("ai_otel_span")
        assert [
            e["properties"]["span_name"] for e in events if e["properties"]["span_name"] in ("inner", "outer")
        ] == []
        [event] = events
        properties = event["properties"]
        assert properties["status_code"] == status
        if not self.inner:
            context = self.otel.get_span_context()
            assert (properties["trace_id"], properties["span_id"]) == (
                f"{context.trace_id:032x}",
                f"{context.span_id:016x}",
            )
        self.provider.shutdown()
        return dict(event)


def interceptor(provider: str, fn: Any) -> Any:
    def response(i: Any, result: Any, model: Any, started: int, kwargs: Any) -> None:
        i.record_call(provider=provider, model=model, requested_model=model, started_ns=started, **result)

    return build_interceptor(
        provider=provider,
        integration=provider,
        analytics=None,
        on_response=response,
        make_observer=lambda i, e, m, s, k: BaseStreamObserver(i, e, m, provider),
    )(fn)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("field", ["str", "repr", "property", "args"])
@pytest.mark.parametrize("inner", [False, True])
@pytest.mark.parametrize("provider", ["openai", "anthropic", "google.genai", "aws.bedrock"])
def test_a_hostile_provider_error_still_sends_one_span(
    analytics: Any, provider: str, inner: bool, field: str, asynchronous: bool
) -> None:
    run = Run(analytics, inner)
    error = hostile_error(field)

    def fail(**kwargs: Any) -> Any:
        run.nested()
        raise error

    async def afail(**kwargs: Any) -> Any:
        run.nested()
        raise error

    call = interceptor(provider, afail if asynchronous else fail)
    with ai.ai_interaction(user_id="u"):
        with pytest.raises(type(error)) as raised:
            run.around(lambda: asyncio.run(call(model="m")) if asynchronous else call(model="m"))
    assert raised.value is error  # the caller gets the original exception, unchanged
    run.one_span()


@pytest.mark.parametrize("field", ["str", "repr", "property", "args"])
@pytest.mark.parametrize("inner", [False, True])
def test_a_hostile_integration_error_still_sends_one_span(analytics: Any, inner: bool, field: str) -> None:
    run = Run(analytics, inner)

    def work() -> None:
        handle = begin_integration(
            ai.current_interaction(), "model", "chat", None, {"gen_ai.request.model": "m"}
        )
        with activate(handle):
            run.nested()
        finish_integration(handle, hostile_error(field))

    with ai.ai_interaction(user_id="u"):
        run.around(work)
    run.one_span()


@pytest.mark.parametrize("update", [False, True])
@pytest.mark.parametrize("inner", [False, True])
def test_hostile_integration_attribute_values_drop_only_themselves(
    analytics: Any, inner: bool, update: bool
) -> None:
    run = Run(analytics, inner)

    def work() -> None:
        initial = {"gen_ai.request.model": "m", "custom.kept": "kept"}
        handle = begin_integration(ai.current_interaction(), "model", "chat", None, initial)
        assert handle is not None
        with activate(handle):
            run.nested()
        bad = {"custom.bad": Hostile(), "custom.nested": {"value": Hostile()}, "custom.list": [Hostile()]}
        if update:
            handle.set_attributes({**bad, "custom.later": "later"})
        else:
            handle.attributes.update(bad)  # metadata the framework mutated after admission
        finish_integration(handle)

    with ai.ai_interaction(user_id="u"):
        run.around(work)
    event = run.one_span(status="ok")
    keys = {
        a["key"]
        for a in event["properties"]["otlp"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["attributes"]
    }
    assert "custom.kept" in keys
    assert ("custom.later" in keys) is update


@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize("inner", [False, True])
def test_falls_back_to_the_admitted_core_with_final_ids_status_and_timing(
    analytics: Any, monkeypatch: Any, inner: bool, failed: bool
) -> None:
    from rudderstack.ai import _span

    run = Run(analytics, inner)
    finished: list[Any] = []

    def work() -> None:
        handle = begin_integration(
            ai.current_interaction(),
            "model",
            "chat",
            None,
            {"gen_ai.request.model": "m"},
            1_760_000_000_000_000_000,
        )
        assert handle is not None
        with activate(handle):
            run.nested()

        def broken(*args: Any, **kwargs: Any) -> Any:
            raise _Boom("message")

        monkeypatch.setattr(_span, "span_message", broken)
        finish_integration(
            handle, RuntimeError("failed") if failed else None, ended_ns=1_760_000_001_500_000_000
        )
        finished.append(handle)

    with ai.ai_interaction(user_id="u"):
        run.around(work)
    event = run.one_span(status="error" if failed else "ok")
    properties, handle = event["properties"], finished[0]
    assert properties["truncated"] is True
    assert (properties["trace_id"], properties["span_id"], properties["parent_span_id"]) == (
        handle.trace_id,
        handle.span_id,
        handle.parent_span_id,
    )
    assert (properties["start_time"], properties["end_time"], properties["duration_ms"]) == (
        "2025-10-09T08:53:20.000Z",
        "2025-10-09T08:53:21.500Z",
        1500,
    )
    otlp = properties["otlp"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    assert (otlp["traceId"], otlp["spanId"], otlp.get("parentSpanId")) == (
        handle.trace_id,
        handle.span_id,
        handle.parent_span_id,
    )
    assert (otlp["startTimeUnixNano"], otlp["endTimeUnixNano"]) == (
        "1760000000000000000",
        "1760000001500000000",
    )
    assert otlp["status"] == {"code": 2 if failed else 1}
    assert event["messageId"] == f"{handle.trace_id}-{handle.span_id}"


@pytest.mark.parametrize("field", ["str", "repr", "property", "args"])
@pytest.mark.parametrize("inner", [False, True])
def test_a_langchain_model_run_with_a_hostile_error_still_sends_one_span(
    analytics: Any, inner: bool, field: str
) -> None:
    from uuid import uuid4

    from rudderstack.ai.langchain import RudderStackCallbackHandler

    run = Run(analytics, inner)
    handler = RudderStackCallbackHandler()
    run_id = uuid4()

    def work() -> None:
        handler.on_chat_model_start({}, [[]], run_id=run_id, metadata={"ls_provider": "openai"})
        run.nested()
        handler.on_llm_error(hostile_error(field), run_id=run_id)

    with ai.ai_interaction(user_id="u"):
        run.around(work)
    run.one_span()


class _HostileAgentsError:
    """An Agents span error whose message raises when read."""

    @property
    def message(self) -> str:
        raise _Boom("message")


@pytest.mark.parametrize("kind", ["generation", "response"])
@pytest.mark.parametrize("inner", [False, True])
def test_an_agents_model_span_with_a_hostile_error_still_sends_one_span(
    analytics: Any, inner: bool, kind: str
) -> None:
    from types import SimpleNamespace

    from rudderstack.ai.openai_agents import RudderStackAgentsTraceProcessor

    run = Run(analytics, inner)
    processor = RudderStackAgentsTraceProcessor()
    sdk = SimpleNamespace(
        trace_id=f"trace-{kind}-{inner}",
        span_id="model",
        parent_id=None,
        started_at="2026-01-01T00:00:00+00:00",
        ended_at="2026-01-01T00:00:01+00:00",
        span_data=SimpleNamespace(type=kind, name=None, model="m"),
        error=_HostileAgentsError(),
    )

    def work() -> None:
        processor.on_span_start(sdk)
        with activate(processor._integration_spans.spans[(sdk.trace_id, "model")]):
            run.nested()
        processor.on_span_end(sdk)

    with ai.ai_interaction(user_id="u"):
        run.around(work)
    event = run.one_span()
    assert event["properties"]["end_time"] == "2026-01-01T00:00:01.000Z"
    processor.shutdown()


@pytest.mark.parametrize("operation", ["converse", "converse_stream"])
@pytest.mark.parametrize("inner", [False, True])
def test_a_bedrock_call_with_a_hostile_error_still_sends_one_span(
    analytics: Any, inner: bool, operation: str
) -> None:
    from rudderstack.ai.bedrock import wrap_bedrock
    from test_bedrock import MODEL as BEDROCK_MODEL
    from test_bedrock import USER, FakeBedrock

    run = Run(analytics, inner)
    error = hostile_error("str")

    class Client(FakeBedrock):
        def converse(self, **kwargs: Any) -> Any:
            run.nested()
            raise error

        def converse_stream(self, **kwargs: Any) -> Any:
            run.nested()
            raise error

    client = wrap_bedrock(Client())
    with ai.ai_interaction(user_id="u"):
        with pytest.raises(type(error)) as raised:
            run.around(lambda: getattr(client, operation)(modelId=BEDROCK_MODEL, messages=USER))
    assert raised.value is error
    run.one_span()
