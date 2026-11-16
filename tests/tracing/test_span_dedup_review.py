"""SDK-6799 executing review: shared coverage, call ancestry, unavailable destinations, delivery limit."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from test_span_dedup import MODEL, wrapped

import rudderstack.ai as ai
from rudderstack.ai._span import activate, begin_integration, finish_integration
from rudderstack.ai.tracing import create_span_processor
from rudderstack.ai.tracing._setup import RudderStackSpanProcessor


def names(analytics: Any) -> list[str]:
    return [e["properties"]["span_name"] for e in analytics.named("ai_otel_span")]


def model_call(kind: str, work: Callable[[], None]) -> None:
    """One SDK model call (a provider wrapper, or a framework model run) doing ``work`` inside."""
    if kind == "wrapper":

        def provider(**kwargs: Any) -> Any:
            work()
            return {"response_id": "r1", "input_tokens": 1, "output_tokens": 1}

        wrapped(provider)(model="gpt-4o-mini")
        return
    chat = begin_integration(ai.current_interaction(), "integration model", "chat")
    with activate(chat):
        work()
    finish_integration(chat)


class _Unaware(RudderStackSpanProcessor):
    """A processor that does not recognize the model-call span itself."""

    def _dedup(self, span: Any) -> None:
        return


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("kind", ["wrapper", "integration"])
def test_inner_coverage_is_shared_across_processors(analytics: Any, kind: str, reverse: bool) -> None:
    ai.configure(emit_spans=True)
    aware = create_span_processor(analytics.client, processor="simple")
    unaware = _Unaware(aware.exporter, processor="simple")
    provider = TracerProvider()
    for processor in (unaware, aware) if reverse else (aware, unaware):
        provider.add_span_processor(processor)
    apm = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(apm))
    tracer = provider.get_tracer("app")
    with ai.ai_interaction(user_id="u"):
        model_call(kind, lambda: tracer.start_span("provider", attributes=MODEL).end())
    assert provider.force_flush()
    assert [s.name for s in apm.get_finished_spans()] == ["provider"]
    assert names(analytics) == [("chat gpt-4o-mini" if kind == "wrapper" else "integration model")]
    provider.shutdown()


def _provider(analytics: Any) -> tuple[TracerProvider, InMemorySpanExporter]:
    provider = TracerProvider()
    provider.add_span_processor(create_span_processor(analytics.client, processor="simple"))
    apm = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(apm))
    return provider, apm


@pytest.mark.parametrize("adopt", [False, True])
@pytest.mark.parametrize("operation", ["execute_tool", "retrieval", "invoke_agent"])
@pytest.mark.parametrize("kind", ["wrapper", "integration"])
def test_a_manual_span_inside_a_call_does_not_hide_it(
    analytics: Any, kind: str, operation: str, adopt: bool
) -> None:
    ai.configure(emit_spans=True)
    provider, apm = _provider(analytics)
    tracer = provider.get_tracer("app")

    def work() -> None:
        with ai.span(name="middleware", operation=operation):  # type: ignore[arg-type]
            tracer.start_span("provider", attributes=MODEL).end()

    with ai.ai_interaction(user_id="u"):
        if adopt:
            with tracer.start_as_current_span("outer", attributes=MODEL):
                model_call(kind, work)
        else:
            model_call(kind, work)
    assert provider.force_flush()
    assert len(apm.get_finished_spans()) == (2 if adopt else 1)
    assert sorted(names(analytics)) == sorted(
        ["middleware", "chat gpt-4o-mini" if kind == "wrapper" else "integration model"]
    )
    provider.shutdown()


def test_call_ancestry_stops_at_the_interaction_boundary(analytics: Any) -> None:
    ai.configure(emit_spans=True)
    provider, _ = _provider(analytics)
    tracer = provider.get_tracer("app")

    def work() -> None:
        with ai.ai_interaction(user_id="other"):
            with ai.span(name="middleware", operation="retrieval"):
                tracer.start_span("foreign provider", attributes=MODEL).end()

    with ai.ai_interaction(user_id="u"):
        model_call("wrapper", work)
    assert provider.force_flush()
    assert sorted(names(analytics)) == ["chat gpt-4o-mini", "foreign provider", "middleware"]
    provider.shutdown()


def _destination_case(kind: str, failure: str, inner: bool, analytics: Any) -> list[str]:
    ai.configure(emit_spans=True, analytics=None if failure == "no SDK client" else analytics.client)
    provider = TracerProvider()
    provider.add_span_processor(create_span_processor(analytics.client, processor="simple"))
    tracer = provider.get_tracer("app")
    calls: list[int] = []

    def work() -> None:
        calls.append(1)
        if inner:
            tracer.start_span("provider", attributes=MODEL).end()

    context = {"traits": {"blob": "a" * 40_000}} if failure == "oversized context" else None
    with ai.ai_interaction(user_id="u", context=context):
        if inner:
            model_call(kind, work)
        else:
            with tracer.start_as_current_span("outer", attributes=MODEL):
                model_call(kind, work)
    assert provider.force_flush()
    assert calls == [1]
    provider.shutdown()
    return names(analytics)


@pytest.mark.parametrize("inner", [False, True])
@pytest.mark.parametrize("failure", ["no SDK client", "oversized context"])
@pytest.mark.parametrize("kind", ["wrapper", "integration"])
def test_otel_exports_when_the_sdk_span_cannot_be_sent(
    analytics: Any, kind: str, failure: str, inner: bool
) -> None:
    got = _destination_case(kind, failure, inner, analytics)
    assert got == ["provider" if inner else "outer"]


@pytest.mark.parametrize("inner", [False, True])
@pytest.mark.parametrize("kind", ["wrapper", "integration"])
def test_a_client_that_fails_at_delivery_loses_the_replacing_span(
    analytics: Any, kind: str, inner: bool
) -> None:
    """Accepted limit: the SDK span is the one kept; if its own client fails, that span is lost."""
    ai.configure(emit_spans=True)
    attempts: list[str] = []

    class Failing:
        def __getattr__(self, name: str) -> Any:
            return getattr(analytics.client, name)

        def track(self, *args: Any, **kwargs: Any) -> Any:
            if kwargs.get("event") != "ai_otel_span":
                return analytics.client.track(*args, **kwargs)
            attempts.append("span")
            raise RuntimeError("SDK delivery failed")

    provider, _ = _provider(analytics)
    tracer = provider.get_tracer("app")

    def work() -> None:
        if inner:
            tracer.start_span("provider", attributes=MODEL).end()

    with ai.ai_interaction(user_id="u", analytics=Failing()):  # type: ignore[arg-type]
        if inner:
            model_call(kind, work)
        else:
            with tracer.start_as_current_span("outer", attributes=MODEL):
                model_call(kind, work)
    assert provider.force_flush()
    assert attempts == ["span"]
    assert names(analytics) == []
    provider.shutdown()
