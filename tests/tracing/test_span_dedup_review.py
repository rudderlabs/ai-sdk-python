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
