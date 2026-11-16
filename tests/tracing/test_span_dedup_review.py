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
