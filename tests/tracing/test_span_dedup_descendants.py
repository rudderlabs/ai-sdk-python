"""Descendants of a covered OTel model span, and children already sent under it (SDK-6799 part 3)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import rudderstack.ai as ai
from rudderstack.ai._span import activate, begin_integration, finish_integration
from rudderstack.ai.tracing import create_span_processor

COMPLETION = {
    "id": "r",
    "model": "m",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
}


def model_call(kind: str, interaction: Any, work: Any) -> str:
    """One SDK model call doing ``work`` inside; returns its span name."""
    if kind == "integration":
        sdk = begin_integration(interaction, "SDK model", "chat")
        with activate(sdk):
            work()
        finish_integration(sdk)
        return "SDK model"
    from rudderstack.ai.openai import wrap_openai

    def create(**kwargs: Any) -> Any:
        work()
        return COMPLETION

    wrap_openai(
        SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    ).chat.completions.create(model="m", messages=[])
    return "chat m"


def exported(analytics: Any) -> list[dict[str, Any]]:
    return [e["properties"] for e in analytics.named("ai_otel_span")]


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("order", ["before-model-end", "after-model-end", "after-sdk-end"])
@pytest.mark.parametrize("operation", ["execute_tool", "retrieval", "invoke_agent"])
@pytest.mark.parametrize("kind", ["wrapper", "integration"])
def test_keeps_the_covered_subtree_under_the_sdk_call(
    analytics: Any, kind: str, operation: str, order: str, processor: str
) -> None:
    ai.configure(emit_spans=True)
    apm = InMemorySpanExporter()
    callbacks: list[Any] = []

    def seen(span: Any, value: Any) -> Any:
        callbacks.append(span)
        return value

    provider = TracerProvider()
    provider.add_span_processor(
        create_span_processor(
            analytics.client,
            processor=processor,
            filter=lambda s: seen(s, True),
            resolve_identity=lambda s: seen(s, {"user_id": "u"}),
            extra_properties=lambda s: seen(s, {}),
        )
    )
    provider.add_span_processor(SimpleSpanProcessor(apm))
    tracer = provider.get_tracer("app")
    finish: list[Any] = []

    def work() -> None:
        parent = tracer.start_span("OTel model", attributes={"gen_ai.operation.name": "chat"})
        with trace.use_span(parent, end_on_exit=False):
            child = tracer.start_span("child", attributes={"gen_ai.operation.name": operation})
            with trace.use_span(child, end_on_exit=False):
                grandchild = tracer.start_span("grandchild", attributes={"gen_ai.operation.name": operation})
            if order != "before-model-end":
                parent.end()
            finish.append(lambda: (grandchild.end(), child.end()))
            if order != "after-sdk-end":
                finish.pop()()
        parent.end()

    with ai.ai_interaction(user_id="u") as interaction:
        sdk_name = model_call(kind, interaction, work)
        while finish:
            finish.pop()()
    assert provider.force_flush()
    spans = exported(analytics)
    sdk = next(s for s in spans if s["span_name"] == sdk_name)
    assert len(spans) == 3
    assert not [s for s in spans if s["span_name"] == "OTel model"]
    child_id = next(s for s in spans if s["span_name"] == "child")["span_id"]
    for span in spans:
        if span is sdk:
            continue
        parent_id = child_id if span["span_name"] == "grandchild" else sdk["span_id"]
        assert (span["parent_span_id"], span["trace_id"]) == (parent_id, sdk["trace_id"])
        otlp = span["otlp"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
        assert (otlp["traceId"], otlp["parentSpanId"]) == (sdk["trace_id"], parent_id)
    app = {s.name: s for s in apm.get_finished_spans()}
    assert sorted(app) == ["OTel model", "child", "grandchild"]
    original = app["OTel model"].get_span_context()
    for name, parent in (("child", app["OTel model"]), ("grandchild", app["child"])):
        span = app[name]
        assert span.parent is not None
        assert span.parent.span_id == parent.get_span_context().span_id
        assert span.get_span_context().trace_id == original.trace_id
        # User callbacks receive the app's span, not the delivery projection.
        mine = [s for s in callbacks if s.name == name]
        assert len(mine) == 3
        assert {s.get_span_context().trace_id for s in mine} == {original.trace_id}
    provider.shutdown()


class _EarlyChild(SpanProcessor):
    """An earlier processor that starts and ends a child of the model span in its start hook."""

    def __init__(self, operation: str, end_inside_start: bool) -> None:
        self.operation, self.end_inside_start = operation, end_inside_start
        self.tracer: Any = None

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        if span.name == "early child" and self.end_inside_start:
            span.end()
        if span.name != "OTel model":
            return
        context = trace.set_span_in_context(span, parent_context)
        self.tracer.start_span(
            "early child", context, attributes={"gen_ai.operation.name": self.operation}
        ).end()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        # Nothing is buffered. OTel 1.30's base returns None, which stops the provider's flush early.
        return True

    def on_end(self, span: ReadableSpan) -> None:
        pass


@pytest.mark.parametrize("end_inside_start", [False, True])
@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("operation", ["execute_tool", "retrieval", "invoke_agent"])
@pytest.mark.parametrize("kind", ["wrapper", "integration"])
def test_an_early_child_already_sent_keeps_its_otel_parent(
    analytics: Any, kind: str, operation: str, processor: str, end_inside_start: bool
) -> None:
    ai.configure(emit_spans=True)
    apm = InMemorySpanExporter()
    early = _EarlyChild(operation, end_inside_start)
    provider = TracerProvider()
    provider.add_span_processor(early)
    provider.add_span_processor(create_span_processor(analytics.client, processor=processor))
    provider.add_span_processor(SimpleSpanProcessor(apm))
    tracer = early.tracer = provider.get_tracer("app")

    def work() -> None:
        with tracer.start_as_current_span("OTel model", attributes={"gen_ai.operation.name": "chat"}):
            pass

    with ai.ai_interaction(user_id="u") as interaction:
        sdk_name = model_call(kind, interaction, work)
    assert provider.force_flush()
    spans = exported(analytics)
    child = next(s for s in spans if s["span_name"] == "early child")
    parent = next(s for s in spans if s["span_id"] == child["parent_span_id"])
    assert child["trace_id"] == parent["trace_id"]
    assert len(spans) == (3 if processor == "simple" else 2)
    assert parent["span_name"] == ("OTel model" if processor == "simple" else sdk_name)
    app = {s.name: s for s in apm.get_finished_spans()}
    original, original_child = app["OTel model"], app["early child"]
    assert original_child.parent is not None
    assert original_child.parent.span_id == original.get_span_context().span_id
    assert original_child.get_span_context().trace_id == original.get_span_context().trace_id
    provider.shutdown()


@pytest.mark.parametrize("delayed", [False, True])
@pytest.mark.parametrize("processor", ["simple", "batch"])
def test_children_an_admission_hook_starts_keep_the_tree(
    analytics: Any, processor: str, delayed: bool
) -> None:
    covered: list[Any] = []
    started: list[Any] = []
    runs: list[int] = []

    def redact(text: str) -> str:
        if not covered or runs:
            return text
        runs.append(1)
        child = tracer.start_span(
            "redactor child",
            trace.set_span_in_context(covered[0]),
            attributes={"gen_ai.operation.name": "execute_tool"},
        )
        deep = tracer.start_span(
            "redactor deep",
            trace.set_span_in_context(child),
            attributes={"gen_ai.operation.name": "retrieval"},
        )
        started.extend([deep, child])
        if not delayed:
            deep.end()
            child.end()
        return text

    class Capture(SpanProcessor):
        def on_start(self, span: Span, parent_context: Context | None = None) -> None:
            if span.name == "covered":
                covered.append(span)

        def force_flush(self, timeout_millis: int = 30000) -> bool:
            return True  # as _EarlyChild: OTel 1.30's base returns None

    ai.configure(emit_spans=True, capture_content=True, redact=redact)
    provider = TracerProvider()
    provider.add_span_processor(Capture())
    provider.add_span_processor(create_span_processor(analytics.client, processor=processor))
    provider.add_span_processor(SimpleSpanProcessor(InMemorySpanExporter()))
    tracer = provider.get_tracer("app")
    with ai.ai_interaction(user_id="u") as interaction:
        sdk = begin_integration(interaction, "SDK model", "chat", None, {"gen_ai.input.messages": "hello"})
        with activate(sdk):
            tracer.start_span("covered", attributes={"gen_ai.operation.name": "chat"}).end()
        finish_integration(sdk)
        for span in started:
            span.end()
    assert provider.force_flush()
    assert runs == [1]
    spans = exported(analytics)
    for span in spans:
        if span["parent_span_id"]:
            parent = next(p for p in spans if p["span_id"] == span["parent_span_id"])
            assert span["trace_id"] == parent["trace_id"]
    assert len(spans) == (4 if processor == "simple" and not delayed else 3)
    provider.shutdown()
