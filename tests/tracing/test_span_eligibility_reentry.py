"""Eligibility runs capture and redaction hooks, which can end the OTel span, call or interaction."""

from __future__ import annotations

from typing import Any

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider

import rudderstack.ai as ai
from rudderstack.ai._span import activate, begin_integration, finish_integration
from rudderstack.ai.tracing import create_span_processor

MODEL = {"gen_ai.operation.name": "chat", "gen_ai.provider.name": "openai"}


def configure(hook: list[Any]) -> None:
    def redact(text: str) -> str:
        if hook:
            hook.pop()()
        return text

    ai.configure(emit_spans=True, capture_content=True, redact=redact)


@pytest.mark.parametrize("kind", ["simple", "batch"])
def test_an_otel_span_ended_by_an_admission_hook_is_never_adopted(analytics: Any, kind: str) -> None:
    hook: list[Any] = []
    configure(hook)
    provider = TracerProvider()
    provider.add_span_processor(create_span_processor(analytics.client, processor=kind))
    with ai.ai_interaction(user_id="u") as interaction:
        outer = provider.get_tracer("app").start_span("outer", attributes=MODEL)
        with trace.use_span(outer, end_on_exit=False):
            hook.append(outer.end)
            model = begin_integration(interaction, "model", "chat", None, {"gen_ai.input.messages": "hello"})
            finish_integration(model)
        outer.end()
    assert provider.force_flush()
    assert not hook
    spans = [e["properties"] for e in analytics.named("ai_otel_span")]
    assert sorted(s["span_name"] for s in spans) == ["model", "outer"]
    assert len({(s["trace_id"], s["span_id"]) for s in spans}) == 2
    provider.shutdown()


@pytest.mark.parametrize("ends", ["call", "interaction"])
def test_a_call_ended_by_an_admission_hook_never_covers_an_otel_span(analytics: Any, ends: str) -> None:
    hook: list[Any] = []
    configure(hook)
    provider = TracerProvider()
    provider.add_span_processor(create_span_processor(analytics.client, processor="simple"))
    with ai.ai_interaction(user_id="u") as interaction:
        model = begin_integration(interaction, "model", "chat", None, {"gen_ai.input.messages": "hello"})
        hook.append((lambda: finish_integration(model)) if ends == "call" else interaction.end)
        with activate(model):
            provider.get_tracer("app").start_span("inner", attributes=MODEL).end()
        finish_integration(model)
    assert provider.force_flush()
    assert not hook
    assert sorted(e["properties"]["span_name"] for e in analytics.named("ai_otel_span")) == ["inner", "model"]
    provider.shutdown()
