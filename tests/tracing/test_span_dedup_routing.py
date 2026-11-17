"""Dedup honours an OTel span's own ``rudderstack.interaction_id`` (SDK-6799 part 3).

A model span the app routed to another interaction (open, ended, paused or unknown) is never covered or
adopted by the ambient interaction's SDK call. No ID, or the ambient interaction's own, dedups as before.
"""

from __future__ import annotations

from typing import Any

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider

import rudderstack.ai as ai
from rudderstack.ai._intercept import BaseStreamObserver, build_interceptor
from rudderstack.ai._span import activate, begin_integration, finish_integration
from rudderstack.ai.tracing import create_span_processor


def local_call(owner: str, work: Any) -> str:
    """One SDK model call of the ambient interaction doing ``work`` inside; returns its span name."""
    if owner == "integration":
        handle = begin_integration(
            ai.current_interaction(), "local model", "chat", None, {"gen_ai.request.model": "m"}
        )
        with activate(handle):
            work()
        finish_integration(handle)
        return "local model"

    def response(i: Any, result: Any, model: Any, started: int, kwargs: Any) -> None:
        i.record_call(provider="openai", model=model, requested_model=model, started_ns=started, **result)

    def create(**kwargs: Any) -> Any:
        work()
        return {"response_id": "local-response", "input_tokens": 2, "output_tokens": 1}

    build_interceptor(
        provider="openai",
        integration="openai",
        analytics=None,
        on_response=response,
        make_observer=lambda i, e, m, s, k: BaseStreamObserver(i, e, m, "openai"),
    )(create)(model="local-model")
    return "chat local-model"


def model_span(tracer: Any, interaction_id: str | None) -> Any:
    attributes: dict[str, Any] = {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": "openai",
        "gen_ai.request.model": "foreign-model",
        "gen_ai.response.model": "foreign-model",
        "gen_ai.response.id": "foreign-response",
        "gen_ai.usage.input_tokens": 6,
        "gen_ai.usage.output_tokens": 4,
    }
    if interaction_id is not None:
        attributes["rudderstack.interaction_id"] = interaction_id
    return tracer.start_span("otel model", attributes=attributes)


def run(analytics: Any, order: str, owner: str, processor: str, route: str, emit_spans: bool = True) -> Any:
    ai.configure(emit_spans=emit_spans)
    provider = TracerProvider()
    provider.add_span_processor(
        create_span_processor(analytics.client, processor=processor, product_events=True)
    )
    tracer = provider.get_tracer("app")
    foreign = ai.start_interaction(user_id="foreign-user")
    if route == "ended":
        foreign.end()
    if route == "paused":
        foreign.pause()
    result: dict[str, Any] = {"foreign": foreign}
    with ai.ai_interaction(user_id="local-user") as local:
        target = {"unknown": "no-such-interaction", "ambient": local.id, "none": None}.get(route, foreign.id)
        if order == "inner":
            result["sdk"] = local_call(owner, lambda: model_span(tracer, target).end())
        else:
            span = result["otel"] = model_span(tracer, target)
            with trace.use_span(span, end_on_exit=False):
                result["sdk"] = local_call(owner, lambda: None)
            span.end()
    if route == "paused":
        foreign.resume()
    if route != "ended":
        foreign.end()
    assert provider.force_flush()
    provider.shutdown()
    result["spans"] = [e["properties"] for e in analytics.named("ai_otel_span")]
    return result


def answers(analytics: Any, user: str) -> list[int]:
    return [
        e["properties"]["llm_call_count"]
        for e in analytics.named("ai_response_received")
        if e.get("userId") == user
    ]


@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("route", ["foreign", "ended", "paused", "unknown"])
@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("owner", ["wrapper", "integration"])
@pytest.mark.parametrize("order", ["inner", "outer"])
def test_a_span_routed_to_another_interaction_is_never_covered_or_adopted(
    analytics: Any, order: str, owner: str, processor: str, route: str, emit_spans: bool
) -> None:
    result = run(analytics, order, owner, processor, route, emit_spans)
    names = sorted(s["span_name"] for s in result["spans"])
    assert names == (sorted(["otel model", result["sdk"]]) if emit_spans else ["otel model"])
    if order == "outer" and emit_spans:
        [foreign_span] = [s for s in result["spans"] if s["span_name"] == "otel model"]
        [sdk] = [s for s in result["spans"] if s["span_name"] == result["sdk"]]
        assert sdk["span_id"] != foreign_span["span_id"]
    # Product events route as before: an open foreign interaction counts the span's call.
    if route == "foreign":
        assert answers(analytics, "foreign-user") == [1]
    if owner == "wrapper":
        assert answers(analytics, "local-user") == [1]


@pytest.mark.parametrize("route", ["ambient", "none"])
@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("owner", ["wrapper", "integration"])
@pytest.mark.parametrize("order", ["inner", "outer"])
def test_no_id_or_the_ambient_id_dedups_with_the_ambient_call(
    analytics: Any, order: str, owner: str, processor: str, route: str
) -> None:
    result = run(analytics, order, owner, processor, route)
    [only] = result["spans"]
    assert only["span_name"] == result["sdk"]
    if order == "outer":
        context = result["otel"].get_span_context()
        assert (only["trace_id"], only["span_id"]) == (f"{context.trace_id:032x}", f"{context.span_id:016x}")
