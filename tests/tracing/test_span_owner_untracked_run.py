"""A run refused at max_open_interactions runs untracked; its detached spans never reach a tracked
same-ID tenant (SDK-7017). Tenants A and B share every ID, each with its own client."""

import gc
import json
import weakref
from contextvars import Context

import pytest
from opentelemetry.sdk.trace import TracerProvider

import rudderstack.ai as ai
from rudderstack.ai.tracing import create_span_processor

IDENTITY = {
    "interaction_id": "shared",
    "user_id": "shared-user",
    "anonymous_id": "shared-anonymous",
    "conversation_id": "shared-conversation",
}
MODEL = {"openinference.span.kind": "LLM", "gen_ai.request.model": "mock"}


def setup(analytics, processor, emit_spans):
    ai.configure(
        emit_spans=emit_spans,
        emit_llm_calls=True,
        capture_content=True,
        redact=False,
        limits={"max_open_interactions": 1},
    )
    provider = TracerProvider()
    span_processor = create_span_processor(analytics.client, processor=processor, product_events=True)
    provider.add_span_processor(span_processor)
    return provider, span_processor


def tracked(interaction):
    return interaction.record_call(provider="openai", model="mock")


def detached(provider, tenant, late):
    """Start ``tenant``'s model span outside any interaction; return it with what is still to set."""
    work = {**MODEL, "gen_ai.completion.0.content": f"{tenant}_PRIVATE_OUTPUT"}
    named = {"rudderstack.interaction_id": IDENTITY["interaction_id"]}
    initial, rest = (work, named) if late else ({**work, **named}, {})
    span = Context().run(
        provider.get_tracer("untracked").start_span, f"{tenant} detached", attributes=initial
    )
    return span, rest


def calls(client):
    return sum(e["properties"].get("llm_call_count", 0) for e in client.named("ai_response_received"))


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("late", [False, True])
def test_refused_runs_span_never_reaches_the_tracked_tenant(
    analytics, make_client, processor, emit_spans, late
):
    provider, span_processor = setup(analytics, processor, emit_spans)
    clients = {label: make_client() for label in "AB"}
    a = ai.start_interaction(**IDENTITY, analytics=clients["A"].client)
    b = ai.start_interaction(**IDENTITY, analytics=clients["B"].client)
    try:
        assert b._untracked  # refused at the cap
        span, rest = detached(provider, "B", late)
        span.set_attributes(rest)
        span.end()
        b.end()
        a.end()
        assert provider.force_flush()
        assert "B_PRIVATE" not in json.dumps(clients["A"].events), clients["A"].events
        assert calls(clients["A"]) == 0
        assert not clients["A"].named("ai_llm_response_received")
        assert not span_processor._owners
    finally:
        b.end()
        a.end()
        provider.shutdown()


def test_refused_run_takes_no_slot(analytics, make_client):
    ai.configure(limits={"max_open_interactions": 1})
    a = ai.start_interaction(**IDENTITY, analytics=make_client().client)
    b = ai.start_interaction(**IDENTITY, analytics=make_client().client)
    try:
        assert tracked(a)
        assert not tracked(b)
        c = ai.start_interaction(user_id="c")
        assert not tracked(c)  # A still holds the only slot; B's entry counts nowhere
        c.end()
        a.end()
        d = ai.start_interaction(user_id="d")
        assert tracked(d)  # B is still open and refused, but it takes no slot
        d.end()
    finally:
        b.end()
        a.end()


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("released", ["ended", "collected"])
@pytest.mark.parametrize("late", [False, True])
def test_tracked_tenant_gets_its_spans_once_the_refused_run_is_gone(
    analytics, make_client, processor, emit_spans, released, late
):
    provider, span_processor = setup(analytics, processor, emit_spans)
    clients = {label: make_client() for label in "AB"}
    a = ai.start_interaction(**IDENTITY, analytics=clients["A"].client)
    b = ai.start_interaction(**IDENTITY, analytics=clients["B"].client)
    try:
        assert b._untracked
        if released == "ended":
            b.end()
        else:
            ref = weakref.ref(b)
            del b
            gc.collect()
            assert ref() is None
        span, rest = detached(provider, "A", late)  # started after B is gone
        span.set_attributes(rest)
        span.end()
        a.end()
        assert provider.force_flush()
        assert len(clients["A"].named("ai_llm_response_received")) == 1
        assert "A_PRIVATE_OUTPUT" in json.dumps(clients["A"].events)
        assert not clients["B"].events
        assert not span_processor._owners
    finally:
        a.end()
        provider.shutdown()
