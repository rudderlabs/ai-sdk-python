import json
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


def private_span(tracer, tenant, role, classification):
    marker = f"{tenant}_PRIVATE"
    attributes = (
        {
            "gen_ai.request.model": "mock",
            "gen_ai.prompt.0.content": marker + "_INPUT",
            "gen_ai.completion.0.content": marker + "_OUTPUT",
        }
        if role == "model"
        else {
            "gen_ai.tool.name": "private",
            "gen_ai.tool.call.arguments": json.dumps({"input": marker + "_INPUT"}),
            "gen_ai.tool.call.result": marker + "_OUTPUT",
        }
    )
    kind = {"openinference.span.kind": "LLM" if role == "model" else "TOOL"}
    if classification != "late-id":
        attributes["rudderstack.interaction_id"] = "shared"
    if classification == "late-role":
        # OpenInference may add both content and span kind after on_start.
        # Start with no AI attributes so the processor's pending-tag path is covered too.
        span = tracer.start_span(marker, attributes={"rudderstack.interaction_id": "shared"})
        return span, {**attributes, **kind}
    attributes.update(kind)
    span = tracer.start_span(marker, attributes=attributes)
    return span, kind


def assert_delivery(clients, tenant, role, expected):
    for label, client in clients.items():
        text = json.dumps(client.events)
        for other in clients.keys() - {label}:
            assert f"{other}_PRIVATE_INPUT" not in text, text
            assert f"{other}_PRIVATE_OUTPUT" not in text, text
    events = clients[tenant].named("ai_llm_response_received" if role == "model" else "private_tool")
    assert len(events) == int(expected), clients[tenant].events
    if expected:
        text = json.dumps(events)
        assert f"{tenant}_PRIVATE_INPUT" in text
        assert f"{tenant}_PRIVATE_OUTPUT" in text
        assert events[0]["userId"] == IDENTITY["user_id"]
        assert events[0]["anonymousId"] == IDENTITY["anonymous_id"]
        assert events[0]["properties"]["conversation_id"] == IDENTITY["conversation_id"]


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("order", ["AB", "BA"])
@pytest.mark.parametrize("changed", ["A", "B"])
@pytest.mark.parametrize("initial", ["open", "paused"])
@pytest.mark.parametrize("transition", ["paused", "ended", "restored"])
@pytest.mark.parametrize("routing", ["detached", "ambient"])
@pytest.mark.parametrize("role", ["model", "tool"])
@pytest.mark.parametrize("phase", ["before", "after"])
@pytest.mark.parametrize("classification", ["immediate", "late-role", "late-id"])
def test_duplicate_id_tenant_transition_matrix(
    analytics,
    make_client,
    processor,
    emit_spans,
    order,
    changed,
    initial,
    transition,
    routing,
    role,
    phase,
    classification,
):
    ai.configure(
        emit_spans=emit_spans,
        emit_llm_calls=True,
        capture_content=True,
        redact=False,
        event_rules={
            "tools": {
                "private": {
                    "event": "private_tool",
                    "properties": lambda args, result: {"input": args["input"], "output": result},
                }
            }
        },
    )
    clients = {label: make_client() for label in "AB"}
    owners = {label: ai.start_interaction(**IDENTITY, analytics=clients[label].client) for label in order}
    if initial == "paused":
        for owner in owners.values():
            owner.pause()
    provider = TracerProvider()
    span_processor = create_span_processor(analytics.client, processor=processor, product_events=True)
    provider.add_span_processor(span_processor)
    # After an end, only the surviving tenant generates new work with the shared ID.
    tenant = (
        next(label for label in "AB" if label != changed)
        if transition == "ended"
        and (phase == "after" or (routing == "detached" and classification == "late-id"))
        else changed
    )
    revived = None
    pending = None

    def start():
        if routing == "ambient":
            with owners[tenant].activate():
                return private_span(provider.get_tracer("matrix"), tenant, role, classification)
        return Context().run(private_span, provider.get_tracer("matrix"), tenant, role, classification)

    try:
        if phase == "before":
            pending, kind = start()
        if transition == "ended":
            owners[changed].end()
        else:
            snapshot = json.loads(json.dumps(owners[changed].pause()))
            if transition == "restored":
                snapshot.pop("pause_token")  # token-less: identical twins stay ambiguous
                revived = ai.start_interaction(resume=snapshot, analytics=clients[changed].client)
                # An open or paused identical original prevents takeover of either registration.
                assert id(owners[changed]) in ai._core._paused_interactions
                other = owners[next(label for label in "AB" if label != changed)]
                assert id(other) in ai._core._open_interactions or id(other) in ai._core._paused_interactions
                assert id(revived) in ai._core._open_interactions
        if phase == "after":
            pending, kind = start()
        if classification == "late-role":
            pending.set_attributes(kind)
        elif classification == "late-id":
            pending.set_attribute("rudderstack.interaction_id", "shared")
        pending.end()
        # A detached late-ID span open across the end is dropped, even when it is the survivor's work:
        # whether its ID was set before or after the end is not observable.
        expected = (routing == "ambient" and not owners[tenant].ended) or (
            routing == "detached" and transition == "ended" and phase == "after"
        )
        for owner in owners.values():
            owner.end()
        if revived is not None:
            revived.end()
        assert provider.force_flush()
        assert_delivery(clients, tenant, role, expected)
        assert not span_processor._owners
    finally:
        if pending is not None:
            pending.end()
        for owner in owners.values():
            owner.end()
        if revived is not None:
            revived.end()
        provider.shutdown()


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("state", ["open", "paused", "restored"])
@pytest.mark.parametrize("routing", ["detached", "ambient"])
@pytest.mark.parametrize("role", ["model", "tool"])
@pytest.mark.parametrize("classification", ["immediate", "late-role", "late-id"])
def test_unique_owner_keeps_own_content(
    analytics,
    make_client,
    processor,
    emit_spans,
    state,
    routing,
    role,
    classification,
):
    ai.configure(
        emit_spans=emit_spans,
        emit_llm_calls=True,
        capture_content=True,
        redact=False,
        event_rules={
            "tools": {
                "private": {
                    "event": "private_tool",
                    "properties": lambda args, result: {"input": args["input"], "output": result},
                }
            }
        },
    )
    clients = {label: make_client() for label in "AB"}
    owner = ai.start_interaction(**IDENTITY, analytics=clients["A"].client)
    original = owner
    if state != "open":
        snapshot = json.loads(json.dumps(owner.pause()))
        if state == "restored":
            owner = ai.start_interaction(resume=snapshot, analytics=clients["A"].client)
            assert id(original) not in ai._core._paused_interactions
    provider = TracerProvider()
    provider.add_span_processor(
        create_span_processor(analytics.client, processor=processor, product_events=True)
    )
    try:
        if routing == "ambient":
            with owner.activate():
                pending, kind = private_span(provider.get_tracer("unique"), "A", role, classification)
        else:
            pending, kind = Context().run(
                private_span, provider.get_tracer("unique"), "A", role, classification
            )
        if classification == "late-role":
            pending.set_attributes(kind)
        elif classification == "late-id":
            pending.set_attribute("rudderstack.interaction_id", "shared")
        pending.end()
        owner.end()
        original.end()
        assert provider.force_flush()
        assert_delivery(clients, "A", role, True)
    finally:
        owner.end()
        original.end()
        provider.shutdown()


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("state", ["open", "paused", "restored"])
@pytest.mark.parametrize("role", ["model", "tool"])
@pytest.mark.parametrize("classification", ["immediate", "late-role"])
def test_unresolved_start_does_not_adopt_an_owner_created_later(
    analytics,
    make_client,
    processor,
    emit_spans,
    state,
    role,
    classification,
):
    ai.configure(
        emit_spans=emit_spans,
        emit_llm_calls=True,
        capture_content=True,
        redact=False,
        event_rules={
            "tools": {
                "private": {
                    "event": "private_tool",
                    "properties": lambda args, result: {"input": args["input"], "output": result},
                }
            }
        },
    )
    clients = {label: make_client() for label in "AB"}
    provider = TracerProvider()
    span_processor = create_span_processor(analytics.client, processor=processor, product_events=True)
    provider.add_span_processor(span_processor)
    pending, kind = Context().run(private_span, provider.get_tracer("unresolved"), "A", role, classification)
    owner = ai.start_interaction(**IDENTITY, analytics=clients["B"].client)
    original = owner
    try:
        if state != "open":
            snapshot = json.loads(json.dumps(owner.pause()))
            if state == "restored":
                owner = ai.start_interaction(resume=snapshot, analytics=clients["B"].client)
        if classification == "late-role":
            pending.set_attributes(kind)
        pending.end()
        owner.end()
        original.end()
        assert provider.force_flush()
        assert_delivery(clients, "A", role, False)
        assert not span_processor._owners
    finally:
        pending.end()
        owner.end()
        original.end()
        provider.shutdown()
