import json
from contextvars import Context

import pytest
from opentelemetry.sdk.trace import TracerProvider

import rudderstack.ai as ai
from rudderstack.ai.tracing import create_span_processor

CHAT = {
    "gen_ai.operation.name": "chat",
    "gen_ai.provider.name": "openai",
    "gen_ai.request.model": "mock",
}
IDENTITY = {
    "interaction_id": "1",
    "user_id": "user-1",
    "anonymous_id": "anon-1",
    "conversation_id": "conversation-1",
}


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("restore", ["none", "a", "b"])
@pytest.mark.parametrize("ambient", ["detached", "foreign", "matching"])
@pytest.mark.parametrize("late_role", [False, True])
def test_ambiguous_start_cannot_redirect_after_its_tenant_ends(
    analytics, make_client, processor, emit_spans, restore, ambient, late_role
):
    ai.configure(emit_spans=emit_spans, emit_llm_calls=True, capture_content=True, redact=False)
    ca, cb = make_client(), make_client()
    a = ai.start_interaction(**IDENTITY, analytics=ca.client)
    snapshot_a = json.loads(json.dumps(a.pause()))
    b = ai.start_interaction(**IDENTITY, analytics=cb.client)
    snapshot_b = json.loads(json.dumps(b.pause()))
    # Token-less snapshots (old ones, storage that drops unknown keys) keep the ambiguity rule.
    snapshot_a.pop("pause_token")
    snapshot_b.pop("pause_token")
    provider = TracerProvider()
    provider.add_span_processor(
        create_span_processor(analytics.client, processor=processor, product_events=True)
    )
    revived = None
    try:
        if restore != "none":
            revived = ai.start_interaction(
                resume=snapshot_a if restore == "a" else snapshot_b,
                analytics=ca.client if restore == "a" else cb.client,
            )
            revived.end()

        def start():
            attributes = {
                **CHAT,
                "rudderstack.interaction_id": "1",
                "gen_ai.prompt.0.role": "user",
                "gen_ai.prompt.0.content": "B_PRIVATE_INPUT",
                "gen_ai.completion.0.content": "B_PRIVATE_OUTPUT",
            }
            return provider.get_tracer("collision").start_span(
                "B private model",
                attributes={"rudderstack.interaction_id": "1"} if late_role else attributes,
            )

        if ambient == "detached":
            pending = Context().run(start)
        elif ambient == "matching":
            with b.activate():
                pending = start()
        else:
            with ai.ai_interaction(interaction_id="foreign", user_id="foreign", analytics=analytics.client):
                pending = start()
        if ambient == "matching":
            if late_role:
                pending.set_attributes(
                    {
                        "openinference.span.kind": "LLM",
                        "gen_ai.prompt.0.content": "B_PRIVATE_INPUT",
                        "gen_ai.completion.0.content": "B_PRIVATE_OUTPUT",
                    }
                )
            pending.end()
        b.end()
        if ambient != "matching":
            if late_role:
                pending.set_attributes(
                    {
                        "openinference.span.kind": "LLM",
                        "gen_ai.prompt.0.content": "B_PRIVATE_INPUT",
                        "gen_ai.completion.0.content": "B_PRIVATE_OUTPUT",
                    }
                )
            pending.end()
        a.end()
        assert provider.force_flush()
        if ambient == "matching":
            assert len(cb.named("ai_llm_response_received")) == 1
            own = json.dumps(cb.named("ai_llm_response_received"))
            assert "B_PRIVATE_INPUT" in own
            assert "B_PRIVATE_OUTPUT" in own
        assert "B_PRIVATE_INPUT" not in json.dumps(ca.events), json.dumps(ca.events)
        assert "B_PRIVATE_OUTPUT" not in json.dumps(ca.events), json.dumps(ca.events)
    finally:
        a.end()
        b.end()
        if revived is not None:
            revived.end()
        provider.shutdown()


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("restore", ["a", "b"])
def test_original_snapshot_collision_is_privacy_safe(analytics, make_client, processor, emit_spans, restore):
    ai.configure(emit_spans=emit_spans, emit_llm_calls=True, capture_content=True, redact=False)
    ca, cb = make_client(), make_client()
    a = ai.start_interaction(**IDENTITY, analytics=ca.client)
    sa = json.loads(json.dumps(a.pause()))
    b = ai.start_interaction(**IDENTITY, analytics=cb.client)
    sb = json.loads(json.dumps(b.pause()))
    sa.pop("pause_token")  # token-less: identical twins stay ambiguous
    sb.pop("pause_token")
    revived = ai.start_interaction(
        resume=sa if restore == "a" else sb,
        analytics=ca.client if restore == "a" else cb.client,
    )
    foreign = ca if restore == "a" else cb
    other = b if restore == "a" else a
    revived.end()
    provider = TracerProvider()
    provider.add_span_processor(
        create_span_processor(analytics.client, processor=processor, product_events=True)
    )
    try:
        Context().run(
            lambda: (
                provider.get_tracer("collision")
                .start_span(
                    "private follow-up",
                    attributes={
                        **CHAT,
                        "rudderstack.interaction_id": other.id,
                        "gen_ai.completion.0.content": "OTHER_TENANT_PRIVATE_OUTPUT",
                    },
                )
                .end()
            )
        )
        a.end()
        b.end()
        assert provider.force_flush()
        assert "OTHER_TENANT_PRIVATE_OUTPUT" not in json.dumps(foreign.events)
    finally:
        a.end()
        b.end()
        revived.end()
        provider.shutdown()
