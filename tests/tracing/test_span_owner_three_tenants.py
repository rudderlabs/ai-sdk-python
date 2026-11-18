import json
from contextvars import Context

import pytest
from opentelemetry.sdk.trace import TracerProvider

import rudderstack.ai as ai
from rudderstack.ai.tracing import create_span_processor


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit", [False, True])
@pytest.mark.parametrize("foreign_ambient", [False, True])
def test_three_tenants_sequential_ids(analytics, make_client, processor, emit, foreign_ambient):
    ai.configure(emit_spans=emit, emit_llm_calls=True, capture_content=True)
    clients = [make_client() for _ in range(3)]
    provider = TracerProvider()
    provider.add_span_processor(
        create_span_processor(analytics.client, processor=processor, product_events=True)
    )
    tracer = provider.get_tracer("check3")
    with ai.ai_interaction(interaction_id="ambient", user_id="foreign"):
        for interaction_id in ["1", "2"]:

            def start(tenant, interaction_id=interaction_id):
                return ai.start_interaction(
                    interaction_id=interaction_id,
                    user_id=f"tenant-{tenant}",
                    analytics=clients[tenant].client,
                )

            def span(tenant, interaction_id=interaction_id):
                def work():
                    return tracer.start_span(
                        "private",
                        attributes={
                            "rudderstack.interaction_id": interaction_id,
                            "gen_ai.operation.name": "chat",
                            "gen_ai.provider.name": "openai",
                            "gen_ai.request.model": "mock",
                            "gen_ai.completion.0.content": f"tenant-{tenant}-secret",
                        },
                    )

                return work() if foreign_ambient else Context().run(work)

            a = start(0)
            first = span(0)
            a.pause()
            b = start(1)
            b.pause()
            first.end()
            second = span(1)
            c = start(2)
            c.pause()
            second.end()
            b.end()
            third = span(2)
            a.end()
            third.end()
            c.end()
    assert provider.force_flush()
    provider.shutdown()
    for tenant, client in enumerate(clients):
        # A's span started with a unique owner; B and C started while the ID was ambiguous.
        assert len(client.named("ai_llm_response_received")) == (2 if tenant == 0 else 0)
        for other in range(3):
            if other != tenant:
                assert f"tenant-{other}-secret" not in json.dumps(client.events)


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("emit", [False, True])
@pytest.mark.parametrize("foreign_ambient", [False, True])
def test_paused_replacement_end_preserves_older_owner(
    analytics, make_client, processor, emit, foreign_ambient
):
    ai.configure(emit_spans=emit, emit_llm_calls=True, capture_content=True)
    clients = [make_client() for _ in range(3)]
    a = ai.start_interaction(interaction_id="shared", user_id="tenant-a", analytics=clients[0].client)
    a.pause()
    b = ai.start_interaction(interaction_id="shared", user_id="tenant-b", analytics=clients[1].client)
    b.pause()
    b.end()
    provider = TracerProvider()
    provider.add_span_processor(
        create_span_processor(analytics.client, processor=processor, product_events=True)
    )
    with ai.ai_interaction(interaction_id="ambient", user_id="foreign"):

        def work():
            return provider.get_tracer("check3").start_span(
                "a-private",
                attributes={
                    "rudderstack.interaction_id": "shared",
                    "gen_ai.operation.name": "chat",
                    "gen_ai.provider.name": "openai",
                    "gen_ai.request.model": "mock",
                    "gen_ai.completion.0.content": "A_SECRET",
                },
            )

        pending = work() if foreign_ambient else Context().run(work)
        c = ai.start_interaction(interaction_id="shared", user_id="tenant-c", analytics=clients[2].client)
        pending.end()
        a.end()
        c.end()
    assert provider.force_flush()
    provider.shutdown()
    assert "A_SECRET" not in json.dumps(clients[2].events), json.dumps(clients[2].events)
    assert clients[2].named("ai_llm_response_received") == []
    assert len(clients[0].named("ai_llm_response_received")) == 1
