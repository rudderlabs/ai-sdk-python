"""OpenTelemetry's weak owner bindings follow collected pause snapshots, like saved callbacks."""

import gc
import json
import weakref

import pytest

import rudderstack.ai as ai
from conftest import has_tracing_extra


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("timing", ["before_json", "after_json", "after_restore", "resume"])
@pytest.mark.parametrize("emit_spans", [False, True])
def test_inflight_span_after_collected_pause(analytics, processor, timing, emit_spans):
    if not has_tracing_extra():
        pytest.skip("requires tracing extra")
    from opentelemetry.sdk.trace import TracerProvider

    from rudderstack.ai.tracing import create_span_processor

    ai.configure(emit_spans=emit_spans, emit_llm_calls=True)
    ai.register_price("gpt-test", input_per_mtok=1, output_per_mtok=2)
    provider = TracerProvider()
    provider.add_span_processor(
        create_span_processor(analytics.client, processor=processor, product_events=True)
    )
    tracer = provider.get_tracer("collected-pause")
    current = ai.start_interaction(user_id="owner", capture_content=False)
    try:
        for cycle in range(3):
            with current.activate():
                span = tracer.start_span(
                    "model",
                    attributes={
                        "gen_ai.operation.name": "chat",
                        "gen_ai.provider.name": "openai",
                        "gen_ai.request.model": "gpt-test",
                        "gen_ai.response.id": f"response-{cycle}",
                        "gen_ai.usage.input_tokens": 10,
                        "gen_ai.usage.output_tokens": 2,
                    },
                )
            raw = current.pause()
            ref = weakref.ref(current)
            if timing == "before_json":
                del current
                gc.collect()
                assert ref() is None
            snapshot = json.loads(json.dumps(raw))
            if timing == "after_json":
                del current
                gc.collect()
                assert ref() is None
            if timing == "resume":
                current.resume()
            else:
                current = ai.start_interaction(resume=snapshot)
                gc.collect()
                assert ref() is None
            span.end()
            provider.force_flush()
            current.pause()
            segment = analytics.named("ai_response_received")[-1]["properties"]
            assert segment["llm_call_count"] == 1, (cycle, segment)
            assert segment["total_input_tokens"] == 10 and segment["total_output_tokens"] == 2
            assert segment["total_cost_usd"] == pytest.approx(0.000014)
        current.end()
        assert len(analytics.named("ai_llm_response_received")) == 3
    finally:
        provider.shutdown()
