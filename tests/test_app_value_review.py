"""Regression coverage for filtered app values and restored context precedence."""

from __future__ import annotations

from typing import Any

import pytest

import rudderstack.ai as ai


class Raises(dict[str, Any]):
    reads = 0

    def items(self) -> Any:
        self.reads += 1
        raise ValueError("app getter failed")


@pytest.mark.parametrize(
    ("slot", "key", "capture"),
    [
        ("end", "feedback_text", False),
        ("pause", "feedback_text", False),
        ("action", "feedback_text", False),
        ("action", "feedback_type", True),
        ("end", "response_status", False),
        ("pause", "response_status", False),
        ("trace", "span_id", False),
        ("trace_callback", "span_id", False),
    ],
)
def test_filtered_values_are_never_walked(analytics: Any, slot: str, key: str, capture: bool) -> None:
    errors: list[Any] = []
    ai.configure(capture_content=capture, on_error=lambda exc, info: errors.append(info))
    value = Raises(secret="private")
    props: dict[str, Any] = {key: value, "keep": "x"}
    props["self"] = props
    if slot == "action":
        ai.track_action(
            "feedback_given", user_id="u", interaction_id="i", conversation_id="c", action_details=props
        )
    elif slot.startswith("trace"):
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor

        from rudderstack.ai.tracing import RudderStackSpanExporter

        provider = TracerProvider()
        exporter = RudderStackSpanExporter(
            analytics, extra_properties=(lambda _span: props) if slot == "trace_callback" else props
        )
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        try:
            with provider.get_tracer("test").start_as_current_span(
                "call", attributes={"gen_ai.operation.name": "chat"}
            ):
                pass
        finally:
            provider.shutdown()
    else:
        run = ai.start_interaction(user_id="u", emit_prompt=False)
        getattr(run, slot)(extra_properties=props)
    assert value.reads == 0
    assert errors == []
    [event] = analytics.events
    sent = event["properties"]["action_details"] if slot == "action" else event["properties"]
    assert sent["keep"] == "x"
    assert "self" not in sent  # The original app map, before filtering, is the walk's root.
    assert key not in sent or isinstance(sent[key], str)
