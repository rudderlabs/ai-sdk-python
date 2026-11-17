"""The innermost active SDK span, ambient or framework-resolved, is the parent and owner (SDK-6799 D2)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import rudderstack.ai as ai
from rudderstack.ai import _span
from test_emit_spans import intercepted


@contextmanager
def framework(interaction: Any, name: str, operation: str) -> Iterator[Any]:
    """A framework span that the SDK resolves through a framework resolver, not the ambient context."""
    handle = _span.begin_integration(interaction, name, operation)
    resolve = lambda: handle  # noqa: E731
    _span._integration_resolvers.add(resolve)
    try:
        yield handle
    finally:
        _span._integration_resolvers.discard(resolve)
        _span.finish_integration(handle)


def spans(analytics: Any) -> dict[str, dict[str, Any]]:
    return {e["properties"]["span_name"]: e["properties"] for e in analytics.named("ai_otel_span")}


def call() -> None:
    intercepted(lambda **k: {"response_id": "r1"})(model="m")


def test_wrapper_under_a_newer_manual_span_does_not_join_an_older_framework_model_run(analytics: Any) -> None:
    ai.configure(emit_spans=True, emit_llm_calls=True)
    with (
        ai.ai_interaction(user_id="u") as i,
        framework(i, "model", "chat"),
        ai.span(name="tool", operation="execute_tool"),
    ):
        call()
    got = spans(analytics)
    assert got["chat m"]["parent_span_id"] == got["tool"]["span_id"]
    assert analytics.one("ai_llm_response_received")["properties"]["span_id"] == got["chat m"]["span_id"]


def test_wrapper_joins_a_framework_model_run_that_is_the_innermost_span(analytics: Any) -> None:
    ai.configure(emit_spans=True, emit_llm_calls=True)
    with (
        ai.ai_interaction(user_id="u") as i,
        ai.span(name="tool", operation="execute_tool"),
        framework(i, "model", "chat"),
    ):
        call()
    got = spans(analytics)
    assert "chat m" not in got
    assert analytics.one("ai_llm_response_received")["properties"]["span_id"] == got["model"]["span_id"]


def test_manual_span_nests_under_a_newer_framework_span(analytics: Any) -> None:
    ai.configure(emit_spans=True)
    with ai.ai_interaction(user_id="u") as i, ai.span(name="outer", operation="invoke_agent"):
        with framework(i, "tool", "execute_tool"), ai.span(name="inner", operation="retrieval"):
            pass
    got = spans(analytics)
    assert got["inner"]["parent_span_id"] == got["tool"]["span_id"]


def test_a_framework_root_keeps_the_ambient_parent_first(analytics: Any) -> None:
    """The framework's current span may be an earlier sibling (Agents delayed callbacks)."""
    ai.configure(emit_spans=True)
    with ai.ai_interaction(user_id="u") as i, framework(i, "sibling", "invoke_agent"):
        with ai.span(name="outer", operation="invoke_agent"):
            child = _span.begin_integration(i, "child", "execute_tool")
            _span.finish_integration(child)
    got = spans(analytics)
    assert got["child"]["parent_span_id"] == got["outer"]["span_id"]


def test_a_manual_span_inside_an_integration_model_span_gives_the_wrapper_its_own_span(
    analytics: Any,
) -> None:
    ai.configure(emit_spans=True, emit_llm_calls=True)
    with ai.ai_interaction(user_id="u") as i:
        chat = _span.begin_integration(i, "model", "chat")
        with _span.activate(chat), ai.span(name="tool", operation="execute_tool"):
            call()
        _span.finish_integration(chat)
    got = spans(analytics)
    assert got["chat m"]["parent_span_id"] == got["tool"]["span_id"]
    assert analytics.one("ai_llm_response_received")["properties"]["span_id"] == got["chat m"]["span_id"]


def test_a_manual_span_inside_an_openai_agents_function_tool_parents_the_wrapper(analytics: Any) -> None:
    from agents import set_trace_processors, set_tracing_disabled
    from agents.tracing import function_span, trace

    from rudderstack.ai.openai_agents import register_openai_agents_tracing

    ai.configure(emit_spans=True)
    set_tracing_disabled(False)
    set_trace_processors([register_openai_agents_tracing()])
    with ai.ai_interaction(user_id="u"), trace("run"), function_span(name="lookup"):
        with ai.span(name="manual", operation="retrieval"):
            call()
    got = spans(analytics)
    assert got["manual"]["parent_span_id"] == got["lookup"]["span_id"]
    assert got["chat m"]["parent_span_id"] == got["manual"]["span_id"]
