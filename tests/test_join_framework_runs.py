"""Framework runs started inside join_interaction (ports of ai-sdk-node test/join-framework-runs.test.ts).

Python's Agents SDK dispatches span callbacks synchronously, so Node's held-callback variants (R4-real
and R5 with a delayed processor) have no Python equivalent; the callback orders they produce are
driven directly in R4.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

import rudderstack.ai as ai
from rudderstack.ai import _span
from rudderstack.ai.langchain import RudderStackCallbackHandler
from test_emit_spans import intercepted


def total_calls(recorder: Any) -> int:
    return sum(e["properties"]["llm_call_count"] for e in recorder.named("ai_response_received"))


@pytest.mark.parametrize("emit_spans", [False, True])
def test_r1_a_joined_langchain_stream_broken_early_counts_once(analytics: Any, emit_spans: bool) -> None:
    ai.configure(emit_spans=emit_spans, emit_llm_calls=True)
    target = ai.start_interaction(user_id="joined")
    handler = RudderStackCallbackHandler()
    model = FakeListChatModel(responses=["hello world"])

    def body(_input: Any, config: Any) -> str:
        with ai.join_interaction(target.id):
            for _chunk in model.stream("hi", config):
                break
        target.end()
        return "done"

    with ai.ai_interaction(user_id="original"):
        RunnableLambda(body).invoke("hi", {"callbacks": [handler]})
    assert total_calls(analytics) == 1


def test_r2_a_joined_foreign_child_adopts_the_handlers_client(local_analytics: Any) -> None:
    ai.configure(emit_spans=True)
    target = ai.start_interaction(user_id="joined")
    handler = RudderStackCallbackHandler(analytics=local_analytics.client)
    model = FakeListChatModel(responses=["hello"])

    def body(_input: Any, config: Any) -> str:
        with ai.join_interaction(target.id):
            model.invoke("hi", config)
        target.end()
        return "done"

    with ai.ai_interaction(user_id="original", analytics=local_analytics.client):
        RunnableLambda(body).invoke("hi", {"callbacks": [handler]})
    assert total_calls(local_analytics) == 1


def test_r3_a_joined_langchain_child_with_a_finished_parent_still_reports(analytics: Any) -> None:
    ai.configure(emit_spans=True)
    target = ai.start_interaction(user_id="joined")
    handler = RudderStackCallbackHandler()
    model = FakeListChatModel(responses=["hello"])
    kept: dict[str, Any] = {}

    def body(_input: Any, config: Any) -> str:
        kept["config"] = config
        return "queued"

    with ai.ai_interaction(user_id="original"):
        RunnableLambda(body).invoke("hi", {"callbacks": [handler]})
    with ai.join_interaction(target.id):
        model.invoke("hi", kept["config"])
    target.end()
    assert total_calls(analytics) == 1


@pytest.mark.parametrize("order", ["parent_first", "child_first"])
def test_r4_an_agents_parent_seen_after_a_joined_child_keeps_its_identity_and_trace(
    analytics: Any, order: str
) -> None:
    from rudderstack.ai.openai_agents import RudderStackAgentsTraceProcessor

    ai.configure(emit_spans=True)
    processor = RudderStackAgentsTraceProcessor()
    original = ai.start_interaction(user_id="original")
    target = ai.start_interaction(user_id="joined")

    def node(span_id: str, parent: str | None, kind: str) -> Any:
        return SimpleNamespace(
            trace_id=f"trace-{order}",
            span_id=span_id,
            parent_id=parent,
            started_at="2026-01-01T00:00:00+00:00",
            ended_at="2026-01-01T00:00:01+00:00",
            span_data=SimpleNamespace(type=kind, name=span_id),
            error=None,
        )

    parent, child = node("parent", None, "agent"), node("child", "parent", "function")

    def start_parent() -> None:
        with original.activate():
            processor.on_span_start(parent)

    if order == "parent_first":
        start_parent()
    with original.activate(), ai.join_interaction(target.id):
        processor.on_span_start(child)
    if order == "child_first":
        start_parent()
    processor.on_span_end(child)
    processor.on_span_end(parent)
    processor.on_trace_end(SimpleNamespace(trace_id=parent.trace_id))
    original.end()
    target.end()
    spans = [
        (e["properties"]["span_name"], e.get("userId"), e["properties"]["trace_id"])
        for e in analytics.named("ai_otel_span")
    ]
    assert next(user for name, user, _ in spans if name == "parent") == "original"
    assert len({trace for _, _, trace in spans}) == 1
    processor.shutdown()


@pytest.mark.parametrize("emit_spans", [False, True])
async def test_r6_a_tracked_agents_runs_own_generation_inside_a_join_counts_once(
    analytics: Any, emit_spans: bool
) -> None:
    from agents import Agent, Model, ModelResponse, set_trace_processors, set_tracing_disabled
    from agents.tracing import generation_span
    from agents.usage import Usage
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    from rudderstack.ai.openai_agents import register_openai_agents_tracing, tracked_run

    ai.configure(emit_spans=emit_spans, emit_llm_calls=True)
    set_tracing_disabled(False)
    set_trace_processors([register_openai_agents_tracing()])
    target = ai.start_interaction(user_id="joined")

    class JoiningModel(Model):
        async def get_response(self, *args: Any, **kwargs: Any) -> Any:
            with (
                ai.join_interaction(target.id),
                generation_span(model="m", usage={"input_tokens": 2, "output_tokens": 1}),
            ):
                pass
            return ModelResponse(
                output=[
                    ResponseOutputMessage(
                        id="msg",
                        content=[
                            ResponseOutputText(annotations=[], text="ok", type="output_text", logprobs=[])
                        ],
                        role="assistant",
                        status="completed",
                        type="message",
                    )
                ],
                usage=Usage(requests=1, input_tokens=2, output_tokens=1, total_tokens=3),
                response_id="joined-response",
            )

        async def stream_response(self, *args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError
            yield

    agent = Agent(name="agent", model=JoiningModel())
    await tracked_run(agent, "hi", tracking={"user_id": "original"})
    target.end()
    assert total_calls(analytics) == 1
    answers = {
        e["userId"]: e["properties"]["llm_call_count"] for e in analytics.named("ai_response_received")
    }
    assert answers.get("original") == 1
    if emit_spans:  # the run's own model span stays with the run too
        spans = analytics.named("ai_otel_span")
        generation = next(e for e in spans if e["properties"]["gen_ai"]["operation_name"] == "chat")
        assert generation["userId"] == "original"


def test_r5_a_lazily_resolved_older_framework_span_orders_before_the_join_parent(analytics: Any) -> None:
    ai.configure(emit_spans=True)
    started = time.time_ns()
    with ai.ai_interaction(user_id="u") as interaction:
        with ai.span(name="explicit", operation="retrieval") as explicit:
            pass
        lazy: dict[str, Any] = {}

        def resolve() -> Any:
            # A framework span the SDK learns about only now, though it started before the join.
            if "span" not in lazy:
                lazy["span"] = _span.begin_integration(
                    interaction, "older-framework", "execute_tool", started_ns=started
                )
            return lazy["span"]

        _span._integration_resolvers.add(resolve)
        try:
            with ai.join_interaction(interaction.id, parent_span_id=explicit.span_id):
                intercepted(lambda **k: {"response_id": "r1"})(model="m")
        finally:
            _span._integration_resolvers.discard(resolve)
            _span.finish_integration(lazy.get("span"))
    spans = {e["properties"]["span_name"]: e["properties"] for e in analytics.named("ai_otel_span")}
    assert spans["chat m"]["parent_span_id"] == spans["explicit"]["span_id"]
