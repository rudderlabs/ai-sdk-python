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


@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize("mode", ["simple", "batch"])
@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("kind", ["generation", "response"])
def test_r7_a_joined_agents_model_whose_parent_starts_late_keeps_its_adopted_ids(
    analytics: Any, kind: str, fallback: bool, mode: str, failed: bool
) -> None:
    from opentelemetry.sdk.trace import TracerProvider

    from rudderstack.ai.openai_agents import RudderStackAgentsTraceProcessor
    from rudderstack.ai.tracing import create_span_processor

    ai.configure(emit_spans=True)
    provider = TracerProvider()
    provider.add_span_processor(create_span_processor(analytics.client, processor=mode))
    tracer = provider.get_tracer("joined-adoption")
    processor = RudderStackAgentsTraceProcessor()
    original = ai.start_interaction(user_id="original")
    target = ai.start_interaction(user_id="target")
    trace_id = f"trace-{kind}-{fallback}-{mode}-{failed}"

    def node(span_id: str, parent: str | None, span_kind: str) -> Any:
        return SimpleNamespace(
            trace_id=trace_id,
            span_id=span_id,
            parent_id=parent,
            started_at="2026-01-01T00:00:00+00:00",
            ended_at="2026-01-01T00:00:01+00:00",
            span_data=SimpleNamespace(type=span_kind, name=span_id, model="m"),
            error={"message": "model failed"} if failed and span_kind == kind else None,
        )

    late, model = node("late-parent", None, "function"), node("model", "late-parent", kind)
    with original.activate():
        with (
            ai.join_interaction(target.id),
            tracer.start_as_current_span(
                "otel-model", attributes={"gen_ai.operation.name": "chat", "gen_ai.provider.name": "openai"}
            ) as outer,
        ):
            processor.on_span_start(model)  # its parent's start callback has not arrived yet
            handle = processor._integration_spans.spans[(trace_id, "model")]
            assert handle.otel_replaced
            child = tracer.start_span("model tool", attributes={"gen_ai.operation.name": "execute_tool"})
            child.end()
            tracer.start_span(
                "otel-tool",
                attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "lookup"},
            ).end()
            if fallback:
                handle.set_attributes({"gen_ai.provider.name": "provider" * 10_000})
            processor.on_span_end(model)
        processor.on_span_start(late)
        processor.on_span_end(late)
        processor.on_trace_end(SimpleNamespace(trace_id=trace_id))
    original.end()
    target.end()
    assert provider.force_flush()
    events = analytics.named("ai_otel_span")
    chat = [e for e in events if (e["properties"].get("gen_ai") or {}).get("operation_name") == "chat"]
    assert len(chat) == 1
    message = chat[0]
    expected_trace = f"{outer.get_span_context().trace_id:032x}"
    expected_span = f"{outer.get_span_context().span_id:016x}"
    tool = next(e for e in events if e["properties"]["span_name"] == "otel-tool")
    assert (tool["properties"]["parent_span_id"], tool["properties"]["trace_id"]) == (
        message["properties"]["span_id"],
        message["properties"]["trace_id"],
    )
    assert message["properties"]["status_code"] == ("error" if failed else "ok")
    assert (message["properties"]["trace_id"], message["properties"]["span_id"]) == (
        expected_trace,
        expected_span,
    )
    assert message["messageId"] == f"{expected_trace}-{expected_span}"
    sent_child = next(
        e for e in events if e["properties"]["span_id"] == f"{child.get_span_context().span_id:016x}"
    )
    assert (sent_child["properties"]["trace_id"], sent_child["properties"]["parent_span_id"]) == (
        expected_trace,
        expected_span,
    )
    processor.shutdown()
    provider.shutdown()


def _late_child(kind: str, config: Any) -> str:
    """A LangChain child run started from a finished parent's saved config; returns its span name."""
    from langchain_core.callbacks import CallbackManagerForRetrieverRun
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever
    from langchain_core.tools import tool

    if kind == "model":
        FakeListChatModel(responses=["ok"]).invoke("hi", config)
        return "chat"
    if kind == "chain":
        RunnableLambda(lambda value: value).invoke("hi", {**config, "run_name": "late chain"})
        return "late chain"
    if kind == "tool":

        @tool
        def lookup(query: str) -> str:
            """Look something up."""
            return query

        lookup.invoke({"query": "x"}, config)
        return "lookup"

    class Docs(BaseRetriever):
        def _get_relevant_documents(
            self, query: str, *, run_manager: CallbackManagerForRetrieverRun
        ) -> list[Document]:
            return [Document(page_content=query)]

    Docs().invoke("q", config)
    return "retrieval"


@pytest.mark.parametrize("joined", [False, True])
@pytest.mark.parametrize("original_state", ["open", "ended"])
@pytest.mark.parametrize("kind", ["model", "chain", "tool", "retriever"])
def test_r8_a_late_langchain_child_keeps_its_finished_parents_span_and_trace(
    analytics: Any, kind: str, original_state: str, joined: bool
) -> None:
    ai.configure(emit_spans=True)
    original = ai.start_interaction(user_id="original")
    target = ai.start_interaction(user_id="joined")
    handler = RudderStackCallbackHandler()
    kept: dict[str, Any] = {}

    def body(_input: Any, config: Any) -> str:
        kept["config"] = config
        return "queued"

    with original.activate():
        RunnableLambda(body).invoke("hi", {"callbacks": [handler], "run_name": "old chain"})
    if original_state == "ended":
        original.end()
    if joined:
        with ai.join_interaction(target.id):
            name = _late_child(kind, kept["config"])
    else:
        name = _late_child(kind, kept["config"])
    original.end()
    target.end()
    spans = [e["properties"] for e in analytics.named("ai_otel_span")]
    parent = next(s for s in spans if s["span_name"] == "old chain")
    children = [
        s
        for s in spans
        if (
            s["span_name"] == name
            or (name == "chat" and (s.get("gen_ai") or {}).get("operation_name") == "chat")
        )
        and s is not parent
    ]
    if not joined and original_state == "ended":
        # No open interaction to count in: the late child is ignored, as before.
        assert children == []
        return
    [child] = children
    assert (child["parent_span_id"], child["trace_id"]) == (parent["span_id"], parent["trace_id"])
    owner = target if joined else original
    assert child["interaction_id"] == owner.id
