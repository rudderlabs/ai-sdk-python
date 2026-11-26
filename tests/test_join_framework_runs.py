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
    pytest.importorskip("opentelemetry.sdk", reason="needs the tracing extra")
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


# ---------------------------------------------------------------- explicit scopes and late saved configs
# Ports of ai-sdk-node test/langchain.test.ts: "explicit child interaction inside a join keeps its calls",
# "saved config explicit child overrides enclosing join", "late saved config under original open
# interaction" and "saved config continuation".

PRIVATE = "child-private-content"
COUNTED = ("chat", "stream", "chain", "wrapped-chat", "achat", "astream", "abandoned", "nested-abandoned")


def _field(kind: str) -> str:
    return "tool_call_count" if kind == "tool" else "llm_call_count"


def _framework_work(kind: str, config: Any) -> None:
    """One kind of LangChain work started from ``config``, carrying ``PRIVATE`` content."""
    import asyncio

    from langchain_core.callbacks import CallbackManagerForRetrieverRun
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever
    from langchain_core.tools import tool

    from test_integration_spans import wrapped_model

    model = FakeListChatModel(responses=["hello"])
    if kind == "chat":
        model.invoke(PRIVATE, config)
    elif kind == "stream":
        for _chunk in model.stream(PRIVATE, config):
            pass  # consumed through its terminal callback
    elif kind == "chain":

        def inner(_input: Any, config: Any) -> Any:  # RunnableLambda passes a parameter named config
            return model.invoke(PRIVATE, config)

        RunnableLambda(inner).invoke(PRIVATE, {**config, "run_name": "inner chain"})
    elif kind == "wrapped-chat":
        wrapped_model().invoke(PRIVATE, config)
    elif kind in ("achat", "astream"):

        async def run() -> None:
            if kind == "achat":
                await model.ainvoke(PRIVATE, config)
            else:
                async for _chunk in model.astream(PRIVATE, config):
                    pass

        asyncio.run(run())
    elif kind == "tool":

        @tool
        def child_tool(text: str) -> str:
            """Echo the text."""
            return text

        child_tool.invoke({"text": PRIVATE}, config)
    elif kind == "retriever":

        class Docs(BaseRetriever):
            def _get_relevant_documents(
                self, query: str, *, run_manager: CallbackManagerForRetrieverRun
            ) -> list[Document]:
                return [Document(page_content=PRIVATE)]

        Docs().invoke(PRIVATE, config)
    elif kind == "abandoned":
        for n, _chunk in enumerate(model.stream("hi", config)):
            if n == 1:
                break
    elif kind == "nested-abandoned":

        def stops(_input: Any, config: Any) -> str:
            for n, _chunk in enumerate(model.stream("hi", config)):
                if n == 1:
                    break
            return "stopped"

        RunnableLambda(stops).invoke("hi", config)
    else:
        raise AssertionError(kind)


def _saved_config(handler: Any, owner: Any) -> Any:
    """The callback config of a parent run that finished in ``owner``."""
    kept: dict[str, Any] = {}

    def body(_input: Any, config: Any) -> str:
        kept["config"] = config
        return "saved"

    with owner.activate():
        RunnableLambda(body).invoke("hi", {"callbacks": [handler], "run_name": "saved-parent"})
    return kept["config"]


def _counts(recorder: Any, interaction: Any, field: str) -> int:
    return sum(
        e["properties"][field]
        for e in recorder.named("ai_response_received")
        if e["properties"]["interaction_id"] == interaction.id
    )


@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("scope", ["activate", "ai_interaction", "ai_task"])
@pytest.mark.parametrize("kind", ["chat", "stream", "chain", "tool", "retriever", "achat", "astream"])
def test_r9_an_explicit_child_inside_a_join_keeps_its_framework_runs(
    analytics: Any, kind: str, scope: str, emit_spans: bool
) -> None:
    ai.configure(emit_spans=emit_spans, emit_llm_calls=True)
    target = ai.start_interaction(user_id="target", capture_content=True)
    handler = RudderStackCallbackHandler()
    children: list[Any] = []

    def body(_input: Any, config: Any) -> str:
        _framework_work(kind, config)
        return "done"

    def run() -> None:
        children.append(ai.current_interaction())
        RunnableLambda(body).invoke("hi", {"callbacks": [handler], "run_name": "child-chain"})

    with ai.join_interaction(target.id):
        if scope == "activate":
            child = ai.start_interaction(user_id="child", capture_content=False)
            with child.activate():
                run()
            child.end()
        elif scope == "ai_interaction":
            with ai.ai_interaction(user_id="child", capture_content=False):
                run()
        else:
            with ai.ai_task("child-task", capture_content=False):
                run()
    target.end()
    [child] = children
    assert child is not target
    assert PRIVATE not in str(analytics.events)
    if kind != "retriever":
        assert _counts(analytics, child, _field(kind)) == 1
        assert _counts(analytics, target, _field(kind)) == 0
    if emit_spans:
        spans = analytics.named("ai_otel_span")
        assert spans
        assert {e["properties"]["interaction_id"] for e in spans} == {child.id}


@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("phase", ["open", "ended", "paused", "cancelled"])
@pytest.mark.parametrize(
    "kind", ["chat", "wrapped-chat", "chain", "stream", "tool", "retriever", "achat", "astream"]
)
def test_r10_an_explicit_child_inside_a_join_owns_a_saved_configs_late_runs(
    analytics: Any, make_client: Any, kind: str, phase: str, emit_spans: bool
) -> None:
    ai.configure(emit_spans=emit_spans, emit_llm_calls=True)
    child_client = make_client()
    original = ai.start_interaction(user_id="original", capture_content=True)
    target = ai.start_interaction(user_id="joined", capture_content=True)
    child = ai.start_interaction(user_id="child", capture_content=False, analytics=child_client.client)
    handler = RudderStackCallbackHandler()
    config = _saved_config(handler, original)
    if phase == "ended":
        original.end()
    elif phase == "paused":
        original.pause()
    elif phase == "cancelled":
        original.end(status="cancelled")
    with ai.join_interaction(target.id), child.activate():
        _framework_work(kind, config)
    child.end()
    target.end()
    original.end()
    events = analytics.events + child_client.events
    assert PRIVATE not in str(events)
    if kind == "wrapped-chat":  # the wrapper and the integration count the call once, in the child
        assert sum(e["properties"]["llm_call_count"] for e in child_client.named("ai_response_received")) == 1
    if kind != "retriever":
        assert _counts(child_client, child, _field(kind)) == 1
        assert _counts(analytics, target, _field(kind)) == 0
        assert _counts(analytics, original, _field(kind)) == 0
    if emit_spans:
        spans = [e for e in events if e["event"] == "ai_otel_span"]
        parent = next(e["properties"] for e in spans if e["properties"]["span_name"] == "saved-parent")
        late = [e for e in spans if e["properties"]["span_name"] != "saved-parent"]
        assert len(late) == (2 if kind == "chain" else 1)
        assert all(e in child_client.events and e["userId"] == "child" for e in late)
        # The span keeps its framework parent and trace.
        assert any(e["properties"]["parent_span_id"] == parent["span_id"] for e in late)
        assert {e["properties"]["trace_id"] for e in late} == {parent["trace_id"]}


def _bare_wrapped(kind: str, scope: str, emit_spans: bool, original_open: bool = True) -> bool:
    """A wrapped call with no active scope joins the late run only through its span (documented)."""
    return kind == "wrapped-chat" and scope == "none" and not (emit_spans and original_open)


@pytest.mark.parametrize(
    ("kind", "scope", "original_state", "emit_spans"),
    [
        (kind, scope, state, spans)
        for kind in ("chat", "stream", "chain", "tool", "retriever", "wrapped-chat", "achat", "astream")
        for scope in ("none", "original", "foreign", "join")
        for state in ("open", "ended")
        for spans in (False, True)
        # An ended interaction is no scope.
        if not (scope == "original" and state == "ended")
        and not _bare_wrapped(kind, scope, spans, state == "open")
    ],
)
def test_r11_a_saved_configs_late_run_counts_once_with_spans_on_or_off(
    analytics: Any, kind: str, scope: str, original_state: str, emit_spans: bool
) -> None:
    ai.configure(emit_spans=emit_spans)
    original = ai.start_interaction(user_id="original")
    other = ai.start_interaction(user_id="other")
    handler = RudderStackCallbackHandler()
    config = _saved_config(handler, original)
    if original_state == "ended":
        original.end()
    if scope == "none":
        _framework_work(kind, config)
    elif scope == "original":
        with original.activate():
            _framework_work(kind, config)
    elif scope == "foreign":
        with other.activate():
            _framework_work(kind, config)
    else:
        with ai.join_interaction(other.id):
            _framework_work(kind, config)
    original.end()
    other.end()
    # Like Node: an active scope owns the run; without one, the saved parent's interaction while open.
    owner = other if scope in ("foreign", "join") else original if original_state == "open" else None
    if kind != "retriever":
        field = _field(kind)
        answers = analytics.named("ai_response_received")
        assert sum(e["properties"][field] for e in answers) == (1 if owner else 0)
        if owner is not None:
            assert _counts(analytics, owner, field) == 1
    if emit_spans:
        late = [
            e["properties"]
            for e in analytics.named("ai_otel_span")
            if e["properties"]["span_name"] != "saved-parent"
        ]
        assert {s["interaction_id"] for s in late} == ({owner.id} if owner else set())
    assert len(handler._runs) == 0


@pytest.mark.parametrize(
    ("kind", "scope", "phase", "exit", "emit_spans"),
    [
        (kind, scope, phase, exit, spans)
        for kind in (
            "chat",
            "wrapped-chat",
            "chain",
            "tool",
            "retriever",
            "abandoned",
            "nested-abandoned",
            "astream",
        )
        for scope in ("none", "ambient", "join")
        for phase in ("resumed", "restored")
        for exit in ("end", "pause")
        for spans in (False, True)
        if not _bare_wrapped(kind, scope, spans)
    ],
)
def test_r12_a_saved_configs_late_run_counts_in_the_resumed_or_restored_segment(
    analytics: Any, kind: str, scope: str, phase: str, exit: str, emit_spans: bool
) -> None:
    import json

    ai.configure(emit_spans=emit_spans)
    original = ai.start_interaction(user_id="original")
    handler = RudderStackCallbackHandler()
    config = _saved_config(handler, original)
    snapshot = original.pause()
    target = original
    if phase == "restored":
        target = ai.start_interaction(resume=json.loads(json.dumps(snapshot)))
    else:
        original.resume()
    if scope == "none":
        _framework_work(kind, config)
    elif scope == "ambient":
        with target.activate():
            _framework_work(kind, config)
    else:
        with ai.join_interaction(target.id):
            _framework_work(kind, config)
    if exit == "end":
        target.end()
    else:
        target.pause()
    answers = analytics.named("ai_response_received")
    assert all(e["properties"]["interaction_id"] == original.id for e in answers)
    if kind != "retriever":
        # Summed over the segments: the first one (paused before the late run) counted nothing.
        assert [e["properties"][_field(kind)] for e in answers] == [0, 1]
    if kind in ("abandoned", "nested-abandoned"):
        if exit == "end":
            assert answers[-1]["properties"]["error_type"] == "cancelled"
        else:
            assert answers[-1]["properties"]["usage_breakdown"][0]["error_count"] == 1
    if emit_spans:
        spans = [e["properties"] for e in analytics.named("ai_otel_span")]
        parent = next(s for s in spans if s["span_name"] == "saved-parent")
        late = [s for s in spans if s is not parent]
        assert len(late) == (2 if kind in ("chain", "nested-abandoned") else 1)
        assert any(s["parent_span_id"] == parent["span_id"] for s in late)
        assert {s["trace_id"] for s in late} == {parent["trace_id"]}
    assert len(handler._runs) == 0
    if phase == "restored":  # the paused original was never revived next to its continuation
        assert original.paused and not original.ended
    target.resume()
    target.end()


@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("state", ["ended", "paused"])
def test_r13_a_late_run_follows_a_json_restored_continuation_that_ended_or_paused(
    analytics: Any, state: str, emit_spans: bool
) -> None:
    import json

    from rudderstack.ai import _core

    ai.configure(emit_spans=emit_spans)
    original = ai.start_interaction(user_id="original")
    handler = RudderStackCallbackHandler()
    config = _saved_config(handler, original)
    restored = ai.start_interaction(resume=json.loads(json.dumps(original.pause())))
    if state == "ended":
        restored.end()
    else:
        restored.pause()
    _framework_work("chat", config)
    answers = analytics.named("ai_response_received")
    # Never revives the superseded paused object: it would end later as a second, duplicate answer.
    assert original.paused and not original.ended
    assert _core.open_interaction(original.id) is (None if state == "ended" else restored)
    if state == "ended":
        assert [e["properties"]["llm_call_count"] for e in answers] == [0, 0]  # no open owner
    else:
        restored.end()
        answers = analytics.named("ai_response_received")
        assert [e["properties"]["llm_call_count"] for e in answers] == [0, 0, 1]


@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("scope", ["ai_interaction", "ai_task", "activate"])
@pytest.mark.parametrize("config", ["inherited", "passed"])
@pytest.mark.parametrize("kind", ["chat", "stream", "chain", "tool", "retriever", "wrapped-chat"])
def test_r14_an_explicit_child_inside_a_live_run_owns_its_framework_runs(
    analytics: Any, kind: str, config: str, scope: str, emit_spans: bool
) -> None:
    """The same rule without a join: a child scope opened inside a running tool owns the sub-run."""
    from langchain_core.tools import tool

    ai.configure(emit_spans=emit_spans, emit_llm_calls=True)
    handler = RudderStackCallbackHandler()
    children: list[Any] = []

    @tool
    def delegate(query: str) -> str:
        """Run a sub-agent in its own interaction."""
        child_scope = (
            ai.ai_interaction(user_id="child", capture_content=False)
            if scope == "ai_interaction"
            else ai.ai_task("sub-agent", capture_content=False)
            if scope == "ai_task"
            else ai.start_interaction(user_id="child", capture_content=False).activate()
        )
        with child_scope:
            children.append(ai.current_interaction())
            # LangChain hands the tool's run to code it calls: this run is its parent either way.
            _framework_work(kind, {} if config == "inherited" else kept["config"])
        if scope == "activate":
            children[-1].end()
        return "delegated"

    kept: dict[str, Any] = {}

    def body(_input: Any, config: Any) -> str:
        kept["config"] = config
        return str(delegate.invoke({"query": "q"}, config))

    with ai.ai_interaction(user_id="outer", capture_content=True) as outer:
        RunnableLambda(body).invoke("hi", {"callbacks": [handler], "run_name": "outer-chain"})
    [child] = children
    assert PRIVATE not in str(analytics.events)
    if kind != "retriever":
        assert _counts(analytics, child, _field(kind)) == 1
    assert _counts(analytics, outer, "llm_call_count") == 0
    assert _counts(analytics, outer, "tool_call_count") == 1  # the delegating tool itself
    if emit_spans:
        spans = [e["properties"] for e in analytics.named("ai_otel_span")]
        inner = [s for s in spans if s["span_name"] not in ("outer-chain", "delegate")]
        assert inner and {s["interaction_id"] for s in inner} == {child.id}
        # The sub-run's span keeps its framework parent (the tool, or the chain whose config was
        # passed), in its trace.
        name = "delegate" if config == "inherited" else "outer-chain"
        framework_parent = next(s for s in spans if s["span_name"] == name)
        assert any(s["parent_span_id"] == framework_parent["span_id"] for s in inner)
        assert {s["trace_id"] for s in inner} == {framework_parent["trace_id"]}


@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("state", ["open", "ended"])
@pytest.mark.parametrize("kind", ["chat", "chain", "tool", "abandoned"])
def test_r15_a_scope_entered_before_a_json_restore_follows_the_restored_run(
    analytics: Any, kind: str, state: str, emit_spans: bool
) -> None:
    import contextvars
    import json

    from rudderstack.ai import _core

    ai.configure(emit_spans=emit_spans)
    original = ai.start_interaction(user_id="original")
    handler = RudderStackCallbackHandler()
    config = _saved_config(handler, original)
    with original.activate():
        queued = contextvars.copy_context()  # work queued in the first segment's scope
    restored = ai.start_interaction(resume=json.loads(json.dumps(original.pause())))
    if state == "ended":
        restored.end()
    queued.run(_framework_work, kind, config)
    restored.end()
    # The superseded paused object is never revived next to its continuation.
    assert original.paused and _core.open_interaction(original.id) is None
    counts = [e["properties"][_field(kind)] for e in analytics.named("ai_response_received")]
    assert counts == ([0, 1] if state == "open" else [0, 0])
    original.end()


@pytest.mark.parametrize("scope", ["join", "trace_owner"])
@pytest.mark.parametrize("kind", ["agent", "function", "generation", "custom"])
def test_r16_an_explicit_child_owns_agents_spans_started_in_it(analytics: Any, kind: str, scope: str) -> None:
    """Agents parity (Node "explicit child interaction overrides an inherited Agents join")."""
    from agents import set_trace_processors, set_tracing_disabled
    from agents.tracing import agent_span, custom_span, function_span, generation_span, trace

    from rudderstack.ai.openai_agents import RudderStackAgentsTraceProcessor

    ai.configure(emit_spans=True)
    processor = RudderStackAgentsTraceProcessor()
    set_tracing_disabled(False)
    set_trace_processors([processor])
    outer = ai.start_interaction(user_id="outer", capture_content=True)
    child = ai.start_interaction(user_id="child", capture_content=False)

    def private_span() -> Any:
        if kind == "agent":
            return agent_span(name="sub-agent")  # a name, not content: ownership only
        if kind == "function":
            return function_span(name="lookup", input=PRIVATE, output=PRIVATE)
        if kind == "generation":
            return generation_span(model="m", input=[{"role": "user", "content": PRIVATE}])
        return custom_span(name="step", data={"note": PRIVATE})

    try:
        if scope == "join":  # the child is activated inside the joined block
            with ai.join_interaction(outer.id), child.activate(), trace("explicit-child"), private_span():
                pass
        else:  # the trace began in the outer interaction; a child scope opened inside it owns its spans
            with outer.activate(), trace("owned-trace"):
                with agent_span(name="outer-agent"), child.activate(), private_span():
                    pass
    finally:
        set_trace_processors([])
        set_tracing_disabled(True)
        processor.shutdown()
    child.end()
    outer.end()
    assert PRIVATE not in str(analytics.events)
    spans = [e for e in analytics.named("ai_otel_span") if e["properties"]["span_name"] != "outer-agent"]
    assert len(spans) == 1
    assert (spans[0]["userId"], spans[0]["properties"]["interaction_id"]) == ("child", child.id)


def _late_counts(analytics: Any, kind: str) -> list[int]:
    return [e["properties"][_field(kind)] for e in analytics.named("ai_response_received")]


@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("previous", ["kept", "collected"])
@pytest.mark.parametrize("cycles", [1, 2, 3])
@pytest.mark.parametrize("kind", ["chat", "stream", "chain", "tool", "achat", "astream", "abandoned"])
def test_r17_a_late_run_counts_in_the_current_segment_through_every_pause_and_restore(
    analytics: Any, kind: str, cycles: int, previous: str, emit_spans: bool
) -> None:
    """A config saved in a bare worker, used after each JSON restore and after the restored run pauses
    again, whether or not the superseded objects are still alive."""
    import contextvars
    import gc
    import json
    import weakref
    from concurrent.futures import ThreadPoolExecutor

    def late_job() -> None:  # a queued job: no SDK context of its own
        contextvars.Context().run(_framework_work, kind, config)

    ai.configure(emit_spans=emit_spans)
    run = {"current": ai.start_interaction(user_id="original")}
    interaction_id = run["current"].id
    handler = RudderStackCallbackHandler()
    with ThreadPoolExecutor(max_workers=1) as pool:
        config = pool.submit(_saved_config, handler, run["current"]).result()
    kept: list[Any] = []
    gone: list[Any] = []
    for _ in range(cycles):
        snapshot = json.loads(json.dumps(run["current"].pause()))
        superseded = run["current"]
        run["current"] = ai.start_interaction(resume=snapshot)
        (kept.append(superseded) if previous == "kept" else gone.append(weakref.ref(superseded)))
        del superseded
        gc.collect()
        assert all(ref() is None for ref in gone)
        late_job()  # in the restored, open segment
    run["current"].pause()  # paused again, for another approval
    gc.collect()
    late_job()  # resumes it: its next segment
    run["current"].end()
    answers = analytics.named("ai_response_received")
    assert {e["properties"]["interaction_id"] for e in answers} == {interaction_id}
    # The first segment paused before any late run; every later one counted its own.
    assert _late_counts(analytics, kind) == [0] + [1] * (cycles + 1)
    assert len(handler._runs) == 0
    assert all(old.paused and not old.ended for old in kept)  # never revived next to the continuation
    if emit_spans:
        spans = [e["properties"] for e in analytics.named("ai_otel_span")]
        parent = next(s for s in spans if s["span_name"] == "saved-parent")
        late = [s for s in spans if s is not parent]
        assert {s["interaction_id"] for s in late} == {interaction_id}
        assert {s["trace_id"] for s in late} == {parent["trace_id"]}
        assert sum(s.get("parent_span_id") == parent["span_id"] for s in late) == cycles + 1


@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("phase", ["resumed", "restored", "restored-collected"])
@pytest.mark.parametrize("repause", [False, True])
def test_r18_a_late_runs_calls_tokens_and_cost_sum_across_segments(
    analytics: Any, phase: str, repause: bool, emit_spans: bool
) -> None:
    import gc
    import json
    from concurrent.futures import ThreadPoolExecutor

    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    ai.configure(emit_spans=emit_spans)
    ai.register_price("gpt-test", input_per_mtok=1, output_per_mtok=2)
    run = {
        "current": ai.start_interaction(
            user_id="owner", anonymous_id="anon", account_id="tenant", conversation_id="conversation"
        )
    }
    with ThreadPoolExecutor(max_workers=1) as pool:
        config = pool.submit(_saved_config, RudderStackCallbackHandler(), run["current"]).result()
    run["current"].record_call(
        provider="openai", model="gpt-test", response_id="first", input_tokens=10, output_tokens=2
    )
    snapshot = json.loads(json.dumps(run["current"].pause()))
    if phase == "resumed":
        run["current"].resume()
    else:
        restored = ai.start_interaction(resume=snapshot)
        if phase == "restored-collected":
            run["current"] = restored
            gc.collect()
        else:
            run["previous"], run["current"] = run["current"], restored
        del restored
    if repause:
        run["current"].pause()
    usage = {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}
    late = AIMessage(
        content="done",
        usage_metadata=usage,  # type: ignore[arg-type]
        response_metadata={"model_name": "gpt-test", "finish_reason": "stop", "id": "late"},
    )
    assert GenericFakeChatModel(messages=iter([late])).invoke("late", config).content == "done"
    run["current"].end()
    answers = analytics.named("ai_response_received")
    totals = {
        field: sum(e["properties"].get(field, 0) for e in answers)
        for field in ("llm_call_count", "total_input_tokens", "total_output_tokens", "total_cost_usd")
    }
    assert (totals["llm_call_count"], totals["total_input_tokens"], totals["total_output_tokens"]) == (
        2,
        20,
        4,
    )
    assert totals["total_cost_usd"] == pytest.approx(0.000028)
    for answer in answers:
        assert (answer["userId"], answer["anonymousId"]) == ("owner", "anon")
        assert answer["properties"]["account_id"] == "tenant"
        assert answer["properties"]["conversation_id"] == "conversation"


@pytest.mark.parametrize("closed", [False, True])
def test_a_span_after_a_framework_child_keeps_its_manual_parent(analytics: Any, closed: bool) -> None:
    """A child run (a late one from a saved config included) ends inside manual span M: N still nests in M."""
    ai.configure(emit_spans=True)
    handler = RudderStackCallbackHandler()
    owner = ai.start_interaction(user_id="owner")
    config = _saved_config(handler, owner) if closed else {"callbacks": [handler]}
    with owner.activate(), ai.span(name="M", operation="execute_tool"):
        RunnableLambda(lambda x: x, name="child").invoke("x", config)
        with ai.span(name="N", operation="execute_tool"):
            pass
    owner.end()
    spans = {e["properties"]["span_name"]: e["properties"] for e in analytics.named("ai_otel_span")}
    assert spans["N"]["parent_span_id"] == spans["M"]["span_id"]
