"""join_interaction: explicit IDs where the SDK's context is lost (SDK-6799 part 3)."""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

import rudderstack.ai as ai
from rudderstack.ai import _join
from rudderstack.ai._intercept import BaseStreamObserver, build_interceptor

FIXTURE = json.loads(
    (Path(__file__).resolve().parents[1] / "spec" / "fixtures" / "explicit-context-v0.1.json").read_text()
)


def call(model: str) -> None:
    """One provider wrapper call, as wrap_openai builds one."""

    def response(i: Any, result: Any, model: Any, started: int, kwargs: Any) -> None:
        i.record_call(provider="openai", model=model, requested_model=model, started_ns=started, **result)

    build_interceptor(
        provider="openai",
        integration="openai",
        analytics=None,
        on_response=response,
        make_observer=lambda i, e, m, s, k: BaseStreamObserver(i, e, m, "openai"),
    )(lambda **kwargs: {"response_id": f"r-{model}", "input_tokens": 1, "output_tokens": 1})(model=model)


def join_warnings(caplog: Any) -> int:
    return sum(
        1 for r in caplog.records if r.levelno == logging.WARNING and "join_interaction" in r.getMessage()
    )


@pytest.mark.parametrize("scenario", FIXTURE["scenarios"], ids=[s["name"] for s in FIXTURE["scenarios"]])
def test_shared_fixture(scenario: dict[str, Any], analytics: Any, caplog: Any) -> None:
    ai.configure(emit_spans=scenario["emit_spans"])
    _join._warned.clear()
    caplog.set_level(logging.WARNING, logger="rudderstack.ai")
    interactions: dict[str, str] = {}
    spans: dict[str, str] = {}
    # LangChain stands in for every framework integration: runs linked by their parent run IDs.
    from rudderstack.ai.langchain import RudderStackCallbackHandler

    handler = RudderStackCallbackHandler()
    runs: dict[str, Any] = {}

    def run_all(steps: list[dict[str, Any]]) -> None:
        for step in steps:
            run(step)

    def run(step: dict[str, Any]) -> None:
        children = step.get("children", [])
        kind = step["kind"]
        if kind == "interaction":
            with ai.ai_interaction(user_id=step["label"]) as interaction:
                interactions[step["label"]] = interaction.id
                run_all(children)
        elif kind == "lost":
            # A bare worker thread or callback library: no interaction, context or span.
            contextvars.Context().run(run_all, children)
        elif kind == "join":
            parent = step.get("parent")
            parent_span_id = None if parent is None else "xyz" if parent == "invalid" else spans[parent]
            with ai.join_interaction(
                interactions.get(step["interaction"], "unknown-id"), parent_span_id=parent_span_id
            ):
                run_all(children)
        elif kind == "manual":
            with ai.span(name=step["label"], operation="execute_tool") as handle:
                spans[step["label"]] = handle.span_id
                run_all(children)
        elif kind == "framework_run":
            label = step["label"]
            runs[label] = uuid.uuid4()
            parent = runs.get(step.get("parent", ""))
            if step.get("model"):
                handler.on_chat_model_start(
                    {},
                    [],
                    run_id=runs[label],
                    parent_run_id=parent,
                    metadata={"ls_provider": "openai", "ls_model_name": label},
                )
                handler.on_llm_end(
                    LLMResult(
                        generations=[[ChatGeneration(message=AIMessage("ok"))]],
                        llm_output={"token_usage": {"prompt_tokens": 1, "completion_tokens": 1}},
                    ),
                    run_id=runs[label],
                    parent_run_id=parent,
                )
                return
            handler.on_chain_start({}, {}, run_id=runs[label], parent_run_id=parent, name=label)
            run_all(children)
            handler.on_chain_end({}, run_id=runs[label], parent_run_id=parent)
        else:
            call(step["label"])

    run_all(scenario["steps"])
    expected = scenario["expected"]
    labels = {interaction_id: label for label, interaction_id in interactions.items()}
    answers = analytics.named("ai_response_received")
    counts = {
        label: sum(
            e["properties"]["llm_call_count"]
            for e in answers
            if labels.get(e["properties"]["interaction_id"]) == label
        )
        for label in expected["answers"]
    }
    assert counts == expected["answers"]
    assert (
        sum(1 for e in answers if e["properties"]["interaction_id"] not in labels)
        == expected["other_answers"]
    )
    assert join_warnings(caplog) == expected["warnings"]
    exported = [e["properties"] for e in analytics.named("ai_otel_span")]
    by_id = {p["span_id"]: p["span_name"].removeprefix("chat ") for p in exported}
    got = [
        {
            "label": p["span_name"].removeprefix("chat "),
            "parent": None if p["parent_span_id"] is None else by_id.get(p["parent_span_id"], "?"),
        }
        for p in exported
    ]
    want = [{"label": s["label"], "parent": s["parent"]} for s in expected["spans"]]
    assert sorted(got, key=json.dumps) == sorted(want, key=json.dumps)
    first = next(iter(expected["answers"]))
    owners = {s["label"]: s.get("interaction", first) for s in expected["spans"]}
    for p in exported:
        assert labels.get(p["interaction_id"]) == owners[p["span_name"].removeprefix("chat ")]


def test_a_bare_thread_pool_joins_by_id_with_its_parent_span(analytics: Any) -> None:
    ai.configure(emit_spans=True)
    seen: list[Any] = []

    with (
        ai.ai_interaction(user_id="u") as interaction,
        ai.span(name="tool", operation="execute_tool") as tool,
    ):

        def job() -> None:
            seen.append(ai.current_interaction())  # submit() copies no context variables
            with ai.join_interaction(interaction.id, parent_span_id=tool.span_id) as joined:
                assert joined is interaction
                call("m")

        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(job).result()
    assert seen == [None]
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1
    spans = {e["properties"]["span_name"]: e["properties"] for e in analytics.named("ai_otel_span")}
    assert spans["chat m"]["parent_span_id"] == spans["tool"]["span_id"]
    assert spans["chat m"]["trace_id"] == spans["tool"]["trace_id"]


def test_results_and_errors_pass_through_and_bad_input_only_warns(analytics: Any, caplog: Any) -> None:
    errors: list[Any] = []
    ai.configure(on_error=lambda error, info: errors.append(error))
    caplog.set_level(logging.WARNING, logger="rudderstack.ai")
    with ai.ai_interaction(user_id="u") as interaction:
        with ai.join_interaction(interaction.id) as joined:
            assert joined is interaction
        with pytest.raises(ValueError, match="app"), ai.join_interaction(interaction.id):
            raise ValueError("app")
        assert ai.current_interaction() is interaction
        _join._warned.clear()
        for bad in ("missing", None, 42):
            with ai.join_interaction(bad) as joined:  # type: ignore[arg-type]
                assert joined is None
                assert ai.current_interaction() is interaction
    assert not errors
    assert join_warnings(caplog) == 1  # at most once a minute per kind


def test_join_warnings_re_arm_after_a_minute(analytics: Any, caplog: Any, monkeypatch: Any) -> None:
    caplog.set_level(logging.WARNING, logger="rudderstack.ai")
    _join._warned.clear()
    now = [1000.0]
    monkeypatch.setattr(_join.time, "monotonic", lambda: now[0])
    for step in (0.0, 59.0, 1.0):  # warns, stays quiet within the minute, warns again
        now[0] += step
        with ai.join_interaction("missing"):
            pass
    assert join_warnings(caplog) == 2


def test_a_paused_interaction_is_not_joinable(analytics: Any, caplog: Any) -> None:
    caplog.set_level(logging.WARNING, logger="rudderstack.ai")
    _join._warned.clear()
    interaction = ai.start_interaction(user_id="u")
    with interaction.activate():
        call("m")
    interaction.pause()
    with ai.join_interaction(interaction.id) as joined:
        assert joined is None
        assert ai.current_interaction() is None
        call("n")
    assert join_warnings(caplog) == 1
    answers = analytics.named("ai_response_received")
    assert [e["properties"]["interaction_id"] == interaction.id for e in answers] == [True, False]


async def test_async_with_joins_and_restores_the_context(analytics: Any) -> None:
    with ai.ai_interaction(user_id="u") as interaction:

        async def job() -> None:
            async with ai.join_interaction(interaction.id) as joined:
                assert ai.current_interaction() is joined is interaction
                call("m")
            assert ai.current_interaction() is None

        await asyncio.get_running_loop().run_in_executor(None, lambda: asyncio.run(job()))
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1


def spans_by_name(analytics: Any) -> dict[str, dict[str, Any]]:
    return {e["properties"]["span_name"]: e["properties"] for e in analytics.named("ai_otel_span")}


def test_j1_an_explicit_parent_wins_over_an_older_openai_agents_function_tool_span(analytics: Any) -> None:
    from agents import set_trace_processors, set_tracing_disabled
    from agents.tracing import function_span, trace

    from rudderstack.ai.openai_agents import register_openai_agents_tracing

    ai.configure(emit_spans=True)
    set_tracing_disabled(False)
    set_trace_processors([register_openai_agents_tracing()])
    with ai.ai_interaction(user_id="u") as interaction:
        with ai.span(name="p", operation="retrieval") as parent:
            pass
        with (
            trace("run"),
            function_span(name="lookup"),
            ai.join_interaction(interaction.id, parent_span_id=parent.span_id),
        ):
            call("m")
            with ai.span(name="inner", operation="execute_tool"):
                call("n")
    got = spans_by_name(analytics)
    assert got["chat m"]["parent_span_id"] == got["p"]["span_id"]
    # Normal nesting resumes below the joined parent.
    assert got["inner"]["parent_span_id"] == got["p"]["span_id"]
    assert got["chat n"]["parent_span_id"] == got["inner"]["span_id"]


def test_j3_joined_work_runs_in_the_joined_runs_context_not_the_callers(
    analytics: Any, make_client: Any
) -> None:
    owner = make_client()
    with ai.ai_context(
        user_id="b-user",
        account_id="b-account",
        agent_version="b-1",
        variant="b",
        surface="web",
        cookies={"rl_session": json.dumps({"id": 1700000000000})},
        analytics=owner.client,
    ):
        joined = ai.start_interaction(conversation_id="b-conversation")
    with ai.ai_context(
        user_id="a-user", account_id="a-account", agent_version="a-1", variant="a", surface="slack"
    ):
        with ai.join_interaction(joined.id):
            scope = ai.current_context()
            ai.track_action("feedback_given", interaction_id=joined.id, action_details={"feedback_value": 1})
            with ai.ai_interaction() as child:
                call("m")
        caller = ai.current_context()
    assert scope is not None
    assert (scope.user_id, scope.account_id, scope.agent_version, scope.variant, scope.conversation_id) == (
        "b-user",
        "b-account",
        "b-1",
        "b",
        "b-conversation",
    )
    assert (child.user_id, child.account_id, child.agent_version, child.variant, child.surface) == (
        "b-user",
        "b-account",
        "b-1",
        "b",
        "web",
    )
    action = owner.one("ai_user_action")
    assert action["userId"] == "b-user"
    assert action["properties"]["account_id"] == "b-account"
    assert action["context"].get("sessionId") == 1700000000000
    assert caller is not None and caller.user_id == "a-user"  # restored after the scope
    joined.end()


def test_j3_a_resumed_run_joins_with_its_own_fields_only(analytics: Any) -> None:
    with ai.ai_context(account_id="b-account", cookies={"rl_anonymous_id": json.dumps("b-anon")}):
        first = ai.start_interaction(user_id="b-user")
    snapshot = json.loads(json.dumps(first.pause()))
    resumed = ai.start_interaction(resume=snapshot)
    with ai.ai_context(
        user_id="a-user", account_id="a-account", cookies={"rl_anonymous_id": json.dumps("a-anon")}
    ):
        with ai.join_interaction(resumed.id):
            scope = ai.current_context()
    assert scope is not None
    assert (scope.user_id, scope.account_id, scope.cookies) == ("b-user", "b-account", None)
    resumed.end()


def test_j4_one_scope_object_is_reusable_re_entrant_and_shareable_across_threads(analytics: Any) -> None:
    import threading

    with ai.ai_interaction(user_id="u") as interaction:
        scope = ai.join_interaction(interaction.id)
    other = ai.start_interaction(user_id="v")
    scope = ai.join_interaction(other.id)
    with scope as first, scope as second:  # re-entrant
        assert first is second is other
    assert ai.current_interaction() is None
    with scope:  # reusable
        assert ai.current_interaction() is other
    assert ai.current_interaction() is None
    barrier = threading.Barrier(2)
    seen: list[Any] = []
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            with scope:
                barrier.wait(timeout=5)  # both threads inside the same scope object at once
                seen.append(ai.current_interaction())
            seen.append(ai.current_interaction())
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    assert sorted(seen, key=lambda i: i is None) == [other, other, None, None]
    scope.__exit__(None, None, None)  # an unmatched exit never raises
    other.end()


def test_j5_an_interaction_that_is_pausing_is_not_joinable(analytics: Any, monkeypatch: Any) -> None:
    from rudderstack.ai._core import Interaction

    seen: list[Any] = []
    interaction = ai.start_interaction(user_id="u")
    finish = Interaction._finish_pause

    def joining_mid_pause(self: Any, *args: Any) -> Any:
        # The pause has begun but the run is still listed as open: another thread joins here.
        with ai.join_interaction(self.id) as joined:
            seen.append(joined)
        return finish(self, *args)

    monkeypatch.setattr(Interaction, "_finish_pause", joining_mid_pause)
    interaction.pause()
    assert seen == [None]


def test_j7_an_openai_agents_span_started_inside_a_join_counts_there_and_keeps_its_trace_parent(
    analytics: Any,
) -> None:
    from types import SimpleNamespace

    from rudderstack.ai.openai_agents import RudderStackAgentsTraceProcessor

    ai.configure(emit_spans=True)
    processor = RudderStackAgentsTraceProcessor()

    def sdk(span_id: str, parent: str | None, kind: str) -> Any:
        return SimpleNamespace(
            trace_id="sdk-trace",
            span_id=span_id,
            parent_id=parent,
            started_at="2026-01-01T00:00:00+00:00",
            ended_at="2026-01-01T00:00:01+00:00",
            span_data=SimpleNamespace(type=kind, name=span_id),
            error=None,
        )

    with ai.ai_interaction(user_id="b") as b, ai.ai_interaction(user_id="a"):
        run, child = sdk("run-a", None, "agent"), sdk("child", "run-a", "function")
        processor.on_span_start(run)
        with ai.join_interaction(b.id):
            processor.on_span_start(child)
        processor.on_span_end(child)
        processor.on_span_end(run)
        processor.on_trace_end(SimpleNamespace(trace_id="sdk-trace"))
    got = spans_by_name(analytics)
    assert got["child"]["interaction_id"] == b.id
    assert got["run-a"]["interaction_id"] != b.id
    assert got["child"]["parent_span_id"] == got["run-a"]["span_id"]
    processor.shutdown()


@pytest.mark.parametrize("case", ["direct", "newer SDK span", "no SDK call"])
def test_an_otel_model_span_inside_a_joined_parent_can_be_replaced(analytics: Any, case: str) -> None:
    """A join's synthetic parent counts as an SDK span: only a direct SDK call replaces the OTel span."""
    pytest.importorskip("opentelemetry.sdk", reason="needs the tracing extra")
    from opentelemetry.sdk.trace import TracerProvider

    from rudderstack.ai.tracing import create_span_processor

    ai.configure(emit_spans=True)
    provider = TracerProvider()
    provider.add_span_processor(create_span_processor(analytics.client, processor="simple"))
    attributes = {"gen_ai.operation.name": "chat", "gen_ai.provider.name": "openai"}
    with (
        ai.ai_interaction(user_id="u") as interaction,
        ai.join_interaction(interaction.id, parent_span_id="1234567890abcdef"),
        provider.get_tracer("app").start_as_current_span("outer", attributes=attributes) as outer,
    ):
        if case == "direct":
            call("m")
            call("m")
        elif case == "newer SDK span":
            with ai.span(name="tool", operation="execute_tool"):
                call("m")
    assert provider.force_flush()
    emitted = [e["properties"] for e in analytics.named("ai_otel_span")]
    outer_id = f"{outer.get_span_context().span_id:016x}"
    if case == "direct":
        assert len(emitted) == 2
        assert emitted[0]["span_id"] == outer_id
        assert emitted[1]["parent_span_id"] == outer_id
        assert emitted[1]["span_id"] != outer_id
        assert not [s for s in emitted if s["span_name"] == "outer"]
    else:
        assert len([s for s in emitted if s["span_name"] == "outer"]) == 1
        if case == "newer SDK span":
            tool = next(s for s in emitted if s["span_name"] == "tool")
            assert next(s for s in emitted if s["span_name"] == "chat m")["parent_span_id"] == tool["span_id"]
        else:
            assert len(emitted) == 1
    provider.shutdown()


# Python's arguments are plain values (no getters): the parent resolver and a warning handler can still
# pause or end the target while the join resolves.
@pytest.mark.parametrize("source", ["warning", "resolver"])
@pytest.mark.parametrize("action", ["pause", "end"])
def test_rechecks_the_joined_interaction_after_callbacks_that_can_close_it(
    analytics: Any, caplog: Any, action: str, source: str
) -> None:
    from rudderstack.ai import _span

    ai.configure(emit_spans=True)
    target = ai.start_interaction(user_id="target")
    calls: list[int] = []

    def invalidate() -> None:
        if not calls:
            calls.append(1)
            getattr(target, action)()

    def resolver() -> None:
        invalidate()

    class Handler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if source == "warning" and record.levelno == logging.WARNING:
                invalidate()

    handler = Handler()
    logging.getLogger("rudderstack.ai").addHandler(handler)
    _join._warned.clear()
    if source == "resolver":
        _span._integration_resolvers.add(resolver)
    try:
        with caplog.at_level(logging.WARNING, "rudderstack.ai"):
            with ai.ai_interaction(user_id="outer"):
                with ai.join_interaction(
                    target.id, parent_span_id="bad" if source == "warning" else "1234567890abcdef"
                ):
                    call("m")
        answers = analytics.named("ai_response_received")
        assert [e["properties"]["llm_call_count"] for e in answers if e.get("userId") == "outer"] == [1]
        assert sum(e["properties"]["llm_call_count"] for e in answers if e.get("userId") == "target") == 0
        assert "no open interaction has this ID" in caplog.text
        if action == "pause":
            assert target.paused
    finally:
        _span._integration_resolvers.discard(resolver)
        logging.getLogger("rudderstack.ai").removeHandler(handler)
        if target.paused:
            target.resume()
        target.end()


# ------------------------------------------- the joined run's resolved client and session (#123)

OWNER_PRIVATE = "owner-private-input"
SESSION = 1700000000000
SESSION_COOKIE = 'rl_session={"id":1700000000000}'


def _joined_work(interaction_id: str) -> None:
    """What code in a join does for the run: helpers, a standalone span, a child with content and a span."""
    ai.track_action("accepted", interaction_id=interaction_id)
    ai.track_score(
        interaction_id=interaction_id, evaluation_name="helpful", evaluator="human", score_value=1.0
    )
    ai.track_classification(interaction_id=interaction_id, intent="billing", outcome="resolved")
    with ai.span(name="joined-step", operation="retrieval"):
        pass
    with ai.ai_interaction(capture_content=True, prompt_text=OWNER_PRIVATE):
        call("m")
        with ai.span(name="child-step", operation="retrieval"):
            pass


def _adopt(interaction: Any, handler: Any) -> None:
    """A framework run of the interaction: the handler's client is adopted (documented resolution)."""
    from langchain_core.runnables import RunnableLambda

    with interaction.activate():
        RunnableLambda(lambda value: value).invoke("hello", {"callbacks": [handler]})


JOINED_EVENTS = {"ai_user_action", "ai_interaction_scored", "ai_interaction_classified"}


@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("phase", ["open", "resumed", "restored"])
def test_a_join_uses_the_runs_adopted_client_never_the_callers(
    analytics: Any, make_client: Any, phase: str, emit_spans: bool
) -> None:
    from rudderstack.ai.langchain import RudderStackCallbackHandler

    ai.configure(emit_spans=emit_spans, emit_llm_calls=True)
    owner = make_client()
    handler = RudderStackCallbackHandler(analytics=owner.client)
    target = ai.start_interaction(user_id="owner-user", account_id="owner-tenant", conversation_id="c")
    _adopt(target, handler)
    if phase == "resumed":
        target.pause()
        target.resume()
    elif phase == "restored":
        target = ai.start_interaction(resume=json.loads(json.dumps(target.pause())))
        _adopt(target, handler)  # the restored run adopts the handler's client again
    assert target.analytics is owner.client
    # The caller's own client, set in its context and globally.
    with ai.ai_context(user_id="other-user", account_id="other-tenant", analytics=analytics.client):
        with ai.join_interaction(target.id):
            _joined_work(target.id)
    target.end()
    assert analytics.events == []  # nothing of the owner's (identity, tenant, content) to another client
    assert {e["event"] for e in owner.events} >= JOINED_EVENTS
    assert all(len(owner.named(name)) == 1 for name in JOINED_EVENTS)
    assert sum(e["properties"]["llm_call_count"] for e in owner.named("ai_response_received")) == 1
    assert OWNER_PRIVATE in str(owner.named("ai_user_prompt_created"))
    if emit_spans:
        assert {e["properties"]["span_name"] for e in owner.named("ai_otel_span")} >= {
            "joined-step",
            "child-step",
        }
    assert all(e.get("userId") == "owner-user" for e in owner.events)


class _HeadersRequest:
    """A Starlette-, Flask- or Werkzeug-like request: only ``.headers``."""

    def __init__(self, cookie: str) -> None:
        self.headers = {"cookie": cookie}


SESSION_SOURCES: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
    # name: (ai_context kwargs, start_interaction kwargs)
    "cookie_mapping": ({}, {"cookies": {"rl_session": json.dumps({"id": SESSION})}}),
    "cookie_header": ({}, {"cookies": SESSION_COOKIE + "; other=1"}),
    "asgi_request": ({}, {"request": {"type": "http", "headers": [(b"cookie", SESSION_COOKIE.encode())]}}),
    "wsgi_environ": ({}, {"request": {"HTTP_COOKIE": SESSION_COOKIE}}),
    "headers_request": ({}, {"request": _HeadersRequest(SESSION_COOKIE)}),
    "context_cookies": ({"cookies": {"rl_session": json.dumps({"id": SESSION})}}, {}),
    "context_request": ({"request": {"type": "http", "headers": [(b"cookie", SESSION_COOKIE.encode())]}}, {}),
    "session_id": ({}, {"context": {"sessionId": SESSION}}),
}


@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("phase", ["open", "resumed"])
@pytest.mark.parametrize("source", list(SESSION_SOURCES))
def test_joined_work_and_spans_carry_the_runs_resolved_session(
    analytics: Any, source: str, phase: str, emit_spans: bool
) -> None:
    ai.configure(emit_spans=emit_spans, emit_llm_calls=True)
    scope, own = SESSION_SOURCES[source]
    with ai.ai_context(**scope):
        target = ai.start_interaction(user_id="owner", conversation_id="conversation", **own)
    if phase == "resumed":
        target.pause()
        target.resume()
    with ai.join_interaction(target.id):
        _joined_work(target.id)
    target.end()
    names = {e["event"] for e in analytics.events}
    assert names >= JOINED_EVENTS | {"ai_user_prompt_created", "ai_response_received"}
    assert not emit_spans or "ai_otel_span" in names
    missing = [e["event"] for e in analytics.events if (e.get("context") or {}).get("sessionId") != SESSION]
    assert missing == []


def test_joins_in_a_long_lived_thread_leave_no_context_entries(analytics: Any) -> None:
    target = ai.start_interaction(user_id="owner")

    def worker() -> int:
        before = len(contextvars.copy_context())
        for _ in range(2000):
            with ai.join_interaction(target.id):
                pass
        return len(contextvars.copy_context()) - before

    with ThreadPoolExecutor(1) as pool:
        growth = pool.submit(worker).result()
    target.end()
    assert growth <= 1  # one variable shared by every scope, not one per join
