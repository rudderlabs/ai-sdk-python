"""One span per call when emit_spans and the span processor both see it (SDK-6799 part 3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import rudderstack.ai as ai
from rudderstack.ai._intercept import BaseStreamObserver, build_interceptor
from rudderstack.ai._span import activate, begin_integration, finish_integration
from rudderstack.ai.tracing import create_span_processor

FIXTURE = json.loads(
    (Path(__file__).resolve().parents[2] / "spec" / "fixtures" / "span-dedup-v0.1.json").read_text()
)
MODEL = {"gen_ai.operation.name": "chat", "gen_ai.provider.name": "openai"}


def wrapped(fn: Any) -> Any:
    """A provider wrapper around ``fn``, as wrap_openai builds one."""

    def response(i: Any, result: Any, model: Any, started: int, kwargs: Any) -> None:
        i.record_call(provider="openai", model=model, requested_model=model, started_ns=started, **result)

    return build_interceptor(
        provider="openai",
        integration="openai",
        analytics=None,
        on_response=response,
        make_observer=lambda i, e, m, s, k: BaseStreamObserver(i, e, m, "openai"),
    )(fn)


class Setup:
    """RudderStack's processor and another vendor's (the APM) on one provider."""

    def __init__(self, analytics: Any) -> None:
        self.apm = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(create_span_processor(analytics.client, processor="simple"))
        self.provider.add_span_processor(SimpleSpanProcessor(self.apm))
        self.tracer = self.provider.get_tracer("app")
        self.analytics = analytics

    def spans(self) -> list[dict[str, Any]]:
        assert self.provider.force_flush()
        return [e["properties"] for e in self.analytics.named("ai_otel_span")]

    def apm_names(self) -> list[str]:
        return [s.name for s in self.apm.get_finished_spans()]


def source(properties: dict[str, Any]) -> Any:
    attributes = properties["otlp"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["attributes"]
    return next((a["value"] for a in attributes if a["key"] == "rudderstack.span_source"), None)


@pytest.mark.parametrize("scenario", FIXTURE["scenarios"], ids=[s["name"] for s in FIXTURE["scenarios"]])
def test_shared_fixture(scenario: dict[str, Any], analytics: Any) -> None:
    ai.configure(emit_spans=scenario["emit_spans"], emit_llm_calls=True)
    setup = Setup(analytics)
    integrations: dict[str, Any] = {}

    def run(node: dict[str, Any]) -> None:
        children = node.get("children", [])
        kind, label = node["kind"], node["label"]
        if kind == "interaction":
            with ai.ai_interaction(user_id=label):
                for child in children:
                    run(child)
        elif kind == "manual":
            with ai.span(name=label, operation=node["operation"]):
                for child in children:
                    run(child)
        elif kind == "integration":
            handle = begin_integration(
                ai.current_interaction(),
                label,
                node["operation"],
                integrations.get(node.get("framework_parent", "")),
            )
            integrations[label] = handle
            with activate(handle):
                for child in children:
                    run(child)
            finish_integration(handle)
        elif kind == "otel":
            attributes = (
                {"llm.request.type": node["operation"]}
                if node.get("legacy")
                else {"gen_ai.operation.name": node["operation"], "gen_ai.system": "openai"}
            )
            span = setup.tracer.start_span(label, attributes=attributes)
            if node.get("end_before_children"):
                span.end()
            with trace.use_span(span, end_on_exit=False):
                for child in children:
                    run(child)
            span.end()
        else:

            def provider(**kwargs: Any) -> Any:
                for child in children:
                    run(child)
                return {"response_id": f"r-{label}", "input_tokens": 1, "output_tokens": 1}

            wrapped(provider)(model=label)

    run(scenario["tree"])
    exported = setup.spans()
    ids = {f"{s.get_span_context().span_id:016x}": s.name for s in setup.apm.get_finished_spans()}

    def label(name: str) -> str:
        return name.removeprefix("chat ")

    ids.update({p["span_id"]: label(p["span_name"]) for p in exported})
    got = [
        {
            "label": label(p["span_name"]),
            "parent": None if p["parent_span_id"] is None else ids.get(p["parent_span_id"], "?"),
        }
        for p in exported
    ]
    assert sorted(got, key=json.dumps) == sorted(scenario["expected_spans"], key=json.dumps)
    assert sorted(setup.apm_names()) == sorted(scenario["other_processors_see"])
    for call in analytics.named("ai_llm_response_received"):
        span_id = call["properties"].get("span_id")
        assert (None if span_id is None else ids.get(span_id)) == scenario["call_span"]
    setup.provider.shutdown()


def test_instrumentation_span_inside_wrapper_is_not_exported(analytics: Any) -> None:
    ai.configure(emit_spans=True, emit_llm_calls=True)
    setup = Setup(analytics)

    def provider(**kwargs: Any) -> Any:
        with setup.tracer.start_as_current_span("openai.chat", attributes=MODEL):
            return {"response_id": "r1", "input_tokens": 10, "output_tokens": 5}

    with ai.ai_interaction(user_id="u"):
        wrapped(provider)(model="gpt-4o-mini")
    [only] = setup.spans()
    assert source(only) == {"stringValue": "wrapper"}
    assert analytics.one("ai_llm_response_received")["properties"]["span_id"] == only["span_id"]
    assert setup.apm_names() == ["openai.chat"]
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1
    setup.provider.shutdown()


def test_wrapper_joins_enclosing_otel_model_span_without_touching_it(analytics: Any) -> None:
    ai.configure(emit_spans=True, emit_llm_calls=True, capture_content=True)
    setup = Setup(analytics)
    with (
        ai.ai_interaction(user_id="u"),
        setup.tracer.start_as_current_span("chat gpt-4o-mini", attributes=MODEL),
    ):
        wrapped(lambda **k: {"response_id": "r1", "input_tokens": 10, "output_tokens": 5})(
            model="gpt-4o-mini"
        )
    [only] = setup.spans()
    assert source(only) is None
    assert analytics.one("ai_llm_response_received")["properties"]["span_id"] == only["span_id"]
    [app] = setup.apm.get_finished_spans()
    assert not [k for k in (app.attributes or {}) if k.startswith(("gen_ai.input", "gen_ai.usage"))]
    setup.provider.shutdown()


def test_spans_off_exports_the_instrumentation_span_as_before(analytics: Any) -> None:
    ai.configure(emit_llm_calls=True)
    setup = Setup(analytics)

    def provider(**kwargs: Any) -> Any:
        with setup.tracer.start_as_current_span("openai.chat", attributes=MODEL):
            return {"response_id": "r1"}

    with ai.ai_interaction(user_id="u"):
        wrapped(provider)(model="gpt-4o-mini")
    assert [p["span_name"] for p in setup.spans()] == ["openai.chat"]
    assert "span_id" not in analytics.one("ai_llm_response_received")["properties"]
    setup.provider.shutdown()


def test_wrapper_inside_framework_tool_owns_the_instrumentation_span(analytics: Any) -> None:
    """The innermost SDK span decides, even while a framework resolver reports an outer tool span."""
    from rudderstack.ai import _span

    ai.configure(emit_spans=True)
    setup = Setup(analytics)
    with ai.ai_interaction(user_id="u") as interaction:
        tool = begin_integration(interaction, "tool", "execute_tool")
        _span._integration_resolvers.add(lambda: tool)
        try:

            def provider(**kwargs: Any) -> Any:
                with setup.tracer.start_as_current_span("openai.chat", attributes=MODEL):
                    return {"response_id": "r1"}

            wrapped(provider)(model="m")
        finally:
            _span._integration_resolvers.clear()
        finish_integration(tool)
    names = sorted(p["span_name"] for p in setup.spans())
    assert names == ["chat m", "tool"]
    setup.provider.shutdown()


# The instrumentation is an example dependency: the e2e job (`uv sync --all-packages`) installs it.
@pytest.mark.e2e
def test_real_openai_instrumentation_inside_wrap_openai(analytics: Any, server: Any) -> None:
    """opentelemetry-instrumentation-openai-v2 patches create; the wrapper's span owns the call."""
    import openai

    instrumentation = pytest.importorskip("opentelemetry.instrumentation.openai_v2")
    OpenAIInstrumentor = instrumentation.OpenAIInstrumentor

    from rudderstack.ai.openai import wrap_openai

    ai.configure(emit_spans=True, emit_llm_calls=True)
    setup = Setup(analytics)
    instrumentor = OpenAIInstrumentor()
    instrumentor.instrument(tracer_provider=setup.provider)
    try:
        client = wrap_openai(openai.OpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0))
        with ai.ai_interaction(user_id="u"):
            client.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}])
    finally:
        instrumentor.uninstrument()
    [only] = setup.spans()
    assert source(only) == {"stringValue": "wrapper"}
    assert analytics.one("ai_llm_response_received")["properties"]["span_id"] == only["span_id"]
    assert len(setup.apm_names()) == 1
    setup.provider.shutdown()


def test_real_pydantic_ai_model_span_around_wrap_openai(analytics: Any, server: Any) -> None:
    """Pydantic AI's own chat span encloses the wrapped client's call: it owns the call."""
    pytest.importorskip("pydantic_ai")
    import openai
    from pydantic_ai import Agent
    from pydantic_ai.capabilities import Instrumentation
    from pydantic_ai.models.instrumented import InstrumentationSettings
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    from rudderstack.ai.openai import wrap_openai

    ai.configure(emit_spans=True, emit_llm_calls=True)
    setup = Setup(analytics)
    client = wrap_openai(openai.AsyncOpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0))
    model = OpenAIChatModel("gpt-4o-mini", provider=OpenAIProvider(openai_client=client))
    settings = InstrumentationSettings(tracer_provider=setup.provider)  # type: ignore[arg-type]
    agent = Agent(model, capabilities=[Instrumentation(settings)])
    with ai.ai_interaction(user_id="u"):
        agent.run_sync("hi")
    chat = [p for p in setup.spans() if (p.get("gen_ai") or {}).get("operation_name") == "chat"]
    assert len(chat) == 1
    assert source(chat[0]) is None
    assert analytics.one("ai_llm_response_received")["properties"]["span_id"] == chat[0]["span_id"]
    setup.provider.shutdown()


@pytest.mark.parametrize("unexported", ["filter", "record_only"])
def test_a_span_this_processor_will_not_export_never_owns_a_call(analytics: Any, unexported: str) -> None:
    from opentelemetry.sdk.trace.sampling import Decision, Sampler, SamplingResult

    class RecordOnly(Sampler):
        def should_sample(
            self,
            parent_context: Any,
            trace_id: int,
            name: str,
            kind: Any = None,
            attributes: Any = None,
            *rest: Any,
        ) -> SamplingResult:
            return SamplingResult(Decision.RECORD_ONLY, attributes)  # keeps the span's attributes

        def get_description(self) -> str:
            return "record only"

    ai.configure(emit_spans=True, emit_llm_calls=True)
    provider = TracerProvider(sampler=RecordOnly()) if unexported == "record_only" else TracerProvider()
    options: dict[str, Any] = {"filter": lambda span: False} if unexported == "filter" else {}
    provider.add_span_processor(create_span_processor(analytics.client, processor="simple", **options))
    with (
        ai.ai_interaction(user_id="u"),
        provider.get_tracer("app").start_as_current_span("chat outer", attributes=MODEL),
    ):
        wrapped(lambda **k: {"response_id": "r1"})(model="gpt-4o-mini")
    assert provider.force_flush()
    [wrapper] = [e["properties"] for e in analytics.named("ai_otel_span")]
    assert source(wrapper) == {"stringValue": "wrapper"}
    assert analytics.one("ai_llm_response_received")["properties"]["span_id"] == wrapper["span_id"]
    provider.shutdown()


def test_a_model_span_starting_after_its_interaction_ended_never_joins(analytics: Any) -> None:
    ai.configure(emit_spans=True)
    setup = Setup(analytics)
    with (
        ai.ai_interaction(user_id="u") as interaction,
        setup.tracer.start_as_current_span("chat outer", attributes=MODEL),
    ):
        interaction.end()
        late = begin_integration(interaction, "late", "chat", allow_ended_interaction=True)
        finish_integration(late)
    assert sorted(p["span_name"] for p in setup.spans()) == ["chat outer", "late"]
    setup.provider.shutdown()


def test_an_agents_model_span_joined_to_an_otel_span_reserves_that_span_id(analytics: Any) -> None:
    from types import SimpleNamespace

    from rudderstack.ai.openai_agents import RudderStackAgentsTraceProcessor

    ai.configure(emit_spans=True)
    setup = Setup(analytics)
    processor = RudderStackAgentsTraceProcessor()

    def sdk(span_id: str, parent: str | None, kind: str) -> Any:
        return SimpleNamespace(
            trace_id="sdk-trace",
            span_id=span_id,
            parent_id=parent,
            started_at="2026-01-01T00:00:00+00:00",
            ended_at="2026-01-01T00:00:01+00:00",
            span_data=SimpleNamespace(type=kind, name=span_id, model="gpt-4o-mini"),
            error=None,
        )

    with ai.ai_interaction(user_id="u"), setup.tracer.start_as_current_span("chat outer", attributes=MODEL):
        generation, tool = sdk("gen", None, "generation"), sdk("tool", "gen", "function")
        processor.on_span_start(generation)
        processor.on_span_start(tool)
        processor.on_span_end(tool)
        processor.on_span_end(generation)
        processor.on_trace_end(SimpleNamespace(trace_id="sdk-trace"))
    spans = {p["span_name"]: p for p in setup.spans()}
    assert sorted(spans) == ["chat outer", "tool"]
    assert spans["tool"]["parent_span_id"] == spans["chat outer"]["span_id"]
    processor.shutdown()
    setup.provider.shutdown()


@pytest.mark.parametrize("order", ["after", "before"])
def test_the_joined_span_is_sent_in_place_of_an_owner_the_filter_rejects_at_end(
    analytics: Any, order: str
) -> None:
    from opentelemetry.trace import Status, StatusCode

    ai.configure(emit_spans=True, emit_llm_calls=True)
    provider = TracerProvider()
    # Accepts the span at start, rejects it once it ends with ERROR.
    provider.add_span_processor(
        create_span_processor(
            analytics.client,
            processor="simple",
            filter=lambda span: span.status.status_code != StatusCode.ERROR,
        )
    )
    outer: Any = None

    def call(**kwargs: Any) -> Any:
        if order == "before":
            outer.set_status(Status(StatusCode.ERROR))
            outer.end()
        return {"response_id": "r1", "input_tokens": 1, "output_tokens": 1}

    with ai.ai_interaction(user_id="u"):
        outer = provider.get_tracer("app").start_span("chat outer", attributes=MODEL)
        with trace.use_span(outer, end_on_exit=False):
            wrapped(call)(model="gpt-4o-mini")
        if order == "after":
            outer.set_status(Status(StatusCode.ERROR))
            outer.end()
    assert provider.force_flush()
    [only] = [e["properties"] for e in analytics.named("ai_otel_span")]
    assert source(only) == {"stringValue": "wrapper"}
    ids = outer.get_span_context()
    assert (only["trace_id"], only["span_id"]) == (f"{ids.trace_id:032x}", f"{ids.span_id:016x}")
    assert analytics.one("ai_llm_response_received")["properties"]["span_id"] == f"{ids.span_id:016x}"
    provider.shutdown()


def test_a_spans_off_wrapper_call_never_looks_up_an_owner_or_imports_opentelemetry(
    analytics: Any, monkeypatch: Any
) -> None:
    from rudderstack.ai import _span

    looked_up: list[Any] = []
    imported: list[str] = []
    real_import = _span.importlib.import_module
    monkeypatch.setattr(_span, "otel_call_owner", lambda *args, **kwargs: looked_up.append(args))
    monkeypatch.setattr(
        _span.importlib,
        "import_module",
        lambda name, *args: imported.append(name) or real_import(name, *args),
    )
    with ai.ai_interaction(user_id="u"):
        wrapped(lambda **k: {"response_id": "r1"})(model="gpt-4o-mini")
    assert looked_up == []
    assert [name for name in imported if name.startswith("opentelemetry")] == []
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1


def rejecting_owner_setup(analytics: Any) -> TracerProvider:
    """A processor that accepts the owner at start and rejects it once it ends with ERROR."""
    from opentelemetry.trace import StatusCode

    provider = TracerProvider()
    provider.add_span_processor(
        create_span_processor(
            analytics.client,
            processor="simple",
            filter=lambda span: span.status.status_code != StatusCode.ERROR,
        )
    )
    return provider


def end_rejected(span: Any) -> None:
    from opentelemetry.trace import Status, StatusCode

    span.set_status(Status(StatusCode.ERROR))
    span.end()


@pytest.mark.parametrize("drain", ["flush", "aflush", "shutdown", "ashutdown"])
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_drain_finishes_an_unread_joined_stream_and_runs_its_owner_fallback(
    analytics: Any, drain: str, asynchronous: bool
) -> None:
    """A joined stream that arrives after its interaction ended is finished only by a drain."""
    import asyncio

    from rudderstack.ai import _span
    from test_emit_spans import intercepted

    ai.configure(emit_spans=True)
    provider = rejecting_owner_setup(analytics)
    reads: list[bool] = []
    interaction = ai.start_interaction(user_id="u")

    def chunks() -> Any:
        reads.append(True)
        yield "chunk"

    async def achunks() -> Any:
        reads.append(True)
        yield "chunk"

    def respond(**kwargs: Any) -> Any:
        interaction.end()
        return chunks()

    async def arespond(**kwargs: Any) -> Any:
        interaction.end()
        return achunks()

    with interaction.activate():
        outer = provider.get_tracer("app").start_span("chat outer", attributes=MODEL)
        with trace.use_span(outer, end_on_exit=False):
            if asynchronous:
                stream = await intercepted(arespond)(model="m", stream=True)
            else:
                stream = intercepted(respond)(model="m", stream=True)
        end_rejected(outer)
    assert provider.force_flush()
    assert not analytics.named("ai_otel_span")
    result = getattr(ai, drain)()
    assert await result if asyncio.iscoroutine(result) else result
    [only] = [e["properties"] for e in analytics.named("ai_otel_span")]
    assert only["span_id"] == f"{outer.get_span_context().span_id:016x}"
    assert only["status_code"] == "error"
    assert reads == []
    assert not _span._pending_wrappers
    await stream.aclose() if asynchronous else stream.close()
    assert len(analytics.named("ai_otel_span")) == 1
    provider.shutdown()


@pytest.mark.parametrize("path", ["non_stream", "raw_response"])
def test_a_settled_joined_call_leaves_nothing_pending(analytics: Any, path: str) -> None:
    from types import SimpleNamespace

    from rudderstack.ai import _span
    from rudderstack.ai.openai import wrap_openai

    ai.configure(emit_spans=True)
    provider = rejecting_owner_setup(analytics)
    create = (
        (lambda **k: SimpleNamespace(status_code=200))
        if path == "raw_response"
        else (lambda **k: {"id": "r1", "model": "m", "choices": [], "usage": {"prompt_tokens": 1}})
    )
    completions = SimpleNamespace(create=create, with_raw_response=SimpleNamespace(create=create))
    endpoint = wrap_openai(SimpleNamespace(chat=SimpleNamespace(completions=completions))).chat.completions
    with ai.ai_interaction(user_id="u"):
        outer = provider.get_tracer("app").start_span("chat outer", attributes=MODEL)
        with trace.use_span(outer, end_on_exit=False):
            target = endpoint.with_raw_response if path == "raw_response" else endpoint
            target.create(model="m", messages=[])
        assert not _span._pending_wrappers
        end_rejected(outer)
    assert provider.force_flush()
    [only] = [e["properties"] for e in analytics.named("ai_otel_span")]
    assert only["span_id"] == f"{outer.get_span_context().span_id:016x}"
    provider.shutdown()


def test_a_joined_agents_model_span_keeps_the_otel_owners_parent_for_its_fallback(analytics: Any) -> None:
    from types import SimpleNamespace

    from rudderstack.ai.openai_agents import RudderStackAgentsTraceProcessor

    ai.configure(emit_spans=True)
    provider = rejecting_owner_setup(analytics)
    tracer = provider.get_tracer("app")
    processor = RudderStackAgentsTraceProcessor()

    def sdk(span_id: str, parent: str | None, kind: str) -> Any:
        return SimpleNamespace(
            trace_id="sdk-trace",
            span_id=span_id,
            parent_id=parent,
            started_at="2026-01-01T00:00:00+00:00",
            ended_at="2026-01-01T00:00:01+00:00",
            span_data=SimpleNamespace(type=kind, name=span_id, model="gpt-4o-mini"),
            error=None,
        )

    with ai.ai_interaction(user_id="u"), tracer.start_as_current_span("root") as root:
        agent, generation = sdk("agent", None, "agent"), sdk("gen", "agent", "generation")
        processor.on_span_start(agent)
        outer = tracer.start_span("chat outer", attributes=MODEL)
        with trace.use_span(outer, end_on_exit=False):
            processor.on_span_start(generation)
            processor.on_span_end(generation)
        end_rejected(outer)
        processor.on_span_end(agent)
        processor.on_trace_end(SimpleNamespace(trace_id="sdk-trace"))
    assert provider.force_flush()
    gen = next(
        e["properties"] for e in analytics.named("ai_otel_span") if e["properties"]["span_name"] == "gen"
    )
    assert gen["span_id"] == f"{outer.get_span_context().span_id:016x}"
    assert gen["parent_span_id"] == f"{root.get_span_context().span_id:016x}"
    processor.shutdown()
    provider.shutdown()


def _rejects_errors(span: Any) -> bool:
    from opentelemetry.trace import StatusCode

    return span.status.status_code != StatusCode.ERROR


def _throws(span: Any) -> bool:
    raise ValueError("filter")


@pytest.mark.parametrize("order", ["owner_ends_after", "owner_ends_before"])
@pytest.mark.parametrize("joined", ["wrapper", "integration"])
@pytest.mark.parametrize(
    ("filters", "count", "kind"),
    [
        pytest.param((lambda s: True, _rejects_errors), 1, "otel", id="one-exports-one-rejects"),
        pytest.param((_rejects_errors, _rejects_errors), 1, "fallback", id="both-reject"),
        pytest.param((lambda s: True, lambda s: True), 2, "otel", id="both-export"),
        pytest.param((_throws, _rejects_errors), 1, "fallback", id="one-throws-one-rejects"),
    ],
)
def test_two_processors_settle_an_owner_once(
    analytics: Any, filters: Any, count: int, kind: str, joined: str, order: str
) -> None:
    from rudderstack.ai._span import begin_integration, finish_integration

    ai.configure(emit_spans=True)
    calls = [0]

    def deciding(chosen: Any) -> Any:
        # Accept at start; decide only on the finished span (calls beyond the start checks).
        def check(span: Any) -> bool:
            calls[0] += 1
            return True if calls[0] <= len(filters) else bool(chosen(span))

        return check

    provider = TracerProvider()
    for chosen in filters:
        provider.add_span_processor(
            create_span_processor(analytics.client, processor="simple", filter=deciding(chosen))
        )
    with ai.ai_interaction(user_id="u") as interaction:
        outer = provider.get_tracer("app").start_span("chat outer", attributes=MODEL)
        with trace.use_span(outer, end_on_exit=False):
            if joined == "wrapper":

                def call(**kwargs: Any) -> Any:
                    if order == "owner_ends_before":
                        end_rejected(outer)
                    return {"response_id": "r1"}

                wrapped(call)(model="gpt-4o-mini")
            else:
                model = begin_integration(interaction, "model", "chat")
                if order == "owner_ends_before":
                    end_rejected(outer)
                finish_integration(model)
        if order == "owner_ends_after":
            end_rejected(outer)
    assert provider.force_flush()
    sent = [e["properties"] for e in analytics.named("ai_otel_span")]
    assert len(sent) == count
    assert all(p["span_id"] == f"{outer.get_span_context().span_id:016x}" for p in sent)
    assert any(source(p) is not None for p in sent) == (kind == "fallback")
    provider.shutdown()


def test_the_exporter_reuses_the_end_of_span_decision(analytics: Any) -> None:
    ai.configure(emit_spans=True)
    answers = [True, False, True]  # start, settlement, export
    provider = TracerProvider()
    provider.add_span_processor(
        create_span_processor(
            analytics.client, processor="simple", filter=lambda span: answers.pop(0) if answers else True
        )
    )
    with (
        ai.ai_interaction(user_id="u"),
        provider.get_tracer("app").start_as_current_span("chat outer", attributes=MODEL),
    ):
        wrapped(lambda **k: {"response_id": "r1"})(model="gpt-4o-mini")
    assert provider.force_flush()
    # Rejected at settlement: only the SDK span goes out, never both.
    [only] = [e["properties"] for e in analytics.named("ai_otel_span")]
    assert source(only) is not None
    provider.shutdown()


@pytest.mark.parametrize("joined", ["wrapper", "integration"])
def test_processor_shutdown_sends_the_joined_span_of_an_owner_that_never_ended(
    analytics: Any, joined: str
) -> None:
    from rudderstack.ai._span import begin_integration, finish_integration

    ai.configure(emit_spans=True)
    setup = Setup(analytics)
    with ai.ai_interaction(user_id="u") as interaction:
        outer = setup.tracer.start_span("chat outer", attributes=MODEL)
        with trace.use_span(outer, end_on_exit=False):
            if joined == "wrapper":
                wrapped(lambda **k: {"response_id": "r1"})(model="gpt-4o-mini")
            else:
                finish_integration(begin_integration(interaction, "model", "chat"))
    setup.provider.shutdown()
    [only] = [e["properties"] for e in analytics.named("ai_otel_span")]
    assert only["span_id"] == f"{outer.get_span_context().span_id:016x}"
    assert source(only) is not None


def test_a_full_owner_registry_never_drops_an_owner_in_use(analytics: Any) -> None:
    kinds: list[str] = []
    ai.configure(
        emit_spans=True,
        limits={"max_map_entries": 1},
        on_error=lambda error, info: kinds.append(info["kind"]),
    )
    provider = rejecting_owner_setup(analytics)
    tracer = provider.get_tracer("app")
    with ai.ai_interaction(user_id="u"):
        first = tracer.start_span("chat first", attributes=MODEL)
        with trace.use_span(first, end_on_exit=False):
            wrapped(lambda **k: {"response_id": "r1"})(model="gpt-4o-mini")
            # A second owner while the first is in use: refused, reported, the call keeps its own span.
            with tracer.start_as_current_span("chat second", attributes=MODEL) as second:
                wrapped(lambda **k: {"response_id": "r2"})(model="gpt-4o-mini")
        end_rejected(first)
    assert provider.force_flush()
    sent = {
        (p["span_id"], source(p) is not None)
        for p in (e["properties"] for e in analytics.named("ai_otel_span"))
    }
    first_id = f"{first.get_span_context().span_id:016x}"
    second_id = f"{second.get_span_context().span_id:016x}"
    assert (first_id, True) in sent  # the first owner's fallback still goes out
    assert (second_id, False) in sent  # the second span is exported as is
    assert len(sent) == 3  # plus the second call's own wrapper span
    assert "limit_reached" in kinds
    provider.shutdown()


class _Collecting:
    """A RudderStack client stand-in that keeps what it is sent; ``block`` holds one span's export."""

    def __init__(self, block: str | None = None) -> None:
        import threading

        self.events: list[dict[str, Any]] = []
        self.block = block
        self.entered, self.release = threading.Event(), threading.Event()

    def track(self, **kwargs: Any) -> None:
        self.events.append(kwargs)
        if self.block and (kwargs.get("properties") or {}).get("span_name") == self.block:
            self.entered.set()
            self.release.wait(5)

    def flush(self) -> None:
        pass

    def span_names(self) -> list[str]:
        return [e["properties"]["span_name"] for e in self.events if e.get("event") == "ai_otel_span"]


def test_a1_an_owner_the_batch_queue_drops_still_leaves_the_call_a_span(analytics: Any) -> None:
    client = _Collecting(block="busy")
    ai.configure(analytics=client, emit_spans=True)
    provider = TracerProvider()
    provider.add_span_processor(
        create_span_processor(
            client,
            export_all_spans=True,
            batch_config={"max_queue_size": 1, "max_export_batch_size": 1, "schedule_delay_millis": 60000},
        )
    )
    tracer = provider.get_tracer("app")
    tracer.start_span("busy").end()
    assert client.entered.wait(5)
    with ai.ai_interaction(user_id="u"), tracer.start_as_current_span("chat outer", attributes=MODEL):
        wrapped(lambda **k: {"response_id": "r1"})(model="gpt-4o-mini")
    tracer.start_span("queued").end()  # the full queue evicts the owner
    client.release.set()
    assert provider.force_flush()
    assert sorted(client.span_names()) == ["busy", "chat gpt-4o-mini", "queued"]
    provider.shutdown()


@pytest.mark.parametrize("joined", ["wrapper", "integration"])
@pytest.mark.parametrize("closing", ["provider", "processor"])
@pytest.mark.parametrize("kind", ["simple", "batch"])
def test_a2_a_shut_down_processor_never_claims_a_call(
    analytics: Any, joined: str, closing: str, kind: str
) -> None:
    from rudderstack.ai._span import begin_integration, finish_integration

    ai.configure(emit_spans=True)
    provider = TracerProvider()
    processor = create_span_processor(analytics.client, processor=kind)
    provider.add_span_processor(processor)
    tracer = provider.get_tracer("app")
    if closing == "provider":
        provider.shutdown()
    else:
        processor.shutdown()
    with (
        ai.ai_interaction(user_id="u") as interaction,
        tracer.start_as_current_span("chat outer", attributes=MODEL),
    ):
        if joined == "wrapper":
            wrapped(lambda **k: {"response_id": "r1"})(model="gpt-4o-mini")
        else:
            finish_integration(begin_integration(interaction, "model", "chat"))
    names = [e["properties"]["span_name"] for e in analytics.named("ai_otel_span")]
    assert names == (["chat gpt-4o-mini"] if joined == "wrapper" else ["model"])


@pytest.mark.parametrize("joined", ["wrapper", "integration"])
@pytest.mark.parametrize("restore", ["in_process", "json"])
def test_a3_a_joined_call_fixes_the_interactions_sdk_trace(analytics: Any, joined: str, restore: str) -> None:
    from rudderstack.ai._span import begin_integration, finish_integration

    ai.configure(emit_spans=True)
    setup = Setup(analytics)
    interaction = ai.start_interaction(user_id="u")
    with interaction.activate(), setup.tracer.start_as_current_span("chat outer", attributes=MODEL) as outer:
        if joined == "wrapper":
            wrapped(lambda **k: {"response_id": "r1"})(model="gpt-4o-mini")
        else:
            finish_integration(begin_integration(interaction, "model", "chat"))
        snapshot = json.loads(json.dumps(interaction.pause()))
    owner_trace = f"{outer.get_span_context().trace_id:032x}"
    assert snapshot.get("sdk_trace_id") == owner_trace
    resumed = ai.start_interaction(resume=snapshot) if restore == "json" else interaction
    if restore == "in_process":
        resumed.resume()
    with resumed.activate(), ai.span(name="after", operation="execute_tool"):
        pass
    resumed.end()
    after = next(e for e in analytics.named("ai_otel_span") if e["properties"]["span_name"] == "after")
    assert after["properties"]["trace_id"] == owner_trace
    setup.provider.shutdown()


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("joined", ["wrapper", "integration"])
def test_a4_a_processor_that_rejects_at_start_still_settles_the_owner(
    analytics: Any, reverse: bool, joined: str
) -> None:
    from opentelemetry.trace import Status, StatusCode

    from rudderstack.ai._span import begin_integration, finish_integration

    ai.configure(emit_spans=True)
    filters = [
        lambda span: span.status.status_code != StatusCode.ERROR,
        lambda span: span.status.status_code == StatusCode.ERROR,
    ]
    if reverse:
        filters.reverse()
    provider = TracerProvider()
    for chosen in filters:
        provider.add_span_processor(
            create_span_processor(analytics.client, processor="simple", filter=chosen)
        )
    with ai.ai_interaction(user_id="u") as interaction:
        with provider.get_tracer("app").start_as_current_span("chat outer", attributes=MODEL) as outer:
            if joined == "wrapper":
                wrapped(lambda **k: {"response_id": "r1"})(model="gpt-4o-mini")
            else:
                finish_integration(begin_integration(interaction, "model", "chat"))
            outer.set_status(Status(StatusCode.ERROR))
    assert provider.force_flush()
    sent = [e["properties"] for e in analytics.named("ai_otel_span")]
    # The second processor exports the owner at its end: no fallback with the same IDs.
    assert [p["span_name"] for p in sent] == ["chat outer"]
    provider.shutdown()


def test_a5_a_delayed_agents_model_start_keeps_its_otel_owner(analytics: Any) -> None:
    from types import SimpleNamespace

    from rudderstack.ai.openai_agents import RudderStackAgentsTraceProcessor

    ai.configure(emit_spans=True)
    setup = Setup(analytics)
    processor = RudderStackAgentsTraceProcessor()

    def sdk(span_id: str, parent: str | None, kind: str) -> Any:
        return SimpleNamespace(
            trace_id="sdk-trace",
            span_id=span_id,
            parent_id=parent,
            started_at="2026-01-01T00:00:00+00:00",
            ended_at="2026-01-01T00:00:01+00:00",
            span_data=SimpleNamespace(type=kind, name=span_id, model="gpt-4o-mini"),
            error=None,
        )

    with (
        ai.ai_interaction(user_id="u"),
        setup.tracer.start_as_current_span("chat outer", attributes=MODEL) as outer,
    ):
        generation, lookup = sdk("generation", None, "generation"), sdk("lookup", "generation", "function")
        processor.on_span_start(lookup)  # the child's callback runs first and reserves its parent's ID
        processor.on_span_start(generation)
        processor.on_span_end(lookup)
        processor.on_span_end(generation)
        processor.on_trace_end(SimpleNamespace(trace_id="sdk-trace"))
    got = {p["span_name"]: p for p in setup.spans()}
    assert sorted(got) == ["chat outer", "lookup"]
    assert got["lookup"]["parent_span_id"] == f"{outer.get_span_context().span_id:016x}"
    processor.shutdown()
    setup.provider.shutdown()


def test_a6_the_held_sends_of_an_owner_are_capped(analytics: Any) -> None:
    kinds: list[str] = []
    ai.configure(
        emit_spans=True,
        limits={"max_map_entries": 1},
        on_error=lambda error, info: kinds.append(info["kind"]),
    )
    provider = rejecting_owner_setup(analytics)
    with ai.ai_interaction(user_id="u"):
        outer = provider.get_tracer("app").start_span("chat outer", attributes=MODEL)
        with trace.use_span(outer, end_on_exit=False):
            wrapped(lambda **k: {"response_id": "r1"})(model="gpt-4o-mini")
            wrapped(lambda **k: {"response_id": "r2"})(model="gpt-4o-mini")
        end_rejected(outer)
    assert provider.force_flush()
    assert len(analytics.named("ai_otel_span")) == 1
    assert "limit_reached" in kinds
    provider.shutdown()


def test_a7_a_throwing_filter_at_the_owners_end_is_a_user_callback_error(analytics: Any) -> None:
    from opentelemetry.trace import Status, StatusCode

    kinds: list[str] = []
    ai.configure(emit_spans=True, on_error=lambda error, info: kinds.append(info["kind"]))

    def throwing(span: Any) -> bool:
        if span.status.status_code == StatusCode.ERROR:
            raise ValueError("filter")
        return True

    provider = TracerProvider()
    provider.add_span_processor(create_span_processor(analytics.client, processor="simple", filter=throwing))
    with ai.ai_interaction(user_id="u"):
        with provider.get_tracer("app").start_as_current_span("chat outer", attributes=MODEL) as outer:
            wrapped(lambda **k: {"response_id": "r1"})(model="gpt-4o-mini")
            outer.set_status(Status(StatusCode.ERROR))
    assert provider.force_flush()
    assert "user_callback" in kinds and "internal" not in kinds
    [only] = [e["properties"] for e in analytics.named("ai_otel_span")]
    assert source(only) is not None
    provider.shutdown()
