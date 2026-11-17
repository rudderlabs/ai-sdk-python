"""One span per call when emit_spans and the span processor both see it (SDK-6799 part 3).

The SDK span is the one sent when it can be sent: an OTel model-call span inside an SDK call is dropped by
every RudderStack processor, and the first direct SDK call inside an outer one takes its IDs.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import rudderstack.ai as ai
from rudderstack.ai._intercept import BaseStreamObserver, build_interceptor
from rudderstack.ai._span import activate, begin_integration, finish_integration
from rudderstack.ai._span_event import message_size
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


class _EarlyChild(SpanProcessor):
    """A processor before RudderStack's that starts and ends a child of a named span in its start hook."""

    def __init__(self) -> None:
        self.children: dict[str, dict[str, str]] = {}
        self.tracer: Any = None

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        child = self.children.get(span.name)
        if child is not None:
            context = trace.set_span_in_context(span, parent_context)
            self.tracer.start_span(
                child["label"], context, attributes={"gen_ai.operation.name": child["operation"]}
            ).end()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        # Nothing is buffered. OTel 1.30's base returns None, which stops the provider's flush early.
        return True


class Setup:
    """RudderStack's processor and another vendor's (the APM) on one provider."""

    def __init__(self, analytics: Any, processor: str = "simple") -> None:
        self.apm = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.early = _EarlyChild()
        self.provider.add_span_processor(self.early)
        self.provider.add_span_processor(create_span_processor(analytics.client, processor=processor))
        self.provider.add_span_processor(SimpleSpanProcessor(self.apm))
        self.tracer = self.early.tracer = self.provider.get_tracer("app")
        self.analytics = analytics

    def spans(self) -> list[dict[str, Any]]:
        assert self.provider.force_flush()
        return [e["properties"] for e in self.analytics.named("ai_otel_span")]

    def apm_names(self) -> list[str]:
        return [s.name for s in self.apm.get_finished_spans()]


def source(properties: dict[str, Any]) -> Any:
    attributes = properties["otlp"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["attributes"]
    return next((a["value"] for a in attributes if a["key"] == "rudderstack.span_source"), None)


def hex_ids(span: Any) -> tuple[str, str, str | None]:
    """An OTel span's trace, span and parent span IDs as the events carry them."""
    ctx = span.get_span_context()
    parent = span.parent
    return f"{ctx.trace_id:032x}", f"{ctx.span_id:016x}", f"{parent.span_id:016x}" if parent else None


def agents_span(span_id: str, parent: str | None, kind: str, trace_id: str = "sdk-trace") -> Any:
    return SimpleNamespace(
        trace_id=trace_id,
        span_id=span_id,
        parent_id=parent,
        started_at="2026-01-01T00:00:00+00:00",
        ended_at="2026-01-01T00:00:01+00:00",
        span_data=SimpleNamespace(
            type=kind, name=None if kind in ("generation", "response") else span_id, model="m"
        ),
        error=None,
    )


def run_agents_delayed_model(model: str, child_state: str) -> None:
    """Python dispatches Agents span callbacks synchronously: drive the delayed model start directly."""
    from rudderstack.ai.openai_agents import RudderStackAgentsTraceProcessor

    processor = RudderStackAgentsTraceProcessor()
    trace_id = f"trace-{model}-{child_state}"
    parent = agents_span(model, None, model, trace_id)
    lookup = agents_span("lookup", model, "function", trace_id)
    second = agents_span("second", model, "function", trace_id)
    processor.on_span_start(lookup)  # the child's callback reserves the model's ID first
    if child_state == "unsent":
        processor.on_span_start(parent)  # released while lookup is still open
        processor.on_span_end(lookup)
    else:
        processor.on_span_end(lookup)  # lookup is sent before the model start arrives
        if child_state == "mixed":
            processor.on_span_start(second)
            processor.on_span_start(parent)  # released while second is open
            processor.on_span_end(second)
        else:
            processor.on_span_start(parent)
    processor.on_span_end(parent)
    processor.on_trace_end(SimpleNamespace(trace_id=trace_id))


def check_budget_core(analytics: Any, expected: dict[str, Any], label: Any) -> None:
    """An SDK span shed for size keeps exactly the admitted core plus what still fits."""
    event = next(
        e for e in analytics.named("ai_otel_span") if label(e["properties"]["span_name"]) == expected["label"]
    )
    properties = event["properties"]
    resource = properties["otlp"]["resourceSpans"][0]
    scope = resource["scopeSpans"][0]
    sdk = scope["spans"][0]
    assert sorted(a["key"] for a in sdk["attributes"]) == expected["attribute_keys"]
    for key in expected.get("shed_attribute_keys", []):
        assert key not in {a["key"] for a in sdk["attributes"]}
    assert {
        "schema_version": "0.1",
        "span_name": expected["label"],
        "span_kind": "client",
        "start_time": "2025-10-09T08:53:20.000Z",
        "end_time": "2025-10-09T08:53:21.500Z",
        "duration_ms": 1500,
        "status_code": "ok",
        "conversation_id": "conversation",
        "truncated": expected["truncated"],
    }.items() <= properties.items()
    assert {
        "operation_name": "chat",
        "provider_name": "openai",
        "request_model": "m",
        "conversation_id": "conversation",
    }.items() <= properties["gen_ai"].items()
    assert (event["userId"], event["anonymousId"], event["event"]) == ("A", "anon", "ai_otel_span")
    assert event["messageId"] == f"{properties['trace_id']}-{properties['span_id']}"
    assert datetime.fromisoformat(event["timestamp"]) == datetime(2025, 10, 9, 8, 53, 21, 500000, UTC)
    assert event["context"]["wrapperLibrary"]["name"] == "rudderstack-ai"
    assert {
        "traceId": properties["trace_id"],
        "spanId": properties["span_id"],
        "name": expected["label"],
        "kind": 3,
        "startTimeUnixNano": "1760000000000000000",
        "endTimeUnixNano": "1760000001500000000",
        "status": {"code": 1},
    }.items() <= sdk.items()
    assert scope["scope"]["name"] == "rudderstack-ai"
    assert (sdk["events"], sdk["links"], resource["resource"]["attributes"]) == ([], [], [])
    assert message_size({k: v for k, v in event.items() if k in BUDGET_FIELDS}) <= 32_000
    attributes = {a["key"]: a["value"] for a in sdk["attributes"]}
    assert {
        "gen_ai.operation.name": {"stringValue": "chat"},
        "gen_ai.provider.name": {"stringValue": "openai"},
        "gen_ai.system": {"stringValue": "openai"},
        "gen_ai.request.model": {"stringValue": "m"},
        "gen_ai.conversation.id": {"stringValue": "conversation"},
        "rudderstack.interaction_id": {"stringValue": properties["interaction_id"]},
        "rudderstack.span_source": {"stringValue": "integration"},
        "user.id": {"stringValue": "A"},
        "rudderstack.anonymous_id": {"stringValue": "anon"},
    }.items() <= attributes.items()


# The fields the SDK measured; the client adds its own (type, library, sentAt, ...) after the budget.
BUDGET_FIELDS = ("event", "userId", "anonymousId", "messageId", "timestamp", "properties")


@pytest.mark.parametrize("scenario", FIXTURE["scenarios"], ids=[s["name"] for s in FIXTURE["scenarios"]])
def test_shared_fixture(scenario: dict[str, Any], analytics: Any) -> None:
    ai.configure(
        emit_spans=scenario["emit_spans"],
        emit_llm_calls=True,
        capture_content=scenario.get("capture_content", False),
    )
    setup = Setup(analytics, scenario.get("processor", "simple"))
    integrations: dict[str, Any] = {}
    otel: dict[str, Any] = {}

    def expand(attributes: dict[str, Any] | None) -> dict[str, Any]:
        return {
            key: [value["repeat"]] * value["count"] if isinstance(value, dict) else value
            for key, value in (attributes or {}).items()
        }

    def ns(ms: int | None) -> int | None:
        return None if ms is None else ms * 1_000_000

    def run(node: dict[str, Any]) -> None:
        children = node.get("children", [])
        kind, label = node["kind"], node["label"]
        if kind == "interaction":
            with ai.ai_interaction(
                user_id=label,
                anonymous_id=node.get("anonymous_id"),
                conversation_id=node.get("conversation_id"),
            ):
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
                expand(node.get("initial_attributes")),
                ns(node.get("start_time_ms")),
            )
            integrations[label] = handle
            with activate(handle):
                for child in children:
                    run(child)
            if handle is not None:
                handle.set_attributes(expand(node.get("completion_attributes")))
            finish_integration(handle, ended_ns=ns(node.get("end_time_ms")))
        elif kind == "otel":
            attributes = (
                {"llm.request.type": node["operation"]}
                if node.get("legacy")
                else {"gen_ai.operation.name": node["operation"], "gen_ai.system": "openai"}
            )
            if "child_before_processor" in node:
                setup.early.children[label] = node["child_before_processor"]
            span = otel[label] = setup.tracer.start_span(label, attributes=attributes)
            if node.get("end_before_children"):
                span.end()
            with trace.use_span(span, end_on_exit=False):
                for child in children:
                    run(child)
            span.end()
        elif kind == "agents_delayed_model":
            run_agents_delayed_model(label, node["child_state"])
        else:

            def provider(**kwargs: Any) -> Any:
                for child in children:
                    run(child)
                return {"response_id": f"r-{label}", "input_tokens": 1, "output_tokens": 1}

            wrapped(provider)(model=label)

    run(scenario["tree"])
    exported = setup.spans()

    def label(name: str) -> str:
        return name.removeprefix("chat ")

    ids = {f"{s.get_span_context().span_id:016x}": s.name for s in setup.apm.get_finished_spans()}
    ids.update({p["span_id"]: label(p["span_name"]) for p in exported})
    got = [
        {
            "label": label(p["span_name"]),
            "parent": None if p["parent_span_id"] is None else ids.get(p["parent_span_id"], "?"),
        }
        for p in exported
    ]
    want = [{"label": s["label"], "parent": s["parent"]} for s in scenario["expected_spans"]]
    assert sorted(got, key=json.dumps) == sorted(want, key=json.dumps)
    for expected in scenario["expected_spans"]:
        if "attribute_keys" in expected:
            check_budget_core(analytics, expected, label)
        if "replaces" in expected:
            [sent] = [p for p in exported if label(p["span_name"]) == expected["label"]]
            assert (sent["trace_id"], sent["span_id"], sent["parent_span_id"]) == hex_ids(
                otel[expected["replaces"]]
            )
    assert sorted(setup.apm_names()) == sorted(scenario["other_processors_see"])
    calls = [c["properties"].get("span_id") for c in analytics.named("ai_llm_response_received")]
    expected_calls = scenario["call_span"]
    if isinstance(expected_calls, list):
        assert [ids.get(span_id) for span_id in calls] == expected_calls
    else:
        for span_id in calls:
            assert (None if span_id is None else ids.get(span_id)) == expected_calls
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


def test_the_first_wrapper_call_takes_the_enclosing_otel_spans_ids(analytics: Any) -> None:
    ai.configure(emit_spans=True, emit_llm_calls=True, capture_content=True)
    setup = Setup(analytics)
    with ai.ai_interaction(user_id="u"), setup.tracer.start_as_current_span("request"):
        with setup.tracer.start_as_current_span("chat outer", attributes=MODEL) as outer:
            wrapped(lambda **k: {"response_id": "r1", "input_tokens": 10, "output_tokens": 5})(
                model="gpt-4o-mini"
            )
    [only] = setup.spans()
    assert source(only) == {"stringValue": "wrapper"}
    assert only["span_name"] == "chat gpt-4o-mini"
    assert (only["trace_id"], only["span_id"], only["parent_span_id"]) == hex_ids(outer)
    assert analytics.one("ai_llm_response_received")["properties"]["span_id"] == only["span_id"]
    setup.provider.shutdown()


def test_another_processor_receives_the_replaced_otel_span_unchanged(analytics: Any) -> None:
    """The trade-off stays on RudderStack's side: an APM gets the application's span as it was."""
    ai.configure(emit_spans=True, emit_llm_calls=True, capture_content=True)
    setup = Setup(analytics)
    attributes = {**MODEL, "gen_ai.request.model": "gpt-4o-mini", "app.route": "/chat"}
    with ai.ai_interaction(user_id="u"):
        with setup.tracer.start_as_current_span("chat outer", attributes=attributes) as outer:
            wrapped(lambda **k: {"response_id": "r1", "input_tokens": 10, "output_tokens": 5})(
                model="gpt-4o-mini"
            )
    [app] = setup.apm.get_finished_spans()
    assert app.name == "chat outer"
    assert app.get_span_context().span_id == outer.get_span_context().span_id
    # The application's attributes, plus only the processor's usual identity tags.
    own = dict(app.attributes or {})
    assert {k: own[k] for k in attributes} == attributes
    assert set(own) - set(attributes) <= {
        "user.id",
        "rudderstack.anonymous_id",
        "rudderstack.interaction_id",
        "gen_ai.conversation.id",
    }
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
    """opentelemetry-instrumentation-openai-v2 patches create; the wrapper's span is the one sent."""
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
    """Pydantic AI's own chat span encloses the wrapped client's call: the call takes its IDs."""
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
    assert source(chat[0]) == {"stringValue": "wrapper"}
    pydantic_chat = next(
        s
        for s in setup.apm.get_finished_spans()
        if (s.attributes or {}).get("gen_ai.operation.name") == "chat"
    )
    assert chat[0]["span_id"] == f"{pydantic_chat.get_span_context().span_id:016x}"
    assert analytics.one("ai_llm_response_received")["properties"]["span_id"] == chat[0]["span_id"]
    setup.provider.shutdown()


@pytest.mark.parametrize("case", ["filter_rejects", "record_only"])
def test_the_sdk_span_is_sent_whatever_the_processors_filter_or_sampler(analytics: Any, case: str) -> None:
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
    provider = TracerProvider(sampler=RecordOnly()) if case == "record_only" else TracerProvider()
    options: dict[str, Any] = {"filter": lambda span: False} if case == "filter_rejects" else {}
    provider.add_span_processor(create_span_processor(analytics.client, processor="simple", **options))
    with ai.ai_interaction(user_id="u"):
        with provider.get_tracer("app").start_as_current_span("chat outer", attributes=MODEL) as outer:
            wrapped(lambda **k: {"response_id": "r1"})(model="gpt-4o-mini")
    assert provider.force_flush()
    [sent] = [e["properties"] for e in analytics.named("ai_otel_span")]
    assert source(sent) == {"stringValue": "wrapper"}
    assert sent["span_id"] == f"{outer.get_span_context().span_id:016x}"
    assert analytics.one("ai_llm_response_received")["properties"]["span_id"] == sent["span_id"]
    provider.shutdown()


def test_a_model_span_starting_after_its_interaction_ended_never_adopts(analytics: Any) -> None:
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


def test_an_agents_model_span_takes_the_otel_spans_id_for_its_children(analytics: Any) -> None:
    from rudderstack.ai.openai_agents import RudderStackAgentsTraceProcessor

    ai.configure(emit_spans=True)
    setup = Setup(analytics)
    processor = RudderStackAgentsTraceProcessor()
    with (
        ai.ai_interaction(user_id="u"),
        setup.tracer.start_as_current_span("chat outer", attributes=MODEL) as outer,
    ):
        generation, tool = agents_span("gen", None, "generation"), agents_span("tool", "gen", "function")
        processor.on_span_start(generation)
        processor.on_span_start(tool)
        processor.on_span_end(tool)
        processor.on_span_end(generation)
        processor.on_trace_end(SimpleNamespace(trace_id="sdk-trace"))
    spans = {p["span_name"]: p for p in setup.spans()}
    assert sorted(spans) == ["generation", "tool"]
    outer_id = f"{outer.get_span_context().span_id:016x}"
    assert spans["generation"]["span_id"] == outer_id
    assert spans["tool"]["parent_span_id"] == outer_id
    processor.shutdown()
    setup.provider.shutdown()


def test_a_spans_off_wrapper_call_never_looks_up_an_otel_span_or_imports_opentelemetry(
    analytics: Any, monkeypatch: Any
) -> None:
    from rudderstack.ai import _span

    looked_up: list[Any] = []
    imported: list[str] = []
    real_import = _span.importlib.import_module
    monkeypatch.setattr(_span, "otel_call_context", lambda *args, **kwargs: looked_up.append(args))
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


@pytest.mark.parametrize("drain", ["flush", "aflush", "shutdown", "ashutdown"])
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_drain_finishes_an_unread_stream_that_took_otel_ids(
    analytics: Any, drain: str, asynchronous: bool
) -> None:
    """A stream that arrives after its interaction ended is finished only by a drain, under the OTel IDs."""
    import asyncio

    from rudderstack.ai import _span
    from test_emit_spans import intercepted

    ai.configure(emit_spans=True)
    setup = Setup(analytics)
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
        outer = setup.tracer.start_span("chat outer", attributes=MODEL)
        with trace.use_span(outer, end_on_exit=False):
            if asynchronous:
                stream = await intercepted(arespond)(model="m", stream=True)
            else:
                stream = intercepted(respond)(model="m", stream=True)
        outer.end()
    assert setup.provider.force_flush()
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
    setup.provider.shutdown()


@pytest.mark.parametrize("path", ["non_stream", "raw_response"])
def test_a_settled_call_that_took_otel_ids_leaves_nothing_pending(analytics: Any, path: str) -> None:
    from rudderstack.ai import _span
    from rudderstack.ai.openai import wrap_openai

    ai.configure(emit_spans=True)
    setup = Setup(analytics)
    create = (
        (lambda **k: SimpleNamespace(status_code=200))
        if path == "raw_response"
        else (lambda **k: {"id": "r1", "model": "m", "choices": [], "usage": {"prompt_tokens": 1}})
    )
    completions = SimpleNamespace(create=create, with_raw_response=SimpleNamespace(create=create))
    endpoint = wrap_openai(SimpleNamespace(chat=SimpleNamespace(completions=completions))).chat.completions
    with ai.ai_interaction(user_id="u"):
        with setup.tracer.start_as_current_span("chat outer", attributes=MODEL) as outer:
            target = endpoint.with_raw_response if path == "raw_response" else endpoint
            target.create(model="m", messages=[])
        assert not _span._pending_wrappers
    [only] = setup.spans()
    assert only["span_id"] == f"{outer.get_span_context().span_id:016x}"
    setup.provider.shutdown()


def test_an_agents_model_span_that_took_otel_ids_keeps_the_otel_spans_parent(analytics: Any) -> None:
    from rudderstack.ai.openai_agents import RudderStackAgentsTraceProcessor

    ai.configure(emit_spans=True)
    setup = Setup(analytics)
    processor = RudderStackAgentsTraceProcessor()
    with ai.ai_interaction(user_id="u"), setup.tracer.start_as_current_span("root") as root:
        agent, generation = agents_span("agent", None, "agent"), agents_span("gen", "agent", "generation")
        processor.on_span_start(agent)
        with setup.tracer.start_as_current_span("chat outer", attributes=MODEL) as outer:
            processor.on_span_start(generation)
            processor.on_span_end(generation)
        processor.on_span_end(agent)
        processor.on_trace_end(SimpleNamespace(trace_id="sdk-trace"))
    spans = {p["span_name"]: p for p in setup.spans()}
    assert spans["generation"]["span_id"] == f"{outer.get_span_context().span_id:016x}"
    assert spans["generation"]["parent_span_id"] == f"{root.get_span_context().span_id:016x}"
    assert "chat outer" not in spans
    processor.shutdown()
    setup.provider.shutdown()


def _rejects_errors(span: Any) -> bool:
    from opentelemetry.trace import StatusCode

    return span.status.status_code != StatusCode.ERROR


def _throws(span: Any) -> bool:
    raise ValueError("filter")


def end_failed(span: Any) -> None:
    from opentelemetry.trace import Status, StatusCode

    span.set_status(Status(StatusCode.ERROR))
    span.end()


@pytest.mark.parametrize("order", ["otel_ends_after", "otel_ends_before"])
@pytest.mark.parametrize("joined", ["wrapper", "integration"])
@pytest.mark.parametrize(
    "filters",
    [
        pytest.param((lambda s: True, lambda s: True), id="both-export"),
        pytest.param((lambda s: True, _rejects_errors), id="one-rejects"),
        pytest.param((_rejects_errors, _rejects_errors), id="both-reject"),
        pytest.param((_throws, _rejects_errors), id="one-throws"),
        pytest.param((_rejects_errors, lambda s: s.status.status_code.name == "ERROR"), id="complementary"),
    ],
)
def test_every_processor_drops_the_replaced_otel_span(
    analytics: Any, filters: Any, joined: str, order: str
) -> None:
    ai.configure(emit_spans=True)
    provider = TracerProvider()
    for chosen in filters:
        provider.add_span_processor(
            create_span_processor(analytics.client, processor="simple", filter=chosen)
        )
    with ai.ai_interaction(user_id="u") as interaction:
        outer = provider.get_tracer("app").start_span("chat outer", attributes=MODEL)
        with trace.use_span(outer, end_on_exit=False):
            if joined == "wrapper":

                def call(**kwargs: Any) -> Any:
                    if order == "otel_ends_before":
                        end_failed(outer)
                    return {"response_id": "r1"}

                wrapped(call)(model="gpt-4o-mini")
            else:
                model = begin_integration(interaction, "model", "chat")
                if order == "otel_ends_before":
                    end_failed(outer)
                finish_integration(model)
        if order == "otel_ends_after":
            end_failed(outer)
    assert provider.force_flush()
    [sent] = [e["properties"] for e in analytics.named("ai_otel_span")]
    assert source(sent) is not None
    assert sent["span_id"] == f"{outer.get_span_context().span_id:016x}"
    provider.shutdown()


@pytest.mark.parametrize("joined", ["wrapper", "integration"])
def test_a_call_that_took_otel_ids_is_sent_when_it_ends_even_if_the_otel_span_never_does(
    analytics: Any, joined: str
) -> None:
    ai.configure(emit_spans=True)
    setup = Setup(analytics)
    with ai.ai_interaction(user_id="u") as interaction:
        outer = setup.tracer.start_span("chat outer", attributes=MODEL)
        with trace.use_span(outer, end_on_exit=False):
            if joined == "wrapper":
                wrapped(lambda **k: {"response_id": "r1"})(model="gpt-4o-mini")
            else:
                finish_integration(begin_integration(interaction, "model", "chat"))
    [only] = [e["properties"] for e in analytics.named("ai_otel_span")]
    assert only["span_id"] == f"{outer.get_span_context().span_id:016x}"
    assert source(only) is not None
    setup.provider.shutdown()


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


def test_a_full_batch_queue_never_costs_a_call_its_span(analytics: Any) -> None:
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
    tracer.start_span("queued").end()
    client.release.set()
    assert provider.force_flush()
    assert sorted(client.span_names()) == ["busy", "chat gpt-4o-mini", "queued"]
    provider.shutdown()


@pytest.mark.parametrize("joined", ["wrapper", "integration"])
@pytest.mark.parametrize("closing", ["provider", "processor"])
@pytest.mark.parametrize("kind", ["simple", "batch"])
def test_a_shut_down_processor_observes_no_call(analytics: Any, joined: str, closing: str, kind: str) -> None:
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
def test_a_call_that_took_otel_ids_fixes_the_interactions_sdk_trace(
    analytics: Any, joined: str, restore: str
) -> None:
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


def test_the_replaced_mark_is_released_with_the_span(analytics: Any) -> None:
    """The shared mark lives as long as the OTel span and is never evicted while in use."""
    import gc

    from rudderstack.ai import _span

    ai.configure(emit_spans=True)
    setup = Setup(analytics)
    with ai.ai_interaction(user_id="u"):
        outer = setup.tracer.start_span("chat outer", attributes=MODEL)
        with trace.use_span(outer, end_on_exit=False):
            wrapped(lambda **k: {"response_id": "r1"})(model="gpt-4o-mini")
        outer.end()
    assert setup.provider.force_flush()
    setup.provider.shutdown()
    setup.apm.clear()
    del outer
    gc.collect()
    # The finalizer only queues the release (it takes no lock); the next operation applies it.
    assert not _span.end_otel_call((0, 0))
    assert not _span._otel_calls_by_key


def test_concurrent_calls_each_take_their_own_otel_spans_ids(analytics: Any) -> None:
    """The shared mark has no capacity: racing threads never lose or duplicate a call's span."""
    import threading

    ai.configure(emit_spans=True, limits=ai.Limits(max_map_entries=1))
    provider = TracerProvider()
    for _ in range(2):  # two RudderStack processors share one mark per span
        provider.add_span_processor(create_span_processor(analytics.client, processor="simple"))
    tracer = provider.get_tracer("app")
    barrier = threading.Barrier(8)
    outers: list[str] = []

    def work(n: int) -> None:
        with (
            ai.ai_interaction(user_id=f"u{n}"),
            tracer.start_as_current_span("chat outer", attributes=MODEL) as outer,
        ):
            outers.append(f"{outer.get_span_context().span_id:016x}")
            barrier.wait(5)
            wrapped(lambda **k: {"response_id": "r"})(model="gpt-4o-mini")

    threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert provider.force_flush()
    sent = [e["properties"] for e in analytics.named("ai_otel_span")]
    assert sorted(s["span_id"] for s in sent) == sorted(outers)
    assert {s["span_name"] for s in sent} == {"chat gpt-4o-mini"}
    provider.shutdown()
