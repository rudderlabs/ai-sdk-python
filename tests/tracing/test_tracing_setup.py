from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import pytest
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util._once import Once

import rudderstack.ai
from rudderstack.ai import ai_interaction
from rudderstack.ai.tracing import create_span_processor, register_tracing
from tracing_support import GEN_AI_ATTRS, validate_event

if TYPE_CHECKING:
    from collections.abc import Iterator

    from rudderstack.analytics import Client

    from mock_server import MockServer


@pytest.mark.parametrize("kind", ["batch", "simple"])
def test_processor_force_flush_delivers_events(server: MockServer, rudder_client: Client, kind: Any) -> None:
    provider = TracerProvider()
    processor = create_span_processor(rudder_client, processor=kind, extra_properties={"kind": kind})
    provider.add_span_processor(processor)
    with provider.get_tracer("t").start_as_current_span("chat", attributes=GEN_AI_ATTRS):
        pass
    assert provider.force_flush()
    [event] = server.events
    validate_event(event)
    assert event["properties"]["kind"] == kind
    provider.shutdown()


def test_register_tracing_on_provided_provider(server: MockServer, rudder_client: Client) -> None:
    provider = TracerProvider(resource=Resource.create({"service.name": "chat-api"}))
    handle = register_tracing(rudder_client, tracer_provider=provider, processor="simple")
    assert handle.tracer_provider is provider
    assert not handle.owns_provider
    with provider.get_tracer("t").start_as_current_span("chat", attributes=GEN_AI_ATTRS):
        pass
    assert handle.force_flush()
    [event] = server.events
    resource_attrs = {
        kv["key"]: kv["value"]
        for kv in event["properties"]["otlp"]["resourceSpans"][0]["resource"]["attributes"]
    }
    assert resource_attrs["service.name"] == {"stringValue": "chat-api"}
    handle.shutdown()
    assert handle.exporter.export([]).name == "FAILURE"  # exporter is shut down
    provider.shutdown()


def test_register_tracing_creates_provider(server: MockServer, rudder_client: Client) -> None:
    handle = register_tracing(
        rudder_client, set_global=False, resource=Resource.create({"service.name": "svc"})
    )
    assert handle.owns_provider
    assert trace.get_tracer_provider() is not handle.tracer_provider
    with handle.tracer_provider.get_tracer("t").start_as_current_span("chat", attributes=GEN_AI_ATTRS):
        pass
    handle.shutdown()  # flushes the batch processor and the RudderStack client
    [event] = server.events
    validate_event(event)


@pytest.fixture
def no_global_provider() -> Iterator[None]:
    """OpenTelemetry sets the global provider once per process; reset it around the test."""

    def clear() -> None:
        trace._TRACER_PROVIDER_SET_ONCE = Once()
        trace._TRACER_PROVIDER = None

    clear()
    yield
    clear()


def test_register_tracing_sets_a_new_global_provider(
    server: MockServer, rudder_client: Client, no_global_provider: None
) -> None:
    handle = register_tracing(rudder_client, processor="simple")
    assert handle.owns_provider
    assert trace.get_tracer_provider() is handle.tracer_provider
    with trace.get_tracer("t").start_as_current_span("chat", attributes=GEN_AI_ATTRS):
        pass
    assert handle.force_flush()
    assert len(server.events) == 1
    handle.shutdown()


def test_register_tracing_joins_an_existing_global_provider(
    server: MockServer, rudder_client: Client, no_global_provider: None
) -> None:
    # The app's own OpenTelemetry setup, with another vendor's processor.
    app_provider = TracerProvider()
    vendor = InMemorySpanExporter()
    app_provider.add_span_processor(SimpleSpanProcessor(vendor))
    trace.set_tracer_provider(app_provider)

    rudderstack.ai.configure(analytics=rudder_client)
    handle = register_tracing(processor="simple")
    assert handle.tracer_provider is app_provider
    assert not handle.owns_provider

    tracer = trace.get_tracer("t")
    with ai_interaction() as interaction:
        with (
            tracer.start_as_current_span("request"),
            tracer.start_as_current_span("chat", attributes=GEN_AI_ATTRS),
        ):
            pass
        interaction.record_call(provider="openai", model="gpt-5", input_tokens=12, output_tokens=7)
    assert handle.force_flush()

    vendor_spans = vendor.get_finished_spans()
    assert sorted(s.name for s in vendor_spans) == ["chat", "request"]
    assert len({s.context.span_id for s in vendor_spans}) == 2
    [event] = [e for e in server.events if e["event"] == "ai_otel_span"]  # only the AI span, once
    validate_event(event)
    [answer] = [e for e in server.events if e["event"] == "ai_response_received"]
    assert event["properties"]["interaction_id"] == answer["properties"]["interaction_id"] == interaction.id
    assert "trace_id" not in answer["properties"]  # joined by interaction_id; trace_id is the app's

    handle.shutdown()  # ours only: the app's provider keeps exporting to the vendor
    with tracer.start_as_current_span("after"):
        pass
    assert [s.name for s in vendor.get_finished_spans()][-1] == "after"
    app_provider.shutdown()


def test_register_tracing_twice_raises(
    server: MockServer, rudder_client: Client, no_global_provider: None
) -> None:
    first = register_tracing(rudder_client, processor="simple")
    with pytest.raises(RuntimeError, match="already"):
        register_tracing(rudder_client, processor="simple")
    with pytest.raises(RuntimeError, match="already"):
        register_tracing(rudder_client, tracer_provider=first.tracer_provider)
    with trace.get_tracer("t").start_as_current_span("chat", attributes=GEN_AI_ATTRS):
        pass
    assert first.force_flush()
    assert len(server.events) == 1
    first.shutdown()


def test_register_tracing_rejects_a_non_sdk_global_provider(
    rudder_client: Client, no_global_provider: None
) -> None:
    trace.set_tracer_provider(trace.NoOpTracerProvider())
    with pytest.raises(RuntimeError, match="create_span_processor"):
        register_tracing(rudder_client)


@pytest.mark.parametrize("propagate", [True, False])
def test_identity_propagates_from_parent_spans(
    server: MockServer, rudder_client: Client, propagate: bool
) -> None:
    provider = TracerProvider()
    provider.add_span_processor(
        create_span_processor(
            rudder_client, processor="simple", propagate_identity=propagate, export_all_spans=True
        )
    )
    tracer = provider.get_tracer("t")
    with tracer.start_as_current_span("request", attributes={"user.id": "u-7", "session.id": "s-7"}):
        with tracer.start_as_current_span("chat", attributes=GEN_AI_ATTRS):
            pass
        with tracer.start_as_current_span("other", attributes={"user.id": "own-user"}):
            pass
    assert provider.force_flush()
    by_name = {e["properties"]["span_name"]: e for e in server.events}
    validate_event(by_name["chat"])
    if propagate:
        assert by_name["chat"]["userId"] == "u-7"
        assert by_name["chat"]["anonymousId"] == "s-7"
        # A non-AI span gets no identity attributes, inherited or not.
        assert by_name["other"]["userId"] == "own-user"
        assert by_name["other"]["anonymousId"] == by_name["other"]["properties"]["trace_id"]
    else:
        assert by_name["chat"]["userId"] is None
        assert by_name["chat"]["anonymousId"] == by_name["chat"]["properties"]["trace_id"]
    provider.shutdown()


@pytest.mark.parametrize("finish", ["force_flush", "shutdown"])
def test_flush_waits_for_classifications(server: MockServer, rudder_client: Client, finish: str) -> None:
    def slow(turn: Any) -> dict[str, str]:
        time.sleep(0.3)
        return {"intent": "order_status", "outcome": "resolved"}

    rudderstack.ai.configure(analytics=rudder_client, classifier={"classify": slow})
    provider = TracerProvider()
    handle = register_tracing(rudder_client, tracer_provider=provider, product_events=True)
    with ai_interaction(user_id="u1", prompt_text="where is my order") as interaction:
        with provider.get_tracer("t").start_as_current_span("chat", attributes=GEN_AI_ATTRS):
            pass
        interaction.end(response_text="on its way")
    getattr(handle, finish)()
    assert "ai_interaction_classified" in [e["event"] for e in server.events]
    provider.shutdown()


def test_batch_config_tunes_the_batch_processor(server: MockServer, rudder_client: Client) -> None:
    with pytest.raises(ValueError, match="max_export_batch_size"):
        create_span_processor(rudder_client, batch_config={"max_queue_size": 1, "max_export_batch_size": 2})
    provider = TracerProvider()
    handle = register_tracing(
        rudder_client, tracer_provider=provider, batch_config={"schedule_delay_millis": 10}
    )
    with provider.get_tracer("t").start_as_current_span("chat", attributes=GEN_AI_ATTRS):
        pass
    deadline = time.monotonic() + 5
    while not server.events and time.monotonic() < deadline:  # exported by the 10 ms schedule, no flush
        time.sleep(0.02)
    assert [e["event"] for e in server.events] == ["ai_otel_span"]
    handle.shutdown()
    provider.shutdown()


# --------------------------------------------------------------------------- containment (SDK-5687)


def _boom(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("secret")


@pytest.fixture
def errors() -> Iterator[list[Any]]:
    seen: list[Any] = []
    rudderstack.ai.configure(on_error=lambda error, info: seen.append(info))
    yield seen
    rudderstack.ai.configure(on_error=None)


@pytest.mark.parametrize(
    ("target", "where"),
    [
        ("_tag", "tracing.on_start"),
        ("_key", "tracing.on_start"),  # on_start keys the owner map before on_end runs
        ("record_span", "tracing.product_events"),
    ],
)
def test_a_failing_processor_hook_never_reaches_the_app(
    server: MockServer,
    rudder_client: Client,
    errors: list[Any],
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    where: str,
) -> None:
    from rudderstack.ai.tracing import _setup

    if target == "_tag":
        monkeypatch.setattr(_setup.RudderStackSpanProcessor, "_tag", _boom)
    else:
        monkeypatch.setattr(_setup, target, _boom)
    provider = TracerProvider()
    provider.add_span_processor(create_span_processor(rudder_client, processor="simple", product_events=True))
    with (
        ai_interaction(user_id="u"),
        provider.get_tracer("t").start_as_current_span("chat", attributes=GEN_AI_ATTRS),
    ):
        pass
    assert {"kind": "internal", "where": where} in errors
    provider.shutdown()


def test_a_failing_classification_wait_never_fails_flush_or_shutdown(
    server: MockServer, rudder_client: Client, errors: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from rudderstack.ai import _classify

    monkeypatch.setattr(_classify, "wait", _boom)
    provider = TracerProvider()
    provider.add_span_processor(create_span_processor(rudder_client, processor="simple"))
    with provider.get_tracer("t").start_as_current_span("chat", attributes=GEN_AI_ATTRS):
        pass
    assert provider.force_flush()
    provider.shutdown()
    assert errors == [{"kind": "internal", "where": "tracing.force_flush"}]  # once per kind per minute
    assert len(server.events) == 1


# --------------------------------------------------------------------------- limits (SDK-5687)


def _limited(entries: int) -> list[Any]:
    from rudderstack.ai import _core

    _core._clients.clear()  # clients remembered by earlier tests would hit the cap first
    seen: list[Any] = []
    rudderstack.ai.configure(
        on_error=lambda error, info: seen.append(info), limits={"max_map_entries": entries}
    )
    return seen


def test_spans_left_open_never_grow_the_processor_past_max_map_entries(
    server: MockServer, rudder_client: Client
) -> None:
    from rudderstack.ai._core import suppress_tracking

    seen = _limited(2)
    provider = TracerProvider()
    processor = create_span_processor(rudder_client, processor="simple")
    provider.add_span_processor(processor)
    tracer = provider.get_tracer("t")
    with ai_interaction(user_id="u", emit_prompt=False):
        open_spans = [tracer.start_span(f"http {i}") for i in range(3)]  # not AI spans: tags held
    assert len(processor._pending) == 2
    assert seen == [{"kind": "limit_reached", "where": "tracing.pending"}]
    with suppress_tracking():
        suppressed = [tracer.start_span(f"classifier {i}") for i in range(3)]
    assert len(processor._suppressed) == 2
    for span in [*open_spans, *suppressed]:
        span.end()
    rudderstack.ai.configure(on_error=None, limits=None)
    provider.shutdown()


def test_the_cookie_identity_cache_is_capped(server: MockServer, rudder_client: Client) -> None:
    from rudderstack.ai import AIContext
    from rudderstack.ai.tracing import _setup

    seen = _limited(2)
    contexts = [AIContext(cookies={"rl_anonymous_id": f"a{i}"}) for i in range(3)]
    for ctx in contexts:
        _setup._context_cookies(ctx)
    assert len(_setup._cookie_cache) <= 2
    assert seen == [{"kind": "limit_reached", "where": "tracing.cookies"}]
    rudderstack.ai.configure(on_error=None, limits=None)


@pytest.mark.parametrize("store", ["owners", "suppressed", "pending"])
def test_span_store_limits_preserve_owners_and_allow_reentrant_callbacks(
    rudder_client: Client, store: str
) -> None:
    import threading

    from test_span_call_rules import fixture_span

    from rudderstack.ai._core import suppress_tracking

    provider = TracerProvider()
    processor = create_span_processor(rudder_client, processor="simple", product_events=store == "owners")
    provider.add_span_processor(processor)
    completed = threading.Event()
    observed = []
    workers = []

    def on_error(_error: BaseException, info: dict[str, Any]) -> None:
        if info["where"] != f"tracing.{store}":
            return

        def process() -> None:
            processor.on_end(fixture_span("other", 999))
            completed.set()

        worker = threading.Thread(target=process)
        workers.append(worker)
        worker.start()
        observed.append(completed.wait(1))

    _limited(1)
    rudderstack.ai.configure(on_error=on_error)
    tracer = provider.get_tracer("t")
    with ai_interaction(user_id="u", emit_prompt=False):
        if store == "suppressed":
            with suppress_tracking():
                spans = [tracer.start_span(f"suppressed {i}") for i in range(2)]
        else:
            spans = [
                tracer.start_span(f"span {i}", attributes=GEN_AI_ATTRS if store == "owners" else {})
                for i in range(2)
            ]
    if store == "owners":
        # Ownership must survive map pressure until end; eviction could redirect a reused tenant ID.
        assert len(processor._owners) == 2
    for worker in workers:
        worker.join(2)
    for span in spans:
        span.end()
    rudderstack.ai.configure(on_error=None, limits=None)
    provider.shutdown()
    assert not processor._owners
    assert observed == ([] if store == "owners" else [True])
