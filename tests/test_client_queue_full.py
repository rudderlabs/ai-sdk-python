"""Events a full RudderStack client queue refuses are reported on every emit path (SDK-7215)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import rudderstack.ai as ai
from rudderstack.ai import _errors, ai_context, configure, start_interaction

FIXTURE = json.loads(
    (Path(__file__).parents[1] / "spec" / "fixtures" / "client-queue-full-v0.1.json").read_text(
        encoding="utf-8"
    )
)
FULL = "the RudderStack client's queue is full; events are dropped"


class FullQueueClient:
    """Accepts ``capacity`` events and refuses the rest, as rudder-sdk-python's ``track`` does."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.delivered: list[str] = []

    def track(self, **kwargs: Any) -> tuple[bool, dict[str, Any]]:
        if len(self.delivered) >= self.capacity:
            return False, kwargs
        self.delivered.append(kwargs["event"])
        return True, kwargs

    def flush(self) -> None:
        pass


@pytest.fixture(autouse=True)
def lifted_throttle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_errors, "ON_ERROR_EVERY_S", 0)


@pytest.fixture
def clean() -> Any:
    configure(analytics=None, emit_spans=False, on_error=None)
    yield
    configure(analytics=None, emit_spans=False, on_error=None)


def run_interaction() -> None:
    start_interaction(user_id="u", prompt_text="hello").end(response_text="answer")


def run_span() -> None:
    configure(emit_spans=True)
    with ai_context(user_id="u"), ai.span(name="step", operation="execute_tool"):
        pass


def run_tracing(client: Any, export_all_spans: bool = True) -> list[Any]:
    """Export one span and return the exporter's results, which ``SimpleSpanProcessor`` discards."""
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    from rudderstack.ai.tracing import RudderStackSpanExporter

    exporter = RudderStackSpanExporter(client, export_all_spans=export_all_spans)
    results: list[Any] = []
    export = exporter.export

    def recorded(spans: Any) -> Any:
        results.append(export(spans))
        return results[-1]

    exporter.export = recorded  # type: ignore[method-assign]
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    try:
        with provider.get_tracer("t").start_as_current_span("step"):
            pass
    finally:
        provider.shutdown()
    return results


def drive(path: str, client: FullQueueClient) -> None:
    configure(analytics=client)
    if path == "interaction":
        run_interaction()
    elif path == "span":
        run_span()
    elif path == "tracing":
        run_tracing(client)
    else:
        raise AssertionError(f"unknown path {path}")


def limit_reached(records: list[Any]) -> list[Any]:
    return [info for _, info in records if info["kind"] == "limit_reached"]


def test_emit_reports_each_refused_event_and_no_accepted_one(clean: Any, error_records: Any) -> None:
    client = FullQueueClient(2)
    configure(analytics=client)
    run_interaction()
    assert limit_reached(error_records) == []
    run_interaction()
    run_interaction()
    assert client.delivered == ["ai_user_prompt_created", "ai_response_received"]
    reports = limit_reached(error_records)
    assert [info["where"] for info in reports] == ["track"] * 4
    assert all(str(error) == FULL for error, info in error_records if info["kind"] == "limit_reached")


def test_span_reports_each_refused_event_and_no_accepted_one(clean: Any, error_records: Any) -> None:
    client = FullQueueClient(1)
    configure(analytics=client)
    run_span()
    assert limit_reached(error_records) == []
    run_span()
    run_span()
    assert client.delivered == ["ai_otel_span"]
    reports = limit_reached(error_records)
    assert [info["where"] for info in reports] == ["track", "track"]
    assert all(str(error) == FULL for error, info in error_records if info["kind"] == "limit_reached")


def test_tracing_exporter_reports_each_refused_event_and_no_accepted_one(
    clean: Any, error_records: Any
) -> None:
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace.export import SpanExportResult

    client = FullQueueClient(1)
    assert run_tracing(client) == [SpanExportResult.SUCCESS]
    assert limit_reached(error_records) == []
    # A refused span still exports as SUCCESS: the report is the signal, not the export result.
    assert run_tracing(client) == [SpanExportResult.SUCCESS]
    assert run_tracing(client) == [SpanExportResult.SUCCESS]
    assert client.delivered == ["ai_otel_span"]
    assert [info["where"] for info in limit_reached(error_records)] == ["track", "track"]
    assert all(str(error) == FULL for error, info in error_records if info["kind"] == "limit_reached")


@pytest.mark.parametrize("path", ["interaction", "span", "tracing"])
def test_refusal_keeps_the_exit_flush_armed(clean: Any, monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    # After a flush that timed out, a still-full queue must not be skipped at exit.
    from rudderstack.ai import _core

    client = FullQueueClient(0)
    configure(analytics=client)
    monkeypatch.setattr(_core, "_unflushed", False)
    drive(path, client)
    assert _core._unflushed is True


@pytest.mark.parametrize("returned", [(True, None), (True, {}), None, "queued", ()])
def test_accepted_returns_are_never_reported(clean: Any, error_records: Any, returned: Any) -> None:
    # (True, None) is a before_enqueue drop; only (False, msg) means a full queue.
    class Client:
        def track(self, **kwargs: Any) -> Any:
            return returned

        def flush(self) -> None:
            pass

    configure(analytics=Client())
    run_interaction()
    run_span()
    run_tracing(Client())
    assert limit_reached(error_records) == []


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["name"])
def test_client_queue_full_fixture(clean: Any, error_records: Any, case: dict[str, Any]) -> None:
    client = FullQueueClient(case["capacity"])
    drive(case["path"], client)
    expected = case["expected"]
    assert client.delivered == expected["delivered"]
    assert [info["kind"] for _, info in error_records] == expected["errors"]
    assert all(info["where"] == "track" for _, info in error_records if info["kind"] == "limit_reached")
