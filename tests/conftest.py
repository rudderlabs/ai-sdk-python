"""Shared fixtures."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import pathlib
import sys
import uuid
import zlib
from collections.abc import Coroutine, Iterator
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from rudderstack.analytics.client import Client

import rudderstack.ai
from mock_server import MockServer
from rudderstack.ai import ErrorInfo, _pricing, configure, start_interaction

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCHEMA = json.loads((ROOT / "spec" / "ai-events-v0.4.schema.json").read_text())
SPEC_EVENTS = {
    "ai_user_prompt_created",
    "ai_response_received",
    "ai_user_action",
    "ai_llm_response_received",
    "ai_limit_reached",
    "ai_task_started",
    "ai_interaction_classified",
    "ai_interaction_scored",
}


def has_tracing_extra() -> bool:
    try:
        return importlib.util.find_spec("opentelemetry.sdk") is not None
    except ModuleNotFoundError:
        return False


# The tracing tests need the `tracing` extra; tests/test_no_extra_baggage.py covers the package without it.
collect_ignore = [] if has_tracing_extra() else ["tracing"]


def schema_errors(event_name: str, properties: dict[str, Any]) -> list[str]:
    definition = {"$schema": SCHEMA["$schema"], "$defs": SCHEMA["$defs"], "$ref": f"#/$defs/{event_name}"}
    return sorted(e.message for e in Draft202012Validator(definition).iter_errors(properties))


def conformance_errors(event: dict[str, Any]) -> list[str]:
    """Schema errors plus the identity rule, for one RudderStack message."""
    name = event.get("event") or ""
    integration = ((event.get("context") or {}).get("wrapperLibrary") or {}).get("integration")
    if name in SPEC_EVENTS or name.startswith("mcp_"):
        errors = schema_errors(name, event["properties"])
    elif not name.startswith("ai_") and "tool_status" in event["properties"]:
        declared = "mcp_declared_tool_event" if integration == "mcp" else "declared_tool_event"
        errors = schema_errors(declared, event["properties"])
    else:
        errors = []
    if not (event.get("userId") or event.get("anonymousId")):
        errors.append("no identity")
    return errors


def assert_conforms(event: dict[str, Any]) -> None:
    errors = conformance_errors(event)
    assert not errors, errors


class Recorder:
    """A real RudderStack client plus read access to what the mock data plane received."""

    def __init__(self, server: MockServer, write_key: str | None = None) -> None:
        self.server = server
        self.write_key = write_key or f"wk_{uuid.uuid4().hex[:8]}"
        self.client = Client(write_key=self.write_key, host=server.url, sync_mode=True, max_retries=0)

    def track(self, *args: Any, **kwargs: Any) -> Any:
        return self.client.track(*args, **kwargs)

    @property
    def events(self) -> list[dict[str, Any]]:
        """Messages this client delivered (the mock records each batch's write key)."""
        return [e for e in self.server.events if e.get("_write_key") == self.write_key]

    def named(self, name: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["event"] == name]

    def one(self, name: str) -> dict[str, Any]:
        found = self.named(name)
        assert len(found) == 1, f"expected exactly one {name}, got {len(found)}: {self.events}"
        return found[0]

    def names(self) -> list[str]:
        return [e["event"] for e in self.events]

    def integrations(self) -> list[str | None]:
        """The adoption tag of every event, in emission order."""
        return [(e.get("context") or {}).get("wrapperLibrary", {}).get("integration") for e in self.events]

    def invalid(self) -> list[tuple[str, list[str]]]:
        return [(e["event"], errs) for e in self.events if (errs := conformance_errors(e))]


def reset() -> None:
    rudderstack.ai.configure(
        analytics=None,
        capture_content=False,
        emit_spans=False,
        emit_llm_calls=False,
        emit_task_started=False,
        tool_breakdown=False,
        identity_from_cookies=True,
        default_prices=True,
        prefer_registered_prices=False,
        redact=None,
        event_rules=None,
        classifier=None,
        evaluator=None,
        credits=None,
        server_feedback=True,
        azure_deployment_models=None,
        on_error=None,
        limits=None,
        sample_rates=None,
    )
    _pricing.clear_prices()
    _pricing._set_default_prices([])
    # Interactions an earlier test left open would otherwise be ended by a later test's shutdown().
    from rudderstack.ai import _classify, _core, _span

    _core._open_interactions.clear()
    _core._pause_slots.clear()
    _core._paused_interactions.clear()  # uncollected paused runs (3.14 GC) would eat the next test's cap
    # Held originals and retirements an earlier test left must not make a later test's span ambiguous.
    _core._superseded.clear()
    _core._refused.clear()
    _core._watched.clear()
    _core._collected.clear()
    _core._retired.clear()
    _core._retired_floor = 0
    _span._pending_wrappers.clear()
    # A client an earlier test remembered (one whose flush raises, say) must not answer a later flush().
    _core._clients.clear()
    _classify.stopped = False  # an earlier test's shutdown() would stop classification for good
    claude = sys.modules.get("rudderstack.ai.claude_agent_sdk")  # sessions remembered across results
    if claude is not None:
        claude._sessions.clear()
    mcp = sys.modules.get("rudderstack.ai.mcp")  # server state lives per process, by server name
    if mcp is not None:
        mcp._states.clear()
        mcp._live_elicitation_keys.clear()
        mcp._server_fields_blocked_until = 0
        mcp._expiries.clear()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    # CI splits the suite across jobs: TEST_SHARD="i/n" keeps the tests whose node id hashes to shard i.
    shard = os.environ.get("TEST_SHARD")
    if not shard:
        return
    index, total = (int(part) for part in shard.split("/"))
    keep: list[pytest.Item] = []
    drop: list[pytest.Item] = []
    for item in items:
        (keep if zlib.crc32(item.nodeid.encode()) % total == index - 1 else drop).append(item)
    config.hook.pytest_deselected(items=drop)
    items[:] = keep


@pytest.fixture(autouse=True)
def litellm_logs_within_the_test(monkeypatch: pytest.MonkeyPatch) -> None:
    """LiteLLM queues its success logging for a worker shared by all event loops. Work still queued when a
    test's loop closes is dropped, and the next async test fails with "never awaited". Run it in tasks,
    which end with their own loop."""
    worker = sys.modules.get("litellm.litellm_core_utils.logging_worker")
    if worker is None:
        return
    tasks: set[asyncio.Task[Any]] = set()

    def run(async_coroutine: Coroutine[Any, Any, Any], *_: Any, **__: Any) -> None:
        task = asyncio.create_task(async_coroutine)
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    monkeypatch.setattr(
        worker.GLOBAL_LOGGING_WORKER,
        "ensure_initialized_and_enqueue",
        run,
    )


@pytest.fixture(scope="session")
def mock() -> Iterator[MockServer]:
    with MockServer() as server:
        yield server


@pytest.fixture
def server(mock: MockServer) -> Iterator[MockServer]:
    mock.reset()
    yield mock
    mock.reset()


@pytest.fixture
def analytics(server: MockServer) -> Iterator[Recorder]:
    """Global client: the simplest setup mode."""
    recorder = Recorder(server)
    reset()
    rudderstack.ai.configure(analytics=recorder.client)
    yield recorder
    reset()
    assert not recorder.invalid(), recorder.invalid()


@pytest.fixture
def local_analytics(server: MockServer) -> Iterator[Recorder]:
    """A client passed explicitly (to an adapter or interaction); nothing configured globally."""
    recorder = Recorder(server)
    reset()
    yield recorder
    reset()
    assert not recorder.invalid(), recorder.invalid()


@pytest.fixture
def make_client(server: MockServer) -> Iterator[Any]:
    """Factory for extra real clients, each with its own write key."""
    made: list[Recorder] = []

    def make() -> Recorder:
        made.append(Recorder(server))
        return made[-1]

    yield make
    for recorder in made:
        assert not recorder.invalid(), recorder.invalid()


@pytest.fixture
def prices() -> Iterator[None]:
    """Customer prices used across provider tests (illustrative values, not list prices)."""
    rudderstack.ai.configure(
        prices={
            "gpt-4o-mini": {"input_per_mtok": 0.15, "output_per_mtok": 0.60, "cached_input_per_mtok": 0.075},
            "gpt-4.1": {"input_per_mtok": 2.00, "output_per_mtok": 8.00, "cached_input_per_mtok": 0.50},
            "claude-sonnet-4-5": {
                "input_per_mtok": 3.00,
                "output_per_mtok": 15.00,
                "cached_input_per_mtok": 0.30,
                "cache_write_per_mtok": 3.75,
            },
            "claude-haiku-4-5": {
                "input_per_mtok": 1.00,
                "output_per_mtok": 5.00,
                "cached_input_per_mtok": 0.10,
                "cache_write_per_mtok": 1.25,
            },
        }
    )
    yield
    _pricing.clear_prices()


# --------------------------------------------------------------------------- tracing (tests/tracing)


@pytest.fixture
def rudder_client(server: MockServer) -> Iterator[Client]:
    """A real RudderStack client with background uploads, as apps use it; nothing configured globally."""
    reset()
    client = Client("test-write-key", host=server.url, upload_interval=0.05, max_retries=0, gzip=True)
    yield client
    client.shutdown()
    reset()


@pytest.fixture
def make_harness(server: MockServer, rudder_client: Client) -> Iterator[Any]:
    """Factory for a real tracer provider exporting through ``rudder_client`` (see ``tracing_support``)."""
    from tracing_support import Harness  # imports OpenTelemetry: only the tracing tests use it

    harnesses: list[Harness] = []

    def make(**options: Any) -> Harness:
        harness = Harness(server, rudder_client, **options)
        harnesses.append(harness)
        return harness

    yield make
    for harness in harnesses:
        harness.provider.shutdown()


def report(interaction, *, span=False, **fields):
    return interaction._record(
        **{
            "provider": "openai",
            "model": "gpt-4.1",
            "from_span": span,
            "started_ns": 100000000,
            "ended_ns": 110000000,
            **fields,
        }
    )


def continue_from_pause(portable):
    def continued(first, mode):
        """Pauses, then continues in process or in an interaction restored from the JSON snapshot."""
        snapshot = first.pause()
        if mode == "in-process":
            first.resume()
            return first
        return start_interaction(resume=portable(snapshot))

    return continued


@pytest.fixture
def error_records() -> Any:
    seen: list[tuple[BaseException, ErrorInfo]] = []
    configure(on_error=lambda error, info: seen.append((error, info)))
    yield seen
    configure(on_error=None)
