"""Cross-language conformance of ``product_events`` with the Node.js SDK."""

from __future__ import annotations

import copy
import json
import re
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from rudderstack.analytics.client import Client
from test_tracing_conformance import _FixtureSpan, _span

import rudderstack.ai
from conftest import conformance_errors, reset
from mock_server import MockServer
from rudderstack.ai import start_interaction
from rudderstack.ai._version import __version__
from rudderstack.ai.tracing import create_span_processor
from test_conformance import differences, normalise

FIXTURE = Path(__file__).resolve().parents[2] / "spec" / "fixtures" / "tracing-product-events-v0.1.json"
CASES: list[dict[str, Any]] = json.loads(FIXTURE.read_text())["cases"]
BASE_NS = 1_760_000_000_000_000_000


def snake(name: str) -> str:
    return re.sub(r"(?<!^)([A-Z])", r"_\1", name).lower()


def shifted(span: dict[str, Any], offset: int) -> dict[str, Any]:
    span = copy.deepcopy(span)
    for key in ("startTimeUnixNano", "endTimeUnixNano"):
        span[key] = str(int(span[key]) + offset)
    for event in span.get("events", []):
        event["timeUnixNano"] = str(int(event["timeUnixNano"]) + offset)
    return span


def classifier(spec: dict[str, Any] | None) -> dict[str, Any] | None:
    """The fixture's deterministic classifier: returns ``classify`` after ``delay_ms``."""
    if spec is None:
        return None
    labels, delay = spec["classify"], spec.get("delay_ms", 0) / 1000

    def classify(turn: Any) -> dict[str, Any]:
        time.sleep(delay)
        return dict(labels)

    return {"classify": classify, **{k: spec[k] for k in ("intents", "outcomes") if k in spec}}


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_matches_node_sdk(server: MockServer, case: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    write_key = f"wk_pe_{uuid.uuid4().hex[:8]}"
    client = Client(write_key=write_key, host=server.url, sync_mode=True, max_retries=0)
    reset()
    config = case["config"]
    rudderstack.ai.configure(
        # "processor_only": the span processor's client is the only one.
        analytics=None if config.get("analytics") == "processor_only" else client,
        classifier=classifier(config.get("classifier")),
        capture_content=config.get("captureContent", False),
        emit_llm_calls=config.get("emitLlmCalls", False),
        tool_breakdown=config.get("toolBreakdown", False),
        prices={
            model: {snake(k): v for k, v in price.items()}
            for model, price in config.get("prices", {}).items()
        },
    )
    processor = create_span_processor(client, processor="simple", product_events=True)
    try:
        base = time.time_ns() // 1_000_000 * 1_000_000
        offset = base - BASE_NS
        now = base
        if config.get("advanceClock"):
            monkeypatch.setattr(time, "time_ns", lambda: now)
            monkeypatch.setattr(time, "time", lambda: now / 1e9)
            # The analytics client timestamps calls at their existing release barrier.
            original_track = client.track

            def track(*args: Any, **kwargs: Any) -> Any:
                kwargs.setdefault("timestamp", datetime.fromtimestamp(now / 1e9, UTC))
                return original_track(*args, **kwargs)

            monkeypatch.setattr(client, "track", track)
        interaction = start_interaction(**{snake(k): v for k, v in case["interaction"].items()})
        for step in case["steps"]:
            if config.get("advanceClock") and step["op"] in ("span", "span_start"):
                stamp = "endTimeUnixNano" if step["op"] == "span" else "startTimeUnixNano"
                now = max(now, int(step["span"][stamp]) + offset)
            if step["op"] == "span":
                processor.on_end(_span(shifted(step["span"], offset)))
            elif step["op"] == "span_start":
                readable = _span(shifted(step["span"], offset))
                started = _FixtureSpan(
                    readable.name,
                    readable.context,
                    parent=readable.parent,
                    attributes=dict(readable.attributes or {}),
                )
                started.start(start_time=readable.start_time)
                processor.on_start(started)
            elif step["op"] == "span_on_end":

                class Finalizer:
                    def __init__(self, spec: dict[str, Any]) -> None:
                        self.spec = spec

                    def finish_cancelled(self) -> None:
                        processor.on_end(_span(shifted(self.spec, offset)))

                interaction.track_stream(Finalizer(step["span"]))
            elif step["op"] == "advance_clock":
                now = int(step["timeUnixNano"]) + offset
            elif step["op"] == "expect_recorded_calls":
                assert interaction._call_count == step["count"]
            elif step["op"] == "sdk_flush":
                assert rudderstack.ai.flush()
            elif step["op"] == "shutdown":
                processor.shutdown()
            elif step["op"] == "wrapper_call":
                call = {snake(k): v for k, v in step["call"].items()}
                if integration := call.pop("integration", None):
                    interaction.note_integration(integration)
                tool_call_ids = call.pop("tool_call_ids", None)
                started = int(call.pop("start_time_unix_nano")) + offset
                ended = int(call.pop("end_time_unix_nano")) + offset
                if interaction._record(started_ns=started, ended_ns=ended, **call) and tool_call_ids:
                    interaction.record_tool_call(tool_call_ids=tool_call_ids)
            elif step["op"] == "flush":
                assert processor.force_flush()
            else:
                assert step["op"] == "end", step
                interaction.end(response_text=step.get("responseText"))
    finally:
        processor.shutdown()
        reset()
    emitted = [e for e in server.events if e.get("_write_key") == write_key and e["event"] != "ai_otel_span"]
    invalid = [(e["event"], errs) for e in emitted if (errs := conformance_errors(e))]
    assert not invalid, invalid
    expected = case["expected"]
    if case["name"] == "per_call_content_data_uri_never_sent":
        # D25: spans-off product content retains the output recorded on main.
        expected = json.loads(
            (Path(__file__).parents[1] / "fixtures/emit-spans-off-main.json")
            .read_text()
            .replace("<sdk-version>", __version__)
        )["tracing_product"]
    actual = normalise(
        emitted,
        exact_durations=True,
        exact_call_timing=config.get("exactCallTiming", False),
        per_call_content=config.get("perCallContent", False),
        exact_tool_call_ids=True,  # span tool-call IDs are fixed in the fixture
    )
    if config.get("exactCallTiming"):
        for raw, event in zip(emitted, actual, strict=True):
            if event["event"] == "ai_llm_response_received":
                timestamp = datetime.fromisoformat(raw["timestamp"].replace("Z", "+00:00"))
                event["timestampOffsetMs"] = round(timestamp.timestamp() * 1000) - base // 1_000_000
    diffs = differences(actual, expected)
    assert not diffs, "\n".join(diffs)
