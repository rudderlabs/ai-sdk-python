"""Posts emitted ``otlp`` payloads verbatim to a real OpenTelemetry Collector.

CI starts ``otel/opentelemetry-collector`` and sets ``OTLP_RECEIVER_URL`` (e.g.
``http://127.0.0.1:4318``). Locally::

    docker run --rm -p 4318:4318 -v $PWD/tests/otelcol.yaml:/etc/otelcol/config.yaml \
        otel/opentelemetry-collector:0.162.0
    OTLP_RECEIVER_URL=http://127.0.0.1:4318 uv run pytest -m otlp_receiver
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any

import pytest
from opentelemetry.trace import Link, Status, StatusCode

from tracing_support import GEN_AI_ATTRS

RECEIVER = os.environ.get("OTLP_RECEIVER_URL")

pytestmark = [
    pytest.mark.otlp_receiver,
    pytest.mark.skipif(not RECEIVER, reason="set OTLP_RECEIVER_URL to a running OTLP/HTTP receiver"),
]


def _post(otlp: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        f"{RECEIVER}/v1/traces",
        data=json.dumps(otlp).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        assert response.status == 200
        body = response.read()
    return json.loads(body) if body else {}


def test_collector_accepts_every_payload(make_harness: Any) -> None:
    h = make_harness(export_all_spans=True, capture_content=True)
    with h.tracer.start_as_current_span("root") as root:
        pass
    with h.tracer.start_as_current_span(
        "chat",
        links=[Link(root.get_span_context(), {"why": "follows"})],
        attributes={
            **GEN_AI_ATTRS,
            "gen_ai.input.messages": "x" * 30_000,  # under the masking cap, over the event limit
            "list.int": (1, 2, 3),
            "ratio": 0.5,
            "flag": True,
        },
    ) as span:
        span.add_event("gen_ai.choice", {"index": 0})
        span.set_status(Status(StatusCode.ERROR, "boom"))
    events = h.events()
    assert len(events) == 2
    assert any(e["properties"].get("truncated") for e in events)
    for event in events:
        reply = _post(event["properties"]["otlp"])
        assert not reply.get("partialSuccess", {}).get("rejectedSpans"), reply
