"""Run the tracing example apps end to end and validate the ``ai_otel_span`` events they sent.

``-m e2e``: OpenAI and the data plane are the local mock. Each event must match
``spec/ai-otel-span-v0.1.schema.json`` and carry valid OTLP/JSON; with ``OTLP_RECEIVER_URL`` set, each
``otlp`` payload is also posted to that OpenTelemetry Collector. ``-m live``: the real OpenAI API
(``OPENAI_API_KEY``), mock data plane.

Requires the examples' dependencies: ``uv sync --all-packages --all-extras``.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
import uuid
from typing import Any

import httpx
import pytest
from test_examples import EXAMPLES, events_for, example_env, free_port, run_script

from mock_server import MockServer

for module in ("opentelemetry.sdk", "opentelemetry.instrumentation.openai_v2", "langchain_openai", "fastapi"):
    pytest.importorskip(module, reason="example dependencies missing: `uv sync --all-packages --all-extras`")

from tracing_support import validate_event  # noqa: E402  (imports OpenTelemetry)

PROMPTS = ("capital of France", "three words", "concise assistant", "geography questions")


@pytest.fixture(scope="module")
def data_plane() -> Any:
    with MockServer() as server:
        yield server


def check(events: list[dict[str, Any]]) -> None:
    assert events
    for event in events:
        validate_event(event)
        tag = event["context"]["wrapperLibrary"]
        assert (tag["name"], tag["integration"]) == ("rudderstack-ai", "tracing")
        assert event["context"]["library"]["name"] == "analytics-python"
        serialized = json.dumps(event)
        for prompt in PROMPTS:
            assert prompt not in serialized, "content must be stripped by default"
    receiver = os.environ.get("OTLP_RECEIVER_URL")
    if receiver:
        for event in events:
            request = urllib.request.Request(
                f"{receiver}/v1/traces",
                data=json.dumps(event["properties"]["otlp"]).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=10) as response:
                assert response.status == 200


def run_example(
    server: MockServer, example: str, live: bool, expected: int
) -> tuple[str, list[dict[str, Any]]]:
    write_key = f"wk_{example}_{uuid.uuid4().hex[:6]}"
    result = run_script(example, example_env(server, write_key, live, "OPENAI"))
    assert result.returncode == 0, f"{example} failed:\n{result.stdout}\n{result.stderr}"
    return result.stdout, events_for(server, write_key, expected)


def run_fastapi(server: MockServer, live: bool) -> tuple[str, list[dict[str, Any]]]:
    write_key = f"wk_fastapi_{uuid.uuid4().hex[:6]}"
    port = free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--port", str(port)],
        cwd=EXAMPLES / "tracing-fastapi-chat",
        env=example_env(server, write_key, live, "OPENAI"),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        base = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 60
        while True:
            try:
                if httpx.get(f"{base}/health", timeout=1).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            assert proc.poll() is None and time.monotonic() < deadline, "tracing-fastapi-chat did not start"
            time.sleep(0.2)
        reply = httpx.post(
            f"{base}/chat",
            json={
                "message": "What is the capital of France?",
                "user_id": "user-1",
                "session_id": "session-1",
            },
            timeout=120,
        ).json()
    finally:
        proc.send_signal(signal.SIGINT)  # runs the lifespan shutdown, which flushes the events
        output, _ = proc.communicate(timeout=30)
    assert "Application shutdown complete" in output, output
    return str(reply["reply"]), events_for(server, write_key, 1)


@pytest.mark.e2e
def test_tracing_openai(data_plane):
    out, events = run_example(data_plane, "tracing-openai", live=False, expected=2)
    assert out.count("Mock answer:") == 2
    check(events)
    assert len(events) == 2
    for event in events:
        gen_ai = event["properties"]["gen_ai"]
        assert (gen_ai["provider_name"], gen_ai["operation_name"]) == ("openai", "chat")
        assert gen_ai["input_tokens"] > 0
        assert gen_ai["output_tokens"] > 0
        assert event["anonymousId"] == event["properties"]["trace_id"]


@pytest.mark.e2e
def test_tracing_langchain_openinference(data_plane):
    out, events = run_example(data_plane, "tracing-langchain-openinference", live=False, expected=4)
    assert "Mock answer:" in out
    check(events)
    names = {e["properties"]["span_name"] for e in events}
    assert {"RunnableSequence", "ChatOpenAI"} <= names
    assert len({e["properties"]["trace_id"] for e in events}) == 1
    for event in events:
        assert event["userId"] == "user-42"
        assert event["anonymousId"] == "session-7"
        assert event["properties"]["session_id"] == "session-7"


@pytest.mark.e2e
def test_tracing_fastapi_chat(data_plane):
    reply, events = run_fastapi(data_plane, live=False)
    assert reply.startswith("Mock answer:")
    check(events)
    [event] = events  # the HTTP server spans are not AI spans, so only the LLM span is exported
    assert event["userId"] == "user-1"
    assert event["anonymousId"] == "session-1"
    assert event["properties"]["parent_span_id"] is not None
    assert event["properties"]["gen_ai"]["request_model"] == "gpt-5-mini"


@pytest.mark.live
@pytest.mark.parametrize(
    "example", ["tracing-openai", "tracing-langchain-openinference", "tracing-fastapi-chat"]
)
def test_tracing_example_live(data_plane, example):
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY not set")
    if example == "tracing-fastapi-chat":
        _, events = run_fastapi(data_plane, live=True)
    else:
        _, events = run_example(data_plane, example, live=True, expected=2)
    check(events)


@pytest.mark.e2e
def test_openai_quickstart_emit_spans(data_plane):
    """EMIT_SPANS=1 on the product example: one schema-valid span per call, joined to its answer."""
    write_key = f"wk_quickstart_spans_{uuid.uuid4().hex[:6]}"
    env = example_env(data_plane, write_key, False, "OPENAI") | {"EMIT_SPANS": "1"}
    result = run_script("openai-quickstart", env)
    assert result.returncode == 0, f"openai-quickstart failed:\n{result.stdout}\n{result.stderr}"
    events = events_for(data_plane, write_key, 7)
    spans = [e for e in events if e["event"] == "ai_otel_span"]
    answers = {e["properties"]["interaction_id"] for e in events if e["event"] == "ai_response_received"}
    assert len(spans) == 2
    for span in spans:
        validate_event(span)
        assert span["properties"]["gen_ai"]["operation_name"] == "chat"
    assert {s["properties"]["interaction_id"] for s in spans} == answers
