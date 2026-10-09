"""Run every example app end to end and validate what reached the data plane.

``-m e2e``: model APIs and the data plane are the local mock; no keys needed.
``-m live``: real OpenAI / Anthropic APIs (keys from the environment), mock data plane, so
the emitted events can still be inspected. Examples whose key is missing are skipped.

Requires the examples' dependencies: ``uv sync --all-packages --all-extras``.
"""

from __future__ import annotations

import os
import pathlib
import socket
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from conftest import conformance_errors
from mock_server import MockServer

EXAMPLES = pathlib.Path(__file__).resolve().parents[2] / "examples"
TIMEOUT = 180


@pytest.fixture(scope="module")
def data_plane() -> Iterator[MockServer]:
    with MockServer() as server:
        yield server


def example_env(server: MockServer, write_key: str, live: bool, needs: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENAI_", "ANTHROPIC_", "RUDDERSTACK_"))}
    env |= {
        "RUDDERSTACK_WRITE_KEY": write_key,
        "RUDDERSTACK_DATA_PLANE_URL": server.url,
        "PYTHONUNBUFFERED": "1",
    }
    if live:
        key = os.environ.get(f"{needs}_API_KEY")
        if not key:
            pytest.skip(f"{needs}_API_KEY not set")
        env[f"{needs}_API_KEY"] = key
        for name in (f"{needs}_MODEL",):
            if os.environ.get(name):
                env[name] = os.environ[name]
    else:
        env |= {
            "OPENAI_API_KEY": "sk-mock",
            "OPENAI_BASE_URL": server.openai_base_url,
            "ANTHROPIC_API_KEY": "sk-ant-mock",
            "ANTHROPIC_BASE_URL": server.url,
        }
    # Keep the Claude Code CLI to model calls only.
    env |= {
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "DISABLE_AUTOUPDATER": "1",
        "DISABLE_TELEMETRY": "1",
    }
    return env


def events_for(
    server: MockServer, write_key: str, expected: int, timeout: float = 15
) -> list[dict[str, Any]]:
    """Events for one write key, waiting for the client's background upload."""
    deadline = time.monotonic() + timeout
    while True:
        events = [e for e in server.events if e.get("_write_key") == write_key]
        if len(events) >= expected or time.monotonic() > deadline:
            return events
        time.sleep(0.1)


def assert_valid(events: list[dict[str, Any]], integration: str) -> None:
    for event in events:
        assert not conformance_errors(event), (event["event"], conformance_errors(event))
        tag = event["context"]["wrapperLibrary"]
        assert tag["name"] == "rudderstack-ai"
        assert tag["integration"] == (integration if event["event"] != "ai_user_action" else "manual")
        assert event["context"]["library"]["name"] == "analytics-python"
    prompts = {e["properties"]["interaction_id"] for e in events if e["event"] == "ai_user_prompt_created"}
    answers = {e["properties"]["interaction_id"] for e in events if e["event"] == "ai_response_received"}
    assert prompts <= answers, "every prompt is joined to an answer by interaction_id"


def run_script(example: str, env: dict[str, str]) -> str:
    result = subprocess.run(
        [sys.executable, "main.py"],
        cwd=EXAMPLES / example,
        env=env,
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
        check=False,
    )
    assert result.returncode == 0, f"{example} failed:\n{result.stdout}\n{result.stderr}"
    return result.stdout


SCRIPTS = [
    # example, key it needs, integration tag, expected event names in order
    (
        "openai-quickstart",
        "OPENAI",
        "openai",
        ["ai_user_prompt_created", "ai_response_received"] * 2 + ["ai_user_action"],
    ),
    (
        "anthropic-quickstart",
        "ANTHROPIC",
        "anthropic",
        ["ai_user_prompt_created", "ai_response_received"] * 2,
    ),
    ("langchain-agent", "OPENAI", "langchain", ["ai_user_prompt_created", "ai_response_received"]),
    (
        "claude-agent-sdk-quickstart",
        "ANTHROPIC",
        "claude-agent-sdk",
        ["ai_user_prompt_created", "ai_response_received"],
    ),
]


def check_script(
    server: MockServer, example: str, needs: str, integration: str, names: list[str], live: bool
):
    write_key = f"wk_{example}_{uuid.uuid4().hex[:6]}"
    run_script(example, example_env(server, write_key, live, needs))
    events = events_for(server, write_key, len(names))
    assert [e["event"] for e in events] == names
    assert_valid(events, integration)
    return events


@pytest.mark.e2e
@pytest.mark.parametrize(("example", "needs", "integration", "names"), SCRIPTS, ids=[s[0] for s in SCRIPTS])
def test_example_script(data_plane, example, needs, integration, names):
    events = check_script(data_plane, example, needs, integration, names, live=False)
    answers = [e["properties"] for e in events if e["event"] == "ai_response_received"]
    assert all(a["response_status"] == "success" for a in answers)
    if example in ("anthropic-quickstart", "langchain-agent", "claude-agent-sdk-quickstart"):
        assert answers[0]["tool_call_count"] >= 1  # the mock model always uses the tool once
        assert answers[0]["llm_call_count"] >= 2
    if example == "claude-agent-sdk-quickstart":
        assert "total_cost_usd" in answers[0]  # reported by the SDK, no prices registered


@pytest.mark.live
@pytest.mark.parametrize(("example", "needs", "integration", "names"), SCRIPTS, ids=[s[0] for s in SCRIPTS])
def test_example_script_live(data_plane, example, needs, integration, names):
    check_script(data_plane, example, needs, integration, names, live=True)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def exercise_support_api(server: MockServer, live: bool) -> list[dict[str, Any]]:
    write_key = f"wk_support_{uuid.uuid4().hex[:6]}"
    port = free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--port", str(port)],
        cwd=EXAMPLES / "support-api",
        env=example_env(server, write_key, live, "OPENAI"),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                if httpx.get(f"{base}/health", timeout=1).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            assert proc.poll() is None and time.monotonic() < deadline, "support-api did not start"
            time.sleep(0.2)
        with httpx.Client(base_url=base, timeout=TIMEOUT) as http:
            body = http.post(
                "/chat", json={"user_id": "user_42", "message": "Where is my refund for order 7?"}
            )
            assert body.status_code == 200, body.text
            chat = body.json()
            assert chat["answer"] and chat["interaction_id"].startswith("int_")
            streamed = http.post(
                "/chat/stream",
                json={"user_id": "user_42", "conversation_id": chat["conversation_id"], "message": "Thanks!"},
            )
            assert streamed.status_code == 200 and streamed.text
            assert streamed.headers["x-interaction-id"].startswith("int_")
            feedback = http.post(
                "/feedback",
                json={
                    "user_id": "user_42",
                    "conversation_id": chat["conversation_id"],
                    "interaction_id": chat["interaction_id"],
                    "helpful": False,
                    "comment": "too slow",
                },
            )
            assert feedback.status_code == 204
        events = events_for(server, write_key, 5)
    finally:
        proc.terminate()
        output = proc.communicate(timeout=30)[0]
    assert len(events) == 5, output
    return events


@pytest.mark.e2e
def test_support_api(data_plane):
    events = exercise_support_api(data_plane, live=False)
    assert [e["event"] for e in events] == [
        "ai_user_prompt_created",
        "ai_response_received",
        "ai_user_prompt_created",
        "ai_response_received",
        "ai_user_action",
    ]
    assert_valid(events, "openai")
    first, second = events[1]["properties"], events[3]["properties"]
    assert first["intent"] == "refund_status" and first["outcome"] == "resolved"
    assert first["llm_call_count"] == 2 and first["tool_call_count"] == 1
    assert "prompt_text" not in events[0]["properties"]  # content capture is off by default
    assert second["conversation_id"] == first["conversation_id"]
    assert second["llm_call_count"] >= 2 and "time_to_first_token_ms" in second
    action = events[4]["properties"]
    assert action["interaction_id"] == first["interaction_id"]
    assert action["action_details"] == {"feedback_type": "thumbs", "feedback_value": False}


@pytest.mark.live
def test_support_api_live(data_plane):
    events = exercise_support_api(data_plane, live=True)
    assert_valid(events, "openai")
