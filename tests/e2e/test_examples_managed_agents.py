"""Claude Managed Agents example: the session recorded live, replayed by the mock server.

``-m e2e`` runs examples/claude-managed-agents-quickstart against
spec/fixtures/cassettes/claude-managed-agents-tools.json (shared with the Node.js SDK): environment,
agent and session creation, the session event stream, the sent events and the final session.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from test_examples import events_for, example_env, run_script

from cassettes import read_cassette, replay_managed_agents
from conftest import conformance_errors
from mock_server import MockServer

EXAMPLE = "claude-managed-agents-quickstart"
CASSETTE = read_cassette("claude-managed-agents-tools.json")


@pytest.fixture(scope="module")
def data_plane() -> Iterator[MockServer]:
    with MockServer() as server:
        yield server


def run(server: MockServer, code: int) -> list[dict[str, Any]]:
    write_key = f"wk_{EXAMPLE}_{uuid.uuid4().hex[:6]}"
    result = run_script(EXAMPLE, example_env(server, write_key, False, "ANTHROPIC"))
    assert result.returncode == code, f"{EXAMPLE}:\n{result.stdout}\n{result.stderr}"
    events = events_for(server, write_key, 2)
    for event in events:
        assert not conformance_errors(event), (event["event"], conformance_errors(event))
        assert event["context"]["wrapperLibrary"]["integration"] == "claude-managed-agents"
    return events


def body(path: str) -> Any:
    return next(
        i["response"]["body"]
        for i in CASSETTE["interactions"]
        if i["request"]["path"].endswith(path) and "body" in i["response"]
    )


@pytest.mark.e2e
def test_replays_the_recorded_session_as_one_priced_answer(data_plane):
    replay_managed_agents(data_plane, CASSETTE)
    try:
        events = run(data_plane, 0)
        assert data_plane.unserved == 0, "every replayed reply is served"
    finally:
        data_plane.reset()
    assert [e["event"] for e in events] == ["ai_user_prompt_created", "ai_response_received"]
    answer = events[1]["properties"]
    assert answer["conversation_id"] == "sesn_016wWdgSK9ouXnMMGFJvH58e"
    assert answer["feature"] == "managed_agents_example"
    assert answer["response_status"] == "success"
    assert answer["response_text"] == "Sunny"
    assert answer["primary_model"] == "claude-haiku-5-5"
    assert answer["llm_call_count"] == 2
    assert answer["tool_call_count"] == 2
    assert answer["total_input_tokens"] == 8879
    assert answer["total_output_tokens"] == 224
    assert answer["total_cached_input_tokens"] == 4283
    assert answer["total_cache_write_tokens"] == 4590
    assert answer["total_cost_usd"] == 0.00072919
    assert [(t["tool_name"], t["call_count"], t["error_count"]) for t in answer["tool_breakdown"]] == [
        ("bash", 1, 0),
        ("get_weather", 1, 0),
    ]


@pytest.mark.e2e
def test_reports_a_rate_limited_session_and_exits_1(data_plane):
    at = "2026-11-16T10:00:00.000000Z"
    stream = [
        {"id": "sevt_1", "type": "user.message", "content": [{"type": "text", "text": "Hi"}]},
        {"id": "sevt_2", "type": "span.model_request_start"},
        {
            "id": "sevt_3",
            "type": "session.error",
            "error": {
                "type": "model_rate_limited_error",
                "message": "Rate limited",
                "retry_status": {"type": "exhausted"},
            },
        },
        {
            "id": "sevt_4",
            "type": "span.model_request_end",
            "is_error": True,
            "model_request_start_id": "sevt_2",
            "model_usage": {"input_tokens": 0, "output_tokens": 0},
        },
        {
            "id": "sevt_5",
            "type": "session.status_idle",
            "stop_details": None,
            "stop_reason": {"type": "retries_exhausted"},
        },
    ]
    sse = "".join(f"event: message\ndata: {json.dumps({**e, 'processed_at': at})}\n\n" for e in stream)
    data_plane.script(
        "managed_agents",
        {"json": body("/v1/environments")},
        {"json": body("/v1/agents")},
        {"json": body("/v1/sessions")},
        {"sse": sse},
        {"json": {"data": []}},
        {"json": body("/v1/sessions/sesn_016wWdgSK9ouXnMMGFJvH58e")},
    )
    try:
        events = run(data_plane, 1)
    finally:
        data_plane.reset()
    answer = events[1]["properties"]
    assert answer["response_status"] == "error"
    assert answer["error_type"] == "rate_limit"
    assert answer["llm_call_count"] == 1


@pytest.mark.e2e
def test_exits_1_when_the_stream_ends_before_the_session_goes_idle(data_plane):
    at = "2026-11-16T10:00:00.000000Z"
    stream = [
        {"id": "sevt_1", "type": "user.message", "content": [{"type": "text", "text": "Hi"}]},
        {"id": "sevt_2", "type": "span.model_request_start"},
    ]
    sse = "".join(f"event: message\ndata: {json.dumps({**e, 'processed_at': at})}\n\n" for e in stream)
    data_plane.script(
        "managed_agents",
        {"json": body("/v1/environments")},
        {"json": body("/v1/agents")},
        {"json": body("/v1/sessions")},
        {"sse": sse},
        {"json": {"data": []}},
        {"json": body("/v1/sessions/sesn_016wWdgSK9ouXnMMGFJvH58e")},
    )
    try:
        events = run(data_plane, 1)
    finally:
        data_plane.reset()
    assert events[1]["properties"]["response_status"] == "cancelled"
