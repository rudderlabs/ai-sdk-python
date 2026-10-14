"""examples/anthropic-advanced: extended thinking with one-hour caching, and the Bedrock and Vertex clients.

``-m e2e`` replays the cassettes shared with the Node.js SDK
(spec/fixtures/cassettes/examples/node-anthropic-{advanced,bedrock-sdk,vertex-sdk}.json) through the
real Anthropic SDK clients and checks every field against the cassette. ``-m live`` runs the advanced
route against the Anthropic API behind the recording proxy (checked against that recording), and the
Bedrock and Vertex routes directly against the clouds (SigV4 signs the real host, so they are not
proxied). Each live run is skipped without its credentials.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from test_examples import ROOT, events_for, example_env, run_script

from assert_events import IDENTITY, assert_ai_events, assert_cassette_events
from cassettes import RecordingProxy, read_cassette, replay_cassette
from conftest import conformance_errors
from mock_server import RATE_LIMITED, MockServer

EXAMPLE = "anthropic-advanced"
PROMPT = "A customer has 37 blue widgets and orders 28 more. How many will they have?"
# What main.py registers for claude-sonnet-4-5, USD per 1M tokens.
INPUT, OUTPUT, CACHED, WRITE_1H = 3, 15, 0.3, 6
LIVE_CREDENTIALS = {
    "advanced": ("ANTHROPIC_API_KEY",),
    "bedrock": ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION", "ANTHROPIC_BEDROCK_MODEL"),
    "vertex": (
        "GOOGLE_APPLICATION_CREDENTIALS",
        "ANTHROPIC_VERTEX_PROJECT_ID",
        "CLOUD_ML_REGION",
        "ANTHROPIC_VERTEX_MODEL",
    ),
}


@pytest.fixture(scope="module")
def data_plane() -> Iterator[MockServer]:
    with MockServer() as server:
        yield server


def mock_env(server: MockServer, write_key: str) -> dict[str, str]:
    """The mock for all three routes: dummy AWS credentials (from example_env) and a fixed Vertex token."""
    return example_env(server, write_key, False, "ANTHROPIC") | {
        "ANTHROPIC_BEDROCK_BASE_URL": server.url,
        "ANTHROPIC_VERTEX_BASE_URL": f"{server.url}/v1",
        "ANTHROPIC_VERTEX_ACCESS_TOKEN": "mock-token",
        "ANTHROPIC_VERTEX_PROJECT_ID": "example-project",
        "CLOUD_ML_REGION": "us-east5",
    }


def run(
    server: MockServer, mode: str, env: dict[str, str] | None = None, code: int = 0
) -> list[dict[str, Any]]:
    write_key = f"wk_{EXAMPLE}_{mode}_{uuid.uuid4().hex[:6]}"
    result = run_script(EXAMPLE, mock_env(server, write_key) | (env or {}), mode)
    assert result.returncode == code, f"{mode}:\n{result.stdout}\n{result.stderr}"
    events = events_for(server, write_key, 2)
    assert [e["event"] for e in events] == ["ai_user_prompt_created", "ai_response_received"]
    for event in events:
        assert not conformance_errors(event), (event["event"], conformance_errors(event))
        assert event["context"]["wrapperLibrary"]["integration"] == "anthropic"
    return events


@pytest.mark.e2e
def test_advanced_thinking_and_one_hour_cache(data_plane):
    """Two calls: the first writes the one-hour cache, the second reads it; thinking is reasoning."""
    cassette = read_cassette("examples/node-anthropic-advanced.json")
    replay_cassette(data_plane, cassette)
    try:
        events = run(data_plane, "advanced")
        assert data_plane.unserved == 0, "every replayed reply is served"
        requests = [r for r in data_plane.requests if r["_path"] == "/v1/messages"]
    finally:
        data_plane.reset()
    assert_cassette_events(events, cassette, "anthropic")
    # call 1: 18 in + 1200 written (1h), 72 out (40 thinking); call 2: 18 in + 1200 read, 54 out (30).
    cost = (36 * INPUT + 1200 * WRITE_1H + 1200 * CACHED + 126 * OUTPUT) / 1e6
    assert cost == pytest.approx(0.009558)
    assert_ai_events(
        events,
        {
            "identity": IDENTITY,
            "status": "success",
            "provider": "anthropic",
            "model": "claude-sonnet-4-5-20250929",
            "finish_reason": "end_turn",
            "llm_call_count": 2,
            "usage": {"input": 2436, "output": 126, "cached": 1200, "cache_write": 1200, "reasoning": 70},
            "cost_usd": cost,
            "tools": {},
            "prompt": PROMPT,
        },
    )
    answer = events[1]["properties"]
    assert (answer["total_reasoning_tokens"], answer["total_cache_write_tokens"]) == (70, 1200)
    assert answer["feature"] == "anthropic_advanced_example"
    assert answer["response_text"] == "The customer will have 65 blue widgets."
    assert len(requests) == 2
    for request in requests:
        assert request["model"] == "claude-sonnet-4-5"
        assert request["thinking"] == {"type": "enabled", "budget_tokens": 1024}
        assert request["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


@pytest.mark.e2e
@pytest.mark.parametrize(
    ("mode", "name", "provider", "model", "path", "input_tokens", "cost"),
    [
        (
            "bedrock",
            "node-anthropic-bedrock-sdk",
            "aws.bedrock",
            "global.anthropic.claude-sonnet-4-5-20250929-v1:0",
            "/model/global.anthropic.claude-sonnet-4-5-20250929-v1:0/invoke",
            42,
            0.000366,
        ),
        (
            "vertex",
            "node-anthropic-vertex-sdk",
            "gcp.vertex_ai",
            "claude-sonnet-4-5@20250929",
            "/v1/projects/example-project/locations/us-east5/publishers/anthropic/models/"
            "claude-sonnet-4-5@20250929:rawPredict",
            44,
            0.000372,
        ),
    ],
)
def test_cloud_client(data_plane, mode, name, provider, model, path, input_tokens, cost):
    """The official Bedrock and Vertex clients: their provider label, model ID and the shared price."""
    cassette = read_cassette(f"examples/{name}.json")
    replay_cassette(data_plane, cassette)
    try:
        events = run(data_plane, mode)
        assert data_plane.unserved == 0, "every replayed reply is served"
        paths = [r["_path"] for r in data_plane.requests]
    finally:
        data_plane.reset()
    assert paths == [path]
    assert_cassette_events(events, cassette, provider)
    assert cost == pytest.approx((input_tokens * INPUT + 16 * OUTPUT) / 1e6)
    assert_ai_events(
        events,
        {
            "identity": IDENTITY,
            "status": "success",
            "provider": provider,
            "model": model,
            "finish_reason": "end_turn",
            "llm_call_count": 1,
            "usage": {"input": input_tokens, "output": 16, "cached": 0, "cache_write": 0},
            "cost_usd": cost,
            "tools": {},
            "prompt": PROMPT,
        },
    )
    (row,) = events[1]["properties"]["usage_breakdown"]
    assert (row["provider"], row["model"], row["cost_usd"]) == (provider, model, pytest.approx(cost))


@pytest.mark.e2e
def test_provider_error(data_plane):
    """A 429 exits 1 with one line, after the error event is delivered."""
    try:
        events = run(data_plane, "advanced", {"ANTHROPIC_MODEL": RATE_LIMITED}, code=1)
    finally:
        data_plane.reset()
    answer = events[1]["properties"]
    assert (answer["response_status"], answer["error_type"]) == ("error", "rate_limit")


def live_env(mode: str) -> dict[str, str]:
    missing = [name for name in LIVE_CREDENTIALS[mode] if not os.environ.get(name)]
    if missing:
        if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(summary, "a", encoding="utf-8") as out:
                out.write(f"- {EXAMPLE} {mode} skipped: missing {', '.join(missing)}\n")
        pytest.skip(f"{', '.join(missing)} not set")
    prefixes = {"advanced": ("ANTHROPIC_",), "bedrock": ("AWS_", "ANTHROPIC_BEDROCK_"), "vertex": ()}[mode]
    return {
        k: v
        for k, v in os.environ.items()
        if k.startswith(prefixes) or k in LIVE_CREDENTIALS[mode] or k == "AWS_SESSION_TOKEN"
    }


@pytest.mark.live
def test_advanced_live(data_plane):
    """Against the Anthropic API, recorded to artifacts/cassettes/examples/python-anthropic-advanced.json."""
    env = live_env("advanced")
    with RecordingProxy("https://api.anthropic.com") as proxy:
        write_key = f"wk_{EXAMPLE}_live_{uuid.uuid4().hex[:6]}"
        run_env = example_env(data_plane, write_key, False, "ANTHROPIC") | env
        run_env["ANTHROPIC_BASE_URL"] = proxy.url
        result = run_script(EXAMPLE, run_env, "advanced")
        cassette = proxy.cassette(run_env)
    path = ROOT / "artifacts" / "cassettes" / "examples" / "python-anthropic-advanced.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cassette, indent=2) + "\n")  # kept even when a check below fails
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    events = events_for(data_plane, write_key, 2)
    for event in events:
        assert not conformance_errors(event), (event["event"], conformance_errors(event))
    assert_cassette_events(events, cassette, "anthropic")
    answer = events[1]["properties"]
    assert answer["llm_call_count"] == 2 and answer["total_reasoning_tokens"] > 0


@pytest.mark.live
@pytest.mark.parametrize(("mode", "provider"), [("bedrock", "aws.bedrock"), ("vertex", "gcp.vertex_ai")])
def test_cloud_client_live(data_plane, mode, provider):
    env = live_env(mode)
    write_key = f"wk_{EXAMPLE}_{mode}_live_{uuid.uuid4().hex[:6]}"
    run_env = example_env(data_plane, write_key, False, "ANTHROPIC")
    # Drop example_env's mock values; the cloud's own credentials follow.
    for name in ["ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", *(k for k in run_env if k.startswith("AWS_"))]:
        run_env.pop(name, None)
    result = run_script(EXAMPLE, run_env | env, mode)
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    events = events_for(data_plane, write_key, 2)
    assert [e["event"] for e in events] == ["ai_user_prompt_created", "ai_response_received"]
    for event in events:
        assert not conformance_errors(event), (event["event"], conformance_errors(event))
    answer = events[1]["properties"]
    assert (answer["response_status"], answer["primary_provider"]) == ("success", provider)
    assert answer["total_input_tokens"] > 0 and answer["total_output_tokens"] > 0
    assert answer["total_cost_usd"] > 0  # the registered claude-sonnet-4-5 price matches the cloud model ID
