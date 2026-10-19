"""Anthropic examples: extended thinking with a one-hour prompt cache, Bedrock and Vertex AI, SDK retries.

``-m e2e`` runs each example's real client against the cassette shared with the Node.js SDK
(spec/fixtures/cassettes/examples/node-anthropic-thinking-cache.json,
node-anthropic-cloud-{bedrock,vertex}.json, node-provider-retries.json), replayed by the mock LLM
server, and checks every field against the cassette.
``-m live`` runs it against the real API behind the recording proxy and checks the events against that
recording; each live run is skipped without its credentials. Expected values come from the cassette, never
from what the SDK emitted.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from test_examples import EXAMPLES, ROOT, events_for, example_env, run_script

from assert_events import assert_cassette_events
from cassettes import RecordingProxy, provider_facts, read_cassette, replay_cassette
from conftest import conformance_errors
from mock_server import MockServer

# The mock adds ``retry-after: 1`` to every 429 (spec/fixtures/CASSETTE-FORMAT.md).
THROTTLED = {
    "status": 429,
    "json": {"type": "error", "error": {"type": "rate_limit_error", "message": "Too many requests (mock)"}},
}
CLOUDS: dict[str, dict[str, Any]] = {
    "bedrock": {
        "provider": "aws.bedrock",
        "env": lambda url: {
            "AWS_BEARER_TOKEN_BEDROCK": "test-bedrock-key",
            "AWS_REGION": "us-east-1",
            "ANTHROPIC_BEDROCK_BASE_URL": url,
        },
        "paths": [
            "/model/us.anthropic.claude-haiku-4-5-20251001-v1:0/invoke",
            "/model/us.anthropic.claude-haiku-4-5-20251001-v1:0/invoke-with-response-stream",
        ],
    },
    "vertex": {
        "provider": "gcp.vertex_ai",
        "env": lambda url: {
            "ANTHROPIC_VERTEX_PROJECT_ID": "example-project",
            "CLOUD_ML_REGION": "us-east5",
            "ANTHROPIC_VERTEX_ACCESS_TOKEN": "test-vertex-token",
            "ANTHROPIC_VERTEX_BASE_URL": f"{url}/v1",
        },
        "paths": [
            "/v1/projects/example-project/locations/us-east5/publishers/anthropic/models/"
            "claude-haiku-4-5@20251001:rawPredict",
            "/v1/projects/example-project/locations/us-east5/publishers/anthropic/models/"
            "claude-haiku-4-5@20251001:streamRawPredict",
        ],
    },
}


@pytest.fixture(scope="module")
def data_plane() -> Iterator[MockServer]:
    with MockServer() as server:
        yield server


def price_of(example: str) -> dict[str, float]:
    """The price the example registers (its prices.py)."""
    spec = importlib.util.spec_from_file_location(f"{example}_prices", EXAMPLES / example / "prices.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    price: dict[str, float] = module.PRICE
    return price


def round8(value: float) -> float:
    return math.floor(value * 1e8 + 0.5) / 1e8


def expected_cost(calls: list[dict[str, int]], price: dict[str, float]) -> float:
    """``total_cost_usd`` of ``calls``, each rounded to 8 decimals as the SDKs price it.

    ``input`` includes cached and cache-write tokens; ``cache_write_1h`` is the part of ``cache_write``
    written to Anthropic's 1-hour cache.
    """
    write = price.get("cache_write_per_mtok", price["input_per_mtok"])
    total = 0.0
    for usage in calls:
        write_1h = usage.get("cache_write_1h", 0)
        cost = (
            (usage["input"] - usage["cached"] - usage["cache_write"]) * price["input_per_mtok"]
            + usage["cached"] * price.get("cached_input_per_mtok", price["input_per_mtok"])
            + (usage["cache_write"] - write_1h) * write
            + write_1h * price.get("cache_write_1h_per_mtok", write)
            + usage["output"] * price["output_per_mtok"]
        )
        total += round8(cost / 1e6)
    return round8(total)


def run(
    server: MockServer,
    example: str,
    env: dict[str, str] | None = None,
    *,
    code: int = 0,
    expected_events: int = 2,
) -> list[dict[str, Any]]:
    """Run ``example`` against the mock: its conformant events."""
    write_key = f"wk_{example}_{uuid.uuid4().hex[:6]}"
    result = run_script(example, example_env(server, write_key, False, "ANTHROPIC") | (env or {}))
    assert result.returncode == code, f"{example}:\n{result.stdout}\n{result.stderr}"
    if code:
        assert "AI request failed" in result.stderr, result.stderr
    events = events_for(server, write_key, expected_events)
    for event in events:
        assert not conformance_errors(event), (event["event"], conformance_errors(event))
    return events


def replayed(
    server: MockServer,
    example: str,
    cassette: dict[str, Any],
    env: dict[str, str] | None = None,
    events: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run ``example`` against the replayed ``cassette``: its events and the model requests."""
    replay_cassette(server, cassette)
    try:
        found = run(server, example, env, expected_events=events)
        assert server.unserved == 0, "every replayed reply is served"
        requests = server.requests
    finally:
        server.reset()  # drop unserved replies
    return found, requests


def recorded_live(
    server: MockServer, example: str, upstream: str, env: dict[str, str], save_as: str, events: int = 2
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run ``example`` against the real API behind the recording proxy: its events and the recording.

    ``env`` values may contain ``{proxy}``, replaced by the proxy's URL.
    """
    write_key = f"wk_{example}_live_{uuid.uuid4().hex[:6]}"
    with RecordingProxy(upstream) as proxy:
        run_env = example_env(server, write_key, False, "ANTHROPIC") | {
            k: v.replace("{proxy}", proxy.url) for k, v in env.items()
        }
        result = run_script(example, run_env)
        cassette = proxy.cassette(run_env)
    path = ROOT / "artifacts" / "cassettes" / "examples" / f"{save_as}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cassette, indent=2) + "\n")  # kept even when a check below fails
    assert result.returncode == 0, f"{example}:\n{result.stdout}\n{result.stderr}"
    found = events_for(server, write_key, events)
    for event in found:
        assert not conformance_errors(event), (event["event"], conformance_errors(event))
    return found, cassette


def require_env(*names: str) -> dict[str, str]:
    missing = [name for name in names if not os.environ.get(name)]
    if missing:
        if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(summary, "a", encoding="utf-8") as out:
                out.write(f"- skipped: no {', '.join(missing)}\n")
        pytest.skip(f"{', '.join(missing)} not set")
    return {name: os.environ[name] for name in names}


def responses(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e["properties"] for e in events if e["event"] == "ai_response_received"]


# ---------------------------------------------------------------- thinking and the one-hour cache


def recorded(cassette: dict[str, Any]) -> list[dict[str, Any]]:
    """Per call: the 1-hour cache writes and the answer's text (thinking blocks excluded)."""
    out = []
    for interaction in cassette["interactions"]:
        response = interaction["response"]
        if "events" not in response:
            body = response["body"]
            out.append(
                {
                    "write_1h": body["usage"]["cache_creation"]["ephemeral_1h_input_tokens"],
                    "text": "".join(b["text"] for b in body["content"] if b["type"] == "text"),
                }
            )
            continue
        payloads = [e["payload"] for e in response["events"]]
        start = next(p for p in payloads if p.get("type") == "message_start")
        out.append(
            {
                "write_1h": start["message"]["usage"]["cache_creation"]["ephemeral_1h_input_tokens"],
                "text": "".join(
                    p["delta"]["text"]
                    for p in payloads
                    if p.get("type") == "content_block_delta" and p["delta"]["type"] == "text_delta"
                ),
            }
        )
    return out


@pytest.mark.e2e
def test_thinking_cache(data_plane):
    """Thinking as reasoning; the first call writes the 1-hour cache, the second (streamed) reads it."""
    cassette = read_cassette("examples/node-anthropic-thinking-cache.json")
    events, requests = replayed(data_plane, "anthropic-thinking-cache", cassette, events=4)
    # Tokens (cached, cache writes, thinking as reasoning), model and finish reason per interaction.
    assert_cassette_events(events, cassette, "anthropic")

    # The recording shows the cache at work: the first call writes it for 1 hour, the second reads it.
    calls = [fact["usage"] for fact in provider_facts(cassette)]
    extra = recorded(cassette)
    assert extra[0]["write_1h"] == calls[0]["cache_write"] > 0
    assert calls[1]["cached"] == calls[0]["cache_write"]
    assert all(call["reasoning"] > 0 for call in calls)

    price = price_of("anthropic-thinking-cache")
    for answer, call, call_extra in zip(responses(events), calls, extra, strict=True):
        # 1-hour writes at their own rate; the answer leaves the thinking out.
        cost = expected_cost([call | {"cache_write_1h": call_extra["write_1h"]}], price)
        assert answer["total_cost_usd"] == pytest.approx(cost, abs=1e-12)
        assert answer["response_text"] == call_extra["text"]
        assert answer["feature"] == "thinking_cache_example"

    bodies = [r for r in requests if r["_path"] == "/v1/messages"]
    assert [b.get("stream", False) for b in bodies] == [False, True]
    for body in bodies:
        assert body["thinking"] == {"type": "enabled", "budget_tokens": 1024}
        (system,) = body["system"]
        assert system["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


@pytest.mark.e2e
def test_thinking_cache_provider_error(data_plane):
    """A 429 (the client's two retries fail too) exits 1 with one line, after the error event."""
    data_plane.script("messages", THROTTLED, THROTTLED, THROTTLED)
    try:
        events = run(data_plane, "anthropic-thinking-cache", code=1)
    finally:
        data_plane.reset()
    (answer,) = responses(events)
    assert (answer["response_status"], answer["error_type"]) == ("error", "rate_limit")


@pytest.mark.live
def test_thinking_cache_live(data_plane):
    env = require_env("ANTHROPIC_API_KEY") | {"ANTHROPIC_BASE_URL": "{proxy}"}
    events, cassette = recorded_live(
        data_plane,
        "anthropic-thinking-cache",
        "https://api.anthropic.com",
        env,
        "python-anthropic-thinking-cache",
        events=4,
    )
    assert_cassette_events(events, cassette, "anthropic")
    calls = [fact["usage"] for fact in provider_facts(cassette)]
    assert calls[0]["cache_write"] > 0 and calls[1]["cached"] == calls[0]["cache_write"]


# ---------------------------------------------------------------- Bedrock and Vertex AI


@pytest.mark.e2e
@pytest.mark.parametrize("cloud", CLOUDS)
def test_anthropic_cloud(data_plane, cloud):
    """The official AnthropicBedrock / AnthropicVertex clients: provider, model, usage, shared price."""
    setup = CLOUDS[cloud]
    cassette = read_cassette(f"examples/node-anthropic-cloud-{cloud}.json")
    env = {"ANTHROPIC_CLOUD": cloud} | setup["env"](data_plane.url)
    events, requests = replayed(data_plane, "anthropic-cloud", cassette, env, events=4)
    assert [e["event"] for e in events] == ["ai_user_prompt_created", "ai_response_received"] * 2
    assert_cassette_events(events, cassette, setup["provider"])
    price = price_of("anthropic-cloud")
    calls = [fact["usage"] for fact in provider_facts(cassette)]
    for answer, call in zip(responses(events), calls, strict=True):
        assert answer["total_cost_usd"] == pytest.approx(expected_cost([call], price), abs=1e-12)
        assert answer["feature"] == "anthropic_cloud_example"
    assert [r["_path"] for r in requests] == setup["paths"]


@pytest.mark.e2e
def test_anthropic_cloud_provider_error(data_plane):
    """A 429 on Vertex (the client's two retries fail too) exits 1, after the error event."""
    data_plane.script("messages", THROTTLED, THROTTLED, THROTTLED)
    env = {"ANTHROPIC_CLOUD": "vertex"} | CLOUDS["vertex"]["env"](data_plane.url)
    try:
        events = run(data_plane, "anthropic-cloud", env, code=1)
    finally:
        data_plane.reset()
    (answer,) = responses(events)
    assert (answer["response_status"], answer["error_type"], answer["primary_provider"]) == (
        "error",
        "rate_limit",
        "gcp.vertex_ai",
    )


@pytest.mark.live
def test_anthropic_cloud_bedrock_live(data_plane):
    """A Bedrock API key is a bearer token, so the request can go through the recording proxy."""
    live = require_env("AWS_BEARER_TOKEN_BEDROCK", "AWS_REGION")
    env = live | {"ANTHROPIC_CLOUD": "bedrock", "ANTHROPIC_BEDROCK_BASE_URL": "{proxy}"}
    if os.environ.get("BEDROCK_MODEL_ID"):
        env["BEDROCK_MODEL_ID"] = os.environ["BEDROCK_MODEL_ID"]
    upstream = f"https://bedrock-runtime.{live['AWS_REGION']}.amazonaws.com"
    events, cassette = recorded_live(
        data_plane, "anthropic-cloud", upstream, env, "python-anthropic-cloud-bedrock", events=4
    )
    assert_cassette_events(events, cassette, "aws.bedrock")


@pytest.mark.live
def test_anthropic_cloud_vertex_live(data_plane):
    live = require_env("ANTHROPIC_VERTEX_ACCESS_TOKEN", "ANTHROPIC_VERTEX_PROJECT_ID", "CLOUD_ML_REGION")
    env = live | {"ANTHROPIC_CLOUD": "vertex", "ANTHROPIC_VERTEX_BASE_URL": "{proxy}/v1"}
    if os.environ.get("VERTEX_MODEL_ID"):
        env["VERTEX_MODEL_ID"] = os.environ["VERTEX_MODEL_ID"]
    region = live["CLOUD_ML_REGION"]
    upstream = (
        "https://aiplatform.googleapis.com"
        if region == "global"
        else f"https://{region}-aiplatform.googleapis.com"
    )
    events, cassette = recorded_live(
        data_plane, "anthropic-cloud", upstream, env, "python-anthropic-cloud-vertex", events=4
    )
    assert_cassette_events(events, cassette, "gcp.vertex_ai")


# ---------------------------------------------------------------- provider SDK retries


@pytest.mark.e2e
def test_provider_retries(data_plane):
    """A 429 from the mock, then the recorded answer: one call, counted and priced once."""
    cassette = read_cassette("examples/node-provider-retries.json")
    data_plane.script("messages", THROTTLED)
    events, requests = replayed(data_plane, "provider-retries", cassette)
    # llm_call_count, usage and finish reason of the one recorded success.
    assert_cassette_events(events, cassette, "anthropic")
    (answer,) = responses(events)
    assert (answer["response_status"], answer["llm_call_count"]) == ("success", 1)
    calls = [fact["usage"] for fact in provider_facts(cassette)]
    assert answer["total_cost_usd"] == pytest.approx(
        expected_cost(calls, price_of("provider-retries")), abs=1e-12
    )
    # Two requests reached the mock: the throttled one and its retry.
    assert [r["_path"] for r in requests] == ["/v1/messages"] * 2


@pytest.mark.e2e
def test_provider_retries_used_up(data_plane):
    """The 429 once the retries are used up: exit 1, one error event for one call."""
    data_plane.script("messages", THROTTLED, THROTTLED, THROTTLED)
    try:
        events = run(data_plane, "provider-retries", code=1)
        paths = [r["_path"] for r in data_plane.requests]
    finally:
        data_plane.reset()
    (answer,) = responses(events)
    assert (answer["response_status"], answer["error_type"], answer["llm_call_count"]) == (
        "error",
        "rate_limit",
        1,
    )
    assert paths == ["/v1/messages"] * 3


@pytest.mark.live
def test_provider_retries_live(data_plane):
    """Live, the API rarely throttles: still one call, checked against the recording."""
    env = require_env("ANTHROPIC_API_KEY") | {"ANTHROPIC_BASE_URL": "{proxy}"}
    events, cassette = recorded_live(
        data_plane, "provider-retries", "https://api.anthropic.com", env, "python-provider-retries"
    )
    assert_cassette_events(events, cassette, "anthropic")
    assert responses(events)[0]["llm_call_count"] == 1
