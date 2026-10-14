"""OpenAI provider examples: the Responses API and Azure OpenAI.

``-m e2e`` runs each example's real client against its cassette (spec/fixtures/cassettes/examples/
node-*.json, shared with the Node.js SDK) replayed by the mock LLM server; ``-m live`` runs it against
the real API behind the recording proxy and checks the events against that recording. Expected
values come from the cassette, never from what the SDK emitted.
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
from mock_server import INSUFFICIENT_QUOTA, MockServer

ANSWER = ["ai_user_prompt_created", "ai_response_received"]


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
    return dict(module.PRICE)


def _round8(value: float) -> float:
    return math.floor(value * 1e8 + 0.5) / 1e8


def expected_cost(calls: list[dict[str, int]], price: dict[str, float]) -> float:
    """``total_cost_usd`` of ``calls`` at ``price``, each call rounded to 8 decimals as the SDKs do."""
    cached_price = price.get("cached_input_per_mtok", price["input_per_mtok"])
    total = 0.0
    for usage in calls:
        cost = (
            (usage["input"] - usage["cached"] - usage["cache_write"]) * price["input_per_mtok"]
            + usage["cached"] * cached_price
            + usage["cache_write"] * price.get("cache_write_per_mtok", price["input_per_mtok"])
            + usage["output"] * price["output_per_mtok"]
        )
        total += _round8(cost / 1e6)
    return _round8(total)


def check_conform(events: list[dict[str, Any]]) -> None:
    for event in events:
        assert not conformance_errors(event), (event["event"], conformance_errors(event))


def mock_env(server: MockServer, write_key: str, env: dict[str, str]) -> dict[str, str]:
    """The examples' mock environment plus ``env``, without the caller's Azure settings.

    With an Azure endpoint, OPENAI_BASE_URL is dropped: AzureOpenAI would take it over the endpoint.
    """
    base = example_env(server, write_key, False, "OPENAI")
    azure = "AZURE_OPENAI_ENDPOINT" in env
    skip = ("AZURE_", "OPENAI_BASE_URL") if azure else ("AZURE_",)
    return {k: v for k, v in base.items() if not k.startswith(skip)} | env


def replayed(
    server: MockServer, example: str, cassette_name: str, expected: int, env: dict[str, str] | None = None
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Run ``example`` against its replayed cassette: its events, the cassette and the model requests."""
    cassette = read_cassette(f"examples/{cassette_name}.json")
    write_key = f"wk_{example}_{uuid.uuid4().hex[:6]}"
    server.reset()
    replay_cassette(server, cassette)
    try:
        result = run_script(example, mock_env(server, write_key, env or {}))
        assert result.returncode == 0, f"{example}:\n{result.stdout}\n{result.stderr}"
        assert server.unserved == 0, "every replayed reply is served"
        events = events_for(server, write_key, expected)
        requests = server.requests
    finally:
        server.reset()  # drop unserved replies
    check_conform(events)
    return events, cassette, requests


def provider_error(server: MockServer, example: str, env: dict[str, str]) -> dict[str, Any]:
    """A 429 insufficient_quota: exit 1 with one line, and the error event is still delivered."""
    write_key = f"wk_{example}_err_{uuid.uuid4().hex[:6]}"
    result = run_script(example, mock_env(server, write_key, env))
    assert result.returncode == 1, f"{example}:\n{result.stdout}\n{result.stderr}"
    assert "AI request failed" in result.stderr
    events = events_for(server, write_key, 2)
    check_conform(events)
    assert [e["event"] for e in events] == ANSWER
    return dict(events[1]["properties"])


def recorded_live(
    server: MockServer, example: str, upstream: str, env: dict[str, str], expected: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run ``example`` against the real API behind the recording proxy: its events and the recording."""
    write_key = f"wk_{example}_live_{uuid.uuid4().hex[:6]}"
    with RecordingProxy(upstream) as proxy:
        run_env = mock_env(server, write_key, {k: v.replace("{proxy}", proxy.url) for k, v in env.items()})
        result = run_script(example, run_env)
        cassette = proxy.cassette(run_env)
    path = ROOT / "artifacts" / "cassettes" / "examples" / f"python-{example}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cassette, indent=2) + "\n")  # kept even when a check below fails
    assert result.returncode == 0, f"{example}:\n{result.stdout}\n{result.stderr}"
    events = events_for(server, write_key, expected)
    check_conform(events)
    return events, cassette


def require_env(*names: str) -> dict[str, str]:
    missing = [name for name in names if not os.environ.get(name)]
    if missing:
        if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(summary, "a", encoding="utf-8") as out:
                out.write(f"- skipped: no {', '.join(missing)}\n")
        pytest.skip(f"{', '.join(missing)} not set")
    return {name: os.environ[name] for name in names}


# ---------------------------------------------------------------- OpenAI Responses


@pytest.mark.e2e
def test_openai_responses(data_plane):
    """Tools, previous_response_id chaining, reasoning tokens and an incomplete follow-up."""
    events, cassette, requests = replayed(data_plane, "openai-responses", "node-openai-responses", 4)
    assert [e["event"] for e in events] == ANSWER * 2
    assert_cassette_events(events, cassette, "openai")

    # Cost: the registered price x each call's usage in the cassette.
    calls = [fact["usage"] for fact in provider_facts(cassette)]
    price = price_of("openai-responses")
    answer, follow_up = (e["properties"] for e in events if e["event"] == "ai_response_received")
    assert answer["total_cost_usd"] == pytest.approx(expected_cost(calls[:2], price), abs=1e-12)
    assert follow_up["total_cost_usd"] == pytest.approx(expected_cost(calls[2:], price), abs=1e-12)

    # Each request chains to the previous response; the tool output answers the cassette's call.
    responses = [
        i["response"]["events"][-1]["payload"]["response"]
        if i["response"].get("events")
        else i["response"]["body"]
        for i in cassette["interactions"]
    ]
    bodies = [r for r in requests if r["_path"] == "/v1/responses"]
    assert [b.get("previous_response_id") for b in bodies] == [None, responses[0]["id"], responses[1]["id"]]
    call = next(item for item in responses[0]["output"] if item["type"] == "function_call")
    assert [(i["type"], i["call_id"]) for i in bodies[1]["input"]] == [
        ("function_call_output", call["call_id"])
    ]
    assert [b.get("stream", False) for b in bodies] == [True, True, False]
    assert bodies[2]["max_output_tokens"] == 16


@pytest.mark.e2e
def test_openai_responses_provider_error(data_plane):
    answer = provider_error(data_plane, "openai-responses", {"OPENAI_MODEL": INSUFFICIENT_QUOTA})
    assert (answer["response_status"], answer["error_type"]) == ("error", "rate_limit")


@pytest.mark.live
def test_openai_responses_live(data_plane):
    env = require_env("OPENAI_API_KEY") | {"OPENAI_BASE_URL": "{proxy}/v1"}
    events, cassette = recorded_live(data_plane, "openai-responses", "https://api.openai.com", env, 4)
    assert [e["event"] for e in events] == ANSWER * 2
    assert_cassette_events(events, cassette, "openai")


# ---------------------------------------------------------------- Azure OpenAI


def azure_env(server: MockServer) -> dict[str, str]:
    return {"AZURE_OPENAI_API_KEY": "test-azure-key", "AZURE_OPENAI_ENDPOINT": server.url}


@pytest.mark.e2e
def test_azure_openai(data_plane):
    """The real AzureOpenAI client: base model reported by the deployment, streamed usage, cost."""
    events, cassette, requests = replayed(
        data_plane, "azure-openai", "node-azure-openai", 2, azure_env(data_plane)
    )
    assert [e["event"] for e in events] == ANSWER
    # primary_model is the base model the deployment reported, not the deployment name.
    assert_cassette_events(events, cassette, "azure.ai.openai")
    calls = [fact["usage"] for fact in provider_facts(cassette)]
    cost = expected_cost(calls, price_of("azure-openai"))
    assert events[1]["properties"]["total_cost_usd"] == pytest.approx(cost, abs=1e-12)
    (request,) = requests
    assert request["_path"] == "/openai/deployments/support-chat/chat/completions"
    assert (request["model"], request["stream"]) == ("support-chat", True)
    assert request["stream_options"] == {"include_usage": True}
    assert request["_headers"]["api-key"] == "test-azure-key"


@pytest.mark.e2e
def test_azure_openai_provider_error(data_plane):
    env = azure_env(data_plane) | {"AZURE_OPENAI_DEPLOYMENT": INSUFFICIENT_QUOTA}
    answer = provider_error(data_plane, "azure-openai", env)
    assert (answer["response_status"], answer["error_type"]) == ("error", "rate_limit")
    assert answer["primary_provider"] == "azure.ai.openai"


@pytest.mark.live
def test_azure_openai_live(data_plane):
    live = require_env("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT")
    env = {"AZURE_OPENAI_API_KEY": live["AZURE_OPENAI_API_KEY"], "AZURE_OPENAI_ENDPOINT": "{proxy}"}
    for name in ("AZURE_OPENAI_DEPLOYMENT", "AZURE_OPENAI_BASE_MODEL", "AZURE_OPENAI_API_VERSION"):
        if os.environ.get(name):
            env[name] = os.environ[name]
    events, cassette = recorded_live(data_plane, "azure-openai", live["AZURE_OPENAI_ENDPOINT"], env, 2)
    assert [e["event"] for e in events] == ANSWER
    assert_cassette_events(events, cassette, "azure.ai.openai")
