"""OpenAI provider examples: Responses API, Azure OpenAI and an SDK retry.

``-m e2e`` runs each example's real client against its cassette (spec/fixtures/cassettes/examples/
node-*.json, shared with the Node.js SDK) replayed by the mock LLM server; ``-m live`` runs it against
the real API behind the recording proxy and checks the events against that recording. Expected
values come from the cassette, never from what the SDK emitted.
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
from cassettes import RecordingProxy, provider_facts, read_cassette, replay_cassette
from conftest import conformance_errors
from mock_server import MockServer

DEPLOYMENT = "support-production"
AZURE = {
    "AZURE_OPENAI_API_KEY": "test-azure-key",
    "AZURE_OPENAI_DEPLOYMENT": DEPLOYMENT,
    "AZURE_OPENAI_MODEL": "gpt-4o-mini",
    "OPENAI_API_VERSION": "2024-10-21",
}
AZURE_LIVE_ENV = ("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_DEPLOYMENT")


@pytest.fixture(scope="module")
def data_plane() -> Iterator[MockServer]:
    with MockServer() as server:
        yield server


def base_env(server: MockServer, write_key: str) -> dict[str, str]:
    """The examples' mock environment, without Azure settings from the caller's shell."""
    env = example_env(server, write_key, False, "OPENAI")
    return {k: v for k, v in env.items() if not k.startswith("AZURE_")}


def check_events(events: list[dict[str, Any]], feature: str) -> None:
    assert [e["event"] for e in events] == ["ai_user_prompt_created", "ai_response_received"]
    for event in events:
        assert not conformance_errors(event), (event["event"], conformance_errors(event))
        assert event["context"]["wrapperLibrary"]["integration"] == "openai"
        assert event["properties"]["feature"] == feature


def replayed(
    server: MockServer, example: str, cassette_name: str, env: dict[str, str] | None = None
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Run ``example`` against its replayed cassette: its events, the cassette and the model requests."""
    cassette = read_cassette(f"examples/{cassette_name}.json")
    write_key = f"wk_{example}_{uuid.uuid4().hex[:6]}"
    server.reset()
    replay_cassette(server, cassette)
    try:
        result = run_script(example, base_env(server, write_key) | (env or {}))
        assert result.returncode == 0, f"{example}:\n{result.stdout}\n{result.stderr}"
        assert server.unserved == 0, "every replayed reply is served"
        events = events_for(server, write_key, 2)
        requests = server.requests
    finally:
        server.reset()  # drop unserved replies
    return events, cassette, requests


def recorded_live(
    server: MockServer, example: str, upstream: str, env: dict[str, str]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run ``example`` against the real API behind the recording proxy: its events and the recording."""
    write_key = f"wk_{example}_live_{uuid.uuid4().hex[:6]}"
    with RecordingProxy(upstream) as proxy:
        run_env = base_env(server, write_key) | {k: v.replace("{proxy}", proxy.url) for k, v in env.items()}
        result = run_script(example, run_env)
        cassette = proxy.cassette(run_env)
    path = ROOT / "artifacts" / "cassettes" / "examples" / f"python-{example}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cassette, indent=2) + "\n")  # kept even when a check below fails
    assert result.returncode == 0, f"{example}:\n{result.stdout}\n{result.stderr}"
    events = events_for(server, write_key, 2)
    for event in events:
        assert not conformance_errors(event), (event["event"], conformance_errors(event))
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

RESPONSES_PROMPT = "Look up order 12345 and summarize its shipping status."
RESPONSES_PRICE = {"input": 1.1, "output": 4.4, "cached": 0.275}  # what main.py registers for o4-mini


def priced(usage: dict[str, int], price: dict[str, float]) -> float:
    cached = usage["cached"] * price.get("cached", price["input"])
    return (
        (usage["input"] - usage["cached"]) * price["input"] + cached + usage["output"] * price["output"]
    ) / 1e6


@pytest.mark.e2e
def test_openai_responses(data_plane):
    """A streamed tool call, previous_response_id, reasoning usage and an incomplete continuation."""
    events, cassette, requests = replayed(data_plane, "openai-responses", "node-openai-responses")
    check_events(events, "openai_responses_example")
    assert_cassette_events(events, cassette, "openai")
    facts = provider_facts(cassette)
    usage = {k: sum(f["usage"][k] for f in facts) for k in facts[0]["usage"]}
    final = cassette["interactions"][-1]["response"]["body"]
    assert_ai_events(
        events,
        {
            "identity": IDENTITY,
            "status": "success",
            "provider": "openai",
            "model": final["model"],
            "finish_reason": "length",  # the continuation stopped at max_output_tokens
            "llm_call_count": 2,
            "usage": usage,
            "cost_usd": priced(usage, RESPONSES_PRICE),
            "tools": {"lookup_order": 1},
            "prompt": RESPONSES_PROMPT,
            "response": final["output_text"],
        },
    )
    assert events[1]["properties"]["outcome"] == "answered"
    first, second = (r for r in requests if r["_path"] == "/v1/responses")
    assert first["stream"] is True and first["reasoning"] == {"effort": "medium"}
    assert [t["name"] for t in first["tools"]] == ["lookup_order"]
    started = cassette["interactions"][0]["response"]["events"][-1]["payload"]["response"]
    call = started["output"][0]
    assert second["previous_response_id"] == started["id"]
    assert second["max_output_tokens"] == 16
    assert [(i["type"], i["call_id"]) for i in second["input"]] == [("function_call_output", call["call_id"])]


@pytest.mark.live
def test_openai_responses_live(data_plane):
    env = require_env("OPENAI_API_KEY") | {"OPENAI_BASE_URL": "{proxy}/v1"}
    events, cassette = recorded_live(data_plane, "openai-responses", "https://api.openai.com", env)
    check_events(events, "openai_responses_example")
    assert_cassette_events(events, cassette, "openai")


# ---------------------------------------------------------------- Azure OpenAI

AZURE_PRICE = {"input": 0.15, "output": 0.6, "cached": 0.075}  # what main.py registers for gpt-4o-mini


@pytest.mark.e2e
def test_azure_openai(data_plane):
    """The real AzureOpenAI client: deployment routing, streamed usage, the deployment's mapped price."""
    env = AZURE | {"AZURE_OPENAI_BASE_URL": f"{data_plane.url}/openai"}
    events, cassette, requests = replayed(data_plane, "azure-openai", "node-azure-openai", env)
    check_events(events, "azure_openai_example")
    (fact,) = provider_facts(cassette)
    assert fact["model"] == DEPLOYMENT  # Azure's leading prompt-filter chunk has an empty model
    assert_ai_events(
        events,
        {
            "identity": IDENTITY,
            "status": "success",
            "provider": "azure.ai.openai",
            "model": DEPLOYMENT,  # events keep the deployment; only the price uses the mapped model
            "finish_reason": fact["finish_reason"],
            "llm_call_count": 1,
            "usage": fact["usage"],
            "cost_usd": priced(fact["usage"], AZURE_PRICE),
            "tools": {},
            "prompt": "How long does standard shipping usually take?",
            "response": "Standard shipping usually takes 3 to 5 business days.",
        },
    )
    answer = events[1]["properties"]
    assert answer["outcome"] == "answered" and "time_to_first_token_ms" in answer
    assert [r["provider"] for r in answer["usage_breakdown"]] == ["azure.ai.openai"]
    (request,) = requests
    assert request["_path"] == f"/openai/deployments/{DEPLOYMENT}/chat/completions"
    assert request["model"] == DEPLOYMENT and request["stream"] is True
    assert request["stream_options"] == {"include_usage": True}
    assert request["_headers"]["api-key"] == AZURE["AZURE_OPENAI_API_KEY"]


@pytest.mark.live
def test_azure_openai_live(data_plane):
    live = require_env(*AZURE_LIVE_ENV)
    env = {k: v for k, v in live.items() if k != "AZURE_OPENAI_ENDPOINT"}
    env |= {"AZURE_OPENAI_BASE_URL": "{proxy}/openai"}
    for name in ("AZURE_OPENAI_MODEL", "OPENAI_API_VERSION"):
        if os.environ.get(name):
            env[name] = os.environ[name]
    events, cassette = recorded_live(data_plane, "azure-openai", live["AZURE_OPENAI_ENDPOINT"], env)
    check_events(events, "azure_openai_example")
    assert_cassette_events(events, cassette, "azure.ai.openai")


# ---------------------------------------------------------------- OpenAI SDK retry

RETRY_PRICE = {"input": 0.4, "output": 1.6}  # what main.py registers for gpt-4.1-mini


@pytest.mark.e2e
def test_openai_retry(data_plane):
    """The SDK's 429-then-success is one logical call: counted once and priced once."""
    events, cassette, requests = replayed(data_plane, "openai-retry", "node-openai-retry")
    check_events(events, "openai_retry_example")
    (fact,) = provider_facts(cassette)  # the retried 429 attempt is no call of its own
    assert [i["response"]["status"] for i in cassette["interactions"]] == [429, 200]
    assert_ai_events(
        events,
        {
            "identity": IDENTITY,
            "status": "success",
            "provider": "openai",
            "model": fact["model"],
            "finish_reason": fact["finish_reason"],
            "llm_call_count": 1,
            "usage": fact["usage"],
            "cost_usd": priced(fact["usage"], RETRY_PRICE),
            "tools": {},
            "prompt": "How long does standard shipping usually take?",
            "response": "Standard shipping usually takes 3 to 5 business days.",
        },
    )
    assert events[1]["properties"]["outcome"] == "answered"
    assert "error_type" not in events[1]["properties"]
    # Two transport attempts with the same request.
    assert [(r["_path"], r["model"]) for r in requests] == [("/v1/chat/completions", "gpt-4.1-mini")] * 2


@pytest.mark.live
def test_openai_retry_live(data_plane):
    """Live, the API rarely throttles: the answer is still one call, checked against the recording."""
    env = require_env("OPENAI_API_KEY") | {"OPENAI_BASE_URL": "{proxy}/v1"}
    events, cassette = recorded_live(data_plane, "openai-retry", "https://api.openai.com", env)
    check_events(events, "openai_retry_example")
    assert_cassette_events(events, cassette, "openai")
    assert events[1]["properties"]["llm_call_count"] == 1
