"""Run every example app end to end and validate what reached the data plane."""

from __future__ import annotations

import base64
import json
import os
import pathlib
import subprocess
import sys
import time
import uuid
from typing import Any
from urllib.parse import quote

import httpx
import pytest
from example_support import data_plane as data_plane

from assert_events import assert_cassette_events
from cassettes import CASSETTES, RecordingProxy, read_cassette, replay_cassette
from conftest import conformance_errors
from mock_server import INSUFFICIENT_QUOTA, OVERLOADED, RATE_LIMITED, MockServer
from mock_server import free_port as free_port

ROOT = pathlib.Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
TIMEOUT = 180
ANONYMOUS_ID = "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c"  # the placeholder the examples forward


def example_env(
    server: MockServer, write_key: str, live: bool, needs: str, model: str | None = None
) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        # GOOGLE_*: the google-genai client also reads GOOGLE_API_KEY and GOOGLE_GENAI_USE_VERTEXAI.
        if not k.startswith(
            (
                "OPENAI_",
                "ANTHROPIC_",
                "GEMINI_",
                "GOOGLE_",
                "RUDDERSTACK_",
                "AWS_",
                "BEDROCK_",
                "OPENROUTER_",
                "LITELLM_",
            )
        )
    }
    env |= {
        "RUDDERSTACK_WRITE_KEY": write_key,
        "RUDDERSTACK_DATA_PLANE_URL": server.url,
        "PYTHONUNBUFFERED": "1",
    }
    if live:
        if needs == "LITELLM":
            pytest.skip("runs against the LiteLLM proxy tier (-m litellm)")
        if needs == "BEDROCK":
            missing = [
                n
                for n in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION")
                if not os.environ.get(n)
            ]
            if missing:
                pytest.skip(f"{', '.join(missing)} not set")
            env |= {k: v for k, v in os.environ.items() if k.startswith(("AWS_", "BEDROCK_"))}
        else:
            key = os.environ.get(f"{needs}_API_KEY")
            if not key:
                pytest.skip(f"{needs}_API_KEY not set")
            env[f"{needs}_API_KEY"] = key
            if os.environ.get(f"{needs}_MODEL"):
                env[f"{needs}_MODEL"] = os.environ[f"{needs}_MODEL"]
    else:
        env |= {
            "OPENAI_API_KEY": "sk-mock",
            "OPENAI_BASE_URL": server.openai_base_url,
            "ANTHROPIC_API_KEY": "sk-ant-mock",
            "ANTHROPIC_BASE_URL": server.url,
            "GEMINI_API_KEY": "gemini-mock",
            "GEMINI_BASE_URL": server.url,
            # The real boto3 client against the mock's cassette replay; no local AWS config or profile.
            "AWS_ENDPOINT_URL_BEDROCK_RUNTIME": server.url,
            "AWS_ACCESS_KEY_ID": "mock",
            "AWS_SECRET_ACCESS_KEY": "mock",
            "AWS_REGION": "us-east-1",
            "AWS_CONFIG_FILE": os.devnull,
            "AWS_SHARED_CREDENTIALS_FILE": os.devnull,
            "AWS_MAX_ATTEMPTS": "1",
            "OPENROUTER_API_KEY": "sk-or-mock",
            "OPENROUTER_BASE_URL": server.openai_base_url,
            # LiteLLM's OpenAI provider against the mock: the first model fails, the fallback answers.
            "LITELLM_BASE_URL": server.openai_base_url,
            "LITELLM_API_KEY": "sk-mock",
            "LITELLM_MODEL": f"openai/{OVERLOADED}",
            "LITELLM_FALLBACK_MODEL": "openai/gpt-4o-mini",
        }
    if model:  # e.g. a mock model that always fails
        env["BEDROCK_MODEL_ID" if needs == "BEDROCK" else f"{needs}_MODEL"] = model
    env["LLM_PROVIDER"] = needs.lower()  # examples that support both providers use this one
    # Keep the Claude Code CLI to model calls only, without its own retries.
    env |= {
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_CODE_MAX_RETRIES": "0",
        "DISABLE_AUTOUPDATER": "1",
        "DISABLE_TELEMETRY": "1",
    }
    return env


def events_for(
    server: MockServer, write_key: str, expected: int, timeout: float = 30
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
        assert tag["name"] == "rudderstack-ai" and tag["specVersion"] == "0.4.0"
        # Evaluator scores carry the answer's integration, track_score ones "manual".
        if event["event"] != "ai_interaction_scored":
            assert tag["integration"] == (integration if event["event"] != "ai_user_action" else "manual")
        assert event["context"]["library"]["name"] == "analytics-python"
        # The examples forward both identities and turn content capture on.
        assert event.get("userId") and event.get("anonymousId"), event
        if event["event"] == "ai_user_prompt_created":
            assert event["properties"].get("prompt_text"), event
        if event["event"] == "ai_response_received" and event["properties"]["response_status"] == "success":
            assert event["properties"].get("response_text"), event
    prompts = {e["properties"]["interaction_id"] for e in events if e["event"] == "ai_user_prompt_created"}
    answers = {e["properties"]["interaction_id"] for e in events if e["event"] == "ai_response_received"}
    assert prompts <= answers, "every prompt is joined to an answer by interaction_id"


def run_script(example: str, env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "main.py", *args],
        cwd=EXAMPLES / example,
        env=env,
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
        check=False,
    )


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
    (
        "google-genai-quickstart",
        "GEMINI",
        "google-genai",
        ["ai_user_prompt_created", "ai_response_received"],
    ),
    (
        "bedrock-converse-tools-streaming",
        "BEDROCK",
        "bedrock",
        ["ai_user_prompt_created", "ai_response_received"],
    ),
    ("langchain-agent", "ANTHROPIC", "langchain", ["ai_user_prompt_created", "ai_response_received"]),
    ("langchain-agent", "OPENAI", "langchain", ["ai_user_prompt_created", "ai_response_received"]),
    (
        "claude-agent-sdk-quickstart",
        "ANTHROPIC",
        "claude-agent-sdk",
        ["ai_user_prompt_created", "ai_response_received"],
    ),
    ("openrouter-quickstart", "OPENROUTER", "openai", ["ai_user_prompt_created", "ai_response_received"]),
    ("litellm-quickstart", "LITELLM", "litellm", ["ai_user_prompt_created", "ai_response_received"]),
]
IDS = [f"{s[0]}-{s[1].lower()}" for s in SCRIPTS]
# Cassette name -> example and the provider key it runs with.
CASSETTE_EXAMPLES = {
    "python-openai-quickstart": ("openai-quickstart", "OPENAI"),
    "python-anthropic-quickstart": ("anthropic-quickstart", "ANTHROPIC"),
    "python-langchain-agent-openai": ("langchain-agent", "OPENAI"),
    "python-openrouter-quickstart": ("openrouter-quickstart", "OPENROUTER"),
}
# primary_provider per key when it is not the key's name: a router reports the served model's vendor.
PROVIDERS = {"OPENROUTER": "openai", "LITELLM": "openai"}


def event_names(example: str, needs: str) -> list[str]:
    return next(s[3] for s in SCRIPTS if s[:2] == (example, needs))


# The API path under the upstream's host, so recordings keep the provider's real paths.
BASE_PATHS = {"OPENAI": "/v1", "OPENROUTER": "/api/v1"}


def check_recorded_example(
    server: MockServer,
    example: str,
    needs: str,
    upstream: str,
    env: dict[str, str],
    override: tuple[str, dict[str, Any]] | None = None,
    save_as: str | None = None,
) -> None:
    """Run an example through a recording proxy to ``upstream``; check its events against the recording."""
    write_key = f"wk_{example}_rec_{uuid.uuid4().hex[:6]}"
    with RecordingProxy(upstream, override) as proxy:
        base_url = proxy.url + BASE_PATHS.get(needs, "")
        run_env = example_env(server, write_key, False, needs) | {f"{needs}_BASE_URL": base_url} | env
        result = run_script(example, run_env)
        cassette = proxy.cassette(run_env)
    if save_as:  # written before any check, so a failed run's recording is kept too
        path = ROOT / "artifacts" / "cassettes" / "examples" / f"{save_as}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cassette, indent=2) + "\n")
    assert result.returncode == 0, f"{example} failed:\n{result.stdout}\n{result.stderr}"
    names = event_names(example, needs)
    events = events_for(server, write_key, len(names))
    assert [e["event"] for e in events] == names
    for event in events:
        assert not conformance_errors(event), (event["event"], conformance_errors(event))
    assert_cassette_events(events, cassette, PROVIDERS.get(needs, needs.lower()))


def check_script(
    server: MockServer, example: str, needs: str, integration: str, names: list[str], live: bool
) -> list[dict[str, Any]]:
    write_key = f"wk_{example}_{uuid.uuid4().hex[:6]}"
    result = run_script(example, example_env(server, write_key, live, needs))
    assert result.returncode == 0, f"{example} failed:\n{result.stdout}\n{result.stderr}"
    events = events_for(server, write_key, len(names))
    assert [e["event"] for e in events] == names
    assert_valid(events, integration)
    return events


@pytest.mark.e2e
@pytest.mark.parametrize(("example", "needs", "integration", "names"), SCRIPTS, ids=IDS)
def test_example_script(data_plane, example, needs, integration, names):
    if needs == "LITELLM":
        pytest.importorskip(
            "litellm.main", reason="needs the litellm dependency group (uv sync --group litellm)"
        )
    events = check_script(data_plane, example, needs, integration, names, live=False)
    assert all(e["anonymousId"] == ANONYMOUS_ID for e in events)
    answers = [e["properties"] for e in events if e["event"] == "ai_response_received"]
    assert all(a["response_status"] == "success" for a in answers)
    if example in (
        "anthropic-quickstart",
        "google-genai-quickstart",
        "langchain-agent",
        "claude-agent-sdk-quickstart",
    ):
        assert answers[0]["tool_call_count"] >= 1  # the mock model always uses the tool once
        assert answers[0]["llm_call_count"] >= 2
    if example in ("claude-agent-sdk-quickstart", "anthropic-quickstart", "google-genai-quickstart"):
        assert "total_cost_usd" in answers[0]  # SDK-reported / registered price
    if example == "bedrock-converse-tools-streaming":
        check_bedrock_answer(answers[0])
    if example == "litellm-quickstart":
        check_litellm_fallback(data_plane, answers[0])


def check_litellm_fallback(server: MockServer, answer: dict[str, Any]) -> None:
    """Two requests (the failed model, then the fallback), one call, from the model that served it."""
    assert [r["model"] for r in server.requests[-2:]] == [OVERLOADED, "gpt-4o-mini"]
    assert (answer["llm_call_count"], answer["primary_provider"]) == (1, "openai")
    assert answer["usage_breakdown"][0]["requested_model"] == f"openai/{OVERLOADED}"


def check_bedrock_answer(answer: dict[str, Any]) -> None:
    """Field by field against spec/fixtures/cassettes/bedrock-converse.json (price 3/15/0.3/3.75)."""
    # call 1: 412 + 1024 written = 1436 in, 54 out; call 2: 96 + 1024 read = 1120 in, 18 out.
    assert answer["llm_call_count"] == 2 and answer["tool_call_count"] == 1
    assert [(t["tool_name"], t["call_count"]) for t in answer["tool_breakdown"]] == [("get_weather", 1)]
    assert answer["primary_provider"] == "aws.bedrock"
    assert answer["primary_model"] == "claude-sonnet-4-5"
    assert answer["finish_reason"] == "stop"
    assert answer["total_input_tokens"] == 2556 and answer["total_output_tokens"] == 72
    assert answer["total_cached_input_tokens"] == 1024 and answer["total_tokens"] == 2628
    assert answer["total_cost_usd"] == 0.0067512  # 0.005886 + 0.0008652


@pytest.mark.e2e
def test_google_genai_example_matches_the_cassette(data_plane):
    """Every field against spec/fixtures/cassettes/google-genai.json (recorded from the real API)."""
    data_plane.reset()  # replay the cassette from its first interaction
    write_key = f"wk_google_{uuid.uuid4().hex[:6]}"
    result = run_script("google-genai-quickstart", example_env(data_plane, write_key, False, "GEMINI"))
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    # google-genai 3.x calls v1, earlier releases v1beta.
    assert [r["_path"].split("/", 2)[2] for r in data_plane.requests] == [
        "models/gemini-3.5-flash-lite:generateContent",
        "models/gemini-3.5-flash-lite:streamGenerateContent",
    ]
    events = events_for(data_plane, write_key, 2)
    assert [e["event"] for e in events] == ["ai_user_prompt_created", "ai_response_received"]
    assert_valid(events, "google-genai")
    p = events[1]["properties"]
    # Cassette: call 1 = 55 prompt, 16 candidates; call 2 = 99 prompt, 16 candidates. No thinking tokens.
    assert (p["response_status"], p["primary_provider"], p["primary_model"]) == (
        "success",
        "gcp.gemini",
        "gemini-3.5-flash-lite",
    )
    assert (p["finish_reason"], p["llm_call_count"], p["tool_call_count"]) == ("stop", 2, 1)
    assert (p["total_input_tokens"], p["total_output_tokens"], p["total_tokens"]) == (154, 32, 186)
    assert p["total_cached_input_tokens"] == 0
    assert "total_reasoning_tokens" not in p
    assert p["usage_breakdown"] == [
        {
            "provider": "gcp.gemini",
            "model": "gemini-3.5-flash-lite",
            "call_count": 2,
            "input_tokens": 154,
            "output_tokens": 32,
            "total_tokens": 186,
            "cached_input_tokens": 0,
            "cache_write_tokens": 0,
            "error_count": 0,
            "cost_usd": pytest.approx((154 * 0.3 + 32 * 2.5) / 1e6),
            "cost_source": "registered",
        }
    ]
    # Gemini 3 models send a function call id, so the function response is tied to its call.
    assert p["tool_breakdown"] == [{"tool_name": "get_weather", "call_count": 1, "error_count": 0}]
    assert p["response_text"] == "The weather in Paris is sunny with a temperature of 20°C."
    assert "time_to_first_token_ms" in p
    assert p["total_cost_usd"] == pytest.approx((154 * 0.3 + 32 * 2.5) / 1e6)


def test_every_python_cassette_has_an_example():
    from test_examples_agents import AGENT_CASSETTES
    from test_examples_runtime import RUNTIME_CASSETTES

    stems = {p.stem for p in (CASSETTES / "examples").glob("python-*.json")}
    assert stems == set(CASSETTE_EXAMPLES) | AGENT_CASSETTES | RUNTIME_CASSETTES


@pytest.mark.e2e
@pytest.mark.parametrize("name", CASSETTE_EXAMPLES)
def test_example_cassette(data_plane, name):
    """The example against its cassette, replayed by the mock LLM server."""
    example, needs = CASSETTE_EXAMPLES[name]
    cassette = read_cassette(f"examples/{name}.json")
    write_key = f"wk_{example}_cassette_{uuid.uuid4().hex[:6]}"
    names = event_names(example, needs)
    replay_cassette(data_plane, cassette)
    try:
        result = run_script(example, example_env(data_plane, write_key, False, needs))
        assert result.returncode == 0, f"{example} failed:\n{result.stdout}\n{result.stderr}"
        assert data_plane.unserved == 0, "every replayed reply is served"
        events = events_for(data_plane, write_key, len(names))
    finally:
        data_plane.reset()  # drop unserved replies
    assert [e["event"] for e in events] == names
    assert_valid(events, events[0]["context"]["wrapperLibrary"]["integration"])
    assert_cassette_events(events, cassette, PROVIDERS.get(needs, needs.lower()))
    if name == "python-openrouter-quickstart":  # OpenRouter's own usage.cost (0) wins over the price
        assert events[1]["properties"]["total_cost_usd"] == 0


@pytest.mark.e2e
@pytest.mark.parametrize(("example", "needs", "integration", "names"), SCRIPTS, ids=IDS)
def test_example_script_provider_error(data_plane, example, needs, integration, names):
    """A provider 429 ends the run with exit code 1 and one line, after the error event is delivered."""
    if needs == "LITELLM":
        pytest.skip("the failing model falls back: no error reaches the app")
    model = INSUFFICIENT_QUOTA if needs == "OPENAI" else RATE_LIMITED
    write_key = f"wk_{example}_err_{uuid.uuid4().hex[:6]}"
    result = run_script(example, example_env(data_plane, write_key, False, needs, model=model))
    assert result.returncode == 1, f"{example}:\n{result.stdout}\n{result.stderr}"
    assert "Traceback" not in result.stderr
    assert "request failed:" in result.stderr.strip().splitlines()[-1], (
        result.stderr
    )  # one line from the example
    events = events_for(data_plane, write_key, 2)
    assert [e["event"] for e in events] == ["ai_user_prompt_created", "ai_response_received"]
    assert_valid(events, integration)
    answer = events[1]["properties"]
    assert answer["response_status"] == "error"
    assert answer["error_type"] == "rate_limit"  # every 429, insufficient_quota included


LIVE_SCRIPTS = [s for s in SCRIPTS if s[:2] not in CASSETTE_EXAMPLES.values()]


@pytest.mark.live
@pytest.mark.parametrize(
    ("example", "needs", "integration", "names"),
    LIVE_SCRIPTS,
    ids=[f"{s[0]}-{s[1].lower()}" for s in LIVE_SCRIPTS],
)
def test_example_script_live(data_plane, example, needs, integration, names):
    check_script(data_plane, example, needs, integration, names, live=True)


LIVE_UPSTREAMS = {
    "OPENAI": "https://api.openai.com",
    "ANTHROPIC": "https://api.anthropic.com",
    "OPENROUTER": "https://openrouter.ai",
}


@pytest.mark.live
@pytest.mark.parametrize("name", CASSETTE_EXAMPLES)
def test_example_recorded_live(data_plane, name):
    """The example against the live API, recorded to artifacts/cassettes/examples/<name>.json."""
    example, needs = CASSETTE_EXAMPLES[name]
    key = os.environ.get(f"{needs}_API_KEY")
    if not key:
        if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(summary, "a", encoding="utf-8") as out:
                out.write(f"- {example} skipped: no key ({needs}_API_KEY)\n")
        pytest.skip(f"{needs}_API_KEY not set")
    env = {f"{needs}_API_KEY": key}
    if os.environ.get(f"{needs}_MODEL"):
        env[f"{needs}_MODEL"] = os.environ[f"{needs}_MODEL"]
    check_recorded_example(data_plane, example, needs, LIVE_UPSTREAMS[needs], env, save_as=name)


# examples/openai-agents replays the cassettes in CASSETTES, shared with the Node.js SDK.
AGENT_ROUTES = {
    "openai.responses": ("responses", "/v1/responses"),
    "openai.chat": ("chat", "/v1/chat/completions"),
}


def measured(actual: Any, expected: Any) -> bool:
    """Equality where a cassette's ``"<number>"`` matches any number."""
    if expected == "<number>":
        return isinstance(actual, int | float) and not isinstance(actual, bool)
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(measured(actual[k], v) for k, v in expected.items())
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(measured(a, e) for a, e in zip(actual, expected, strict=True))
        )
    return bool(actual == expected)


@pytest.mark.e2e
@pytest.mark.parametrize(("mode", "api"), [("responses", "responses"), ("chat", "chat_completions")])
def test_openai_agents_cassette(data_plane, mode, api):
    """The triage handoff, specialist calls and tools as one interaction, field by field."""
    cassette = json.loads((CASSETTES / f"openai-agents-triage-{mode}.json").read_text())
    route, path = AGENT_ROUTES[cassette["route"]]
    data_plane.reset()
    data_plane.script(route, *(dict(reply) for reply in cassette["replies"]))
    write_key = f"wk_openai_agents_{uuid.uuid4().hex[:6]}"
    env = example_env(data_plane, write_key, False, "OPENAI") | {"OPENAI_AGENTS_API": api}
    result = run_script("openai-agents", env)
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    events = events_for(data_plane, write_key, 2)
    assert [e["event"] for e in events] == ["ai_user_prompt_created", "ai_response_received"]
    assert_valid(events, "openai-agents")
    prompt, response = (e["properties"] for e in events)
    for key, value in cassette["expected"].items():
        assert measured(response.get(key), value), (key, response.get(key), value)
    # The session ID is the conversation, on both events.
    assert isinstance(response["conversation_id"], str)
    assert prompt["conversation_id"] == response["conversation_id"]
    assert (prompt["feature"], prompt["prompt_text"]) == ("support_agent", "Where is order 1234?")
    assert [e["userId"] for e in events] == ["user_42", "user_42"]
    # Every scripted reply was requested, through the selected API.
    assert [r["_path"] for r in data_plane.requests] == [path] * len(cassette["replies"])


@pytest.mark.live
def test_openai_agents_live(data_plane):
    write_key = f"wk_openai_agents_live_{uuid.uuid4().hex[:6]}"
    result = run_script("openai-agents", example_env(data_plane, write_key, True, "OPENAI"))
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    events = events_for(data_plane, write_key, 2)
    assert [e["event"] for e in events] == ["ai_user_prompt_created", "ai_response_received"]
    assert_valid(events, "openai-agents")
    answer = events[1]["properties"]
    assert answer["response_status"] == "success" and answer["llm_call_count"] >= 2
    assert {row["agent_name"] for row in answer["usage_breakdown"]} >= {"triage"}


def check_background_agent(server: MockServer, live: bool, model: str | None = None) -> list[dict[str, Any]]:
    write_key = f"wk_background_{uuid.uuid4().hex[:6]}"
    result = run_script("background-agent", example_env(server, write_key, live, "ANTHROPIC", model=model))
    assert result.returncode == (1 if model else 0), f"{result.stdout}\n{result.stderr}"
    events = events_for(server, write_key, 2)
    assert [e["event"] for e in events] == ["ai_response_received"] * 2
    child, run = (e["properties"] for e in events)
    for event in events:
        assert not conformance_errors(event), (event["event"], conformance_errors(event))
        assert event["context"]["wrapperLibrary"]["specVersion"] == "0.4.0"
        # The actor of a background run is the system; the human it works for is on_behalf_of.
        assert event.get("userId") is None and event["anonymousId"] == "ai_system"
        p = event["properties"]
        assert p["trigger"] == "system"
        assert (p["account_id"], p["on_behalf_of"]) == ("acme-workspace", "user_42")
    assert (run["task_name"], run["trigger_source"]) == ("alert-triage", "schedule")
    assert "parent_interaction_id" not in run
    assert child["task_name"] == "alert-summary" and child["trigger_source"] == "agent"
    assert child["parent_interaction_id"] == run["interaction_id"]
    assert child["conversation_id"] == run["conversation_id"]
    return events


@pytest.mark.e2e
def test_background_agent(data_plane):
    events = check_background_agent(data_plane, live=False)
    assert [e["context"]["wrapperLibrary"]["integration"] for e in events] == ["anthropic"] * 2
    child, run = (e["properties"] for e in events)
    assert child["response_status"] == run["response_status"] == "success"
    assert child["response_text"] and run["response_text"] and run["outcome"] == "resolved"
    assert run["llm_call_count"] == 1 and "total_cost_usd" in run


@pytest.mark.e2e
def test_background_agent_provider_error(data_plane):
    """A 429 in the sub-task fails both runs; both error events are flushed before the exit."""
    events = check_background_agent(data_plane, live=False, model=RATE_LIMITED)
    assert all(e["properties"]["response_status"] == "error" for e in events)
    assert all(e["properties"]["error_type"] == "rate_limit" for e in events)


@pytest.mark.live
def test_background_agent_live(data_plane):
    check_background_agent(data_plane, live=True)


def check_scores_evaluator(server: MockServer, live: bool) -> None:
    """Two evaluator scores and one human score, all on the answer's interaction."""
    write_key = f"wk_scores_{uuid.uuid4().hex[:6]}"
    result = run_script("scores-evaluator", example_env(server, write_key, live, "OPENAI"))
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    events = events_for(server, write_key, 5)
    assert sorted(e["event"] for e in events) == sorted(
        ["ai_user_prompt_created", "ai_response_received"] + ["ai_interaction_scored"] * 3
    )  # the judge's own model call is never tracked
    assert_valid(events, "openai")
    [answer] = [e["properties"] for e in events if e["event"] == "ai_response_received"]
    scores = sorted(
        (e["properties"] for e in events if e["event"] == "ai_interaction_scored"),
        key=lambda s: s["evaluation_name"],
    )
    for score in scores:
        assert (score["interaction_id"], score["conversation_id"]) == (
            answer["interaction_id"],
            answer["conversation_id"],
        )
    review, concise, helpfulness = scores
    assert (review["evaluation_name"], review["evaluator"], review["score_value"]) == (
        "agent_review",
        "human",
        4,
    )
    assert review["explanation"] == "Correct, but could link the shipping policy."
    assert (concise["evaluation_name"], concise["evaluator"]) == ("concise", "code")
    assert concise["score_value"] == len(answer["response_text"])
    assert (helpfulness["evaluation_name"], helpfulness["evaluator"]) == ("helpfulness", "model")
    assert helpfulness["score_label"] in ("helpful", "unhelpful")
    if not live:
        assert concise["score_label"] == "pass" and helpfulness["score_label"] == "helpful"


@pytest.mark.e2e
def test_scores_evaluator(data_plane):
    check_scores_evaluator(data_plane, live=False)


@pytest.mark.e2e
def test_scores_evaluator_provider_error(data_plane):
    """A failed answer gets no evaluator score, and the script exits with one line."""
    write_key = f"wk_scores_err_{uuid.uuid4().hex[:6]}"
    env = example_env(data_plane, write_key, False, "OPENAI", model=INSUFFICIENT_QUOTA)
    result = run_script("scores-evaluator", env)
    assert result.returncode == 1 and "request failed:" in result.stderr.strip().splitlines()[-1]
    events = events_for(data_plane, write_key, 2)
    assert [e["event"] for e in events] == ["ai_user_prompt_created", "ai_response_received"]
    assert_valid(events, "openai")
    assert events[1]["properties"]["error_type"] == "rate_limit"


@pytest.mark.live
def test_scores_evaluator_live(data_plane):
    check_scores_evaluator(data_plane, live=True)


def check_cost_estimation(server: MockServer, live: bool, model: str | None = None) -> dict[str, Any]:
    """The answer's total_cost_usd comes from the registered price and equals the printed estimate."""
    write_key = f"wk_cost_{uuid.uuid4().hex[:6]}"
    result = run_script("cost-estimation", example_env(server, write_key, live, "OPENAI", model=model))
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    events = events_for(server, write_key, 2)
    assert [e["event"] for e in events] == ["ai_user_prompt_created", "ai_response_received"]
    for event in events:  # content capture is off here, unlike the other examples
        assert not conformance_errors(event), (event["event"], conformance_errors(event))
        assert "prompt_text" not in event["properties"] and "response_text" not in event["properties"]
    answer = events[1]["properties"]
    assert answer["response_status"] == "success" and answer["feature"] == "cost_example"
    if answer.get("total_cost_usd") is not None:
        printed = next(line for line in result.stdout.splitlines() if line.startswith("Cost on "))
        assert float(printed.rsplit("$", 1)[1]) == pytest.approx(answer["total_cost_usd"], abs=1e-8)
        assert answer["usage_breakdown"][0]["cost_usd"] == answer["total_cost_usd"]
    return {"answer": answer, "stdout": result.stdout}


@pytest.mark.e2e
def test_cost_estimation(data_plane):
    run = check_cost_estimation(data_plane, live=False)
    answer = run["answer"]
    # gpt-4.1-mini at $0.40 in ($0.10 cached) / $1.60 out per million tokens.
    cached = answer["total_cached_input_tokens"]
    expected = (
        (answer["total_input_tokens"] - cached) * 0.4 + cached * 0.1 + answer["total_output_tokens"] * 1.6
    ) / 1e6
    assert answer["total_cost_usd"] == pytest.approx(expected, abs=1e-8)
    assert answer["total_cost_source"] == answer["usage_breakdown"][0]["cost_source"] == "registered"
    what_if = next(line for line in run["stdout"].splitlines() if line.startswith("Same tokens on gpt-4.1:"))
    assert float(what_if.rsplit("$", 1)[1]) == pytest.approx(answer["total_cost_usd"] * 5, abs=1e-7)


@pytest.mark.e2e
def test_cost_estimation_unpriced_model(data_plane):
    run = check_cost_estimation(data_plane, live=False, model="example-unpriced-model")
    assert "Cost on example-unpriced-model: unpriced" in run["stdout"]
    assert "total_cost_usd" not in run["answer"]
    assert "cost_usd" not in run["answer"]["usage_breakdown"][0]


@pytest.mark.live
def test_cost_estimation_live(data_plane):
    check_cost_estimation(data_plane, live=True)


def js_sdk_cookie(name: str, value: Any) -> str:
    """A cookie as the RudderStack JavaScript SDK (v3) sets it: RS_ENC_v3_ + base64 JSON, URL-encoded."""
    encrypted = "RS_ENC_v3_" + base64.b64encode(json.dumps(value).encode()).decode()
    return f"{name}={quote(encrypted, safe='')}"


CHAT_ANONYMOUS_ID = "b7a1f0e2-5c3d-4e8f-9a6b-1c2d3e4f5a6b"
CHAT_SESSION_ID = 1760342400123
# The page sends a demo user ID; the browser SDK's cookies carry the anonymousId and session.
CHAT_IDENTITY = {
    "x-user-id": "demo_user_1",
    "cookie": "; ".join(
        [
            js_sdk_cookie("rl_anonymous_id", CHAT_ANONYMOUS_ID),
            js_sdk_cookie(
                "rl_session", {"id": CHAT_SESSION_ID, "expiresAt": 4102444800000, "autoTrack": True}
            ),
        ]
    ),
}


class ChatApp:
    """The chat-app example under uvicorn, on a free port."""

    def __init__(
        self, server: MockServer, live: bool, model: str | None = None, env: dict[str, str] | None = None
    ) -> None:
        self.write_key = f"wk_chat_{uuid.uuid4().hex[:6]}"
        self.server = server
        port = free_port()
        self.base = f"http://127.0.0.1:{port}"
        self.proc = subprocess.Popen(
            [sys.executable, "main.py"],
            cwd=EXAMPLES / "chat-app",
            env=example_env(server, self.write_key, live, "ANTHROPIC", model=model)
            | {
                "PORT": str(port),
                "RUDDERSTACK_JS_WRITE_KEY": "js-write-key",
                "RUDDERSTACK_CONFIG_URL": "https://api.example.com",
            }
            | (env or {}),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

    def __enter__(self) -> httpx.Client:
        deadline = time.monotonic() + 120  # imports are slow on a busy runner
        while True:
            try:
                if httpx.get(f"{self.base}/config", timeout=1).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            assert self.proc.poll() is None and time.monotonic() < deadline, "chat-app did not start"
            time.sleep(0.2)
        self.http = httpx.Client(base_url=self.base, timeout=TIMEOUT, headers=CHAT_IDENTITY)
        return self.http

    def __exit__(self, *exc: object) -> None:
        self.http.close()
        self.proc.terminate()
        self.output = self.proc.communicate(timeout=60)[0]

    def events(self, expected: int) -> list[dict[str, Any]]:
        return events_for(self.server, self.write_key, expected)


def exercise_chat_app(
    server: MockServer, live: bool, env: dict[str, str] | None = None, spans: int = 0
) -> list[dict[str, Any]]:
    app = ChatApp(server, live, env=env)
    with app as http:
        # The page gets the JavaScript source's key and the optional control plane URL.
        assert http.get("/config").json() == {
            "writeKey": "js-write-key",
            "dataPlaneUrl": server.url,
            "configUrl": "https://api.example.com",
        }
        assert '<script type="module" src="/app.js">' in http.get("/").text
        first = http.post("/api/chat", json={"message": "Where is my refund for order 7?"})
        assert first.status_code == 200 and first.text
        interaction_id = first.headers["x-interaction-id"]
        conversation_id = first.headers["x-conversation-id"]
        assert uuid.UUID(interaction_id).version == 4
        second = http.post("/api/chat", json={"message": "Thanks!", "conversation_id": conversation_id})
        assert second.status_code == 200 and second.text
        feedback = http.post(
            "/api/feedback",
            json={"interaction_id": interaction_id, "conversation_id": conversation_id, "helpful": True},
        )
        assert feedback.status_code == 204
        events = app.events(5 + spans)
    assert len(events) == 5 + spans, app.output
    return events


@pytest.mark.e2e
def test_chat_app(data_plane):
    events = exercise_chat_app(data_plane, live=False)
    assert [e["event"] for e in events] == [
        "ai_user_prompt_created",
        "ai_response_received",
        "ai_user_prompt_created",
        "ai_response_received",
        "ai_user_action",
    ]
    assert_valid(events, "anthropic")
    # The browser's identity and session, from its JavaScript SDK cookies (the middleware).
    for event in events:
        assert event["userId"] == "demo_user_1" and event["anonymousId"] == CHAT_ANONYMOUS_ID
        assert event["context"]["sessionId"] == CHAT_SESSION_ID
    first, second = events[1]["properties"], events[3]["properties"]
    assert events[0]["properties"]["prompt_text"] == "Where is my refund for order 7?"
    assert first["response_status"] == "success" and "time_to_first_token_ms" in first
    assert "total_cost_usd" in first  # the app registers a price for its model
    assert second["conversation_id"] == first["conversation_id"]
    action = events[4]["properties"]
    assert action["interaction_id"] == first["interaction_id"]
    assert action["action_details"] == {"feedback_type": "thumbs", "feedback_value": True}


@pytest.mark.e2e
def test_chat_app_requires_js_write_key(data_plane):
    if (EXAMPLES / "chat-app" / ".env").exists():
        pytest.skip("a local .env may supply RUDDERSTACK_JS_WRITE_KEY")
    # The page must never get the server write key.
    proc = subprocess.run(
        [sys.executable, "-c", "import app"],
        cwd=EXAMPLES / "chat-app",
        env=example_env(data_plane, "wk_chat_nojs", False, "ANTHROPIC"),
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
        check=False,
    )
    assert proc.returncode != 0 and "RUDDERSTACK_JS_WRITE_KEY" in proc.stderr, proc.stderr


@pytest.mark.e2e
def test_chat_app_provider_error(data_plane):
    app = ChatApp(data_plane, live=False, model=RATE_LIMITED)
    with app as http:
        reply = http.post("/api/chat", json={"message": "Where is my refund for order 7?"})
        assert reply.status_code == 200 and "The model provider failed: RateLimitError" in reply.text
        events = app.events(2)
    assert [e["event"] for e in events] == ["ai_user_prompt_created", "ai_response_received"]
    assert_valid(events, "anthropic")
    assert events[1]["properties"]["response_status"] == "error"
    assert events[1]["properties"]["error_type"] == "rate_limit"


@pytest.mark.live
def test_chat_app_live(data_plane):
    events = exercise_chat_app(data_plane, live=True)
    assert_valid(events, "anthropic")


TRACING = {"RUDDERSTACK_TRACING": "1"}


def check_chat_app_join(events: list[dict[str, Any]], integration: str = "anthropic") -> None:
    """Spans and AI events of each answer share the trace and the interaction."""
    from tracing_support import validate_event  # imports OpenTelemetry

    spans = [e for e in events if e["event"] == "ai_otel_span"]
    product = [e for e in events if e["event"] != "ai_otel_span"]
    assert_valid(product, integration)
    answers = [e["properties"] for e in product if e["event"] == "ai_response_received"]
    assert len(spans) == len(answers) == 2
    for span in spans:
        validate_event(span)
        assert span["context"]["wrapperLibrary"]["integration"] == "tracing"
        assert span["userId"] == "demo_user_1"
        assert span["anonymousId"] == CHAT_ANONYMOUS_ID
    by_interaction = {s["properties"]["interaction_id"]: s["properties"] for s in spans}
    for answer in answers:
        span = by_interaction[answer["interaction_id"]]
        assert answer["trace_id"] == span["trace_id"]
        assert span["conversation_id"] == answer["conversation_id"]


@pytest.mark.e2e
def test_chat_app_with_tracing(data_plane):
    pytest.importorskip("opentelemetry.instrumentation.anthropic", reason="run `uv sync --all-packages`")
    events = exercise_chat_app(data_plane, live=False, env=TRACING, spans=2)
    check_chat_app_join(events)


@pytest.mark.e2e
@pytest.mark.parametrize(
    ("wrap", "integration"), [("0", "tracing"), ("1", "anthropic")], ids=["spans-only", "wrapper-and-spans"]
)
def test_chat_app_with_product_events_from_spans(data_plane, wrap, integration):
    pytest.importorskip("opentelemetry.instrumentation.anthropic", reason="run `uv sync --all-packages`")
    env = TRACING | {"RUDDERSTACK_PRODUCT_EVENTS": "1", "RUDDERSTACK_WRAP_CLIENT": wrap}
    events = exercise_chat_app(data_plane, live=False, env=env, spans=2)
    check_chat_app_join(events, integration)
    for answer in (e["properties"] for e in events if e["event"] == "ai_response_received"):
        assert answer["llm_call_count"] == 1  # with the wrapper too: one call, not two
        assert answer["primary_provider"] == "anthropic"
        assert answer["total_input_tokens"] > 0 and answer["total_output_tokens"] > 0
        assert answer["total_cost_usd"] > 0
        assert answer["finish_reason"]


@pytest.mark.live
def test_chat_app_with_tracing_live(data_plane):
    events = exercise_chat_app(data_plane, live=True, env=TRACING, spans=2)
    check_chat_app_join(events)


@pytest.mark.e2e
def test_approval_loop(data_plane):
    replay_cassette(data_plane, read_cassette("examples/approval-loop.json"))
    write_key = f"wk_approval_{uuid.uuid4().hex[:6]}"
    result = run_script("approval-loop", example_env(data_plane, write_key, False, "ANTHROPIC"))
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    events = events_for(data_plane, write_key, 4)
    assert [e["event"] for e in events] == ["ai_task_started"] + ["ai_response_received"] * 3
    for event in events:
        assert not conformance_errors(event), conformance_errors(event)
        assert event.get("userId") is None and event["anonymousId"] == "ai_system"
        assert event["context"]["wrapperLibrary"]["specVersion"] == "0.4.0"
    segments = [e["properties"] for e in events[1:]]
    assert [s["response_status"] for s in segments] == ["paused", "paused", "success"]
    assert [s["llm_call_count"] for s in segments] == [1, 1, 1]
    assert len({e["properties"]["interaction_id"] for e in events}) == 1
    assert all(s["task_name"] == "refund-approval" and s["trigger_source"] == "queue" for s in segments)
    assert all("pause_count" not in s for s in segments[:2])
    assert segments[-1]["pause_count"] == 2 and segments[-1]["total_paused_ms"] >= 0
