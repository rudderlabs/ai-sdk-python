"""Runtime-shape examples: cookieless bots, failed streams and a serverless handler.

``-m e2e`` replays each example's cassette (spec/fixtures/cassettes/examples/python-<example>.json)
through the mock LLM server; ``-m live`` runs the example against the Anthropic API behind the
recording proxy and checks the events against that recording. Expected values always come from
the cassette, never from what the SDK emitted.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import uuid
from collections.abc import Callable, Iterator
from types import ModuleType
from typing import Any

import pytest
from test_examples import EXAMPLES, ROOT, events_for, example_env, run_script

from assert_events import IDENTITY, assert_ai_events
from cassettes import RecordingProxy, expected_interactions, provider_facts, read_cassette, replay_cassette
from conftest import conformance_errors
from mock_server import UNAUTHORIZED, MockServer

ANTHROPIC = "https://api.anthropic.com"
# The python-*.json cassettes the tests below replay.
RUNTIME_CASSETTES = {
    "python-cookieless-bot",
    "python-streaming-failures",
    "python-streaming-failures-provider-error",
}


@pytest.fixture(scope="module")
def data_plane() -> Iterator[MockServer]:
    with MockServer() as server:
        yield server


def example_module(example: str, module: str) -> ModuleType:
    """A helper module of an example (not its main.py, which configures the SDK on import)."""
    spec = importlib.util.spec_from_file_location(f"{example}_{module}", EXAMPLES / example / f"{module}.py")
    assert spec and spec.loader
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def tool_counts(names: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1
    return counts


def assert_conform(events: list[dict[str, Any]]) -> None:
    for event in events:
        assert not conformance_errors(event), (event["event"], conformance_errors(event))


def replayed(
    server: MockServer,
    example: str,
    cassette_name: str,
    *args: str,
    code: int = 0,
    expected_events: int = 1,
    env: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run ``example`` against its replayed cassette; its events and the cassette."""
    cassette = read_cassette(f"examples/{cassette_name}.json")
    write_key = f"wk_{example}_{uuid.uuid4().hex[:6]}"
    replay_cassette(server, cassette)
    try:
        result = run_script(example, example_env(server, write_key, False, "ANTHROPIC") | (env or {}), *args)
        assert result.returncode == code, f"{example} {args}:\n{result.stdout}\n{result.stderr}"
        assert server.unserved == 0, "every replayed reply is served"
        events = events_for(server, write_key, expected_events)
    finally:
        server.reset()  # drop unserved replies
    assert_conform(events)
    return events, cassette


def recorded_live(
    server: MockServer,
    example: str,
    save_as: str,
    *args: str,
    code: int = 0,
    expected_events: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run ``example`` against the Anthropic API behind the recording proxy; its events and the recording."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(summary, "a", encoding="utf-8") as out:
                out.write(f"- {example} skipped: no key (ANTHROPIC_API_KEY)\n")
        pytest.skip("ANTHROPIC_API_KEY not set")
    write_key = f"wk_{example}_live_{uuid.uuid4().hex[:6]}"
    with RecordingProxy(ANTHROPIC) as proxy:
        env = example_env(server, write_key, False, "ANTHROPIC") | {
            "ANTHROPIC_API_KEY": key,
            "ANTHROPIC_BASE_URL": proxy.url,
        }
        if os.environ.get("ANTHROPIC_MODEL"):
            env["ANTHROPIC_MODEL"] = os.environ["ANTHROPIC_MODEL"]
        result = run_script(example, env, *args)
        cassette = proxy.cassette(env)
    path = ROOT / "artifacts" / "cassettes" / "examples" / f"{save_as}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cassette, indent=2) + "\n")  # kept even when a check below fails
    assert result.returncode == code, f"{example} {args}:\n{result.stdout}\n{result.stderr}"
    events = events_for(server, write_key, expected_events)
    assert_conform(events)
    return events, cassette


# ---------------------------------------------------------------- streaming failures

STOP_RULE: Callable[[], Callable[[Any], bool]] = example_module("streaming-failures", "stop_rule").stop_rule


def seen_by_sdk(cassette: dict[str, Any]) -> dict[str, Any]:
    """The stream as the SDK saw it: a user abort ends it at the event the user stopped on."""
    first, *rest = cassette["interactions"]
    events = first["response"].get("events")
    if not events or provider_facts(cassette)[0]["status"] == "error":
        return cassette
    stops_here = STOP_RULE()
    cut = next(i for i, event in enumerate(events) if stops_here(event["payload"]))
    response = first["response"] | {"events": events[: cut + 1]}
    return cassette | {"interactions": [first | {"response": response}, *rest]}


def check_streaming_failure(events: list[dict[str, Any]], cassette: dict[str, Any]) -> None:
    assert [e["event"] for e in events] == ["ai_user_prompt_created", "ai_response_received"]
    (fact,) = provider_facts(seen_by_sdk(cassette))
    failed = fact["status"] == "error"
    assert_ai_events(
        events,
        {
            "identity": IDENTITY,
            "status": "error" if failed else "cancelled",
            "provider": "anthropic",
            "model": fact["model"],
            "finish_reason": fact["finish_reason"],
            "llm_call_count": 1,
            "usage": fact["usage"],
            "cost_usd": None,  # partial usage is never priced
            "tools": tool_counts(fact["tools"]),
        },
    )
    error_type = events[-1]["properties"].get("error_type")
    if failed:
        assert isinstance(error_type, str) and error_type != "cancelled", error_type
    else:
        assert error_type == "cancelled"
    assert fact["usage"]["input"] > 0, "the failure happened after the model started answering"


@pytest.mark.e2e
@pytest.mark.parametrize(
    ("scenario", "name", "code"),
    [
        ("abort", "python-streaming-failures", 0),
        ("provider-error", "python-streaming-failures-provider-error", 1),
    ],
)
def test_streaming_failures(data_plane, scenario, name, code):
    """Tokens and parallel tool calls seen before a user abort or a provider error are kept."""
    events, cassette = replayed(
        data_plane, "streaming-failures", name, scenario, code=code, expected_events=2
    )
    check_streaming_failure(events, cassette)


@pytest.mark.live
def test_streaming_failures_live(data_plane):
    """The user abort only: a provider cannot be made to fail mid-stream on demand."""
    events, cassette = recorded_live(
        data_plane, "streaming-failures", "python-streaming-failures", "abort", expected_events=2
    )
    check_streaming_failure(events, cassette)


# ---------------------------------------------------------------- cookieless bot

BOT_SAMPLE = example_module("cookieless-bot", "sample")
BOT_PRICE = {"input": 1, "output": 5}  # what main.py registers, USD per 1M tokens


def priced(usage: dict[str, int], price: dict[str, float]) -> float:
    """Cost of ``usage`` at input/output prices, rounded like the SDKs (half up, 1e-8)."""
    cost = (usage["input"] * price["input"] + usage["output"] * price["output"]) / 1e6
    return math.floor(cost * 1e8 + 0.5) / 1e8


def check_cookieless_bot(events: list[dict[str, Any]], cassette: dict[str, Any]) -> None:
    assert [e["event"] for e in events] == [
        "ai_user_prompt_created",
        "ai_response_received",
        "ai_response_received",
    ]
    responses = [e for e in events if e["event"] == "ai_response_received"]
    expected = expected_interactions(provider_facts(cassette), responses)
    slack = BOT_SAMPLE.slack_identity(BOT_SAMPLE.SLACK_MENTION)
    digest = BOT_SAMPLE.digest_identity(BOT_SAMPLE.DIGEST["workspace"], BOT_SAMPLE.DIGEST["date"])
    scopes = [
        ({"user_id": slack["user_id"]}, slack),
        ({"anonymous_id": digest["anonymous_id"]}, digest),
    ]
    for response, values, (identity, scope) in zip(responses, expected, scopes, strict=True):
        group = [
            e for e in events if e["properties"]["interaction_id"] == response["properties"]["interaction_id"]
        ]
        assert_ai_events(
            group,
            values
            | {
                "identity": identity,
                "conversation_id": scope["conversation_id"],
                "provider": "anthropic",
                "cost_usd": priced(values["usage"], BOT_PRICE),
            },
        )
        # The other ID stays unset (analytics-python sends it as null).
        unset = "anonymousId" if "user_id" in identity else "userId"
        assert all(e.get(unset) is None for e in group), group
    # The shared fallback never appears: every event carries the identity its handler set.
    assert not [e for e in events if e.get("anonymousId") == "ai_system"]
    slack_answer, digest_answer = (r["properties"] for r in responses)
    assert (slack_answer["trigger"], slack_answer["trigger_source"], slack_answer["account_id"]) == (
        "user",
        "slack",
        slack["account_id"],
    )
    assert (
        digest_answer["trigger"],
        digest_answer["trigger_source"],
        digest_answer["account_id"],
        digest_answer["task_name"],
    ) == ("system", "schedule", digest["account_id"], "daily-digest")


@pytest.mark.e2e
def test_cookieless_bot(data_plane):
    """The Slack user and the per-workspace cron identity stay apart from ai_system."""
    events, cassette = replayed(data_plane, "cookieless-bot", "python-cookieless-bot", expected_events=3)
    check_cookieless_bot(events, cassette)


@pytest.mark.live
def test_cookieless_bot_live(data_plane):
    events, cassette = recorded_live(data_plane, "cookieless-bot", "python-cookieless-bot", expected_events=3)
    check_cookieless_bot(events, cassette)


# ---------------------------------------------------------------- serverless handler

LAMBDA_EVENTS = ["ai_user_prompt_created", "ai_response_received", "ai_interaction_classified"]
# A synthetic Responses answer shared with the Node.js SDK's lambda-handler example.
LAMBDA_CASSETTE = "node-lambda-handler"


def check_lambda(
    server: MockServer, mode: str, env: dict[str, str] | None = None, model: str | None = None
) -> list[dict[str, Any]]:
    """Run one invocation; every event must be delivered before the process exits (no background wait)."""
    write_key = f"wk_lambda_{mode}_{uuid.uuid4().hex[:6]}"
    run_env = example_env(server, write_key, False, "OPENAI", model=model) | (env or {})
    result = run_script("lambda-handler", run_env, mode)
    assert result.returncode == (1 if model else 0), f"{result.stdout}\n{result.stderr}"
    events = [e for e in server.events if e.get("_write_key") == write_key]  # already flushed
    assert_conform(events)
    assert all(e["userId"] == "user_42" for e in events)
    return events


def check_lambda_answer(events: list[dict[str, Any]], cassette: dict[str, Any]) -> None:
    """The answer field by field against the cassette, then its classification."""
    assert [e["event"] for e in events] == LAMBDA_EVENTS
    (expected,) = expected_interactions(provider_facts(cassette), events[1:2])
    assert_ai_events(events, expected | {"identity": {"user_id": "user_42"}, "provider": "openai"})
    # A server-side handler knows the user only (analytics-python sends anonymousId as null).
    assert all(e.get("anonymousId") is None for e in events), events
    classified = events[2]["properties"]
    assert (classified["intent"], classified["outcome"]) == ("support", "resolved")


@pytest.mark.e2e
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_lambda_handler_flushes_before_returning(data_plane, mode):
    cassette = read_cassette(f"examples/{LAMBDA_CASSETTE}.json")
    replay_cassette(data_plane, cassette)
    try:
        events = check_lambda(data_plane, mode)
        assert data_plane.unserved == 0, "every replayed reply is served"
    finally:
        data_plane.reset()  # drop unserved replies
    check_lambda_answer(events, cassette)


@pytest.mark.e2e
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_lambda_handler_flushes_provider_errors(data_plane, mode):
    events = check_lambda(data_plane, mode, model=UNAUTHORIZED)
    assert [e["event"] for e in events] == LAMBDA_EVENTS[:2]  # a failed answer is not classified
    response = events[1]["properties"]
    assert (response["response_status"], response["error_type"]) == ("error", "auth_error")


@pytest.mark.live
def test_lambda_handler_live(data_plane):
    """Live, through the recording proxy: the events against that recording."""
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(summary, "a", encoding="utf-8") as out:
                out.write("- lambda-handler skipped: no key (OPENAI_API_KEY)\n")
        pytest.skip("OPENAI_API_KEY not set")
    with RecordingProxy("https://api.openai.com") as proxy:
        env = {"OPENAI_API_KEY": key, "OPENAI_BASE_URL": f"{proxy.url}/v1"}
        if os.environ.get("OPENAI_MODEL"):
            env["OPENAI_MODEL"] = os.environ["OPENAI_MODEL"]
        try:
            events = check_lambda(data_plane, "async", env)
        finally:
            cassette = proxy.cassette(env)
            path = ROOT / "artifacts" / "cassettes" / "examples" / "python-lambda-handler.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(cassette, indent=2) + "\n")  # kept even when a check fails
    check_lambda_answer(events, cassette)
