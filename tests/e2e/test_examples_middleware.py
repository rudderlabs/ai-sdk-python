"""The Django and Flask middleware examples: a real dev server, identity from the browser SDK's cookies.

``-m e2e`` starts each example's server against the mock LLM server and data plane and posts one chat
request carrying the RudderStack JavaScript SDK (v3) cookies; the events must carry that identity.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from test_examples import (
    CHAT_ANONYMOUS_ID,
    CHAT_SESSION_ID,
    EXAMPLES,
    TIMEOUT,
    assert_valid,
    events_for,
    example_env,
    free_port,
    js_sdk_cookie,
)

from mock_server import RATE_LIMITED, MockServer

BROWSER_USER_ID = "browser_user_7"
COOKIES = "; ".join(
    [
        "theme=dark",  # unrelated cookies are ignored
        js_sdk_cookie("rl_anonymous_id", CHAT_ANONYMOUS_ID),
        js_sdk_cookie("rl_session", {"id": CHAT_SESSION_ID, "expiresAt": 4102444800000, "autoTrack": True}),
        js_sdk_cookie("rl_user_id", BROWSER_USER_ID),
    ]
)
QUESTION = "Where is my refund for order 7?"


@pytest.fixture(scope="module")
def data_plane() -> Iterator[MockServer]:
    with MockServer() as server:
        yield server


def post_chat(
    server: MockServer, example: str, model: str | None = None
) -> tuple[httpx.Response, list[dict[str, Any]]]:
    """Start ``example``'s server, post one chat request with the cookies, and collect its events."""
    write_key = f"wk_{example}_{uuid.uuid4().hex[:6]}"
    port = free_port()
    env = example_env(server, write_key, False, "OPENAI", model=model) | {"PORT": str(port)}
    proc = subprocess.Popen(
        [sys.executable, "main.py"],
        cwd=EXAMPLES / example,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.monotonic() + 120  # imports are slow on a busy runner
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                assert proc.poll() is None and time.monotonic() < deadline, f"{example} did not start"
                time.sleep(0.2)
        reply = httpx.post(
            f"http://127.0.0.1:{port}/api/chat",
            json={"message": QUESTION},
            headers={"cookie": COOKIES},
            timeout=TIMEOUT,
        )
        events = events_for(server, write_key, 2)
    finally:
        proc.terminate()
        output = proc.communicate(timeout=60)[0]
    assert [e["event"] for e in events] == ["ai_user_prompt_created", "ai_response_received"], output
    return reply, events


def assert_cookie_identity(events: list[dict[str, Any]]) -> None:
    assert_valid(events, "openai")
    for event in events:
        assert event["anonymousId"] == CHAT_ANONYMOUS_ID
        assert event["userId"] == BROWSER_USER_ID  # rl_user_id: the fallback when the app passes none
        assert event["context"]["sessionId"] == CHAT_SESSION_ID


@pytest.mark.e2e
@pytest.mark.parametrize(
    ("example", "feature"), [("django-middleware", "django_chat"), ("flask-middleware", "flask_chat")]
)
def test_middleware_example(data_plane, example, feature):
    reply, events = post_chat(data_plane, example)
    assert reply.status_code == 200, reply.text
    assert_cookie_identity(events)
    prompt, answer = (e["properties"] for e in events)
    assert (prompt["feature"], prompt["prompt_text"]) == (feature, QUESTION)
    assert reply.json() == {"answer": answer["response_text"], "interaction_id": answer["interaction_id"]}
    assert (answer["response_status"], answer["primary_provider"], answer["llm_call_count"]) == (
        "success",
        "openai",
        1,
    )
    assert answer["total_cost_usd"] > 0  # the price main.py registers


@pytest.mark.e2e
@pytest.mark.parametrize("example", ["django-middleware", "flask-middleware"])
def test_middleware_example_provider_error(data_plane, example):
    """A 429: the view answers 502, and the error event still carries the cookie identity."""
    reply, events = post_chat(data_plane, example, model=RATE_LIMITED)
    assert reply.status_code == 502
    assert reply.json() == {"error": "AI request failed: RateLimitError"}
    assert_cookie_identity(events)
    answer = events[1]["properties"]
    assert (answer["response_status"], answer["error_type"]) == ("error", "rate_limit")
