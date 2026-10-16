"""The record-call example: ai_interaction + record_call around a plain HTTP call to Cohere's Chat API.

``-m e2e`` points the example at a local stand-in for ``POST /v2/chat`` (Cohere's documented v2 response
shape) and the mock data plane; the answer must carry the reported tokens and the registered price.
"""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from test_examples import ANONYMOUS_ID, assert_valid, events_for, example_env, run_script
from test_examples_openai_providers import expected_cost, price_of

from mock_server import MockServer

QUESTION = "How long does standard shipping usually take?"
REPLY = {
    "id": "c14c80c3-18eb-4519-9460-6c92edd8cfb4",
    "finish_reason": "COMPLETE",
    "message": {
        "role": "assistant",
        "content": [{"type": "text", "text": "Standard shipping usually takes 3-5 business days."}],
    },
    "usage": {
        "billed_units": {"input_tokens": 9, "output_tokens": 14},
        "tokens": {"input_tokens": 215, "output_tokens": 14},
    },
}


class Cohere:
    """A local ``POST /v2/chat``: answers ``REPLY`` (or ``status``) and keeps each request."""

    def __init__(self, status: int = 200) -> None:
        self.requests: list[dict[str, Any]] = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                owner.requests.append({"path": self.path, "auth": self.headers["authorization"], **body})
                payload = json.dumps(REPLY if status == 200 else {"message": "too many requests"}).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def __enter__(self) -> Cohere:
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture(scope="module")
def data_plane() -> Iterator[MockServer]:
    with MockServer() as server:
        yield server


def run(server: MockServer, cohere: Cohere, returncode: int) -> list[dict[str, Any]]:
    write_key = f"wk_record_call_{uuid.uuid4().hex[:6]}"
    env = example_env(server, write_key, False, "OPENAI") | {
        "COHERE_API_KEY": "co-mock",
        "COHERE_BASE_URL": cohere.url,
    }
    result = run_script("record-call", env)
    assert result.returncode == returncode, f"{result.stdout}\n{result.stderr}"
    events = events_for(server, write_key, 2)
    assert [e["event"] for e in events] == ["ai_user_prompt_created", "ai_response_received"]
    assert_valid(events, "manual")
    assert all(e["anonymousId"] == ANONYMOUS_ID for e in events)
    (request,) = cohere.requests
    assert (request["path"], request["auth"], request["model"]) == (
        "/v2/chat",
        "Bearer co-mock",
        "command-a-03-2025",
    )
    assert request["messages"] == [{"role": "user", "content": QUESTION}]
    return events


@pytest.mark.e2e
def test_record_call(data_plane):
    """The reported call: model, billed tokens, finish reason and the registered price."""
    with Cohere() as cohere:
        events = run(data_plane, cohere, 0)
    answer = events[1]["properties"]
    tokens = REPLY["usage"]["billed_units"]
    assert (answer["response_status"], answer["primary_provider"], answer["primary_model"]) == (
        "success",
        "cohere",
        "command-a-03-2025",
    )
    assert (answer["llm_call_count"], answer["finish_reason"]) == (1, "stop")
    assert (answer["total_input_tokens"], answer["total_output_tokens"]) == (9, 14)
    usage = {
        "input": tokens["input_tokens"],
        "output": tokens["output_tokens"],
        "cached": 0,
        "cache_write": 0,
    }
    cost = expected_cost([usage], price_of("record-call"))
    assert answer["total_cost_usd"] == pytest.approx(cost, abs=1e-12)
    assert answer["response_text"] == REPLY["message"]["content"][0]["text"]


@pytest.mark.e2e
def test_record_call_provider_error(data_plane):
    """A 429: the failed call is recorded unpriced, the script exits 1 after the error event is sent."""
    with Cohere(status=429) as cohere:
        events = run(data_plane, cohere, 1)
    answer = events[1]["properties"]
    assert (answer["response_status"], answer["error_type"]) == ("error", "rate_limit")
    assert answer["llm_call_count"] == 1
    assert "total_cost_usd" not in answer
