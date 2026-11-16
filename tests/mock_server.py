"""Local stand-in for the OpenAI, Anthropic, Google Gen AI, Bedrock Runtime and RudderStack data plane APIs.

Tests and the example apps point the real SDK clients at this server (``OPENAI_BASE_URL``,
``ANTHROPIC_BASE_URL``, ``AWS_ENDPOINT_URL_BEDROCK_RUNTIME``, the RudderStack data plane URL), so
everything above the socket is the real code path. Standard library only, so it runs before any
dependency is installed.

By default it answers like a tiny model: it calls the first tool offered when no tool result
is in the conversation yet, otherwise it answers in text. Gemini requests replay
``spec/fixtures/cassettes/google-genai.json`` in order (``mock-rate-limited`` gets a 429). Tests that
need exact payloads queue them with :meth:`MockServer.script`.
Bedrock Converse replays the recorded (or synthetic) cassette
``spec/fixtures/cassettes/bedrock-converse.json``.

Run it standalone to try the examples without API keys::

    python tests/mock_server.py --port 8787
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import gzip
import itertools
import json
import pathlib
import re
import struct
import threading
import zlib
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

RATE_LIMITED = "mock-rate-limited"
INSUFFICIENT_QUOTA = "mock-insufficient-quota"  # OpenAI's 429 for an account out of credit
OVERLOADED = "mock-overloaded"
FAILED = "mock-failed"
UNAUTHORIZED = "mock-unauthorized"
FORBIDDEN = "mock-forbidden"
STREAM_ERROR = "mock-stream-error"

Script = dict[str, Any]
EVENT_STREAM = "application/vnd.amazon.eventstream"
# Claude Managed Agents API paths: environments, agents, sessions and their events.
MANAGED_AGENTS_PATH = re.compile(r"^/v1/(environments|agents|sessions)(/|$)")
# Gemini replies replay this cassette, shared byte for byte with @rudderstack/ai.
GOOGLE_CASSETTE = json.loads(
    (
        Path(__file__).resolve().parents[1] / "spec" / "fixtures" / "cassettes" / "google-genai.json"
    ).read_text()
)

BEDROCK_CASSETTE = (
    pathlib.Path(__file__).resolve().parents[1] / "spec/fixtures/cassettes/bedrock-converse.json"
)


def _sse(events: list[tuple[str | None, Any]]) -> str:
    out = []
    for name, data in events:
        payload = data if isinstance(data, str) else json.dumps(data)
        out.append((f"event: {name}\n" if name else "") + f"data: {payload}\n\n")
    return "".join(out)


def _sample_args(schema: dict[str, Any] | None) -> dict[str, Any]:
    """Arguments that satisfy a tool's JSON schema well enough for demo tools."""
    props = (schema or {}).get("properties") or {}
    args: dict[str, Any] = {}
    for name, spec in props.items():
        kind = spec.get("type") if isinstance(spec, dict) else None
        args[name] = 7 if kind in ("integer", "number") else (True if kind == "boolean" else "7")
    return args


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return ""


def _write_key(authorization: str | None) -> str | None:
    """The write key from the data plane's HTTP basic auth (``write_key:``)."""
    if not authorization or not authorization.lower().startswith("basic "):
        return None
    try:
        return base64.b64decode(authorization[6:]).decode().split(":", 1)[0]
    except ValueError:
        return None


def _event_stream_header(name: str, value: str) -> bytes:
    raw_name, raw_value = name.encode(), value.encode()
    return struct.pack(">B", len(raw_name)) + raw_name + struct.pack(">BH", 7, len(raw_value)) + raw_value


def event_stream_frame(event_type: str, payload: Any) -> bytes:
    """One AWS event-stream message (``application/vnd.amazon.eventstream``) carrying a JSON event."""
    headers = b"".join(
        _event_stream_header(name, value)
        for name, value in (
            (":event-type", event_type),
            (":content-type", "application/json"),
            (":message-type", "event"),
        )
    )
    body = json.dumps(payload).encode()
    prelude = struct.pack(">II", 16 + len(headers) + len(body), len(headers))
    message = prelude + struct.pack(">I", zlib.crc32(prelude)) + headers + body
    return message + struct.pack(">I", zlib.crc32(message))


def responses_from_chat(chat: dict[str, Any]) -> dict[str, Any]:
    """Serve the same scripted model reply through either Chat Completions or Responses."""
    message = chat["choices"][0]["message"]
    output = []
    if message.get("content") is not None:
        output.append(
            {
                "type": "message",
                "id": f"msg_{chat['id']}",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": message["content"], "annotations": []}],
            }
        )
    for call in message.get("tool_calls") or []:
        output.append(
            {
                "type": "function_call",
                "id": f"fc_{call['id']}",
                "call_id": call["id"],
                "name": call["function"]["name"],
                "arguments": call["function"]["arguments"],
                "status": "completed",
            }
        )
    usage = chat["usage"]
    return {
        "id": f"resp_{chat['id']}",
        "object": "response",
        "created_at": chat["created"],
        "model": chat["model"],
        "status": "completed",
        "output": output,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": usage["prompt_tokens"],
            "output_tokens": usage["completion_tokens"],
            "total_tokens": usage["total_tokens"],
            "input_tokens_details": {
                "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            },
            "output_tokens_details": {
                "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
            },
        },
    }


def responses_sse(final: dict[str, Any]) -> str:
    """The Responses API event stream that ends in ``final``, in the order the real API sends it."""
    events: list[dict[str, Any]] = [
        {
            "type": "response.created",
            "response": {**final, "status": "in_progress", "output": [], "usage": None},
        }
    ]
    for index, item in enumerate(final.get("output") or []):
        if item["type"] == "message":
            events.append(
                {
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": {**item, "status": "in_progress", "content": []},
                }
            )
            for part_index, part in enumerate(item["content"]):
                where = {"item_id": item["id"], "output_index": index, "content_index": part_index}
                events += [
                    {"type": "response.content_part.added", **where, "part": {**part, "text": ""}},
                    {"type": "response.output_text.delta", **where, "delta": part["text"], "logprobs": []},
                    {"type": "response.output_text.done", **where, "text": part["text"], "logprobs": []},
                    {"type": "response.content_part.done", **where, "part": part},
                ]
        elif item["type"] == "function_call":
            where = {"item_id": item["id"], "output_index": index}
            events += [
                {
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": {**item, "status": "in_progress", "arguments": ""},
                },
                {"type": "response.function_call_arguments.delta", **where, "delta": item["arguments"]},
                {
                    "type": "response.function_call_arguments.done",
                    **where,
                    "arguments": item["arguments"],
                    "name": item["name"],
                },
            ]
        elif item["type"].endswith("_call"):
            events.append(
                {
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": {**item, "status": "in_progress"},
                }
            )
        events.append({"type": "response.output_item.done", "output_index": index, "item": item})
    events.append({"type": f"response.{final['status']}", "response": final})
    return _sse([(e["type"], {**e, "sequence_number": n}) for n, e in enumerate(events)])


class _State:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.scripts: dict[str, deque[Script]] = defaultdict(deque)
        self.requests: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.ids = itertools.count(1)
        self.bedrock_turns: dict[str, int] = defaultdict(int)  # cassette position per Converse route
        self.release = threading.Event()
        self.cassette_turns: dict[str, int] = defaultdict(int)


class MockServer:
    """Threaded HTTP server; use as a context manager or call :meth:`start` / :meth:`stop`."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self.state = _State()
        handler = type("Handler", (_Handler,), {"state": self.state})
        self._httpd = ThreadingHTTPServer((host, port), handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        """Base URL, e.g. ``http://127.0.0.1:52341``."""
        host, port = self._httpd.server_address[:2]
        return f"http://{host!s}:{port}"

    @property
    def openai_base_url(self) -> str:
        """Value for ``OPENAI_BASE_URL``."""
        return f"{self.url}/v1"

    def start(self) -> MockServer:
        """Start serving in a background thread."""
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop serving and release the port."""
        self.state.release.set()
        self._httpd.shutdown()
        self._httpd.server_close()

    def __enter__(self) -> MockServer:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def script(self, route: str, *items: Script) -> None:
        """Queue exact replies for ``route``.

        Routes: ``chat``, ``responses``, ``messages``, ``google.generate``, ``google.stream``, and
        ``managed_agents`` (Claude Managed Agents environments, agents, sessions and their events, any
        method).

        Each item is ``{"json": body, "status": 200}``, ``{"sse": text}``, ``{"eventstream": [{"event",
        "payload"}]}`` (AWS event-stream messages) or ``{"hang": True}`` (never answer, until :meth:`reset`
        or :meth:`stop`). ``{"sse": text, "hang_after": True}`` sends
        the events, then keeps the stream open without ending it. ``content_type`` overrides the reply's;
        ``headers`` adds response headers.
        """
        with self.state.lock:
            self.state.scripts[route].extend(items)

    @property
    def unserved(self) -> int:
        """Queued replies not sent yet."""
        with self.state.lock:
            return sum(len(queue) for queue in self.state.scripts.values())

    @property
    def requests(self) -> list[dict[str, Any]]:
        """Bodies of the model requests received so far, with ``_path`` added."""
        with self.state.lock:
            return list(self.state.requests)

    @property
    def events(self) -> list[dict[str, Any]]:
        """RudderStack messages received on ``/v1/batch``."""
        with self.state.lock:
            return list(self.state.events)

    def reset(self) -> None:
        """Forget received requests, events and unused scripts."""
        with self.state.lock:
            self.state.requests.clear()
            self.state.events.clear()
            self.state.scripts.clear()
            self.state.cassette_turns.clear()
            self.state.bedrock_turns.clear()
            self.state.release.set()  # free hanging requests
            self.state.release = threading.Event()


class _Handler(BaseHTTPRequestHandler):
    state: _State
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        pass

    # ------------------------------------------------------------------ plumbing

    def _body(self) -> Any:
        raw = self.rfile.read(int(self.headers.get("content-length") or 0))
        if self.headers.get("content-encoding") == "gzip":
            raw = gzip.decompress(raw)
        return json.loads(raw) if raw else {}

    def _send(
        self,
        status: int,
        body: Any = None,
        *,
        sse: str | None = None,
        content_type: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        data = (sse if sse is not None else json.dumps(body if body is not None else {})).encode()
        extra_headers = headers or {}
        self.send_response(status)
        default_type = "text/event-stream" if sse is not None else "application/json"
        self.send_header("content-type", content_type or default_type)
        self.send_header("content-length", str(len(data)))
        self.send_header("request-id", "req_mock")
        if status in (429, 529) and not any(name.lower() == "retry-after" for name in extra_headers):
            self.send_header("retry-after", "1")
        for name, value in extra_headers.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def _send_open_stream(self, status: int, sse: str) -> None:
        """Send ``sse`` as the first chunk of a stream that never ends (until reset or stop)."""
        data = sse.encode()
        self.send_response(status)
        self.send_header("content-type", "text/event-stream")
        self.send_header("transfer-encoding", "chunked")
        self.send_header("request-id", "req_mock")
        self.end_headers()
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()
        self.state.release.wait(60)
        self.close_connection = True

    def _scripted(self, route: str) -> bool:
        with self.state.lock:
            queue = self.state.scripts.get(route)
            item = queue.popleft() if queue else None
        if item is None:
            return False
        if item.get("hang"):
            # Never answer: the client times out or aborts. Released on reset/stop.
            self.state.release.wait(60)
            self.close_connection = True
            return True
        if "eventstream" in item:  # AWS event-stream messages (a Bedrock InvokeModel stream)
            data = b"".join(event_stream_frame(e["event"], e["payload"]) for e in item["eventstream"])
            self.send_response(item.get("status", 200))
            self.send_header("content-type", item.get("content_type") or EVENT_STREAM)
            self.send_header("content-length", str(len(data)))
            for name, value in (item.get("headers") or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)
        elif "sse" in item and item.get("hang_after"):
            self._send_open_stream(item.get("status", 200), item["sse"])
        elif "sse" in item:
            self._send(
                item.get("status", 200),
                sse=item["sse"],
                content_type=item.get("content_type"),
                headers=item.get("headers"),
            )
        else:
            self._send(
                item.get("status", 200),
                item.get("json"),
                content_type=item.get("content_type"),
                headers=item.get("headers"),
            )
        return True

    def _next_id(self) -> int:
        return next(self.state.ids)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/_mock/events":
            with self.state.lock:
                self._send(200, {"events": self.state.events})
        elif path == "/_mock/requests":
            with self.state.lock:
                self._send(200, {"requests": self.state.requests})
        elif path == "/_mock/health":
            self._send(200, {"ok": True})
        elif MANAGED_AGENTS_PATH.match(path) and self._scripted("managed_agents"):
            return
        else:
            self._send(404, {"error": {"type": "not_found", "message": path}})

    def do_DELETE(self) -> None:
        if urlparse(self.path).path == "/_mock/events":
            with self.state.lock:
                self.state.events.clear()
                self.state.requests.clear()
            self._send(200, {})
        else:
            self._send(404, {})

    def do_HEAD(self) -> None:
        self._send(200, {})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        body = self._body()
        if path.endswith("/v1/batch"):
            write_key = _write_key(self.headers.get("authorization"))
            with self.state.lock:
                self.state.events.extend({**m, "_write_key": write_key} for m in body.get("batch", []))
            self._send(200, {})
            return
        with self.state.lock:
            self.state.requests.append(
                {**body, "_path": path, "_headers": {k.lower(): v for k, v in self.headers.items()}}
            )
        if MANAGED_AGENTS_PATH.match(path):
            # Claude Managed Agents: scripted replies only, served in order.
            if not self._scripted("managed_agents"):
                self._send(404, {"error": {"type": "not_found_error", "message": path}})
        elif path.startswith("/model/") and path.endswith(("/converse", "/converse-stream")):
            self._bedrock(path)
        elif path.endswith("/chat/completions"):
            self._chat(body)
        elif path.endswith("/responses"):
            self._responses(body)
        elif path.endswith("/messages/count_tokens"):
            self._send(200, {"input_tokens": 20})
        elif path.endswith(
            ("/messages", ":rawPredict", ":streamRawPredict", "/invoke", "/invoke-with-response-stream")
        ):
            # The Anthropic SDK's Vertex (rawPredict) and Bedrock (InvokeModel) clients send Messages bodies.
            self._messages(body)
        elif path.endswith((":generateContent", ":streamGenerateContent")):
            self._gemini(path, stream=path.endswith(":streamGenerateContent"))
        else:
            self._send(404, {"error": {"type": "not_found", "message": path}})

    def _openai_error(self, model: str) -> bool:
        if model == RATE_LIMITED:
            self._send(429, {"error": {"message": "slow down", "type": "rate_limit_exceeded"}})
        elif model == INSUFFICIENT_QUOTA:
            self._send(
                429,
                {
                    "error": {
                        "message": "You exceeded your current quota.",
                        "type": "insufficient_quota",
                        "code": "insufficient_quota",
                    }
                },
            )
        elif model == UNAUTHORIZED:
            error = {"message": "Incorrect API key provided (mock)", "type": "invalid_request_error"}
            self._send(401, {"error": {**error, "code": "invalid_api_key"}})
        elif model == FORBIDDEN:
            error = {"message": "Forbidden (mock)", "type": "invalid_request_error"}
            self._send(403, {"error": {**error, "code": "permission_denied"}})
        else:
            return False
        return True

    # ------------------------------------------------------------------ OpenAI chat completions

    def _chat(self, body: dict[str, Any]) -> None:
        if self._scripted("chat"):
            return
        model = body.get("model", "mock-model")
        if self._openai_error(model):
            return
        if model == OVERLOADED:
            self._send(500, {"error": {"message": "overloaded", "type": "server_error"}})
            return
        messages = body.get("messages") or []
        cid = f"chatcmpl-mock{self._next_id()}"
        usage = {
            "prompt_tokens": 20 + 5 * len(messages),
            "completion_tokens": 12,
            "total_tokens": 32 + 5 * len(messages),
            # Non-zero cache and reasoning counts, so every test exercises the cache arithmetic.
            "prompt_tokens_details": {"cached_tokens": 8},
            "completion_tokens_details": {"reasoning_tokens": 4},
        }
        tools = body.get("tools") or []
        wants_tool = bool(tools) and not any(m.get("role") == "tool" for m in messages)
        if wants_tool:
            fn = tools[0].get("function", {})
            call = {
                "id": f"call_{cid}",
                "type": "function",
                "function": {
                    "name": fn.get("name"),
                    "arguments": json.dumps(_sample_args(fn.get("parameters"))),
                },
            }
            message: dict[str, Any] = {"role": "assistant", "content": None, "tool_calls": [call]}
            finish = "tool_calls"
        else:
            last = next((m for m in reversed(messages) if m.get("role") == "user"), {})
            message = {"role": "assistant", "content": f"Mock answer: {_text_of(last.get('content'))[:60]}"}
            finish = "stop"
        if not body.get("stream"):
            self._send(
                200,
                {
                    "id": cid,
                    "object": "chat.completion",
                    "created": 1,
                    "model": model,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                    "usage": usage,
                },
            )
            return
        base = {"id": cid, "object": "chat.completion.chunk", "created": 1, "model": model}
        chunks: list[dict[str, Any]] = [
            {
                **base,
                "choices": [
                    {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}
                ],
            }
        ]
        if wants_tool:
            call = message["tool_calls"][0]
            chunks.append(
                {
                    **base,
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": None,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": call["id"],
                                        "type": "function",
                                        "function": {
                                            "name": call["function"]["name"],
                                            "arguments": call["function"]["arguments"],
                                        },
                                    }
                                ]
                            },
                        }
                    ],
                }
            )
        else:
            for word in message["content"].split(" "):
                chunks.append(
                    {
                        **base,
                        "choices": [{"index": 0, "delta": {"content": word + " "}, "finish_reason": None}],
                    }
                )
        chunks.append({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
        if (body.get("stream_options") or {}).get("include_usage"):
            chunks.append({**base, "choices": [], "usage": usage})
        self._send(200, sse=_sse([(None, c) for c in chunks] + [(None, "[DONE]")]))

    # ------------------------------------------------------------------ OpenAI responses

    def _responses(self, body: dict[str, Any]) -> None:
        if self._scripted("responses"):
            return
        model = body.get("model", "mock-model")
        if self._openai_error(model):
            return
        items = body.get("input")
        items = items if isinstance(items, list) else [{"role": "user", "content": items or ""}]
        rid = f"resp_mock{self._next_id()}"
        tools = [t for t in body.get("tools") or [] if t.get("type") == "function"]
        wants_tool = bool(tools) and not any(i.get("type") == "function_call_output" for i in items)
        if wants_tool:
            output: list[dict[str, Any]] = [
                {
                    "type": "function_call",
                    "id": f"fc_{rid}",
                    "call_id": f"call_{rid}",
                    "name": tools[0]["name"],
                    "status": "completed",
                    "arguments": json.dumps(_sample_args(tools[0].get("parameters"))),
                }
            ]
            text = ""
        else:
            last = next((i for i in reversed(items) if i.get("role") == "user"), {})
            text = f"Mock answer: {_text_of(last.get('content'))[:60]}"
            output = [
                {
                    "type": "message",
                    "id": f"msg_{rid}",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text, "annotations": []}],
                }
            ]
        status = "failed" if model == FAILED else "completed"
        final = {
            "id": rid,
            "object": "response",
            "created_at": 1,
            "model": model,
            "status": status,
            "output": output,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "error": {"code": "server_error", "message": "mock failure"} if status == "failed" else None,
            "usage": {
                "input_tokens": 20 + 5 * len(items),
                "output_tokens": 12,
                "total_tokens": 32 + 5 * len(items),
                "input_tokens_details": {"cached_tokens": 8},
                "output_tokens_details": {"reasoning_tokens": 4},
            },
        }
        if not body.get("stream"):
            self._send(200, final)
            return
        self._send(200, sse=responses_sse(final))

    # ------------------------------------------------------------------ Google Gen AI

    def _gemini(self, path: str, *, stream: bool) -> None:
        """Scripted replies, else the next interaction of the Google Gen AI cassette for this route."""
        route = "google.stream" if stream else "google.generate"
        if self._scripted(route):
            return
        if path.rsplit("/", 1)[-1].split(":", 1)[0] == RATE_LIMITED:
            self._send(429, {"error": {"code": 429, "message": "slow down", "status": "RESOURCE_EXHAUSTED"}})
            return
        turns = [
            i
            for i in GOOGLE_CASSETTE["interactions"]
            if i["request"]["path"].split("?", 1)[0].endswith(":streamGenerateContent") == stream
        ]
        with self.state.lock:
            n = self.state.cassette_turns[route]
            self.state.cassette_turns[route] += 1
        if n >= len(turns):
            self._send(404, {"error": {"code": 404, "message": "mock: no cassette interaction left"}})
            return
        response = turns[n]["response"]
        if "events" in response:
            self._send(response["status"], sse=_sse([(None, e["payload"]) for e in response["events"]]))
        else:
            self._send(response["status"], response["body"])

    # ------------------------------------------------------------------ Anthropic messages

    def _messages(self, body: dict[str, Any]) -> None:
        if self._scripted("messages"):
            return
        model = body.get("model", "mock-model")
        if model == RATE_LIMITED:
            self._send(429, {"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}})
            return
        if model == OVERLOADED:
            self._send(529, {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})
            return
        if model == UNAUTHORIZED:
            error = {"type": "authentication_error", "message": "invalid x-api-key (mock)"}
            self._send(401, {"type": "error", "error": error})
            return
        if model == FORBIDDEN:
            self._send(
                403, {"type": "error", "error": {"type": "permission_error", "message": "Forbidden (mock)"}}
            )
            return
        messages = body.get("messages") or []
        mid = f"msg_mock{self._next_id()}"
        tools = [t for t in body.get("tools") or [] if "input_schema" in t]
        has_result = any(
            isinstance(m.get("content"), list)
            and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in m["content"])
            for m in messages
        )
        if tools and not has_result:
            block: dict[str, Any] = {
                "type": "tool_use",
                "id": f"toolu_{mid}",
                "name": tools[0]["name"],
                "input": _sample_args(tools[0].get("input_schema")),
            }
            stop = "tool_use"
        else:
            last = next((m for m in reversed(messages) if m.get("role") == "user"), {})
            block = {"type": "text", "text": f"Mock answer: {_text_of(last.get('content'))[:60]}"}
            stop = "end_turn"
        usage = {
            "input_tokens": 20 + 5 * len(messages),
            "output_tokens": 12,
            "cache_read_input_tokens": 16,
            "cache_creation_input_tokens": 8,
        }
        thinking = (
            [{"type": "thinking", "thinking": "I should answer concisely.", "signature": "mock-signature"}]
            if (body.get("thinking") or {}).get("type") == "enabled"
            else []
        )
        message = {
            "id": mid,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [*thinking, block],
            "stop_reason": stop,
            "stop_sequence": None,
            "usage": usage,
        }
        if not body.get("stream"):
            self._send(200, message)
            return
        start_block = {**block, "input": {}} if block["type"] == "tool_use" else {"type": "text", "text": ""}
        delta = (
            {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
            if block["type"] == "tool_use"
            else {"type": "text_delta", "text": block["text"]}
        )
        start: tuple[str, Any] = (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    **message,
                    "content": [],
                    "stop_reason": None,
                    "usage": {**usage, "output_tokens": 1},
                },
            },
        )
        events: list[tuple[str | None, Any]] = [start, ("ping", {"type": "ping"})]
        if model == STREAM_ERROR:
            error = {"type": "overloaded_error", "message": "Overloaded (mock)"}
            self._send(200, sse=_sse([*events, ("error", {"type": "error", "error": error})]))
            return
        if thinking:
            events += [
                (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                    },
                ),
                (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "thinking_delta", "thinking": thinking[0]["thinking"]},
                    },
                ),
                (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "signature_delta", "signature": thinking[0]["signature"]},
                    },
                ),
                ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            ]
        index = len(thinking)
        events += [
            (
                "content_block_start",
                {"type": "content_block_start", "index": index, "content_block": start_block},
            ),
            ("content_block_delta", {"type": "content_block_delta", "index": index, "delta": delta}),
            ("content_block_stop", {"type": "content_block_stop", "index": index}),
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop, "stop_sequence": None},
                    "usage": {"output_tokens": usage["output_tokens"]},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
        self._send(200, sse=_sse(events))

    # ------------------------------------------------------------------ Bedrock Converse

    def _bedrock(self, path: str) -> None:
        model_id = unquote(path.split("/")[2])
        if model_id == RATE_LIMITED:
            data = json.dumps({"message": "Too many requests, please wait before trying again."}).encode()
            self.send_response(429)
            self.send_header("content-type", "application/json")
            self.send_header("x-amzn-ErrorType", "ThrottlingException")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        route = path.rsplit("/", 1)[1]
        turns = [
            i["response"]
            for i in json.loads(BEDROCK_CASSETTE.read_text())["interactions"]
            if i["request"]["path"].endswith(f"/{route}")
        ]
        with self.state.lock:
            response = turns[self.state.bedrock_turns[route] % len(turns)]
            self.state.bedrock_turns[route] += 1
        if "events" in response:
            data = b"".join(event_stream_frame(e["event"], e["payload"]) for e in response["events"])
        else:
            data = json.dumps(response["body"]).encode()
        self.send_response(response["status"])
        for name, value in response["headers"].items():
            self.send_header(name, value)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main() -> None:
    """Serve until interrupted."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    args = parser.parse_args()
    server = MockServer(args.host, args.port)
    print(f"Mock LLM + data plane on {server.url}", flush=True)
    print(f"  OPENAI_BASE_URL={server.openai_base_url}", flush=True)
    print(f"  ANTHROPIC_BASE_URL={server.url}", flush=True)
    print(f"  AWS_ENDPOINT_URL_BEDROCK_RUNTIME={server.url}", flush=True)
    print(f"  RUDDERSTACK_DATA_PLANE_URL={server.url}", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        server._httpd.serve_forever()


if __name__ == "__main__":
    main()
