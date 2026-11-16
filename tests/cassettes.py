"""Provider cassettes: scrubbing, provider facts, replay and recording (spec/fixtures/CASSETTE-FORMAT.md)."""

from __future__ import annotations

import base64
import datetime
import json
import pathlib
import re
import struct
import threading
from collections import Counter
from collections.abc import Callable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

import httpx

from mock_server import EVENT_STREAM, MANAGED_AGENTS_PATH, MockServer

CASSETTES = pathlib.Path(__file__).resolve().parents[1] / "spec" / "fixtures" / "cassettes"
REDACTED = "<redacted>"
SENSITIVE_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "x_api_key",
        "authorization",
        "proxy_authorization",
        "access_token",
        "refresh_token",
        "secret",
        "client_secret",
        "organization",
        "organization_id",
        "org_id",
        "openai_organization",
        "project",
        "project_id",
        "openai_project",
        "request_id",
        "x_request_id",
    }
)
KEY_PATTERN = re.compile(
    r"sk-[A-Za-z0-9_-]{16,}|org-[A-Za-z0-9]{16,}|proj_[A-Za-z0-9]{16,}|req_[A-Za-z0-9]{16,}"
)
SECRET_ENV = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "AZURE_OPENAI_API_KEY",
    "AWS_BEARER_TOKEN_BEDROCK",
    "ANTHROPIC_VERTEX_ACCESS_TOKEN",
)
ROUTES = {
    "/chat/completions": "openai.chat",
    "/responses": "openai.responses",
    "/messages": "anthropic.messages",
    ":generateContent": "google.generate",
    ":streamGenerateContent": "google.stream",
}
# Anthropic Messages on Amazon Bedrock (InvokeModel) and Google Vertex AI (rawPredict); Vertex's
# token counter is the ``count-tokens`` model, not a model call.
BEDROCK_INVOKE = re.compile(r"/model/[^/]+/invoke(?:-with-response-stream)?$")
VERTEX_PREDICT = re.compile(r"/publishers/anthropic/models/([^/:]+):(?:rawPredict|streamRawPredict)$")
MOCK_ROUTES = {
    "openai.chat": "chat",
    "openai.responses": "responses",
    "anthropic.messages": "messages",
    "google.generate": "google.generate",
    "google.stream": "google.stream",
}


# --------------------------------------------------------------------------- scrubbing


def _scrub_value(value: Any, secrets: list[str]) -> Any:
    if isinstance(value, dict):
        return {
            k: REDACTED if k.lower().replace("-", "_") in SENSITIVE_KEYS else _scrub_value(v, secrets)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_scrub_value(item, secrets) for item in value]
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, REDACTED)
        return KEY_PATTERN.sub(REDACTED, value)
    return value


# Response headers a recording keeps: the LiteLLM proxy's served model and cost are event inputs.
KEPT_HEADERS = ("content-type", "x-litellm-model-name", "x-litellm-response-cost")


def scrub(cassette: dict[str, Any], env: Mapping[str, str]) -> dict[str, Any]:
    """The cassette without credentials or account and request IDs; ``env`` is the process environment."""
    secrets = [v for name in SECRET_ENV if len(v := env.get(name) or "") >= 8]
    interactions = []
    for interaction in cassette["interactions"]:
        request, response = interaction["request"], interaction["response"]
        scrubbed: dict[str, Any] = {
            "status": response["status"],
            "headers": {k.lower(): v for k, v in response["headers"].items() if k.lower() in KEPT_HEADERS},
        }
        if "events" in response:
            scrubbed["events"] = [
                {**entry, "payload": _scrub_value(entry["payload"], secrets)} for entry in response["events"]
            ]
        else:
            scrubbed["body"] = _scrub_value(response.get("body"), secrets)
        interactions.append(
            {
                "request": {
                    "method": request["method"],
                    "path": request["path"].split("?", 1)[0],
                    **(
                        {"sdk_retry_count": request["sdk_retry_count"]}
                        if "sdk_retry_count" in request
                        else {}
                    ),
                },
                "response": scrubbed,
            }
        )
    return {**cassette, "interactions": interactions}


# --------------------------------------------------------------------------- provider facts


def _route(path: str) -> str | None:
    path = path.split("?", 1)[0]
    if BEDROCK_INVOKE.search(path):
        return "anthropic.messages"
    if vertex := VERTEX_PREDICT.search(path):
        return "anthropic.messages" if vertex.group(1) != "count-tokens" else None
    return next((api for suffix, api in ROUTES.items() if path.endswith(suffix)), None)


def _get(value: Any, *keys: str | int) -> Any:
    for key in keys:
        if isinstance(key, int):
            value = value[key] if isinstance(value, list) and len(value) > key else None
        else:
            value = value.get(key) if isinstance(value, dict) else None
    return value


def _n(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _usage(
    input: Any = 0, output: Any = 0, cached: Any = 0, cache_write: Any = 0, reasoning: Any = 0
) -> dict[str, int]:
    return {
        "input": _n(input),
        "output": _n(output),
        "cached": _n(cached),
        "cache_write": _n(cache_write),
        "reasoning": _n(reasoning),
    }


def _chat_usage(usage: Any) -> dict[str, int]:
    return _usage(
        _get(usage, "prompt_tokens"),
        _get(usage, "completion_tokens"),
        _get(usage, "prompt_tokens_details", "cached_tokens"),
        0,
        _get(usage, "completion_tokens_details", "reasoning_tokens"),
    )


def _responses_fact(fact: dict[str, Any], response: Any) -> None:
    if not isinstance(response, dict):
        return
    output = response.get("output") or []
    calls = [
        item.get("name") for item in output if isinstance(item, dict) and item.get("type") == "function_call"
    ]
    status = response.get("status")
    if calls:
        finish = "tool_calls"
    elif status == "completed":
        finish = "stop"
    elif status == "incomplete" and _get(response, "incomplete_details", "reason") == "max_output_tokens":
        finish = "length"
    else:
        finish = status
    usage = response.get("usage")
    fact |= {
        "model": response.get("model"),
        "finish_reason": finish,
        "usage": _usage(
            _get(usage, "input_tokens"),
            _get(usage, "output_tokens"),
            _get(usage, "input_tokens_details", "cached_tokens"),
            0,
            _get(usage, "output_tokens_details", "reasoning_tokens"),
        ),
        "tools": calls,
    }
    if isinstance(response.get("error"), dict):
        fact["status"] = "error"


def _anthropic_usage(usage: Any) -> dict[str, int]:
    cached, written = (
        _n(_get(usage, "cache_read_input_tokens")),
        _n(_get(usage, "cache_creation_input_tokens")),
    )
    return _usage(
        _n(_get(usage, "input_tokens")) + cached + written,
        _get(usage, "output_tokens"),
        cached,
        written,
        _get(usage, "output_tokens_details", "thinking_tokens"),
    )


def _gemini_fact(fact: dict[str, Any], payloads: list[Any]) -> None:
    """Fold Gemini payloads (one body, or a stream's chunks) into ``fact``."""
    for payload in payloads:
        if not isinstance(payload, dict):
            continue
        if isinstance(payload.get("error"), dict):
            fact["status"] = "error"
            break
        if fact["model"] is None:
            fact["model"] = payload.get("modelVersion")
        if (finish := _get(payload, "candidates", 0, "finishReason")) is not None:
            fact["finish_reason"] = finish
        # A stream's usageMetadata is a running total: the last one is the call's.
        if (usage := payload.get("usageMetadata")) is not None:
            thoughts = _n(_get(usage, "thoughtsTokenCount"))
            fact["usage"] = _usage(
                _n(_get(usage, "promptTokenCount")) + _n(_get(usage, "toolUsePromptTokenCount")),
                _n(_get(usage, "candidatesTokenCount")) + thoughts,
                _get(usage, "cachedContentTokenCount"),
                0,
                thoughts,
            )
        for part in _get(payload, "candidates", 0, "content", "parts") or []:
            if isinstance(name := _get(part, "functionCall", "name"), str):
                fact["tools"].append(name)


def _bedrock_chunk(entry: dict[str, Any]) -> dict[str, Any]:
    """A Bedrock ``chunk`` message carries one Anthropic stream event, base64 JSON in ``bytes``."""
    data = _get(entry.get("payload"), "bytes")
    if entry.get("event") != "chunk" or not isinstance(data, str):
        return entry
    payload = json.loads(base64.b64decode(data))
    return {"event": payload.get("type"), "payload": payload}


def _fact(api: str, response: dict[str, Any]) -> dict[str, Any]:
    fact: dict[str, Any] = {
        "api": api,
        "status": "success",
        "model": None,
        "finish_reason": None,
        "usage": _usage(),
        "tools": [],
    }
    if response["status"] >= 400:
        fact["status"] = "error"
        return fact
    events = response.get("events")
    if events is not None:
        events = [_bedrock_chunk(entry) for entry in events]
    body = response.get("body")
    if api.startswith("google."):
        _gemini_fact(fact, [e["payload"] for e in events] if events is not None else [body])
    elif api == "openai.chat" and events is None:
        fact |= {
            "model": _get(body, "model"),
            "finish_reason": _get(body, "choices", 0, "finish_reason"),
            "usage": _chat_usage(_get(body, "usage")),
            "tools": [
                _get(call, "function", "name")
                for call in _get(body, "choices", 0, "message", "tool_calls") or []
            ],
        }
        if isinstance(_get(body, "error"), dict):
            fact["status"] = "error"
    elif api == "openai.chat":
        payloads = [e["payload"] for e in events if isinstance(e["payload"], dict)]
        for payload in payloads:
            if isinstance(payload.get("error"), dict):
                fact["status"] = "error"
                break
            if not fact["model"] and payload.get("model"):
                fact["model"] = payload["model"]
            if (finish := _get(payload, "choices", 0, "finish_reason")) is not None:
                fact["finish_reason"] = finish
            if payload.get("usage") is not None:
                fact["usage"] = _chat_usage(payload["usage"])
            for call in _get(payload, "choices", 0, "delta", "tool_calls") or []:
                if _get(call, "function", "name"):
                    fact["tools"].append(call["function"]["name"])
    elif api == "openai.responses" and events is None:
        _responses_fact(fact, body)
    elif api == "openai.responses":
        for entry in events:
            payload = entry["payload"]
            if not isinstance(payload, dict):
                continue
            if payload.get("type") in ("response.completed", "response.incomplete", "response.failed"):
                _responses_fact(fact, payload.get("response"))
            elif isinstance(payload.get("error"), dict):
                fact["status"] = "error"
    elif events is None:  # anthropic.messages
        fact |= {
            "model": _get(body, "model"),
            "finish_reason": _get(body, "stop_reason"),
            "usage": _anthropic_usage(_get(body, "usage")),
            "tools": [b.get("name") for b in _get(body, "content") or [] if _get(b, "type") == "tool_use"],
        }
    else:
        usage: dict[str, Any] = {}
        for entry in events:
            payload = entry["payload"]
            kind = entry.get("event") or _get(payload, "type")
            if kind == "error":
                fact["status"] = "error"
                break
            if kind == "message_start":
                fact["model"] = _get(payload, "message", "model")
                usage = dict(_get(payload, "message", "usage") or {})
            elif kind == "content_block_start" and _get(payload, "content_block", "type") == "tool_use":
                fact["tools"].append(payload["content_block"].get("name"))
            elif kind == "message_delta":
                if (stop := _get(payload, "delta", "stop_reason")) is not None:
                    fact["finish_reason"] = stop
                usage |= {k: v for k, v in (_get(payload, "usage") or {}).items() if v is not None}
        fact["usage"] = _anthropic_usage(usage)
    return fact


def provider_facts(cassette: dict[str, Any]) -> list[dict[str, Any]]:
    """One call fact per interaction on a model route, in order."""
    facts = []
    for interaction in cassette["interactions"]:
        if not (api := _route(interaction["request"]["path"])):
            continue
        response = interaction["response"]
        fact = _fact(api, response)
        served = response["headers"].get("x-litellm-model-name")
        if served and api.startswith("openai."):  # the LiteLLM proxy's served deployment
            fact["model"] = served
        # Stainless retries happen inside one wrapped SDK invocation. Keep every HTTP attempt in
        # the cassette, but use only its final response when checking the logical call's event.
        retry = interaction["request"].get("sdk_retry_count", 0)
        if retry > 0 and facts and facts[-1]["api"] == api and facts[-1]["status"] == "error":
            facts[-1] = fact
        else:
            facts.append(fact)
    return facts


def expected_interactions(
    calls: list[dict[str, Any]], responses: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Split ``calls`` among ``ai_response_received`` events by their ``llm_call_count``."""
    expected = []
    rest = list(calls)
    for response in responses:
        count = response["properties"]["llm_call_count"]
        assert count <= len(rest), f"llm_call_count: an interaction takes {count} calls, {len(rest)} left"
        taken, rest = rest[:count], rest[count:]
        succeeded = [c for c in taken if c["status"] == "success"]
        last = succeeded[-1] if succeeded else None
        status = "error" if taken and taken[-1]["status"] == "error" else "success"
        if status == "success" and last and last["finish_reason"] == "length":
            status = "incomplete"  # spec v0.4: an answer cut off at the output-token limit
        expected.append(
            {
                "status": status,
                "model": last and last["model"],
                "finish_reason": last and last["finish_reason"],
                "llm_call_count": count,
                "usage": {k: sum(c["usage"][k] for c in taken) for k in _usage()},
                "tools": dict(Counter(name for c in taken for name in c["tools"])),
            }
        )
    assert not rest, f"llm_call_count: {len(rest)} calls taken by no interaction"
    return expected


# --------------------------------------------------------------------------- replay


def read_cassette(name: str) -> dict[str, Any]:
    """A cassette under spec/fixtures/cassettes, e.g. ``examples/python-openai-quickstart.json``."""
    loaded: dict[str, Any] = json.loads((CASSETTES / name).read_text())
    return loaded


def _sse(events: list[dict[str, Any]]) -> str:
    out = []
    for entry in events:
        payload = entry["payload"]
        data = payload if isinstance(payload, str) else json.dumps(payload)
        out.append((f"event: {entry['event']}\n" if entry.get("event") else "") + f"data: {data}\n\n")
    return "".join(out)


def replay_cassette(server: MockServer, cassette: dict[str, Any]) -> None:
    """Queue every model-route interaction as an exact reply of the mock LLM server."""
    for interaction in cassette["interactions"]:
        api = _route(interaction["request"]["path"])
        if api is None:
            continue
        response = interaction["response"]
        item: dict[str, Any] = {
            "status": response["status"],
            "content_type": response["headers"]["content-type"],
            "headers": {k: v for k, v in response["headers"].items() if k != "content-type"},
        }
        if "events" in response and EVENT_STREAM in item["content_type"]:
            item["eventstream"] = [
                {"event": e.get("event") or "", "payload": e["payload"]} for e in response["events"]
            ]
        elif "events" in response:
            item["sse"] = _sse(response["events"])
        elif isinstance(response["body"], str):
            item["sse"] = response["body"]  # sent as is
        else:
            item["json"] = response["body"]
        server.script(MOCK_ROUTES[api], item)


def replay_managed_agents(server: MockServer, cassette: dict[str, Any]) -> None:
    """Queue every Claude Managed Agents interaction, in recorded order: the app makes the same requests."""
    for interaction in cassette["interactions"]:
        if not MANAGED_AGENTS_PATH.match(interaction["request"]["path"]):
            continue
        response = interaction["response"]
        item: dict[str, Any] = {
            "status": response["status"],
            "content_type": response["headers"]["content-type"],
            "headers": {k: v for k, v in response["headers"].items() if k != "content-type"},
        }
        if "events" in response:
            item["sse"] = _sse(response["events"])
        else:
            item["json"] = response["body"]
        server.script("managed_agents", item)


# --------------------------------------------------------------------------- recording


def parse_sse(text: str) -> list[dict[str, Any]]:
    """Server-sent events as cassette ``events`` entries."""
    entries = []
    for block in re.split(r"\r?\n\r?\n", text):
        name, data = None, []
        for line in block.splitlines():
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].removeprefix(" "))
        if not data:
            continue
        raw = "\n".join(data)
        try:
            payload = json.loads(raw)
        except ValueError:
            payload = raw
        entries.append({"event": name, "payload": payload} if name else {"payload": payload})
    return entries


def parse_event_stream(body: bytes) -> list[dict[str, Any]]:
    """AWS event-stream messages as cassette ``events`` entries (``:event-type`` and JSON payload)."""
    entries = []
    at = 0
    while at + 16 <= len(body):
        total, headers_length = struct.unpack_from(">II", body, at)
        headers_end = at + 12 + headers_length
        event = None
        h = at + 12
        while h < headers_end:
            name_length = body[h]
            name = body[h + 1 : h + 1 + name_length].decode()
            h += 1 + name_length
            if body[h] != 7:
                raise ValueError(f"event stream: header type {body[h]} is not supported")
            (length,) = struct.unpack_from(">H", body, h + 1)
            value = body[h + 3 : h + 3 + length].decode()
            h += 3 + length
            if name == ":event-type":
                event = value
        raw = body[headers_end : at + total - 4].decode()
        try:
            payload: Any = json.loads(raw)
        except ValueError:
            payload = raw
        entries.append({"event": event, "payload": payload} if event else {"payload": payload})
        at += total
    return entries


_HOP_HEADERS = frozenset(
    {"host", "content-length", "transfer-encoding", "connection", "keep-alive", "accept-encoding"}
)


class RecordingProxy:
    """Forwards to ``upstream`` unchanged, streams each response back as it arrives and records it.

    ``upstream`` is a base URL, or a function of the request path for an app that calls several providers.

    ``override`` is ``(path_suffix, json_fields)``: merged into the JSON body of requests whose path ends
    with the suffix, before forwarding only.
    """

    def __init__(
        self, upstream: str | Callable[[str], str], override: tuple[str, dict[str, Any]] | None = None
    ) -> None:
        self.interactions: list[dict[str, Any]] = []
        self._condition = threading.Condition()
        self._active_requests = 0
        proxy = self
        http = httpx.Client(timeout=None)

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                pass

            def _forward(self) -> None:
                with proxy._condition:
                    proxy._active_requests += 1
                try:
                    body = self.rfile.read(int(self.headers.get("content-length") or 0))
                    if override and body and urlsplit(self.path).path.endswith(override[0]):
                        body = json.dumps(json.loads(body) | override[1]).encode()
                    headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP_HEADERS}
                    headers["accept-encoding"] = "identity"
                    request = http.build_request(
                        self.command,
                        (upstream if isinstance(upstream, str) else upstream(self.path)).rstrip("/")
                        + self.path,
                        headers=headers,
                        content=body,
                    )
                    response = http.send(request, stream=True)
                    try:
                        self.send_response(response.status_code)
                        for name, value in response.headers.multi_items():
                            if name.lower() not in _HOP_HEADERS:
                                self.send_header(name, value)
                        self.send_header("transfer-encoding", "chunked")
                        self.end_headers()
                        chunks = []
                        client_gone = False
                        for chunk in response.iter_raw():
                            chunks.append(chunk)
                            # A client that went away (an aborted stream) does not cut the recording.
                            if not client_gone:
                                client_gone = not self._send_chunk(chunk)
                        if not client_gone:
                            self._send_chunk(b"")
                    finally:
                        response.close()
                    raw = b"".join(chunks)
                    text = raw.decode("utf-8", errors="replace")
                    content_type = response.headers.get("content-type", "")
                    recorded: dict[str, Any] = {
                        "status": response.status_code,
                        "headers": dict(response.headers),
                    }
                    if content_type.startswith("text/event-stream"):
                        recorded["events"] = parse_sse(text)
                    elif EVENT_STREAM in content_type:
                        recorded["events"] = parse_event_stream(raw)
                    else:
                        try:
                            recorded["body"] = json.loads(text)
                        except ValueError:
                            recorded["body"] = text
                    with proxy._condition:
                        recorded_request: dict[str, Any] = {"method": self.command, "path": self.path}
                        retry = self.headers.get("x-stainless-retry-count", "0")
                        if retry.isdecimal() and int(retry) > 0:
                            recorded_request["sdk_retry_count"] = int(retry)
                        proxy.interactions.append({"request": recorded_request, "response": recorded})
                finally:
                    with proxy._condition:
                        proxy._active_requests -= 1
                        proxy._condition.notify_all()

            def _send_chunk(self, chunk: bytes) -> bool:
                """Write one chunk (``b""`` ends the body); ``False`` once the client is gone."""
                try:
                    self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                    self.wfile.flush()
                except OSError:
                    return False
                return True

            do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = _forward

        self._http = http
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host!s}:{port}"

    def __enter__(self) -> RecordingProxy:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._http.close()

    def cassette(self, env: Mapping[str, str]) -> dict[str, Any]:
        """The scrubbed recording so far."""
        recorded_at = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._condition:
            self._condition.wait_for(lambda: self._active_requests == 0)
            interactions = list(self.interactions)
        return scrub({"synthetic": False, "recorded_at": recorded_at, "interactions": interactions}, env)
