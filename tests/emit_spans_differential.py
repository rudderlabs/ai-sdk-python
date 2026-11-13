"""Deterministic product-event matrix, runnable against an extracted origin/main tree."""

from __future__ import annotations

import contextlib
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import rudderstack.ai as ai
from rudderstack.ai import _core
from rudderstack.ai.anthropic import wrap_anthropic
from rudderstack.ai.bedrock import wrap_bedrock
from rudderstack.ai.google_genai import wrap_google_genai
from rudderstack.ai.openai import wrap_openai

PROVIDERS = ("openai", "responses", "anthropic", "bedrock", "google")
SCENARIOS = (
    "response",
    "terminal",
    "no_terminal",
    "close",
    "end",
    "error",
    "stream_error",
    "retry",
    "getter",
    "raw",
    "raw_stream",
    "helper",
    "content_keys",
    "content_object",
)


class Getter:
    @property
    def content(self) -> Any:
        raise ValueError("content getter")


class Stream:
    def __init__(self, chunks: list[Any], failed: bool) -> None:
        self.chunks, self.failed = chunks, failed

    def __iter__(self) -> Any:
        yield from self.chunks
        if self.failed:
            raise ValueError("stream failure")

    def close(self) -> None:
        pass


def retry_target(provider: str, response: Any) -> tuple[Any, Any, list[int]]:
    """Drive real provider SDK retry logic over a scripted 503 then 200 transport."""
    import httpx

    attempts: list[int] = []

    def send(request: Any) -> Any:
        status = 503 if not attempts else 200
        attempts.append(status)
        body = (
            response
            if status == 200
            else {"error": {"message": "retry", "type": "server_error", "code": 503, "status": "UNAVAILABLE"}}
        )
        return httpx.Response(status, json=body, headers={"retry-after-ms": "1"})

    if provider in ("openai", "responses"):
        import openai

        client = wrap_openai(
            openai.OpenAI(
                api_key="test", max_retries=1, http_client=httpx.Client(transport=httpx.MockTransport(send))
            )
        )
        return (
            (client.responses if provider == "responses" else client.chat.completions),
            client.close,
            attempts,
        )
    if provider == "anthropic":
        import anthropic

        if hasattr(anthropic._base_client, "httpx2"):
            import httpx2 as httpx
        response.update(type="message", role="assistant", stop_sequence=None)
        client = wrap_anthropic(
            anthropic.Anthropic(
                api_key="test", max_retries=1, http_client=httpx.Client(transport=httpx.MockTransport(send))
            )
        )
        return client.messages, client.close, attempts
    if provider == "google":
        from google import genai
        from google.genai import types

        client = wrap_google_genai(
            genai.Client(
                api_key="test",
                http_options=types.HttpOptions(
                    httpx_client=httpx.Client(transport=httpx.MockTransport(send)),
                    retry_options=types.HttpRetryOptions(
                        attempts=2, initial_delay=0.001, max_delay=0.001, jitter=0
                    ),
                ),
            )
        )
        return client.models, client.close, attempts

    import io

    import boto3
    from botocore.awsrequest import AWSResponse
    from botocore.config import Config

    class Body(io.BytesIO):
        def stream(self, **kwargs: Any) -> Any:
            yield self.getvalue()

    raw = boto3.client(
        "bedrock-runtime",
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
        config=Config(retries={"total_max_attempts": 2, "mode": "standard"}),
    )

    def send_bedrock(request: Any) -> Any:
        status = 503 if not attempts else 200
        attempts.append(status)
        body = response if status == 200 else {"message": "retry"}
        return AWSResponse(
            request.url,
            status,
            {"content-type": "application/json", "x-amzn-errortype": "ServiceUnavailableException"},
            Body(json.dumps(body).encode()),
        )

    raw._endpoint.http_session.send = send_bedrock
    return wrap_bedrock(raw), raw.close, attempts


def run(provider: str, scenario: str, capture: bool, calls: bool) -> dict[str, list[Any]]:
    events: list[Any] = []
    client = SimpleNamespace(track=lambda **event: events.append(event), flush=lambda: None)
    config = {
        "analytics": client,
        "capture_content": capture,
        "emit_llm_calls": calls,
        "on_error": lambda *args: None,
    }
    if hasattr(_core._config, "emit_spans"):
        config["emit_spans"] = False
    ai.configure(**config)
    _core._new_id = lambda: "fixed"
    _core.time.monotonic = lambda: 100.0
    _core.time.time_ns = lambda: 100_000_000_000
    _core.time.time = lambda: 100.0
    terminal = scenario != "no_terminal"
    response: Any
    request: Any
    if provider == "openai":
        response = {
            "id": "r",
            "model": "m",
            "usage": {"prompt_tokens": 7, "completion_tokens": 3},
            "choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}],
        }
        chunks = [
            {
                **response,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "answer"},
                        "finish_reason": "stop" if terminal else None,
                    }
                ],
            }
        ]
        request = {
            "model": "m",
            "messages": [Getter()] if scenario == "getter" else [{"role": "user", "content": "question"}],
        }
    elif provider == "responses":
        response = {
            "id": "r",
            "model": "m",
            "status": "completed",
            "usage": {"input_tokens": 7, "output_tokens": 3},
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "answer"}],
                }
            ],
        }
        chunks = (
            [{"type": "response.completed", "response": response}]
            if terminal
            else [{"type": "response.output_text.delta", "delta": "answer"}]
        )
        request = {"model": "m", "input": "question"}
    elif provider == "anthropic":
        response = {
            "id": "r",
            "model": "m",
            "usage": {"input_tokens": 7, "output_tokens": 3},
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": "answer"}],
        }
        chunks = [{"type": "message_start", "message": response}]
        if terminal:
            chunks += [
                {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
                {"type": "message_stop"},
            ]
        request = {
            "model": "m",
            "messages": [Getter()] if scenario == "getter" else [{"role": "user", "content": "question"}],
        }
    elif provider == "bedrock":
        response = {
            "output": {"message": {"content": [{"text": "answer"}]}},
            "usage": {"inputTokens": 7, "outputTokens": 3},
            "stopReason": "end_turn",
        }
        chunks = [
            {"metadata": {"usage": response["usage"]}},
            {"contentBlockDelta": {"delta": {"text": "answer"}}},
        ]
        if terminal:
            chunks += [{"messageStop": {"stopReason": "end_turn"}}]
        request = {"modelId": "m", "messages": [{"role": "user", "content": [{"text": "question"}]}]}
    else:
        response = {
            "response_id": "r",
            "model_version": "m",
            "usage_metadata": {"prompt_token_count": 7, "candidates_token_count": 3},
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": "answer"}]},
                    "finish_reason": "STOP" if terminal else None,
                }
            ],
        }
        chunks = [response]
        request = {"model": "m", "contents": "question"}

    def original(**kwargs: Any) -> Any:
        if scenario == "error":
            raise ValueError("provider failure")
        if scenario in ("raw", "raw_stream"):
            raw = SimpleNamespace(parse=lambda: response, headers={}, status_code=200)
            return contextlib.nullcontext(raw) if scenario == "raw_stream" else raw
        if scenario == "helper":
            return contextlib.nullcontext(SimpleNamespace(_raw_stream=Stream(chunks, False)))
        if scenario in ("terminal", "no_terminal", "close", "end", "stream_error"):
            stream = Stream(chunks, scenario == "stream_error")
            return {"stream": stream} if provider == "bedrock" else stream
        # Provider-internal retries remain inside this invocation (Python wraps SDK methods).
        if scenario == "retry":
            attempts = iter([503, 200])
            while next(attempts) != 200:
                pass
        return response

    methods = SimpleNamespace(
        create=original,
        parse=original,
        stream=original,
        with_raw_response=SimpleNamespace(create=original),
        with_streaming_response=SimpleNamespace(create=original),
    )
    if provider in ("openai", "responses"):
        wrapped = wrap_openai(SimpleNamespace(chat=SimpleNamespace(completions=methods), responses=methods))
        target = wrapped.responses if provider == "responses" else wrapped.chat.completions
    elif provider == "anthropic":
        target = wrap_anthropic(SimpleNamespace(messages=methods)).messages
    elif provider == "bedrock":
        target = wrap_bedrock(SimpleNamespace(converse=original, converse_stream=original))
    else:
        target = wrap_google_genai(
            SimpleNamespace(
                models=SimpleNamespace(generate_content=original, generate_content_stream=original)
            )
        ).models

    def close() -> None:
        pass

    attempts = []
    before_end: list[Any] | None = None
    if scenario == "retry":
        target, close, attempts = retry_target(provider, response)
        if provider == "anthropic":
            request["max_tokens"] = 10
    with ai.ai_interaction(user_id="u", emit_prompt=False) as owner:
        try:
            if scenario.startswith("content_"):
                value = (
                    {True: "bool", "0": 1, "1": 2}
                    if scenario == "content_keys"
                    else SimpleNamespace(answer="value")
                )
                owner.record_call(
                    provider=provider, model="m", output_tool_calls=[{"name": "tool", "arguments": value}]
                )
            elif scenario in ("raw", "raw_stream", "helper", "content_keys", "content_object"):
                if provider in ("bedrock", "google"):
                    return {"before_end": [], "before_flush": [], "after_flush": []}
                result = (
                    target.stream(**request)
                    if scenario == "helper"
                    else getattr(
                        target, "with_streaming_response" if scenario == "raw_stream" else "with_raw_response"
                    ).create(**request)
                )
                if scenario != "raw":
                    with result as entered:
                        if scenario == "helper":
                            list(entered._raw_stream)
            else:
                streamed = scenario in ("terminal", "no_terminal", "close", "end", "stream_error")
                if provider == "bedrock":
                    result = (target.converse_stream if streamed else target.converse)(**request)
                    if streamed:
                        result = result["stream"]
                elif provider == "google":
                    result = (target.generate_content_stream if streamed else target.generate_content)(
                        **request
                    )
                else:
                    result = target.create(**request, stream=streamed)
                if streamed:
                    if scenario == "close":
                        result.close()
                    elif scenario == "end":
                        before_end = copy.deepcopy(events)
                        owner.end()
                    else:
                        list(result)
        except (ValueError, AttributeError):
            pass
        if before_end is None:
            before_end = copy.deepcopy(events)
    before_flush = copy.deepcopy(events)
    close()
    if scenario == "retry":
        assert attempts == [503, 200], attempts
    ai.flush()
    _core._clients.clear()
    return {"before_end": before_end, "before_flush": before_flush, "after_flush": events}


def matrix() -> dict[str, Any]:
    return {
        f"{p}/{s}/{capture}/{calls}": run(p, s, capture, calls)
        for p in PROVIDERS
        for s in SCENARIOS
        for capture in (False, True)
        for calls in (False, True)
    }


def compatibility_outputs() -> dict[str, Any]:
    """Record the two spans-off content conformance exceptions using main's implementation."""
    import asyncio

    import conftest
    from mock_server import MockServer

    configure = ai.configure

    def main_configure(**kwargs: Any) -> None:
        kwargs.pop("emit_spans", None)
        configure(**kwargs)

    ai.configure = main_configure

    def reset() -> None:
        configure(analytics=None, capture_content=False, emit_llm_calls=False, redact=None)
        _core._open_interactions.clear()
        _core._paused_interactions.clear()
        _core._clients.clear()
        ai.clear_prices()

    conftest.reset = reset
    sys.path.insert(0, str(Path(__file__).parent / "tracing"))
    import test_tracing_product_events_conformance as tracing

    import test_conformance

    outputs: dict[str, Any] = {}

    def record(actual: Any, expected: Any, **kwargs: Any) -> list[Any]:
        outputs[key] = actual
        return []

    test_conformance.differences = record
    tracing.differences = record
    with MockServer() as server:
        key = "conformance"
        scenario = next(
            s
            for s in test_conformance.FIXTURE["scenarios"]
            if s["name"] == "per_call_content_binary_never_sent"
        )
        asyncio.run(test_conformance.test_conformance(server, {**scenario, "name": "record_main"}))
        server.reset()
        key = "tracing_product"
        case = next(s for s in tracing.CASES if s["name"] == "per_call_content_data_uri_never_sent")
        tracing.test_matches_node_sdk(server, {**case, "name": "record_main"})
    return outputs


if __name__ == "__main__":
    result = compatibility_outputs() if "--compatibility" in sys.argv else matrix()
    print(json.dumps(result, sort_keys="--compatibility" not in sys.argv, default=str))
