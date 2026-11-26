"""In-process fakes for the benchmarks, the load test and the property tests."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx

MODEL = "gpt-4.1-mini-2025-04-14"
CHAT_PARAMS: dict[str, Any] = {
    "model": "gpt-4.1-mini",
    "messages": [{"role": "user", "content": "Where is my order?"}],
}
# A 4 KB user prompt with an email address and a phone number for masking to find.
LONG_PROMPT = (
    "Where is my order? " * 100 + "Reach me at jane.doe@example.com or +1 415 555 0100. " + "Thanks. " * 260
)
LONG_ANSWER = "Your order ships tomorrow. " * 150
# Same shape as LONG_PROMPT for masking's folded view: CJK with fullwidth punctuation, emoji with ZWJ.
CJK_TEXT = (
    "我的订单在哪里？请尽快回复，谢谢。" * 100  # noqa: RUF001 - fullwidth punctuation is the point
    + "Reach me at jane.doe@example.com or +1 415 555 0100. "
    + "谢谢（再次）。" * 300  # noqa: RUF001
)
EMOJI_TEXT = (
    "Where is my order? 👩\u200d💻👍🏽 " * 100
    + "Reach me at jane.doe@example.com or +1 415 555 0100. "
    + "Thanks 👨\u200d👩\u200d👧 " * 260
)
TOOLS = [
    {
        "type": "function",
        "function": {"name": "lookup_order", "parameters": {"type": "object", "properties": {}}},
    }
]


class NullAnalytics:
    """A RudderStack client that drops every event, so only the SDK's own work is measured."""

    def track(self, *args: Any, **kwargs: Any) -> None:
        pass


def _completion(content: str) -> bytes:
    return json.dumps(
        {
            "id": "chatcmpl-bench",
            "object": "chat.completion",
            "created": 1760400000,
            "model": MODEL,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content, "refusal": None},
                    "finish_reason": "stop",
                    "logprobs": None,
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
        }
    ).encode()


_TOOL_CALL = json.dumps(
    {
        "id": "chatcmpl-bench-tool",
        "object": "chat.completion",
        "created": 1760400000,
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "refusal": None,
                    "tool_calls": [
                        {
                            "id": "call_bench",
                            "type": "function",
                            "function": {"name": "lookup_order", "arguments": '{"order":"A-1"}'},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
                "logprobs": None,
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
    }
).encode()


def chat_stream_events(chunks: int) -> list[bytes]:
    """Emit SSE role, content, finish and usage chunks followed by ``[DONE]``."""
    base = {"id": "chatcmpl-bench", "object": "chat.completion.chunk", "created": 1760400000, "model": MODEL}
    data = [
        {
            **base,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
        },
        *[{**base, "choices": [{"index": 0, "delta": {"content": "token "}, "finish_reason": None}]}]
        * chunks,
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {
            **base,
            "choices": [],
            "usage": {"prompt_tokens": 12, "completion_tokens": chunks, "total_tokens": 12 + chunks},
        },
    ]
    return [f"data: {json.dumps(d)}\n\n".encode() for d in data] + [b"data: [DONE]\n\n"]


def _handler(
    *, stream_chunks: int, long_answer: bool | str, fail_every: int | None
) -> Callable[[httpx.Request], tuple[int, bytes | list[bytes]]]:
    """Reply with a tool call or text, stream on request, and rate-limit every ``fail_every`` calls."""
    text = _completion(
        long_answer
        if isinstance(long_answer, str)
        else LONG_ANSWER
        if long_answer
        else "Your order ships tomorrow."
    )
    stream = chat_stream_events(stream_chunks)
    requests = 0

    def answer(request: httpx.Request) -> tuple[int, bytes | list[bytes]]:
        nonlocal requests
        requests += 1
        if fail_every and requests % fail_every == 0:
            return 429, b'{"error":{"message":"rate limited","type":"rate_limit_error"}}'
        body = json.loads(request.content)
        if body.get("stream"):
            return 200, stream
        wants_tool = body.get("tools") and not any(m.get("role") == "tool" for m in body.get("messages", []))
        return 200, _TOOL_CALL if wants_tool else text

    return answer


def _response(status: int, body: bytes | list[bytes], stream: Any) -> httpx.Response:
    if isinstance(body, list):
        return httpx.Response(status, headers={"content-type": "text/event-stream"}, content=stream(body))
    return httpx.Response(status, headers={"content-type": "application/json"}, content=body)


def fake_openai(
    *, stream_chunks: int = 100, long_answer: bool | str = False, fail_every: int | None = None
) -> Any:
    """An ``openai.OpenAI`` client whose transport answers in process."""
    from openai import OpenAI

    answer = _handler(stream_chunks=stream_chunks, long_answer=long_answer, fail_every=fail_every)
    transport = httpx.MockTransport(lambda request: _response(*answer(request), stream=iter))
    return OpenAI(
        api_key="bench",
        base_url="http://bench.invalid/v1",
        max_retries=0,
        http_client=httpx.Client(transport=transport),
    )


def fake_async_openai(*, stream_chunks: int = 100, fail_every: int | None = None) -> Any:
    """An ``openai.AsyncOpenAI`` client whose transport answers in process."""
    from openai import AsyncOpenAI

    async def chunks(events: list[bytes]) -> AsyncIterator[bytes]:
        for event in events:
            yield event

    answer = _handler(stream_chunks=stream_chunks, long_answer=False, fail_every=fail_every)

    async def handle(request: httpx.Request) -> httpx.Response:
        return _response(*answer(request), stream=chunks)

    return AsyncOpenAI(
        api_key="bench",
        base_url="http://bench.invalid/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    )


def mcp_server(name: str = "bench-mcp") -> Any:
    """An ``MCPServer`` with one ``lookup_order`` tool."""
    from mcp.server.mcpserver import MCPServer

    server = MCPServer(name, version="1.0.0")

    # Text content only, as the Node.js and Go fakes return.
    @server.tool(structured_output=False)
    def lookup_order(order: str) -> str:
        """Order status."""
        return f"{order}: shipped"

    return server
