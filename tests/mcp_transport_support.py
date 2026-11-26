"""Transport fakes and tools shared by both MCP adapter versions."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import anyio


def input_stream(input_read):
    class Input:
        def __aiter__(self):
            return self

        async def __anext__(self):
            return await input_read.receive()

    return Input


def failing_http_app(app, failed_write, TEXT):
    async def failing_app(scope, receive, send):

        async def failing_send(message):
            if (
                failed_write
                and message["type"] == "http.response.body"
                and (TEXT.encode() in message.get("body", b""))
            ):
                raise anyio.BrokenResourceError
            await send(message)

        await app(scope, receive, failing_send)

    return failing_app


def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def own_capability(name):
    def request_capability(capability: str) -> str:
        """The server's own tool."""
        return f"own {capability}"

    request_capability.__name__ = name
    return request_capability


def json_output(output_send):
    class Output:
        async def write(self, text):
            await output_send.send(json.loads(text))
            return len(text)

        async def flush(self):
            pass

    return Output


def tenant_identity(tenant):
    def identify(auth):
        tenant.set("request-tenant")
        return {"user_id": "user"}

    return identify


def tenant_redactor(seen, tenant):
    def redact(text):
        seen.append(tenant.get())
        return "[tenant]" if tenant.get() == "request-tenant" else text

    return redact


def register_owned_tool(server, seen):
    def register():

        @server.tool()
        def owned(request_context: dict[str, Any]) -> str:
            seen.append(request_context)
            return "ok"

    return register


def failing_stream(failed_write):
    class Stream:
        async def send(self, message):
            if failed_write:
                raise anyio.BrokenResourceError

    return Stream


def checked_write(events, success):
    async def send(self, message):
        assert not events
        if not success:
            raise OSError("write failed")

    return send


def broken(reason: str) -> str:
    """Always fails."""
    raise ValueError(f"cannot do {reason}")


def list_destinations(workspace_id: str) -> dict[str, Any]:
    """One page of destinations."""
    return {"items": [workspace_id], "next_cursor": "page-2"}


def observing_consumer(seen, consumer):
    def observe(*args):
        seen.append(args[-1])
        return "auth_error" if consumer == "classify_tool_error" else True

    return observe


def advancing_stream(advance_write):
    class Stream:
        async def send(self, _message):
            advance_write()

    return Stream


def blocked_listing(listing_started):
    async def slow_listing(*args):
        listing_started.set()
        await asyncio.Future()

    return slow_listing
