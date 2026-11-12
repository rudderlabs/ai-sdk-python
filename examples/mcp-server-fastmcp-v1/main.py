"""Call the FastMCP (``mcp`` 1.x) server as an AI client would: over stdio, then Streamable HTTP.

``mcp`` 1.x speaks the ``initialize`` handshake (2025-11-25); the server process sends the events.
"""

import os
import socket
import subprocess
import sys
import time
import uuid
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Any

import anyio
import mcp.types as types
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client

HERE = Path(__file__).parent
CLIENT = types.Implementation(name="example-agent", title="Example Agent", version="1.0.0")


async def confirm(context: Any, params: Any) -> types.ElicitResult:
    return types.ElicitResult(action="accept", content={"confirmed": True})


async def session(transport: AbstractAsyncContextManager[Any]) -> None:
    # The calling agent's IDs: its answer's interaction_id and its trace, so the calls join it.
    meta = {
        "com.rudderstack/interaction_id": str(uuid.uuid4()),
        "traceparent": f"00-{uuid.uuid4().hex}-{uuid.uuid4().hex[:16]}-01",
    }
    async with (
        transport as (read, write, *_),
        ClientSession(read, write, client_info=CLIENT, elicitation_callback=confirm) as client,
    ):
        await client.initialize()
        tools = {tool.name for tool in (await client.list_tools()).tools}
        assert "submit_feedback" in tools
        context = {"intent": "debug_model", "user_sentiment": "negative"}
        await client.call_tool("list_models", {"project_id": "prj_1", "request_context": context}, meta=meta)
        created = await client.call_tool("create_audience", {"name": "churn-risk"}, meta=meta)
        assert created.structuredContent == {"result": "created churn-risk"}, created
        await client.read_resource("models://model_1")  # type: ignore[arg-type]
        await client.get_prompt("explain_model", {"model_id": "model_1"})
        await client.call_tool(
            "submit_feedback", {"category": "feature_request", "capability": "bulk_export"}, meta=meta
        )
    print(f"called {len(tools)} tools")


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_for(port: int, timeout: float = 20) -> None:
    deadline = time.monotonic() + timeout
    while True:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
            return
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.1)


def main() -> None:
    # stdio: one server process, as a desktop client runs a local server.
    stdio = StdioServerParameters(
        command=sys.executable, args=[str(HERE / "server.py")], env=dict(os.environ)
    )
    print("stdio", end=" ")
    anyio.run(session, stdio_client(stdio))

    # Streamable HTTP: one remote server.
    port = free_port()
    command = [sys.executable, str(HERE / "server.py"), "--http", "--port", str(port)]
    with subprocess.Popen(command) as process:  # noqa: S603 - our own server script
        try:
            wait_for(port)
            print("streamable HTTP", end=" ")
            anyio.run(session, streamable_http_client(f"http://127.0.0.1:{port}/mcp"))
        finally:
            process.terminate()  # uvicorn shuts down gracefully; the server flushes its events
            process.wait(timeout=30)


if __name__ == "__main__":
    main()
