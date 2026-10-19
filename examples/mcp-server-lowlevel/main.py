"""Call the low-level example server as an AI client would: over stdio and Streamable HTTP, on both eras.

``legacy`` is the 2025 ``initialize`` handshake; ``2026-07-28`` the stateless per-request envelope. The
server process sends the events; this script only drives it.
"""

import os
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import anyio
import mcp_types as types
from mcp import Client
from mcp.client.stdio import StdioServerParameters
from mcp.shared.exceptions import MCPError

HERE = Path(__file__).parent
CLIENT = types.Implementation(name="example-agent", title="Example Agent", version="1.0.0")
MODES = ["legacy", "2026-07-28"]


async def session(server: Any, mode: str) -> None:
    # The calling agent's IDs: its answer's interaction_id and its trace, so the calls join it.
    meta = {
        "com.rudderstack/interaction_id": str(uuid.uuid4()),
        "traceparent": f"00-{uuid.uuid4().hex}-{uuid.uuid4().hex[:16]}-01",
    }
    async with Client(server, mode=mode, client_info=CLIENT) as client:
        context = {"intent": "debug_delivery"}
        await client.call_tool(
            "get_delivery_status", {"destination_id": "dst_1", "request_context": context}, meta=meta
        )
        try:
            await client.call_tool("replay_failed_events", {"destination_id": "dst_1"}, meta=meta)
        except MCPError as error:
            print(f"{mode}: replay refused: {error}")
        await client.read_resource("deliveries://dst_1")
        await client.get_prompt("triage_failure", {"destination_id": "dst_1"})
    print(f"{mode}: done")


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
    # stdio: one server process per session, as a desktop client runs a local server.
    stdio = StdioServerParameters(
        command=sys.executable, args=[str(HERE / "server.py")], env=dict(os.environ)
    )
    for mode in MODES:
        print("stdio", end=" ")
        anyio.run(session, stdio, mode)

    # Streamable HTTP: one remote server for both sessions.
    port = free_port()
    command = [sys.executable, str(HERE / "server.py"), "--http", "--port", str(port)]
    with subprocess.Popen(command) as process:  # noqa: S603 - our own server script
        try:
            wait_for(port)
            for mode in MODES:
                print("streamable HTTP", end=" ")
                anyio.run(session, f"http://127.0.0.1:{port}/mcp", mode)
        finally:
            process.terminate()  # uvicorn shuts down gracefully; the server flushes its events
            process.wait(timeout=30)


if __name__ == "__main__":
    main()
