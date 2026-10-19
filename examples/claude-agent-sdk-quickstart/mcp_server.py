"""A local MCP server with one ``lookup_order`` tool, over stdio or Streamable HTTP.

``python mcp_server.py stdio``: the Claude Agent SDK starts it itself (the default in main.py).
``python mcp_server.py http``: serves ``/mcp`` on ``MCP_HTTP_PORT`` (0 picks a free port) and prints
``MCP_HTTP_URL=...`` for main.py.
"""

import json
import os
import socket
import sys

from mcp.server.mcpserver import MCPServer

server = MCPServer("orders-example", version="1.0.0")


@server.tool(description="Look up the status of an order by its number")
def lookup_order(orderId: str) -> str:  # the tool's argument name, as in the Node.js example
    return json.dumps({"orderId": orderId, "status": "shipped", "eta": "in 2 days"})


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


if __name__ == "__main__":
    transport = sys.argv[1] if len(sys.argv) > 1 else ""
    if transport == "stdio":
        server.run()
    elif transport == "http":
        port = int(os.getenv("MCP_HTTP_PORT", "0")) or free_port()
        print(f"MCP_HTTP_URL=http://127.0.0.1:{port}/mcp", flush=True)
        server.run(transport="streamable-http", host="127.0.0.1", port=port)
    else:
        sys.exit("Usage: python mcp_server.py stdio|http")
