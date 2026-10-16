# MCP server

`server.py` is a workspace MCP server (`mcp` v2 `MCPServer`) tracked with `wrap_mcp_server`: two tools, an elicitation, a resource template, a prompt, a declared tool event (`audience_created`), `request_context` intents and the injected `request_capability` tool. `main.py` calls it as an AI client would, over stdio and Streamable HTTP, each on the 2025 `initialize` handshake and the stateless 2026-07-28 envelope. The server process sends the events.

```bash
cp .env.example .env   # RudderStack write key and data plane URL
uv run main.py
```

Run the server alone for your own client: `uv run server.py` (stdio) or `uv run server.py --http --port 8000` (Streamable HTTP at `/mcp`).

Over stdio there is no OAuth token, so `identify` reports the local user (`MCP_USER_ID`, default `user_42`) and workspace; behind OAuth it maps the verified token.
