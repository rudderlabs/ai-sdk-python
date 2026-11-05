# MCP server

`server.py` is a workspace MCP server (`mcp` v2 `MCPServer`) tracked with `wrap_mcp_server`: two tools, an elicitation, a resource template, a prompt, a declared tool event (`audience_created`), `request_context` intents and the injected `request_capability` tool. `main.py` calls it as an AI client would, over stdio and Streamable HTTP, each on the 2025 `initialize` handshake and the stateless 2026-07-28 envelope. The server process sends the events.

`request_context` is off by default. This example opts in explicitly with `wrap_mcp_server(..., request_context={"intents": [...]})` in `server.py`; `request_context=True` enables context without an intent list. Omit the option or pass `None` or `False` to leave tool schemas and client arguments untouched.

```bash
cp .env.example .env   # RudderStack write key and data plane URL
uv run main.py
```

Run the server alone for your own client: `uv run server.py` (stdio) or `uv run server.py --http --port 8000` (Streamable HTTP at `/mcp`).

Over stdio there is no OAuth token, so `identify` reports the local user (`MCP_USER_ID`, default `user_42`) and workspace; behind OAuth it maps the verified token.

## Test

From the repository root. Against the mock data plane, asserting every event field by field and against the v0.4 schema (CI):

```bash
uv run pytest -m e2e tests/e2e/test_examples_mcp.py::test_mcp_server_example
```

Against your data plane (skipped, with the missing names, when either variable is unset):

```bash
RUDDERSTACK_WRITE_KEY=<write-key> RUDDERSTACK_DATA_PLANE_URL=<data-plane-url> uv run pytest -m live 'tests/e2e/test_examples_mcp.py::test_mcp_server_example_live[mcp-server]'
```
