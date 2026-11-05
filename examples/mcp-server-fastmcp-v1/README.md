# MCP server: FastMCP (mcp 1.x)

`server.py` is a data-models MCP server built with `mcp` 1.x `FastMCP` (`from mcp.server.fastmcp import FastMCP`) and tracked with the same `wrap_mcp_server` call as the 2.x examples: two tools, an elicitation (`ctx.elicit`), a resource template, a prompt, a declared tool event (`audience_created`), `request_context` intents and the injected `request_capability` tool. `main.py` calls it as an AI client would, over stdio and Streamable HTTP. `mcp` 1.x speaks the `initialize` handshake only (2025-11-25 and earlier), never the stateless 2026-07-28 envelope.

`request_context` is off by default. This example opts in explicitly with `wrap_mcp_server(..., request_context={"intents": [...]})` in `server.py`; `request_context=True` enables context without an intent list. Omit the option or pass `None` or `False` to leave tool schemas and client arguments untouched.

This example has its own environment (`mcp==1.30.0`); the repository's workspace uses `mcp` 2.x.

```bash
cp .env.example .env   # RudderStack write key and data plane URL
uv run main.py
```

Run the server alone for your own client: `uv run server.py` (stdio) or `uv run server.py --http --port 8000` (Streamable HTTP at `/mcp`).

## Test

From the repository root, in the `mcp1` dependency group. Against the mock data plane, asserting every event field by field and against the v0.4 schema (CI):

```bash
uv sync --no-default-groups --group mcp1
uv run --no-sync pytest -m e2e tests/e2e/test_examples_mcp.py::test_mcp_server_fastmcp_v1_example
```

Against your data plane (skipped, with the missing names, when either variable is unset):

```bash
RUDDERSTACK_WRITE_KEY=<write-key> RUDDERSTACK_DATA_PLANE_URL=<data-plane-url> uv run --no-sync pytest -m live tests/e2e/test_examples_mcp.py::test_mcp_server_fastmcp_v1_example_live
```
