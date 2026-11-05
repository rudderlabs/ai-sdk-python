# MCP server (low-level)

`server.py` is a delivery MCP server built on the low-level `mcp.server.lowlevel.Server` (handlers see raw requests), tracked with `wrap_mcp_server` exactly as an `MCPServer` is: two tools (one fails with a protocol error), a resource template, a prompt and `request_context` intents. `main.py` calls it as an AI client would, over stdio and Streamable HTTP, each on the 2025 `initialize` handshake and the stateless 2026-07-28 envelope. The server process sends the events.

`request_context` is off by default. This example opts in explicitly with `wrap_mcp_server(..., request_context={"intents": [...]})` in `server.py`; `request_context=True` enables context without an intent list. Omit the option or pass `None` or `False` to leave tool schemas and client arguments untouched.

```bash
cp .env.example .env   # RudderStack write key and data plane URL
uv run main.py
```

Run the server alone for your own client: `uv run server.py` (stdio) or `uv run server.py --http --port 8000` (Streamable HTTP at `/mcp`).

## Events sent

| Event | Count | Notes |
| --- | --- | --- |
| `mcp_client_seen` | 3 | one per server process and client: two stdio processes, one HTTP server for both sessions |
| `mcp_tool_called` | 8 | per session: `get_delivery_status` (`success`, `intent: debug_delivery`) and `replay_failed_events` (`error`, `invalid_request`), joined by the client's `interaction_id` and `trace_id` |
| `mcp_resource_read` | 4 | `resource_name: deliveries://{destination_id}` |
| `mcp_prompt_used` | 4 | `prompt_name: triage_failure` |

Tool arguments and results are never sent, only their names, sizes and content types.

## Test

From the repository root. Against the mock data plane, asserting every event field by field and against the v0.4 schema (CI):

```bash
uv run pytest -m e2e tests/e2e/test_examples_mcp.py::test_mcp_server_lowlevel_example
```

Against your data plane (skipped, with the missing names, when either variable is unset):

```bash
RUDDERSTACK_WRITE_KEY=<write-key> RUDDERSTACK_DATA_PLANE_URL=<data-plane-url> uv run pytest -m live 'tests/e2e/test_examples_mcp.py::test_mcp_server_example_live[mcp-server-lowlevel]'
```
