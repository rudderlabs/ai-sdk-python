# Claude Agent SDK quickstart

`tracked_query` is a drop-in for `claude_agent_sdk.query()`: it yields the same messages and emits the events from the final `ResultMessage`. Cost and per-model usage come from the SDK, so no prices are needed.

The agent gets one tool, `lookup_order`, on a real local MCP server (`mcp_server.py`, built on the `mcp` package) and no built-in Claude Code tools. The server is configured as `orders`, so with `tool_breakdown` on the response event reports `{"tool_name": "lookup_order", "mcp_server": "orders", "call_count": 1}`.

## Run over stdio

```bash
cp .env.example .env   # then fill in the real values
uv run main.py
```

stdio is the default: the Claude Agent SDK starts `mcp_server.py` itself.

## Run over Streamable HTTP

Start the server in one terminal; it prints its URL (`MCP_HTTP_PORT` picks the port, default a free one):

```bash
uv run mcp_server.py http
# MCP_HTTP_URL=http://127.0.0.1:<port>/mcp
```

Then run the agent against that URL:

```bash
MCP_TRANSPORT=http MCP_HTTP_URL=http://127.0.0.1:<port>/mcp uv run main.py
```

The SDK runs its bundled Claude Code CLI, which reads `ANTHROPIC_API_KEY` (and `ANTHROPIC_BASE_URL` if set) from the environment. `ANTHROPIC_MODEL` overrides the model (default `claude-haiku-4-5`).

## Events sent

| Event | Count | Notes |
| --- | --- | --- |
| `ai_user_prompt_created` | 1 | |
| `ai_response_received` | 1 | `total_cost_usd` from the SDK, `llm_call_count` per API call, `tool_call_count`, `tool_breakdown` with `mcp_server` |

## Test without keys

`uv run pytest tests/e2e/test_examples.py -m e2e -k claude_agent_sdk_mcp` (from the repository root) runs both transports against the mock LLM server and mock data plane.
