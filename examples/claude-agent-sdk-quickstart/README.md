# Claude Agent SDK quickstart

Uses `tracked_query` as a drop-in for `claude_agent_sdk.query()`. It yields the same messages and emits events from the final `ResultMessage`.

Cost and per-model usage come from the Claude Agent SDK (`cost_source: reported`). When it doesn't supply a cost, the SDK uses matching registered or default prices. The agent gets the `lookup_order` tool on the local `orders` MCP server. `mcp_server.py` builds that server with the `mcp` package. Built-in Claude Code tools are disabled.

## Run

See [Setup](../README.md#setup).

stdio is the default: the Claude Agent SDK starts `mcp_server.py` itself.

Over Streamable HTTP, start the server in one terminal; it prints its URL (`MCP_HTTP_PORT` picks the port, default a free one):

```bash
uv run python mcp_server.py http
# MCP_HTTP_URL=http://127.0.0.1:<port>/mcp
```

Then run the agent against that URL:

```bash
MCP_TRANSPORT=http MCP_HTTP_URL=http://127.0.0.1:<port>/mcp uv run python main.py
```

The SDK runs its bundled Claude Code CLI, which reads `ANTHROPIC_API_KEY` (and `ANTHROPIC_BASE_URL` if set) from the environment. `ANTHROPIC_MODEL` overrides the model (default `claude-haiku-4-5`).

## Test without keys

```bash
uv run pytest tests/e2e/test_examples_agents.py -m e2e -k claude_mcp
uv run pytest tests/e2e/test_examples.py -m e2e -k claude-agent-sdk-quickstart
```

The first selection replays the real recording `spec/fixtures/cassettes/examples/python-claude-agent-sdk-mcp.json` over both transports. Checks each event field, including `mcp_server: orders`. The second selection uses a model that calls the tool once. It also checks a 429 error and exit code 1.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | Before the first model call | `feature: claude_agent_example`, `prompt_text`; `context.wrapperLibrary.integration: claude-agent-sdk` |
| `ai_response_received` | After the final `ResultMessage` | `response_status: success`; `llm_call_count` (one per API call, at least 2); `tool_call_count` at least 1; `tool_breakdown` row `{"tool_name": "lookup_order", "mcp_server": "orders", "call_count": 1}`; `total_cost_usd` from the SDK (greater than 0); no `total_reasoning_tokens`; `response_text` |

Live test against the real API over stdio. Requires `ANTHROPIC_API_KEY`:

```bash
uv run pytest tests/e2e/test_examples_agents.py -m live -k claude_mcp
```
