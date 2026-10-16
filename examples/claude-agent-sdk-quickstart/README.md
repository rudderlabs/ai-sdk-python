# Claude Agent SDK quickstart

`tracked_query` is a drop-in for `claude_agent_sdk.query()`: it yields the same messages and emits the events from the final `ResultMessage`. Cost and per-model usage come from the SDK, so no prices are needed. The agent gets one tool, `lookup_order`, on a real local MCP server (`mcp_server.py`, built on the `mcp` package) configured as `orders`, and no built-in Claude Code tools.

## Run

```bash
cp .env.example .env    # RUDDERSTACK_WRITE_KEY, RUDDERSTACK_DATA_PLANE_URL, ANTHROPIC_API_KEY
uv run python main.py
```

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

From the repository root. The first runs both transports against `spec/fixtures/cassettes/examples/python-claude-agent-sdk-mcp.json`, a recording of a real run replayed by the mock LLM server, and checks every event field against the recorded calls, including `mcp_server: "orders"` on the tool. The second runs the example against the mock model (which always uses the tool once) and a mock 429 (`response_status: error`, `error_type: rate_limit`, exit code 1).

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | Before the first model call | `feature: claude_agent_example`, `prompt_text`; `context.wrapperLibrary.integration: claude-agent-sdk` |
| `ai_response_received` | After the final `ResultMessage` | `response_status: success`; `llm_call_count` (one per API call, at least 2); `tool_call_count` at least 1; `tool_breakdown` row `{"tool_name": "lookup_order", "mcp_server": "orders", "call_count": 1}`; `total_cost_usd` from the SDK (greater than 0); no `total_reasoning_tokens`; `response_text` |

Against the real API over stdio, through the recording proxy, with the events checked against that recording (skipped without `ANTHROPIC_API_KEY`):

```bash
uv run pytest tests/e2e/test_examples_agents.py -m live -k claude_mcp
```

Content capture is on, so events carry prompt and answer text. The library default is off: review for PII before enabling it in production.
