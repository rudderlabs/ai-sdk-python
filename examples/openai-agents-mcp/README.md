# OpenAI Agents SDK with an MCP server

An agent (`tracked_run`) answers two questions with the `list_destinations` tool of [`../mcp-server`](../mcp-server), started once over stdio (`MCPServerStdio`) and kept open for both. `tool_meta_resolver=rudderstack_mcp_tool_meta()` puts each answer's `interaction_id` and `trace_id` (`com.rudderstack/trace_id`) in the `_meta` of every `tools/call`, so the server's `mcp_tool_called` joins the agent's `ai_response_received` on `interaction_id` and `trace_id`. When a span processor registered with `link_trace_id=True` linked the `trace_id`, it also sends the active span's `traceparent`.

```bash
cp .env.example .env   # OpenAI API key, RudderStack write key and data plane URL
uv run main.py
```

The agent and the server it starts send to the same source.

## Events sent

| Event | Count | Sent by | Notes |
| --- | --- | --- | --- |
| `ai_user_prompt_created` | 2 | agent | |
| `ai_response_received` | 2 | agent | `tool_call_count: 1`, `trace_id` from `tracking` |
| `mcp_client_seen` | 1 | server | one server instance for the whole run |
| `mcp_tool_called` | 2 | server | `interaction_id` and `trace_id` of the answer that made the call, `call_index: 0` |

## Test

From the repository root. Against the scripted mock model and the mock data plane, asserting the join field by field and every event against the v0.4 schema (CI):

```bash
uv run pytest -m e2e tests/e2e/test_examples_mcp.py::test_openai_agents_mcp_example_joins_the_server_events
```

Against the OpenAI API and your data plane (skipped, with the missing names, when a variable is unset):

```bash
OPENAI_API_KEY=<key> RUDDERSTACK_WRITE_KEY=<write-key> RUDDERSTACK_DATA_PLANE_URL=<data-plane-url> uv run pytest -m live tests/e2e/test_examples_mcp.py::test_openai_agents_mcp_example_live
```
