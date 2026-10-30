# Deep Agents dogfood

A fast check of the multi-agent fields. By default it records two agents' calls and two tool calls by hand (`record_call`, `record_tool_call`, `record_tool_result`) against an in-memory analytics client, asserts agent rows, cache writes, MCP name splitting, `parent_tool` nesting, safe tool error types and measured durations, validates every event against `spec/ai-events-v0.4.schema.json`, and prints the `ai_response_received` properties. With `DOGFOOD_LIVE=1` it drives the same checks through a real Deep Agents graph (`support` delegating to a `researcher` subagent with `lookup_order`) on Claude.

## Run

No network or keys for the default path; nothing is sent to RudderStack (events stay in memory).

```bash
cd examples/deep_agents_dogfood
uv run python main.py
```

Live Deep Agents run (reads `ANTHROPIC_API_KEY` and optionally `ANTHROPIC_MODEL` from the environment; there is no `.env` file). Without the key it prints `SKIP: ...` and exits 0:

```bash
DOGFOOD_LIVE=1 ANTHROPIC_API_KEY=<your key> uv run python main.py
```

## Test without keys

No e2e test. A unit test runs the deterministic path from the repository root:

```bash
uv run pytest tests/test_tool_breakdown.py -k dogfood
```

It checks that `tool_breakdown` is set and that `usage_breakdown` has rows for `support` and `researcher`.

## Validate

Deterministic path:

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | When the interaction starts | Valid against the schema; `userId: dogfood`; `feature: multi_agent` |
| `ai_response_received` | When the interaction ends | `usage_breakdown` rows for `support` and `researcher` (`error_count` sums to 1); `total_cache_write_tokens: 25`; `tool_breakdown` row `lookup` with `mcp_server: orders`, `agent_name: researcher`, `parent_tool: task`, `error_count: 1`, `error_types: {"timeout": 1}`, `duration_ms: 12`, `measured_count: 1`, plus a `summarize` row |

Live path: the same two events, schema-valid, with `usage_breakdown` and `tool_breakdown` rows from the real graph (`support` and `researcher`, `lookup_order`).

No live test; run it with real keys (see Run) and check the table above.
