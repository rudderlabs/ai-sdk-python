# Claude Agent SDK subagents

Tracks a main agent that delegates through `Agent` to a declared `researcher` subagent. `tracked_query` reports the run as one answer.

The researcher calls `lookup_order` on the in-process `orders` MCP server built with `create_sdk_mcp_server`. Its messages carry `parent_tool_use_id`. The usage and tool rows name the subagent and the tool call that launched it. `CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1` keeps delegation in one answer. Cost comes from the SDK.

## Run

See [Setup](../README.md#setup).

The SDK runs its bundled Claude Code CLI, which reads `ANTHROPIC_API_KEY` (and `ANTHROPIC_BASE_URL` if set) from the environment. `ANTHROPIC_MODEL` overrides the model (default `claude-haiku-4-5`).

## Test without keys

```bash
uv run pytest tests/e2e/test_examples_agents.py -m e2e -k claude_subagents
```

Replays `spec/fixtures/cassettes/examples/python-claude-agent-sdk-subagents.json`, recorded through the Claude CLI. Uses a fresh `CLAUDE_CONFIG_DIR`. Checks each event field, including subagent usage and tool rows.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | Before the first model call | `feature: claude_subagents_example`, `prompt_text`; `context.wrapperLibrary.integration: claude-agent-sdk` |
| `ai_response_received` | After the final `ResultMessage` | `usage_breakdown` row with `agent_name: researcher` whose `call_count` and tokens are the subagent's calls (those after the main loop's `Agent` call, before its final answer); `tool_breakdown`: `lookup_order` with `agent_name: researcher`, `parent_tool: Agent`, `mcp_server: orders`, and an `Agent` row without `agent_name`; `total_cost_usd` from the SDK; no `total_reasoning_tokens` (the SDK reports no thinking split); `response_text` |

Live test against the real API. Requires `ANTHROPIC_API_KEY`:

```bash
uv run pytest tests/e2e/test_examples_agents.py -m live -k claude_subagents
```
