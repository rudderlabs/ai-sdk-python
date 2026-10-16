# Claude Agent SDK subagents

The main agent delegates through the `Agent` tool to a declared `researcher` subagent, which calls `lookup_order` on an in-process MCP server (`orders`, built with `create_sdk_mcp_server`). `tracked_query` reports the whole run as one answer: the subagent's messages carry `parent_tool_use_id`, so `usage_breakdown` and `tool_breakdown` name the subagent and the tool call that launched it. Background tasks are disabled (`CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1`) so the delegation stays in this one answer; cost comes from the SDK.

## Run

```bash
cp .env.example .env    # RUDDERSTACK_WRITE_KEY, RUDDERSTACK_DATA_PLANE_URL, ANTHROPIC_API_KEY
uv run python main.py
```

The SDK runs its bundled Claude Code CLI, which reads `ANTHROPIC_API_KEY` (and `ANTHROPIC_BASE_URL` if set) from the environment. `ANTHROPIC_MODEL` overrides the model (default `claude-haiku-4-5`).

## Test without keys

```bash
uv run pytest tests/e2e/test_examples_agents.py -m e2e -k claude_subagents
```

From the repository root: replays `spec/fixtures/cassettes/examples/python-claude-agent-sdk-subagents.json` (a real Anthropic recording through the CLI) through the mock LLM server, with a fresh `CLAUDE_CONFIG_DIR`, and checks every event field against the recorded calls, including the subagent's usage row and tool rows.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | Before the first model call | `feature: claude_subagents_example`, `prompt_text`; `context.wrapperLibrary.integration: claude-agent-sdk` |
| `ai_response_received` | After the final `ResultMessage` | `usage_breakdown` row with `agent_name: researcher` whose `call_count` and tokens are the subagent's calls (those after the main loop's `Agent` call, before its final answer); `tool_breakdown`: `lookup_order` with `agent_name: researcher`, `parent_tool: Agent`, `mcp_server: orders`, and an `Agent` row without `agent_name`; `total_cost_usd` from the SDK; no `total_reasoning_tokens` (the SDK reports no thinking split); `response_text` |

Against the real API, through the recording proxy, with the events checked against that recording (skipped without `ANTHROPIC_API_KEY`):

```bash
uv run pytest tests/e2e/test_examples_agents.py -m live -k claude_subagents
```

Content capture is on, so events carry prompt and answer text. The library default is off: review for PII before enabling it in production.
