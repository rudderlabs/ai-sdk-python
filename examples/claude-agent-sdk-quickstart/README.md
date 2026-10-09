# Claude Agent SDK quickstart

`tracked_query` is a drop-in for `claude_agent_sdk.query()`: it yields the same messages and emits the events from the final `ResultMessage`. Cost and per-model usage come from the SDK, so no prices are needed. The agent gets one in-process MCP tool and no built-in Claude Code tools.

## Run

```bash
cp .env.example .env   # then fill in the real values
uv run main.py
```

The SDK runs its bundled Claude Code CLI, which reads `ANTHROPIC_API_KEY` (and `ANTHROPIC_BASE_URL` if set) from the environment.

## Events sent

| Event | Count | Notes |
| --- | --- | --- |
| `ai_user_prompt_created` | 1 | |
| `ai_response_received` | 1 | `total_cost_usd` from the SDK, `llm_call_count` per API call, `tool_call_count` |
