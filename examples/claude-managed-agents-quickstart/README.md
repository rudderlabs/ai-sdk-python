# Claude Managed Agents quickstart

A Claude Managed Agents session on `claude-haiku-5-5` runs `echo hi` with the built-in bash tool, calls a custom `get_weather` tool the app answers, then replies. `track_session_events` reads the session's event stream and reports the turn as one answer with both model requests and both tools. The example registers a price for `claude-haiku-5-5` (replace it with your rates).

## Run

```bash
cp .env.example .env    # RUDDERSTACK_WRITE_KEY, RUDDERSTACK_DATA_PLANE_URL, ANTHROPIC_API_KEY; optionally ANTHROPIC_MODEL
uv run python main.py
```

The example creates an environment and an agent on each run; set `MANAGED_ENVIRONMENT_ID` and `MANAGED_AGENT_ID` to reuse ones you created before.

## Test without keys

```bash
uv run pytest tests/e2e/test_examples_managed_agents.py -m e2e
```

From the repository root: replays `spec/fixtures/cassettes/claude-managed-agents-tools.json` (recorded live, shared with the Node.js SDK) through the local mock server and checks the answer's tokens, cost and tools, and that a rate-limited session delivers the error event before the script exits with code 1.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | The turn's `user.message` | `feature: managed_agents_example`, `conversation_id` (the session ID), `prompt_text` |
| `ai_response_received` | The session goes idle (`end_turn`) | `response_status: success`, `llm_call_count: 2`, `tool_call_count: 2`, `tool_breakdown` (`bash`, `get_weather`), `primary_model`, `total_cost_usd`, `response_text` |

Every event has the forwarded `anonymousId` and `context.wrapperLibrary.integration: claude-managed-agents`.
