# Background agent

A scheduled job with no user waiting on it: `ai_task("alert-triage")` triages alerts with Claude and runs one nested `ai_task("alert-summary")` per alert. Both are `system`-triggered, so no `ai_user_prompt_created` is sent and `userId` stays unset; the customer goes in `account_id` and the human the job works for in `on_behalf_of`. The run flushes the RudderStack client when it exits, so a cron job or Lambda delivers its events before it stops.

## Run

```bash
cp .env.example .env    # ANTHROPIC_API_KEY, RUDDERSTACK_WRITE_KEY, RUDDERSTACK_DATA_PLANE_URL; optionally ANTHROPIC_MODEL
uv run python main.py
```

## Test without keys

```bash
uv run pytest tests/e2e/test_examples.py -m e2e -k background_agent
```

From the repository root: the script runs against the mock LLM server (`tests/mock_server.py`) and the mock data plane, and both events are checked against the conformance schema. A second test rate-limits the model (429): both runs report the error and are flushed before the script exits with code 1.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_response_received` | The sub-task ends (sent first) | `task_name: alert-summary`, `trigger_source: agent`, `parent_interaction_id` = the run's `interaction_id`, the run's `conversation_id`, `account_id: acme-workspace`, `on_behalf_of: user_42`, `response_text` |
| `ai_response_received` | The run ends | `task_name: alert-triage`, `trigger_source: schedule`, no `parent_interaction_id`, `account_id: acme-workspace`, `on_behalf_of: user_42`, `outcome: resolved`, `llm_call_count: 1`, `total_cost_usd` |

Both: `trigger: system`, no `userId`, `anonymousId: ai_system`, `context.wrapperLibrary.integration: anthropic`. On a provider error both have `response_status: error` and `error_type: rate_limit`.

Against the real API, with the mock data plane (skipped without `ANTHROPIC_API_KEY`):

```bash
uv run pytest tests/e2e/test_examples.py -m live -k background_agent
```

Content capture is on, so events carry answer text. The library default is off: review for PII before enabling it in production.
