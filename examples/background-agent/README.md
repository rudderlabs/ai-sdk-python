# Background agent

Tracks a scheduled Claude job with `ai_task("alert-triage")`. It runs a nested `ai_task("alert-summary")` for each alert.

Both tasks are system-triggered, so `ai_user_prompt_created` is absent and `userId` is unset. `account_id` names the customer. `on_behalf_of` names the human the job serves. The run flushes on exit so cron jobs and Lambda deliver events before stopping.

## Run

See [Setup](../README.md#setup).

Set `ANTHROPIC_API_KEY`. `ANTHROPIC_MODEL` optionally overrides the model.

## Test without keys

```bash
uv run pytest tests/e2e/test_examples.py -m e2e -k background_agent
```

Checks both task events against the schema. Also checks that both 429 errors are flushed before exit code 1.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_response_received` | The sub-task ends (sent first) | `task_name: alert-summary`, `trigger_source: agent`, `parent_interaction_id` = the run's `interaction_id`, the run's `conversation_id`, `account_id: acme-workspace`, `on_behalf_of: user_42`, `response_text` |
| `ai_response_received` | The run ends | `task_name: alert-triage`, `trigger_source: schedule`, no `parent_interaction_id`, `account_id: acme-workspace`, `on_behalf_of: user_42`, `outcome: resolved`, `llm_call_count: 1`, `total_cost_usd` |

Both: `trigger: system`, no `userId`, `anonymousId: ai_system`, `context.wrapperLibrary.integration: anthropic`. On a provider error both have `response_status: error` and `error_type: rate_limit`.

Live test against the real API. Requires `ANTHROPIC_API_KEY`:

```bash
uv run pytest tests/e2e/test_examples.py -m live -k background_agent
```
