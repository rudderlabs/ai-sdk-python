# Background agent

A scheduled job with no user waiting on it: `ai_task("alert-triage")` triages alerts with Claude and runs one nested `ai_task("alert-summary")` per alert. Both are `system`-triggered, so no `ai_user_prompt_created` is sent and `userId` stays unset; the customer goes in `account_id` and the human the job works for in `on_behalf_of`. The run flushes the RudderStack client when it exits, so a cron job or Lambda delivers its events before it stops.

## Run

```bash
cp .env.example .env   # then fill in the real values
uv run main.py
```

## Events sent

| Event | Count | Notes |
| --- | --- | --- |
| `ai_response_received` | 1 | the sub-task: `task_name: alert-summary`, `parent_interaction_id` = the run's `interaction_id`, `trigger_source: agent`, the run's `conversation_id`, `account_id` and `on_behalf_of` |
| `ai_response_received` | 1 | the run: `task_name: alert-triage`, `trigger_source: schedule`, `account_id: acme-workspace`, `on_behalf_of: user_42`, `outcome: resolved` |

All events have `trigger: system` and `anonymousId: ai_system`.
