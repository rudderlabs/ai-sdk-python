# Cookieless bot and cron job

A Slack bot handler and a nightly cron job, both answering with a wrapped Anthropic client. Neither runs in a browser, so there are no cookies and no browser `anonymousId` to forward: each sets its identity and conversation explicitly.

- **Slack mention** (`ai_interaction`): `user_id` is the Slack user who mentioned the bot, `account_id` the Slack workspace, `conversation_id` `slack:<team>:<channel>:<thread_ts>`, so a thread is one conversation.
- **Daily digest** (`ai_task`): the system is the actor, so there is no `user_id`. `anonymous_id` is `workspace:<team>`, scoped to the workspace, with `account_id` and `conversation_id` `digest:<team>:<date>`.

## Why not leave identity out

An event with neither `userId` nor `anonymousId` is sent with `anonymousId: "ai_system"`, the same value for every bot, job and tenant. That is intended (machine activity never counts as a person's), but identity-based analytics then see all of it as one anonymous user: one "user" with every bot conversation, and journeys that merge across workspaces. Pass a tenant-scoped `anonymous_id` (or the real `user_id` when a person asked) and a stable `conversation_id` for every bot and job.

## Run

```bash
cd examples/cookieless-bot
cp .env.example .env    # ANTHROPIC_API_KEY, RUDDERSTACK_WRITE_KEY, RUDDERSTACK_DATA_PLANE_URL; optionally ANTHROPIC_MODEL
uv run python main.py
```

## Test without keys

```bash
uv run pytest tests/e2e/test_examples_runtime.py -m e2e -k cookieless_bot
```

From the repository root: replays `spec/fixtures/cassettes/examples/python-cookieless-bot.json`, a real recording, and checks each answer's tokens, model and cost (the registered 1/5 USD per 1M tokens) against it, and its identity and conversation against the handler inputs in `sample.py`.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | Slack mention, before the model call | `userId: U024BE7LH` (no `anonymousId`); `conversation_id: slack:T024BE7LD:C024BE91L:1760432400.000100`; `feature: support_bot`; `prompt_text` |
| `ai_response_received` | Slack mention answered | Same identity and `conversation_id`; `trigger: user`, `trigger_source: slack`, `account_id: T024BE7LD`; tokens and `total_cost_usd` |
| `ai_response_received` | Digest task ends (no prompt event) | `anonymousId: workspace:T024BE7LD` (no `userId`); `conversation_id: digest:T024BE7LD:2026-10-14`; `trigger: system`, `trigger_source: schedule`, `account_id: T024BE7LD`, `task_name: daily-digest`; tokens and `total_cost_usd` |

No event carries `anonymousId: ai_system`.

Against the real API, through the recording proxy, with the events checked against that recording (skipped without `ANTHROPIC_API_KEY`):

```bash
uv run pytest tests/e2e/test_examples_runtime.py -m live -k cookieless_bot
```

Content capture is on, so events carry prompt and answer text. The library default is off: review for PII before enabling it in production.
