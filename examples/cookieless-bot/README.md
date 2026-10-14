# Cookieless bot and cron job

A Slack bot handler and a nightly cron job, both answering with a wrapped Anthropic client. Neither runs in a browser, so there are no cookies and no browser `anonymousId` to forward: each sets its identity and conversation explicitly.

- **Slack mention** (`ai_interaction`): `user_id` is the Slack user who mentioned the bot, `account_id` the Slack workspace, `conversation_id` `slack:<team>:<channel>:<thread_ts>`, so a thread is one conversation.
- **Daily digest** (`ai_task`): the system is the actor, so there is no `user_id`. `anonymous_id` is `workspace:<team>`, scoped to the workspace, with `account_id` and `conversation_id` `digest:<team>:<date>`.

## Why not leave identity out

An event with neither `userId` nor `anonymousId` is sent with `anonymousId: "ai_system"`, the same value for every bot, job and tenant. That is intended (machine activity never counts as a person's), but identity-based analytics then see all of it as one anonymous user: one "user" with every bot conversation, and journeys that merge across workspaces. Pass a tenant-scoped `anonymous_id` (or the real `user_id` when a person asked) and a stable `conversation_id` for every bot and job.

Events sent: `ai_user_prompt_created` and `ai_response_received` for the mention, `ai_response_received` (`trigger: system`, `task_name: daily-digest`) for the digest.

## Run

```sh
cd examples/cookieless-bot
cp .env.example .env    # fill in ANTHROPIC_API_KEY, RUDDERSTACK_WRITE_KEY and RUDDERSTACK_DATA_PLANE_URL
uv run python main.py
```

## Test without keys

`uv run pytest -m e2e tests/e2e/test_examples_runtime.py` replays `spec/fixtures/cassettes/examples/python-cookieless-bot.json`, a real recording, and checks each answer's tokens, model and cost against it, and its identity and conversation against the handler inputs. `-m live` records against the real API and checks the events against that recording.
