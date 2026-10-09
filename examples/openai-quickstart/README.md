# OpenAI quickstart

Wraps an `openai.OpenAI` client with `wrap_openai` and tracks two answers (one plain, one streamed) plus a thumbs-up.

## Run

```bash
cp .env.example .env   # then fill in the real values
uv run main.py
```

`uv run` installs this example and `rudderstack-ai` from the local checkout into the repository's workspace environment.

## Events sent

| Event | Count | Notes |
| --- | --- | --- |
| `ai_user_prompt_created` | 2 | one per `ai_interaction` |
| `ai_response_received` | 2 | tokens, latency, model; `outcome` on the first, `time_to_first_token_ms` on the streamed one |
| `ai_user_action` | 1 | `feedback_given`, joined by `interaction_id` |

No prices are registered, so the events carry tokens and no cost. See the main README for `register_price`.
