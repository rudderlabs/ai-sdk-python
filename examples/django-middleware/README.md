# Django middleware

A one-file Django app uses `rudderstack.ai.middleware.DjangoAIContextMiddleware` in `MIDDLEWARE`. Its `/api/chat` view answers with `wrap_openai`.

Each request runs inside `ai_context(request=...)`. Identity comes from the RudderStack JavaScript SDK v3 cookies. `rl_anonymous_id` supplies `anonymousId`. `rl_session` supplies `context.sessionId`. `rl_user_id` supplies a fallback `userId`. The model's price is registered in `main.py`.

With authentication, pass `user_id=` (the signed-in user) to `ai_interaction`: explicit values win over the cookies, and `rl_user_id` is set by the browser.

## Run

See [Setup](../README.md#setup).

Set `OPENAI_API_KEY`. The development server defaults to http://127.0.0.1:8000. `PORT` overrides the port.

From a page that loads the RudderStack JavaScript SDK on the same site, or with its cookies copied from the browser:

```bash
curl -s http://127.0.0.1:8000/api/chat -H 'content-type: application/json' \
  -H 'cookie: rl_anonymous_id=<value>; rl_session=<value>' -d '{"message": "Where is my refund?"}'
```

## Test without keys

```bash
uv run pytest tests/e2e/test_examples_middleware.py -m e2e -k django
```

Posts a chat request with JavaScript SDK cookies. Checks `anonymousId`, `userId` and `context.sessionId` on both events. Also checks the view's 502 response and error event after a 429.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | A POST to `/api/chat` | `anonymousId` and `context.sessionId` from the cookies, `feature: django_chat`, `prompt_text` |
| `ai_response_received` | The answer | the same identity, `primary_provider: openai`, `llm_call_count: 1`, `total_cost_usd` from the registered price |
| `ai_response_received` | 429 from OpenAI | `response_status: error`, `error_type: rate_limit`; the view answers 502 |

No live test.
