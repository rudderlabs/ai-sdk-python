# Django middleware

A one-file Django app with `rudderstack.ai.middleware.DjangoAIContextMiddleware` in `MIDDLEWARE`. Every request runs inside `ai_context(request=...)`, so the interaction in the `/api/chat` view takes its identity from the RudderStack JavaScript SDK (v3) cookies the browser sends: `anonymousId` from `rl_anonymous_id`, `context.sessionId` from `rl_session`, and `userId` from `rl_user_id` as a fallback. The view answers with a `wrap_openai` client; the model's price is registered in `main.py`.

With authentication, pass `user_id=` (the signed-in user) to `ai_interaction`: explicit values win over the cookies, and `rl_user_id` is set by the browser.

## Run

```bash
cp .env.example .env    # OPENAI_API_KEY, RUDDERSTACK_WRITE_KEY, RUDDERSTACK_DATA_PLANE_URL
uv run main.py          # Django's dev server on http://127.0.0.1:8000 (or $PORT)
```

From a page that loads the RudderStack JavaScript SDK on the same site, or with its cookies copied from the browser:

```bash
curl -s http://127.0.0.1:8000/api/chat -H 'content-type: application/json' \
  -H 'cookie: rl_anonymous_id=<value>; rl_session=<value>' -d '{"message": "Where is my refund?"}'
```

## Test without keys

```bash
uv run pytest tests/e2e/test_examples_middleware.py -m e2e -k django
```

From the repository root: starts the dev server against the mock OpenAI API and data plane, posts one chat request with JavaScript SDK cookies, and checks that both events carry the cookies' `anonymousId`, `userId` and `context.sessionId`. A second test answers with a 429 and checks the view's 502 and the error event.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | A POST to `/api/chat` | `anonymousId` and `context.sessionId` from the cookies, `feature: django_chat`, `prompt_text` |
| `ai_response_received` | The answer | the same identity, `primary_provider: openai`, `llm_call_count: 1`, `total_cost_usd` from the registered price |
| `ai_response_received` | 429 from OpenAI | `response_status: error`, `error_type: rate_limit`; the view answers 502 |

No live test.

Content capture is on, so events carry prompt and answer text. The library default is off: review for PII before enabling it in production.
