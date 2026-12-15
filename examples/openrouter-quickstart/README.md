# OpenRouter quickstart

Wraps an `openai.OpenAI` client pointed at OpenRouter with `wrap_openai(provider="openrouter")` and streams one answer. The call is reported under the served model's vendor, with OpenRouter's own `usage.cost` ahead of any registered price.

## Run

See [Setup](../README.md#setup).

Set `OPENROUTER_API_KEY`. `OPENROUTER_BASE_URL` optionally overrides the endpoint.

`OPENROUTER_MODEL` defaults to `openai/gpt-oss-20b:free`. OpenRouter sends usage on every stream: its final chunk carries `usage` and one choice with an empty delta repeating `finish_reason`, counted once.

## Test without keys

```bash
uv run pytest tests/e2e/test_examples.py -m e2e -k openrouter
```

Replays `spec/fixtures/cassettes/examples/python-openrouter-quickstart.json` and checks each event field. Includes `total_cost_usd: 0` and `total_cost_source: reported` from OpenRouter's `usage.cost`. Also checks delivery of a 429 error before exit code 1.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | Start of the interaction | `feature: openrouter_quickstart`, `prompt_text` |
| `ai_response_received` | After the streamed answer | `response_status: success`, `primary_provider` is the served model's vendor (`openai/gpt-oss-20b` -> `openai`), `primary_model` the full name, `total_cost_usd` from OpenRouter's `usage.cost` (`0` on `:free` models), `total_cost_source: reported`, `response_text` |
| `ai_response_received` (provider error) | A failed call | `response_status: error`, `error_type: rate_limit` |

Both events have `userId: user_42`, the forwarded `anonymousId`, and `context.wrapperLibrary.integration: openai`.

Live test against the real API. Requires `OPENROUTER_API_KEY`:

```bash
uv run pytest tests/e2e/test_examples.py -m live -k openrouter
```
