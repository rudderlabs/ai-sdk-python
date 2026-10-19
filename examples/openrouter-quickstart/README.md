# OpenRouter quickstart

Wraps an `openai.OpenAI` client pointed at OpenRouter with `wrap_openai(provider="openrouter")` and streams one answer. The call is reported under the served model's vendor, with OpenRouter's own `usage.cost` ahead of any registered price.

## Run

```bash
cp .env.example .env    # RUDDERSTACK_WRITE_KEY, RUDDERSTACK_DATA_PLANE_URL, OPENROUTER_API_KEY; optionally OPENROUTER_MODEL, OPENROUTER_BASE_URL
uv run python main.py
```

`OPENROUTER_MODEL` defaults to `openai/gpt-oss-20b:free`. OpenRouter sends usage on every stream: its final chunk carries `usage` and one choice with an empty delta repeating `finish_reason`, counted once.

## Test without keys

```bash
uv run pytest tests/e2e/test_examples.py -m e2e -k openrouter
```

From the repository root: runs the example against the local mock server, replays `spec/fixtures/cassettes/examples/python-openrouter-quickstart.json` and checks every event field against it (including `total_cost_usd: 0` from OpenRouter's `usage.cost`), and checks that a provider 429 still delivers the error event before the script exits with code 1.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | Start of the interaction | `feature: openrouter_quickstart`, `prompt_text` |
| `ai_response_received` | After the streamed answer | `response_status: success`, `primary_provider` is the served model's vendor (`openai/gpt-oss-20b` -> `openai`), `primary_model` the full name, `total_cost_usd` from OpenRouter's `usage.cost` (`0` on `:free` models), `response_text` |
| `ai_response_received` (provider error) | A failed call | `response_status: error`, `error_type: rate_limit` |

Both events have `userId: user_42`, the forwarded `anonymousId`, and `context.wrapperLibrary.integration: openai`.

Against the real API, through the recording proxy, with the events checked against that recording (skipped without `OPENROUTER_API_KEY`):

```bash
uv run pytest tests/e2e/test_examples.py -m live -k openrouter
```

Content capture is on, so events carry prompt and answer text. The library default is off: review for PII before enabling it in production.
