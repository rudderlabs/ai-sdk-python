# Provider retries

The Anthropic client retries a 429 inside one `messages.create()` call. The wrapper reports `llm_call_count: 1` with the answering reply's usage and cost.

After retry exhaustion, `ai_response_received` has `response_status: error` and `error_type: rate_limit`.

## Run

See [Setup](../README.md#setup).

Set `ANTHROPIC_API_KEY`.

## Test without keys

```bash
uv run pytest tests/e2e/test_examples_anthropic.py -m e2e -k provider_retries
```

Answers with a 429, then the recorded answer from `spec/fixtures/cassettes/examples/node-provider-retries.json`. Checks each event field and cost. Also checks retry exhaustion after repeated 429s.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | The question | `feature: provider_retries_example`, `prompt_text` |
| `ai_response_received` | Answer after a retried 429 | `response_status: success`, `llm_call_count: 1`, the answering reply's tokens, `total_cost_usd` priced once |
| `ai_response_received` | Retries used up (three 429s) | `response_status: error`, `error_type: rate_limit`, `llm_call_count: 1`; the script exits with code 1 |

Live test against the real API. Requires `ANTHROPIC_API_KEY`; a real run is usually not throttled:

```bash
uv run pytest tests/e2e/test_examples_anthropic.py -m live -k provider_retries
```
