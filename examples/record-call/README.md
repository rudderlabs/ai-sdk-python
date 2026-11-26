# Manual instrumentation with record_call

Calls Cohere's [Chat API v2](https://docs.cohere.com/reference/chat) over HTTP with `httpx`. It reports the call manually inside `ai_interaction`.

Use `interaction.record_call(provider="cohere", model=..., input_tokens=..., output_tokens=..., finish_reason=...)`. Token counts come from Cohere's `usage.billed_units`. `register_price` in `prices.py` supplies `total_cost_usd`. Failed requests use `error_type` and `usage_known=False`, so they stay unpriced.

Events carry `context.wrapperLibrary.integration: manual`; pass `integration=` to `record_call` to name your own adapter.

## Run

See [Setup](../README.md#setup).

Set `COHERE_API_KEY`. `COHERE_BASE_URL` optionally overrides the endpoint.

## Test without keys

```bash
uv run pytest tests/e2e/test_examples_record_call.py -m e2e -k record_call
```

Checks the request to a local `POST /v2/chat` stand-in using Cohere's documented response shape. Checks reported tokens and cost at the registered price. Also checks an unpriced 429 error.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | The question | `feature: record_call_example`, `prompt_text` |
| `ai_response_received` | The answer | `primary_provider: cohere`, `primary_model: command-a-03-2025`, `llm_call_count: 1`, `finish_reason: stop`, `total_input_tokens` / `total_output_tokens` from `billed_units`, `total_cost_usd` at the registered price |
| `ai_response_received` | 429 from Cohere | `response_status: error`, `error_type: rate_limit`, no `total_cost_usd`; the script exits with code 1 |

No live test.
