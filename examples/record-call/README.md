# Manual instrumentation with record_call

For a provider no wrapper covers: the app calls [Cohere's Chat API (v2)](https://docs.cohere.com/reference/chat) over plain HTTP with `httpx` inside `ai_interaction(...)` and reports the call itself with `interaction.record_call(provider="cohere", model=..., input_tokens=..., output_tokens=..., finish_reason=...)`. The tokens are Cohere's `usage.billed_units`; `register_price` (in `prices.py`) turns them into `total_cost_usd`. A failed request is recorded with `error_type` and `usage_known=False`, so it stays unpriced.

Events carry `context.wrapperLibrary.integration: manual`; pass `integration=` to `record_call` to name your own adapter.

## Run

```bash
cp .env.example .env    # COHERE_API_KEY, RUDDERSTACK_WRITE_KEY, RUDDERSTACK_DATA_PLANE_URL
uv run main.py
```

## Test without keys

```bash
uv run pytest tests/e2e/test_examples_record_call.py -m e2e -k record_call
```

From the repository root: points the example at a local stand-in for `POST /v2/chat` (Cohere's documented response shape) and the mock data plane, and checks the request, the reported tokens and the cost at the registered price. A second test answers with a 429 and checks the unpriced error event.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | The question | `feature: record_call_example`, `prompt_text` |
| `ai_response_received` | The answer | `primary_provider: cohere`, `primary_model: command-a-03-2025`, `llm_call_count: 1`, `finish_reason: stop`, `total_input_tokens` / `total_output_tokens` from `billed_units`, `total_cost_usd` at the registered price |
| `ai_response_received` | 429 from Cohere | `response_status: error`, `error_type: rate_limit`, no `total_cost_usd`; the script exits with code 1 |

No live test.

Content capture is on, so events carry prompt and answer text. The library default is off: review for PII before enabling it in production.
