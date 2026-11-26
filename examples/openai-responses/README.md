# OpenAI Responses

`wrap_openai` on the Responses API with a reasoning model (default `gpt-5-mini`):

1. One answer: a streamed `lookup_order` function call, then its output sent back with `previous_response_id` and streamed. 2. A follow-up chained to that answer with `max_output_tokens: 16`: a reasoning model can spend it all on reasoning, so the response ends `incomplete`.

The price for the model is in `prices.py`.

## Run

See [Setup](../README.md#setup).

Set `OPENAI_API_KEY`. `OPENAI_MODEL` optionally overrides the model. `OPENAI_BASE_URL` optionally overrides the endpoint.

## Test without keys

```bash
uv run pytest tests/e2e/test_examples_openai_providers.py -m e2e -k openai_responses
```

Replays `spec/fixtures/cassettes/examples/node-openai-responses.json` through the real OpenAI client. Checks each event field, cost and `previous_response_id` chaining. Also checks a 429 `insufficient_quota` error.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | Each of the two questions | `feature: responses_example`, `intent` (`order_status`, `delivery_options`), `prompt_text` |
| `ai_response_received` | First answer (tool loop) | `primary_provider: openai`, `llm_call_count: 2`, `tool_call_count: 1`, `total_reasoning_tokens`, `total_cost_usd` from `prices.py` |
| `ai_response_received` | Follow-up | `llm_call_count: 1`, `finish_reason: length` (response `incomplete`), `total_reasoning_tokens` |
| `ai_response_received` | 429 from the API | `response_status: error`, `error_type: rate_limit`; the script exits with code 1 |

Live test against the real API. Requires `OPENAI_API_KEY`:

```bash
uv run pytest tests/e2e/test_examples_openai_providers.py -m live -k openai_responses
```
