# OpenAI Responses

`wrap_openai` on the Responses API with a reasoning model (default `gpt-5-mini`):

1. One answer: a streamed `lookup_order` function call, then its output sent back with `previous_response_id` and streamed.
2. A follow-up chained to that answer with `max_output_tokens: 16`: a reasoning model can spend it all on reasoning, so the response ends `incomplete`.

The price for the model is in `prices.py`.

## Run

```bash
cp .env.example .env    # OPENAI_API_KEY; optionally OPENAI_MODEL, OPENAI_BASE_URL
uv run python main.py
```

## Test without keys

```bash
uv run pytest tests/e2e/test_examples_openai_providers.py -m e2e -k openai_responses
```

From the repository root: replays `spec/fixtures/cassettes/examples/node-openai-responses.json` (shared with the Node.js SDK) through the real OpenAI client and checks every event field, the cost and the `previous_response_id` chaining against it. A second test answers with a 429 `insufficient_quota` and checks the error event.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | Each of the two questions | `feature: responses_example`, `intent` (`order_status`, `delivery_options`), `prompt_text` |
| `ai_response_received` | First answer (tool loop) | `primary_provider: openai`, `llm_call_count: 2`, `tool_call_count: 1`, `total_reasoning_tokens`, `total_cost_usd` from `prices.py` |
| `ai_response_received` | Follow-up | `llm_call_count: 1`, `finish_reason: length` (response `incomplete`), `total_reasoning_tokens` |
| `ai_response_received` | 429 from the API | `response_status: error`, `error_type: rate_limit`; the script exits with code 1 |

Against the real API, through the recording proxy, with the events checked against that recording (skipped without `OPENAI_API_KEY`):

```bash
uv run pytest tests/e2e/test_examples_openai_providers.py -m live -k openai_responses
```

Content capture is on, so events carry prompt and answer text. The library default is off: review for PII before enabling it in production.
