# Provider retries

The Anthropic client retries a throttled call (429, then success) inside one `messages.create()`. The wrapper sees one call, so `ai_response_received` reports `llm_call_count: 1` with the usage and cost of the reply that answered. When the retries are used up, it reports `response_status: error` with `error_type: rate_limit`.

## Run

```bash
cp .env.example .env
uv run python main.py
```

## Test without keys

```bash
uv run pytest tests/e2e/test_examples_anthropic.py -m e2e -k provider_retries
```

From the repository root: the mock LLM server answers with a 429 first, then the recorded answer from `spec/fixtures/cassettes/examples/node-provider-retries.json`; every event field and the cost are checked against the cassette. A second test returns 429s until the retries are used up.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | The question | `feature: provider_retries_example`, `prompt_text` |
| `ai_response_received` | Answer after a retried 429 | `response_status: success`, `llm_call_count: 1`, the answering reply's tokens, `total_cost_usd` priced once |
| `ai_response_received` | Retries used up (three 429s) | `response_status: error`, `error_type: rate_limit`, `llm_call_count: 1`; the script exits with code 1 |

Against the real API, through the recording proxy, with the events checked against that recording (skipped without `ANTHROPIC_API_KEY`; a real run is usually not throttled):

```bash
uv run pytest tests/e2e/test_examples_anthropic.py -m live -k provider_retries
```

Content capture is on, so events carry prompt and answer text. The library default is off: review for PII before enabling it in production.
