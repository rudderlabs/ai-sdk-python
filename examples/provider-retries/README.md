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

After a retry, `ai_response_received` has `response_status: success`, `llm_call_count: 1`, the answering reply's tokens, and `total_cost_usd` priced once. With the retries used up, it has `response_status: error` and `error_type: rate_limit`, and the script exits with code 1.

Against the real API, through the recording proxy, with the events checked against that recording (skipped without `ANTHROPIC_API_KEY`; a real run is usually not throttled):

```bash
uv run pytest tests/e2e/test_examples_anthropic.py -m live -k provider_retries
```

Content capture is on, so events carry prompt and answer text. The library default is off: review for PII before enabling it in production.
