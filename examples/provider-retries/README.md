# Provider retries

The Anthropic client retries a throttled call (429, then success) inside one `messages.create()`. The wrapper sees one call, so `ai_response_received` reports `llm_call_count: 1` with the usage and cost of the reply that answered. When the retries are used up, it reports `response_status: error` with `error_type: rate_limit`.

```bash
cp .env.example .env
uv run python main.py
```

The test replays a 429 from the mock, then the recorded answer (`spec/fixtures/cassettes/examples/node-provider-retries.json`). Content capture is on; the library default is off: review for PII before enabling it in production.
