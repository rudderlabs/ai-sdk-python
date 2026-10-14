# OpenAI retry

The OpenAI client with `max_retries=1`: when its first attempt gets HTTP 429 and the retry succeeds, the SDK retries inside one `create()` call, so `ai_response_received` reports one successful call (`llm_call_count: 1`), priced once with the registered `gpt-4.1-mini` price.

```bash
cp .env.example .env
uv run python main.py
```

A live provider cannot be made to throttle exactly once, so the retry itself is checked by `uv run pytest tests/e2e/test_examples_openai_providers.py -m e2e`, which replays the synthetic `spec/fixtures/cassettes/examples/node-openai-retry.json` (429, then success) through the real client. Against the live API the example usually answers on the first attempt.
