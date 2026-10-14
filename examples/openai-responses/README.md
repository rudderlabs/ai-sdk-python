# OpenAI Responses

`wrap_openai` on the Responses API with a reasoning model (default `gpt-5-mini`):

1. One answer: a streamed `lookup_order` function call, then its output sent back with `previous_response_id` and streamed. `llm_call_count: 2`, `tool_call_count: 1`, reasoning tokens.
2. A follow-up chained to that answer with `max_output_tokens: 16`: a reasoning model can spend it all on reasoning, so the response ends `incomplete` (`finish_reason: length`).

The price for the model is in `prices.py`.

```bash
cp .env.example .env
uv run python main.py
```

`uv run pytest tests/e2e/test_examples_openai_providers.py -m e2e` replays `spec/fixtures/cassettes/examples/node-openai-responses.json` through the real OpenAI client and checks every event field and the cost against it.
