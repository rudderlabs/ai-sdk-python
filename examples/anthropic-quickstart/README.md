# Anthropic quickstart

Wraps `anthropic.Anthropic` with `wrap_anthropic` for a tool-loop answer and a streamed answer. The `lookup_order` loop makes two model calls but sends one `ai_response_received`.

The streamed answer uses `messages.stream()`. Replace the registered `claude-haiku-4-5` price with your rates. Register a price for any `ANTHROPIC_MODEL` override.

## Run

See [Setup](../README.md#setup).

Set `ANTHROPIC_API_KEY`. `ANTHROPIC_BASE_URL` optionally overrides the endpoint.

## Test without keys

```bash
uv run pytest tests/e2e/test_examples.py -m e2e -k anthropic-quickstart
```

Replays `spec/fixtures/cassettes/examples/python-anthropic-quickstart.json` and checks each event field and cost. Also checks delivery of a 429 error before exit code 1.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | Each of the 2 `ai_interaction`s | `feature: order_help`, `intent` (`refund_status`, then `small_talk`), `prompt_text` |
| `ai_response_received` | End of the tool-loop answer | `response_status: success`, `llm_call_count: 2`, `tool_call_count: 1`, `outcome: resolved`, `primary_provider: anthropic`, `total_cost_usd`, `response_text` |
| `ai_response_received` | End of the streamed answer | `llm_call_count: 1`, token totals, `total_cost_usd` |
| `ai_response_received` (provider error) | A failed call | `response_status: error`, `error_type: rate_limit` |

Anthropic cache reads and writes are folded into `total_input_tokens`; cache reads also appear in `total_cached_input_tokens`. Every event has `userId: user_42`, the forwarded `anonymousId`, and `context.wrapperLibrary.integration: anthropic`.

Live test against the real API. Requires `ANTHROPIC_API_KEY`:

```bash
uv run pytest tests/e2e/test_examples.py -m live -k anthropic-quickstart
```
