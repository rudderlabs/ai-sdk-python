# Anthropic quickstart

Wraps an `anthropic.Anthropic` client with `wrap_anthropic`. The first answer runs a `lookup_order` tool loop (two model calls), which still produces one `ai_response_received`; the second uses the `messages.stream()` helper. The example registers a price for `claude-haiku-4-5` (replace it with your rates); for another `ANTHROPIC_MODEL`, register its price too.

## Run

```bash
cp .env.example .env    # RUDDERSTACK_WRITE_KEY, RUDDERSTACK_DATA_PLANE_URL, ANTHROPIC_API_KEY; optionally ANTHROPIC_MODEL, ANTHROPIC_BASE_URL
uv run python main.py
```

## Test without keys

```bash
uv run pytest tests/e2e/test_examples.py -m e2e -k anthropic-quickstart
```

From the repository root: runs the example against the local mock server, replays `spec/fixtures/cassettes/examples/python-anthropic-quickstart.json` and checks every event field and the cost against it, and checks that a provider 429 still delivers the error event before the script exits with code 1.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | Each of the 2 `ai_interaction`s | `feature: order_help`, `intent` (`refund_status`, then `small_talk`), `prompt_text` |
| `ai_response_received` | End of the tool-loop answer | `response_status: success`, `llm_call_count: 2`, `tool_call_count: 1`, `outcome: resolved`, `primary_provider: anthropic`, `total_cost_usd`, `response_text` |
| `ai_response_received` | End of the streamed answer | `llm_call_count: 1`, token totals, `total_cost_usd` |
| `ai_response_received` (provider error) | A failed call | `response_status: error`, `error_type: rate_limit` |

Anthropic cache reads and writes are folded into `total_input_tokens`; cache reads also appear in `total_cached_input_tokens`. Every event has `userId: user_42`, the forwarded `anonymousId`, and `context.wrapperLibrary.integration: anthropic`.

Against the real API, through the recording proxy, with the events checked against that recording (skipped without `ANTHROPIC_API_KEY`):

```bash
uv run pytest tests/e2e/test_examples.py -m live -k anthropic-quickstart
```

Content capture is on, so events carry prompt and answer text. The library default is off: review for PII before enabling it in production.
