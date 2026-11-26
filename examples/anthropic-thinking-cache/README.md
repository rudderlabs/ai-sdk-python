# Anthropic thinking and prompt caching

Two answers on Claude Haiku 4.5 with extended thinking (`budget_tokens: 1024`) and a ~5,600-token system prompt (`handbook.txt`) cached for one hour (`cache_control: {"type": "ephemeral", "ttl": "1h"}`):

1. A plain answer writes the system prompt to the cache. 2. A streamed answer (`messages.stream()`) reads it.

## Run

See [Setup](../README.md#setup).

Set `ANTHROPIC_API_KEY`.

## Test without keys

```bash
uv run pytest tests/e2e/test_examples_anthropic.py -m e2e -k thinking_cache
```

Replays `spec/fixtures/cassettes/examples/node-anthropic-thinking-cache.json` and checks each event field and cost. Also checks retry exhaustion after 429s.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | Each of the two questions | `feature: thinking_cache_example`, `prompt_text` |
| `ai_response_received` | First answer (writes the cache) | `total_cache_write_tokens` > 0 (included in `total_input_tokens`), `total_reasoning_tokens` (thinking, part of the output tokens), `total_cost_usd` with the writes at `cache_write_1h_per_mtok` (see `prices.py`) |
| `ai_response_received` | Second answer, streamed (reads the cache) | `total_cached_input_tokens` equal to the first answer's cache writes, `total_reasoning_tokens`, `response_text` without the thinking |
| `ai_response_received` | Retries used up (429s) | `response_status: error`, `error_type: rate_limit`; the script exits with code 1 |

Live test against the real API. Requires `ANTHROPIC_API_KEY`:

```bash
uv run pytest tests/e2e/test_examples_anthropic.py -m live -k thinking_cache
```

Answer text leaves the thinking out.
