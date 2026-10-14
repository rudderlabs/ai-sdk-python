# Anthropic thinking and prompt caching

Two answers on Claude Haiku 4.5 with extended thinking (`budget_tokens: 1024`) and a ~5,600-token system prompt (`handbook.txt`) cached for one hour (`cache_control: {"type": "ephemeral", "ttl": "1h"}`):

1. A plain answer writes the system prompt to the cache.
2. A streamed answer (`messages.stream()`) reads it.

Each `ai_response_received` reports the thinking tokens as `total_reasoning_tokens` (they are part of the output tokens), the cache write or read, and a cost that prices one-hour writes at `cache_write_1h_per_mtok` (see `prices.py`).

```bash
cp .env.example .env
uv run python main.py
```

Content capture is on, so events carry prompt and answer text (the answer leaves the thinking out). The library default is off: review for PII before enabling it in production.
