# Anthropic quickstart

Wraps an `anthropic.Anthropic` client with `wrap_anthropic`. The first answer runs a tool loop (two model calls), which still produces one `ai_response_received`. The second uses the `messages.stream()` helper.

## Run

```bash
cp .env.example .env   # then fill in the real values
uv run main.py
```

## Events sent

| Event | Count | Notes |
| --- | --- | --- |
| `ai_user_prompt_created` | 2 | |
| `ai_response_received` | 2 | the first has `llm_call_count: 2`, `tool_call_count: 1`, `outcome: resolved` |

Anthropic cache reads and writes are folded into `total_input_tokens`; cache reads also appear in `total_cached_input_tokens`.
