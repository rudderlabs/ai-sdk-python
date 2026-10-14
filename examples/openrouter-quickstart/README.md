# OpenRouter quickstart

Wraps an `openai.OpenAI` client pointed at OpenRouter with `wrap_openai(provider="openrouter")` and streams one answer.

## Run

```bash
cp .env.example .env   # then fill in the real values
uv run main.py
```

## Events sent

| Event | Count | Notes |
| --- | --- | --- |
| `ai_user_prompt_created` | 1 | |
| `ai_response_received` | 1 | `primary_provider` is the served model's vendor (`openai/gpt-oss-20b` -> `openai`), `primary_model` the full name; cost is OpenRouter's `usage.cost` (`0` on `:free` models), ahead of any registered price |

OpenRouter sends usage on every stream: its final chunk carries `usage` and one choice with an empty delta repeating `finish_reason`, counted once. CI replays `spec/fixtures/cassettes/examples/python-openrouter-quickstart.json`; the live workflow runs it when `OPENROUTER_API_KEY` is set.
