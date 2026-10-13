# OpenAI Agents quickstart

Runs an OpenAI Agents SDK workflow with one local function tool and reports the whole run as one RudderStack AI interaction via `run_agent_sync` and `wrap_openai`.

## Prerequisites

- Python 3.12 or later.
- `OPENAI_API_KEY` for live OpenAI runs, or `OPENAI_BASE_URL` pointed at the local mock server.
- RudderStack write key and data plane URL.

## Run

```bash
cp .env.example .env   # then fill in the real values
uv run main.py
```

For local mock runs from this repository, start `python tests/mock_server.py --port 8787` and set `OPENAI_BASE_URL=http://127.0.0.1:8787/v1`.

The example sets `OPENAI_AGENTS_DISABLE_TRACING=1` in `.env.example` because RudderStack event validation does not require OpenAI's separate Agents trace export. To opt back into OpenAI Agents tracing, remove that variable and pass an explicit `RunConfig` to the helper.

## Events sent

| Event | Count | Notes |
| --- | --- | --- |
| `ai_user_prompt_created` | 1 | Carries the prompt and the example conversation ID. |
| `ai_response_received` | 1 | `integration: openai-agents`, `primary_provider: openai`, token totals, `usage_breakdown.agent_name: weather_agent`, and `tool_breakdown` for `get_weather`. |

No prices are registered, so the events carry tokens and no cost. See the main README for `register_price`.
