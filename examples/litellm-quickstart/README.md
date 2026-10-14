# LiteLLM quickstart

Instruments the LiteLLM SDK with `instrument_litellm()` and makes one `litellm.completion` call with `fallbacks=`: the first model fails, the fallback answers. The answer is one call, from the model that served it, with `requested_model` naming the one asked for.

## Run

```bash
cp .env.example .env   # then fill in the real values
uv run main.py
```

It is not a workspace member: LiteLLM 1.83.1 and later require `openai<3`, and the other examples use openai 3. `uv run` gives it its own environment.

By default it calls a LiteLLM proxy on `http://127.0.0.1:4000` in front of Ollama (`tests/litellm/config.yaml`, as CI runs it).

## Events sent

| Event | Count | Notes |
| --- | --- | --- |
| `ai_user_prompt_created` | 1 | |
| `ai_response_received` | 1 | `llm_call_count: 1` although LiteLLM sent two requests; `usage_breakdown[0].requested_model` is the failed model |

Cost is LiteLLM's `response_cost` when it prices the model, else a registered price, else omitted.
