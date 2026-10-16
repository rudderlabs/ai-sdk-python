# Google Gen AI quickstart

Wraps a `google.genai.Client` with `wrap_google_genai`. A Gemini chat calls a `get_weather` function, gets the result back and streams the answer, all in one `ai_interaction`. The example registers a price for `gemini-3.5-flash-lite` (replace it with your rates), so the event carries `total_cost_usd`.

## Run

```bash
cp .env.example .env   # then fill in the real values
uv run main.py
```

Set `GEMINI_MODEL` to use another model (default `gemini-3.5-flash-lite`). For Vertex AI, create the client with `genai.Client(vertexai=True, project=..., location=...)`; its calls report provider `google.vertex`, so register a price with `provider="google.vertex"` for them.

## Events sent

| Event | Count | Notes |
| --- | --- | --- |
| `ai_user_prompt_created` | 1 | |
| `ai_response_received` | 1 | `llm_call_count: 2`, `tool_call_count: 1`, thinking tokens as `total_reasoning_tokens` (inside `total_output_tokens`) |

## Test without keys

`uv run pytest -m e2e` runs this example with the real `google-genai` client against the local mock server, which replays [`spec/fixtures/cassettes/google-genai.json`](../../spec/fixtures/cassettes/google-genai.json), and checks every event field against that cassette. The cassette was recorded from the real Gemini API (`gemini-3.5-flash-lite`) and scrubbed.
