# Google Gen AI quickstart

Wraps a `google.genai.Client` with `wrap_google_genai`. A Gemini chat calls a `get_weather` function, gets the result back and streams the answer, all in one `ai_interaction`. The example registers a price for `gemini-3.5-flash-lite` (replace it with your rates), so the event carries `total_cost_usd`.

## Run

```bash
cp .env.example .env    # RUDDERSTACK_WRITE_KEY, RUDDERSTACK_DATA_PLANE_URL, GEMINI_API_KEY; optionally GEMINI_MODEL, GEMINI_BASE_URL
uv run python main.py
```

`GEMINI_MODEL` defaults to `gemini-3.5-flash-lite`. For Vertex AI, create the client with `genai.Client(vertexai=True, project=..., location=...)`; its calls report provider `gcp.vertex_ai`, so register a price with `provider="gcp.vertex_ai"` for them.

## Test without keys

```bash
uv run pytest tests/e2e/test_examples.py -m e2e -k google
```

From the repository root: runs the example with the real `google-genai` client against the local mock server, which replays [`spec/fixtures/cassettes/google-genai.json`](../../spec/fixtures/cassettes/google-genai.json) (recorded from the real Gemini API with `gemini-3.5-flash-lite`, scrubbed), and checks every event field and the cost against it. A second test checks that a provider 429 still delivers the error event before the script exits with code 1.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | Start of the interaction | `feature: google_genai_example`, `prompt_text` |
| `ai_response_received` | After the streamed answer | `response_status: success`, `primary_provider: gcp.gemini`, `primary_model`, `llm_call_count: 2`, `tool_call_count: 1`, `finish_reason: stop`, `time_to_first_token_ms`, `tool_breakdown` `[{tool_name: get_weather, call_count: 1, error_count: 0}]`, `usage_breakdown`, `total_cost_usd`, `response_text`; `total_reasoning_tokens` (inside `total_output_tokens`) only when the model reports thinking tokens |
| `ai_response_received` (provider error) | A failed call | `response_status: error`, `error_type: rate_limit` |

Both events have `userId: user_42`, the forwarded `anonymousId`, and `context.wrapperLibrary.integration: google-genai`.

Against the real API (skipped without `GEMINI_API_KEY`):

```bash
uv run pytest tests/e2e/test_examples.py -m live -k google
```

Content capture is on, so events carry prompt and answer text. The library default is off: review for PII before enabling it in production.
