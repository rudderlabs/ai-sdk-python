# Google Gen AI quickstart

Wraps `google.genai.Client` with `wrap_google_genai`. A Gemini chat calls `get_weather` and streams the answer in one `ai_interaction`.

The tool result is sent back before the stream starts. The registered `gemini-3.5-flash-lite` price supplies `total_cost_usd`. Replace it with your rates.

## Run

See [Setup](../README.md#setup).

Set `GEMINI_API_KEY`. `GEMINI_BASE_URL` optionally overrides the endpoint.

`GEMINI_MODEL` defaults to `gemini-3.5-flash-lite`. For Vertex AI, create the client with `genai.Client(vertexai=True, project=..., location=...)`; its calls report provider `gcp.vertex_ai`, so register a price with `provider="gcp.vertex_ai"` for them.

## Test without keys

```bash
uv run pytest tests/e2e/test_examples.py -m e2e -k google
```

Replays [`spec/fixtures/cassettes/google-genai.json`](../../spec/fixtures/cassettes/google-genai.json) through the real Google Gen AI client. The recording is scrubbed from a real `gemini-3.5-flash-lite` run. Checks each event field and cost. Also checks delivery of a 429 error before exit code 1.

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
