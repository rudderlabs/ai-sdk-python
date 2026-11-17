# OpenAI quickstart

Wraps an `openai.OpenAI` client with `wrap_openai(..., stream_usage=True)` and tracks two answers (one plain, one streamed) plus a thumbs-up sent with `track_action`. No prices are registered, so the events carry tokens and no cost; see the main README for `register_price`.

## Run

```bash
cp .env.example .env    # RUDDERSTACK_WRITE_KEY, RUDDERSTACK_DATA_PLANE_URL, OPENAI_API_KEY; optionally OPENAI_MODEL, OPENAI_BASE_URL
uv run python main.py
```

`uv run` installs this example and `rudderstack-ai` from the local checkout into the repository's workspace environment. `OPENAI_BASE_URL` also points it at any OpenAI-compatible endpoint (the local mock, or Ollama with `OPENAI_MODEL=qwen3:1.7b`). `EMIT_SPANS=1` also sends one `ai_otel_span` per model call (`emit_spans`), the product-and-traces setup ([choose a setup](../../docs/tracing.md#choose-a-setup)).

## Test without keys

```bash
uv run pytest tests/e2e/test_examples.py -m e2e -k openai-quickstart
```

From the repository root: runs the example against the local mock server, replays `spec/fixtures/cassettes/examples/python-openai-quickstart.json` and checks every event field against it, and checks that a provider 429 (`insufficient_quota`) still delivers the error event before the script exits with code 1.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | Each of the 2 `ai_interaction`s | `feature: quickstart`, `intent` (`product_question`, then `haiku`), `input_method: text` on the first, `prompt_text` |
| `ai_response_received` | End of each interaction | `response_status: success`, `primary_provider: openai`, `primary_model`, token totals, `latency_ms`; `outcome: answered` on the first; `time_to_first_token_ms` on the streamed one; `response_text`; no `total_cost_usd` |
| `ai_user_action` | After the second answer | `action_type: feedback_given`, `action_details` `{feedback_type: thumbs, feedback_value: true}`, the second answer's `interaction_id`; `context.wrapperLibrary.integration: manual` |
| `ai_response_received` (provider error) | A failed call | `response_status: error`, `error_type: rate_limit` (every 429, `insufficient_quota` included) |
| `ai_otel_span` | With `EMIT_SPANS=1`, each call finished | `span_name: chat <model>`, `gen_ai.operation_name: chat`, `interaction_id` (same as its answer), token counts |

Every event has `userId: user_42` and the forwarded `anonymousId`. `context.wrapperLibrary.integration` is `openai`, except on `ai_user_action` (`manual`) and `ai_otel_span` (`tracing`).

Against the real API, through the recording proxy, with the events checked against that recording (skipped without `OPENAI_API_KEY`):

```bash
uv run pytest tests/e2e/test_examples.py -m live -k openai-quickstart
```

Content capture is on, so events carry prompt and answer text. The library default is off: review for PII before enabling it in production.
