# OpenAI quickstart

Wraps `openai.OpenAI` with `wrap_openai(..., stream_usage=True)` for a plain and a streamed answer. `track_action` adds thumbs-up feedback.

No prices are registered, so matching models use the bundled list prices (`cost_source: default`). See [Cost](../../docs/events.md#cost) for `register_price` overrides.

## Run

See [Setup](../README.md#setup).

Set `OPENAI_API_KEY`. `OPENAI_MODEL` optionally overrides the model.

`OPENAI_BASE_URL` also points it at any OpenAI-compatible endpoint (the local mock, or Ollama with `OPENAI_MODEL=qwen3:1.7b`). `EMIT_SPANS=1` also sends one `ai_otel_span` per model call (`emit_spans`), the product-and-traces setup ([choose a setup](../../docs/tracing.md#choose-a-setup)).

## Test without keys

```bash
uv run pytest tests/e2e/test_examples.py -m e2e -k openai-quickstart
```

Replays `spec/fixtures/cassettes/examples/python-openai-quickstart.json` and checks each event field. Also checks delivery of a 429 `insufficient_quota` error before exit code 1.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | Each of the 2 `ai_interaction`s | `feature: quickstart`, `intent` (`product_question`, then `haiku`), `input_method: text` on the first, `prompt_text` |
| `ai_response_received` | End of each interaction | `response_status: success`, `primary_provider: openai`, `primary_model`, token totals, `latency_ms`; `outcome: answered` on the first; `time_to_first_token_ms` on the streamed one; `response_text`; no `total_cost_usd` |
| `ai_user_action` | After the second answer | `action_type: feedback_given`, `action_details` `{feedback_type: thumbs, feedback_value: true}`, the second answer's `interaction_id`; `context.wrapperLibrary.integration: manual` |
| `ai_response_received` (provider error) | A failed call | `response_status: error`, `error_type: rate_limit` (every 429, `insufficient_quota` included) |
| `ai_otel_span` | With `EMIT_SPANS=1`, each call finished | `span_name: chat <model>`, `gen_ai.operation_name: chat`, `interaction_id` (same as its answer), token counts |

Every event has `userId: user_42` and the forwarded `anonymousId`. `context.wrapperLibrary.integration` is `openai`, except on `ai_user_action` (`manual`) and `ai_otel_span` (`tracing`).

Live test against the real API. Requires `OPENAI_API_KEY`:

```bash
uv run pytest tests/e2e/test_examples.py -m live -k openai-quickstart
```
