# Streaming failures

Streams an Anthropic answer in which the model calls two tools in parallel (`lookup_customer`, `lookup_order`), and the stream does not finish:

- `python main.py abort`: the user presses stop while the second tool call is streaming in. Leaving the `with` block closes the stream; the SDK records a cancelled call.
- `python main.py provider-error`: the provider sends an `error` event mid-stream; the Anthropic SDK raises and the example exits with code 1.

Either way `ai_response_received` keeps what was seen before the failure. That partial usage is never priced, so `total_cost_usd` is absent.

## Run

```bash
cd examples/streaming-failures
cp .env.example .env    # ANTHROPIC_API_KEY, RUDDERSTACK_WRITE_KEY, RUDDERSTACK_DATA_PLANE_URL; optionally ANTHROPIC_MODEL
uv run python main.py abort
```

A real API cannot be made to fail mid-stream, so `provider-error` only fails against the test cassette.

## Test without keys

```bash
uv run pytest tests/e2e/test_examples_runtime.py -m e2e -k streaming_failures
```

From the repository root: replays `spec/fixtures/cassettes/examples/python-streaming-failures.json`, a real recorded stream (the abort happens client-side), and `python-streaming-failures-provider-error.json`, derived from it by cutting the stream where the user stops and appending Anthropic's documented `error` event (`synthetic: true`). The expected tokens and tools come from the cassette, cut at the same event (`stop_rule.py`).

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | Before the stream starts | `feature: streaming_failures_example`, `prompt_text` |
| `ai_response_received` | When the stream stops or fails | `response_status: cancelled` with `error_type: cancelled` (abort), or `response_status: error` with another `error_type` (provider error); `llm_call_count: 1`; `total_input_tokens` / `total_output_tokens` from `message_start`; both tool calls in `tool_call_count` and `tool_breakdown`; `finish_reason` as seen; no `total_cost_usd` |

The abort against the real API, through the recording proxy, with the events checked against that recording (skipped without `ANTHROPIC_API_KEY`):

```bash
uv run pytest tests/e2e/test_examples_runtime.py -m live -k streaming_failures
```

Content capture is on, so events carry prompt and answer text. The library default is off: review for PII before enabling it in production.
