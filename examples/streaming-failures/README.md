# Streaming failures

Streams an Anthropic answer in which the model calls two tools in parallel (`lookup_customer`, `lookup_order`), and the stream does not finish:

- `python main.py abort`: the user presses stop while the second tool call is streaming in. Leaving the `with` block closes the stream; the SDK records a cancelled call.
- `python main.py provider-error`: the provider sends an `error` event mid-stream; the Anthropic SDK raises and the example exits with code 1.

Either way `ai_response_received` keeps what was seen before the failure: `response_status` `cancelled` or `error`, the input and output tokens from `message_start`, and both tool calls in `tool_call_count` and `tool_breakdown`. That partial usage is never priced, so `total_cost_usd` is absent.

## Run

```sh
cd examples/streaming-failures
cp .env.example .env    # fill in ANTHROPIC_API_KEY, RUDDERSTACK_WRITE_KEY and RUDDERSTACK_DATA_PLANE_URL
uv run python main.py abort
```

A real API cannot be made to fail mid-stream, so `provider-error` only fails against the test cassette.

## Test without keys

`-m e2e` replays `spec/fixtures/cassettes/examples/python-streaming-failures.json`, a real recorded stream (the abort happens client-side), and `python-streaming-failures-provider-error.json`, derived from it by cutting the stream where the user stops and appending Anthropic's documented `error` event (`synthetic: true`). The expected tokens and tools come from the cassette, cut at the same event (`stop_rule.py`). `-m live` records the abort against the real API and checks the events against that recording.
