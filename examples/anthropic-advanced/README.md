# Anthropic advanced features and cloud clients

`wrap_anthropic` on three routes, one interaction each:

- `advanced` (default): the Anthropic API with extended thinking (`budget_tokens: 1024`) and a system prompt cached for one hour (`cache_control: {"type": "ephemeral", "ttl": "1h"}`). The same request runs twice: the first call writes the cache, the second reads it. The response event reports `total_reasoning_tokens`, `total_cache_write_tokens` and `total_cached_input_tokens`, and prices one-hour writes at `cache_write_1h_per_mtok`.
- `bedrock`: the official `AnthropicBedrock` client (InvokeModel), reported as `aws.bedrock`.
- `vertex`: the official `AnthropicVertex` client (rawPredict), reported as `gcp.vertex_ai`.

One `register_price("claude-sonnet-4-5", ...)` prices all three: Bedrock's `global.anthropic.` prefix and `-v1:0` suffix and Vertex's `@20250929` revision still match it.

Events sent: `ai_user_prompt_created`, `ai_response_received`.

```bash
cp .env.example .env
uv run python main.py            # advanced
uv run python main.py bedrock    # AWS credentials and AWS_REGION
uv run python main.py vertex     # gcloud auth application-default login
```

Content capture is on (`capture_content=True`), so events carry `prompt_text` and `response_text`. The library default is off; review for PII before enabling it in production. On a provider error the script prints one line, still delivers the `response_status: error` event, and exits with code 1.

## Test without keys

`uv run pytest tests/e2e/test_examples_anthropic_cloud.py -m e2e` replays `spec/fixtures/cassettes/examples/node-anthropic-{advanced,bedrock-sdk,vertex-sdk}.json` (shared with the Node.js SDK) through the real clients against the local mock server, and checks every event field against the cassette.
