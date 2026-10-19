# Bedrock Converse: tools and streaming

Wraps a boto3 `bedrock-runtime` client with `wrap_bedrock`. One answer, one interaction: `converse` returns a `get_weather` tool call, the example runs the tool, then `converse_stream` streams the final answer after the tool result. The system prompt ends with a cache point, so the second call reads what the first one wrote to the prompt cache.

## Run

```bash
cp .env.example .env    # RUDDERSTACK_WRITE_KEY, RUDDERSTACK_DATA_PLANE_URL, AWS_REGION, BEDROCK_MODEL_ID
uv run python main.py
```

AWS credentials come from boto3's standard chain (environment, profile, SSO, role). The model needs Converse and tool use; the default is the `us.anthropic.claude-sonnet-4-5-20250929-v1:0` inference profile. The registered `claude-sonnet-4-5` price covers that model ID.

## Test without keys

```bash
uv run pytest tests/e2e/test_examples.py -m e2e -k bedrock
```

From the repository root: the local mock server replays `spec/fixtures/cassettes/bedrock-converse.json` through the real boto3 client (`AWS_ENDPOINT_URL_BEDROCK_RUNTIME`), and the test checks the answer's tokens, cache reads and cost against it. A second test checks that a provider 429 still delivers the error event before the script exits with code 1.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | Start of the interaction | `prompt_text` |
| `ai_response_received` | After the streamed answer | `response_status: success`, `primary_provider: aws.bedrock`, `primary_model: us.anthropic.claude-sonnet-4-5-20250929-v1:0`, `llm_call_count: 2`, `tool_call_count: 1`, `tool_breakdown` with `get_weather` (`call_count: 1`), `finish_reason: stop`, `total_input_tokens` (cache reads and writes included), `total_cached_input_tokens`, `total_cost_usd`, `response_text` |
| `ai_response_received` (provider error) | A failed call | `response_status: error`, `error_type: rate_limit` |

Both events have `userId: user_42`, the forwarded `anonymousId`, and `context.wrapperLibrary.integration: bedrock`.

Against the real API (skipped without `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and `AWS_REGION`):

```bash
uv run pytest tests/e2e/test_examples.py -m live -k bedrock
```

Content capture is on, so events carry prompt and answer text. The library default is off: review for PII before enabling it in production.
