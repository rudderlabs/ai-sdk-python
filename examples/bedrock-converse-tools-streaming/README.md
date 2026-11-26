# Bedrock Converse: tools and streaming

Wraps a boto3 `bedrock-runtime` client with `wrap_bedrock`. Tool use and the streamed answer form one interaction.

`converse` returns a `get_weather` call. The example runs the tool and passes its result to `converse_stream` for the final answer. The system prompt ends with a cache point. The second call reads the prompt cache written by the first.

## Run

See [Setup](../README.md#setup).

Set `AWS_REGION` and `BEDROCK_MODEL_ID` for your deployment.

AWS credentials come from boto3's standard chain (environment, profile, SSO, role). The model needs Converse and tool use; the default is the `us.anthropic.claude-sonnet-4-5-20250929-v1:0` inference profile. The registered `claude-sonnet-4-5` price covers that model ID.

## Test without keys

```bash
uv run pytest tests/e2e/test_examples.py -m e2e -k bedrock
```

Replays `spec/fixtures/cassettes/bedrock-converse.json` through boto3 with `AWS_ENDPOINT_URL_BEDROCK_RUNTIME`. Checks tokens, cache reads and cost. Also checks delivery of a 429 error before exit code 1.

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
