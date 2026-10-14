# Bedrock Converse: tools and streaming

Wraps a boto3 `bedrock-runtime` client with `wrap_bedrock`. One answer, one interaction: `converse` returns a `get_weather` tool call, the example runs the tool, then `converse_stream` streams the final answer after the tool result. The system prompt ends with a cache point, so the second call reads what the first one wrote to the prompt cache.

## Run

```bash
cp .env.example .env   # then fill in the real values
uv run main.py
```

AWS credentials come from boto3's standard chain. The model needs Converse and tool use; the default is the `us.anthropic.claude-sonnet-4-5-20250929-v1:0` inference profile.

## Events sent

| Event | Count | Notes |
| --- | --- | --- |
| `ai_user_prompt_created` | 1 | |
| `ai_response_received` | 1 | `llm_call_count: 2`, `tool_call_count: 1`, `tool_breakdown` for `get_weather`, `finish_reason: stop` |

Bedrock cache reads and writes are folded into `total_input_tokens`; cache reads also appear in `total_cached_input_tokens`. The registered `claude-sonnet-4-5` price covers the Bedrock model ID, so the events carry `cost_usd` and `total_cost_usd`.

CI runs this example against the local mock server, which replays `spec/fixtures/cassettes/bedrock-converse.json` through the real boto3 client (`AWS_ENDPOINT_URL_BEDROCK_RUNTIME`).
