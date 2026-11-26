# Anthropic on Bedrock and Vertex AI

Runs Claude Haiku 4.5 through the Anthropic SDK's cloud clients. It produces one plain answer and one answer with `messages.stream()`.

`AnthropicBedrock` uses InvokeModel. `AnthropicVertex` uses rawPredict. `wrap_anthropic(client, provider=...)` reports them as `aws.bedrock` and `gcp.vertex_ai`. The `claude-haiku-4-5` price in `prices.py` matches both the Bedrock inference profile and the Vertex model ID.

## Run

See [Setup](../README.md#setup).

Set `ANTHROPIC_CLOUD` to `bedrock` or `vertex`.

- Bedrock: a Bedrock API key (`AWS_BEARER_TOKEN_BEDROCK`) and `AWS_REGION`; `BEDROCK_MODEL_ID` overrides the model.
- Vertex AI: `ANTHROPIC_VERTEX_PROJECT_ID` and `CLOUD_ML_REGION`; credentials from Application Default Credentials, or an access token in `ANTHROPIC_VERTEX_ACCESS_TOKEN`; `VERTEX_MODEL_ID` overrides the model.

## Test without keys

```bash
uv run pytest tests/e2e/test_examples_anthropic.py -m e2e -k anthropic_cloud
```

Replays `spec/fixtures/cassettes/examples/node-anthropic-cloud-bedrock.json` and `spec/fixtures/cassettes/examples/node-anthropic-cloud-vertex.json` once per cloud. Checks each event field and cost. Also checks Vertex retry exhaustion after 429s.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | Each of the two questions | `feature: anthropic_cloud_example`, `prompt_text` |
| `ai_response_received` | Plain answer, then streamed answer | `primary_provider` and `usage_breakdown[].provider` are `aws.bedrock` or `gcp.vertex_ai`; `primary_model` is the cloud model ID (`us.anthropic.claude-haiku-4-5-...` or `claude-haiku-4-5@...`); `total_cost_usd` from the `claude-haiku-4-5` price |
| `ai_response_received` | Retries used up (429s) | `response_status: error`, `error_type: rate_limit`; the script exits with code 1 |

Live test against the real clouds. Requires each cloud's credentials:

```bash
uv run pytest tests/e2e/test_examples_anthropic.py -m live -k anthropic_cloud
```
