# Anthropic on Bedrock and Vertex AI

Claude Haiku 4.5 through the Anthropic SDK's own cloud clients, `AnthropicBedrock` (InvokeModel) or `AnthropicVertex` (rawPredict): one answer, then one streamed answer (`messages.stream()`). `wrap_anthropic(client, provider=...)` reports the calls as `aws.bedrock` or `gcp.vertex_ai`, and one price registered for `claude-haiku-4-5` matches both the Bedrock inference profile and the Vertex model ID (see `prices.py`).

## Run

```bash
cp .env.example .env    # ANTHROPIC_CLOUD=bedrock or vertex, and that cloud's settings
uv run python main.py
```

- Bedrock: a Bedrock API key (`AWS_BEARER_TOKEN_BEDROCK`) and `AWS_REGION`; `BEDROCK_MODEL_ID` overrides the model.
- Vertex AI: `ANTHROPIC_VERTEX_PROJECT_ID` and `CLOUD_ML_REGION`; credentials from Application Default Credentials, or an access token in `ANTHROPIC_VERTEX_ACCESS_TOKEN`; `VERTEX_MODEL_ID` overrides the model.

## Test without keys

```bash
uv run pytest tests/e2e/test_examples_anthropic.py -m e2e -k anthropic_cloud
```

From the repository root: replays `spec/fixtures/cassettes/examples/node-anthropic-cloud-bedrock.json` and `node-anthropic-cloud-vertex.json` (shared with the Node.js SDK) through the mock LLM server, once per cloud, and checks every event field and the cost against them. A third test answers Vertex with 429s until the client's retries are used up and checks the error event.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | Each of the two questions | `feature: anthropic_cloud_example`, `prompt_text` |
| `ai_response_received` | Plain answer, then streamed answer | `primary_provider` and `usage_breakdown[].provider` are `aws.bedrock` or `gcp.vertex_ai`; `primary_model` is the cloud model ID (`us.anthropic.claude-haiku-4-5-...` or `claude-haiku-4-5@...`); `total_cost_usd` from the `claude-haiku-4-5` price |
| `ai_response_received` | Retries used up (429s) | `response_status: error`, `error_type: rate_limit`; the script exits with code 1 |

Against the real clouds, through the recording proxy, with the events checked against that recording (skipped without each cloud's credentials):

```bash
uv run pytest tests/e2e/test_examples_anthropic.py -m live -k anthropic_cloud
```

Content capture is on, so events carry prompt and answer text. The library default is off: review for PII before enabling it in production.
